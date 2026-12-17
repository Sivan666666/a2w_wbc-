#!/usr/bin/env python3
"""Stage 3A Pre-Training GPU Physics-Consistency Probe (zero training, frozen Polish4K Actor).

Verifies directly in Isaac Gym physics BEFORE launching 3K training:
1. No-DR noiseless orthogonal +/-20N / +/-40N probe (X, Y, Z) + zero-force check:
   - Sign correlation > 0.95 on all 3 axes (zero sign inversion, zero frame mismatch).
   - Zero-force bias & axis RMSE for:
       (A) grav_only (use_coriolis=False, use_inertia=False)
       (B) grav_plus_coriolis (use_coriolis=True, use_inertia=False)
       (C) full_rnea (use_coriolis=True, use_inertia=True)
2. Full-DR noisy short rollout (64 envs x 500 steps, full [60,30,40] N):
   - Compares grav_only vs grav_plus_coriolis vs full_rnea on noisy realistic closed-loop F_phys RMSE,
     p95/p99 error, and clip fraction, ensuring zero NaN/Inf and confirming the cleanest F_phys dynamic configuration.
"""
# IMPORTANT: import isaacgym before torch!
import isaacgym
import legged_gym.envs  # noqa: F401
from isaacgym import gymapi, gymutil
from isaacgym.torch_utils import quat_apply

import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from bootstrap.full_task_utils import finite_tree
from bootstrap.isaaclab_bringup_common import sha256_file, write_json
from bootstrap.stage3a_fphys_train import (
    EXPECTED_POLISH4K_BYTES,
    EXPECTED_POLISH4K_ITER,
    EXPECTED_POLISH4K_SHA256,
    PLAN_ID,
    seed_all,
)
from legged_gym.b2_gym_learn.rsl_rl_stage2 import Stage2Runner
from legged_gym.envs.a2w.stage3a_fphys_config import A2WStage3aFphysCfg
from legged_gym.envs.a2w.stage3a_fphys_task import A2WStage3aFphysTask
from legged_gym.envs.a2w.stage2_clean60n_h043_kd15_polish_config import A2WStage2Clean60nH043Kd15PolishTrainCfg
from legged_gym.utils import class_to_dict


ORTHO_PROBES = [
    ('P00_zero',      (0.0,   0.0,   0.0),  None),
    ('P01_posX_20N',  (20.0,  0.0,   0.0),  0),
    ('P02_negX_20N',  (-20.0, 0.0,   0.0),  0),
    ('P03_posX_40N',  (40.0,  0.0,   0.0),  0),
    ('P04_negX_40N',  (-40.0, 0.0,   0.0),  0),
    ('P05_posY_20N',  (0.0,   20.0,  0.0),  1),
    ('P06_negY_20N',  (0.0,  -20.0,  0.0),  1),
    ('P07_posZ_20N',  (0.0,   0.0,   20.0), 2),
    ('P08_negZ_20N',  (0.0,   0.0,  -20.0), 2),
    ('P09_negZ_40N',  (0.0,   0.0,  -40.0), 2),
    ('P10_roll_X20',  (20.0,  0.0,   0.0),  0),  # rolling + turning under +20N X
    ('P11_roll_Z_m20',(0.0,   0.0,  -20.0), 2),  # rolling + turning under -20N Z
]


def _build_probe_env(num_envs, seed, nodr_noiseless):
    seed_all(seed)
    cfg = A2WStage3aFphysCfg()
    cfg.env.num_envs = int(num_envs)
    cfg.env.send_timeouts = True
    cfg.seed = int(seed)
    cfg.domain_rand.push_robots = False
    cfg.commands.ranges.lin_vel_y = [0.0, 0.0]
    cfg.control.gripper_closed_prob = 1.0
    cfg.control.gripper_closed_rad = 0.0
    if nodr_noiseless:
        cfg.env.teleop_mode = True
        cfg.noise.add_noise = False
        cfg.domain_rand.randomize_pd_gains = False
        cfg.domain_rand.randomize_action_delay = False
        cfg.domain_rand.randomize_friction = False
        cfg.domain_rand.randomize_restitution = False
        cfg.domain_rand.randomize_all_body_mass = False
        cfg.domain_rand.randomize_all_body_inertia = False
        cfg.domain_rand.randomize_base_mass = False
        cfg.domain_rand.randomize_gripper_mass = False
        cfg.domain_rand.randomize_base_com = False
        cfg.init_state.origin_perturb_range = 0.0
        cfg.init_state.rand_yaw_range = 0.0
    else:
        cfg.env.teleop_mode = False
        cfg.noise.add_noise = True

    sim_params = gymapi.SimParams()
    gymutil.parse_sim_config(class_to_dict(cfg.sim), sim_params)
    sim_params.use_gpu_pipeline = True
    sim_params.physx.use_gpu = True
    sim_params.physx.num_threads = 2

    env = A2WStage3aFphysTask(cfg, sim_params, gymapi.SIM_PHYSX, 'cuda:0', headless=True)
    return env, cfg


def _eval_variants_on_step(env):
    """Evaluate grav_only, grav_coriolis, and full_rnea on the current step's noisy proprioception & tau_arm."""
    proprio_71 = env.proprio_obs_history[:, -1, :]
    base_omega = proprio_71[:, 0:3] / float(env.obs_scales.ang_vel)
    proj_grav = proprio_71[:, 3:6]
    q_arm = proprio_71[:, 18:24] + env.default_dof_pos[:, env.ari]
    q_g = proprio_71[:, 68:69]
    if env._arm_torque_step_count > 0:
        tau_arm = env._arm_torque_step_sum / float(env._arm_torque_step_count)
    else:
        tau_arm = env.torques[:, env.ari].detach()

    out = {}
    for name, uc, ui in (
        ('grav_only', False, False),
        ('grav_coriolis', True, False),
        ('full_rnea', True, True),
    ):
        d = env.z1_dyn.compute_f_phys(
            q_arm=q_arm,
            tau_arm=tau_arm,
            projected_gravity=proj_grav,
            dq_arm=env._prev_dq_arm_filt,
            ddq_arm=env._prev_ddq_arm_filt,
            q_g=q_g,
            dq_g=env._prev_dq_g_filt,
            ddq_g=env._prev_ddq_g_filt,
            base_ang_vel=base_omega,
            base_ang_acc=env._prev_base_domega_filt,
            damping_lambda=float(env.cfg.env.fphys_damping_lambda),
            f_clip_n=float(env.cfg.env.fphys_clip_n),
            use_coriolis=uc,
            use_inertia=ui,
        )
        out[name] = d['f_phys_yaw'].detach().cpu().numpy().astype(np.float64)
    return out


def _err_summary(pred, gt):
    err = pred - gt
    l2 = np.linalg.norm(err, axis=-1)
    vec_rmse = float(np.sqrt(np.mean(np.sum(err * err, axis=-1))))
    axis_rmse = [round(float(np.sqrt(np.mean(err[..., i] ** 2))), 4) for i in range(3)]
    axis_bias = [round(float(np.mean(err[..., i])), 4) for i in range(3)]
    axis_corr = []
    for i in range(3):
        x = gt[..., i].reshape(-1)
        y = pred[..., i].reshape(-1)
        if np.std(x) > 1e-6 and np.std(y) > 1e-6:
            axis_corr.append(round(float(np.corrcoef(x, y)[0, 1]), 5))
        else:
            axis_corr.append(None)
    return {
        'vector_rmse_N': round(vec_rmse, 4),
        'mean_l2_N': round(float(l2.mean()), 4),
        'p95_l2_N': round(float(np.percentile(l2, 95)), 4),
        'p99_l2_N': round(float(np.percentile(l2, 99)), 4),
        'axis_rmse_N': axis_rmse,
        'axis_bias_N': axis_bias,
        'axis_corr': axis_corr,
    }


def main():
    run = Path(os.environ['UNIFP_RUN']).resolve(strict=True)
    seed = int(os.environ.get('UNIFP_SEED', '42'))
    base_ckpt = Path(os.environ['UNIFP_BASE_POLISH4K']).resolve(strict=True)
    base_sha = sha256_file(base_ckpt)
    base_bytes = int(base_ckpt.stat().st_size)
    assert base_sha == EXPECTED_POLISH4K_SHA256 and base_bytes == EXPECTED_POLISH4K_BYTES

    t0 = time.monotonic()
    report = {
        'plan_id': PLAN_ID,
        'probe': 'stage3a_fphys_physics_consistency_probe',
        'seed': seed,
        'base_polish4k_checkpoint': str(base_ckpt),
        'base_polish4k_sha256': base_sha,
        'gpu_uuid': os.environ.get('UNIFP_GPU_UUID', ''),
    }

    # --- PART 1: No-DR noiseless orthogonal +/-20/40 N probe (48 envs = 12 regimes x 4) ---
    per_reg = 4
    n_env_p1 = len(ORTHO_PROBES) * per_reg
    env1, _ = _build_probe_env(n_env_p1, seed, nodr_noiseless=True)
    try:
        # Use Polish4K's own Stage2Runner policy (reading proprio_history_71) to drive the robot cleanly!
        train_p4k = class_to_dict(A2WStage2Clean60nH043Kd15PolishTrainCfg())
        # Temporarily alias proprio_history -> proprio_history_71 for Polish4K frozen rollout
        runner1 = Stage2Runner(env1, train_p4k, device='cuda:0')
        loaded1 = runner1.load(str(base_ckpt), load_optimizer=False, restore_rng=False)
        assert int(loaded1.get('iter', -1)) == EXPECTED_POLISH4K_ITER
        pol1 = runner1.get_inference_policy()

        onset = 100
        total_steps_p1 = 350

        def _override1(e, step_i):
            e.commands[:, :] = 0.0
            e.ee_goal_hybrid[:, 0] = 0.55
            e.ee_goal_hybrid[:, 1] = 0.00
            e.ee_goal_hybrid[:, 2] = 0.50
            e.ee_goal_orn_local_quat[:, :] = 0.0
            e.ee_goal_orn_local_quat[:, 3] = 1.0
            e.gripper_target[:, 0] = 0.0
            e.current_f_ext_world[:, :] = 0.0
            e.current_f_cmd_local[:, :] = 0.0
            for idx, (rname, f_xyz, _) in enumerate(ORTHO_PROBES):
                sl = slice(idx * per_reg, (idx + 1) * per_reg)
                if rname.startswith('P10_') or rname.startswith('P11_'):
                    e.commands[sl, 0] = 0.35
                    e.commands[sl, 2] = 0.25
                if step_i >= onset:
                    fl = torch.tensor(f_xyz, dtype=torch.float32, device=e.device).unsqueeze(0).expand(per_reg, 3)
                    e.current_f_ext_world[sl] = quat_apply(e.base_yaw_quat[sl], fl)

        env1.set_command_override_fn(_override1)
        obs = env1.reset_all_and_fill_obs()

        gt_list = []
        p4k_list = []
        var_lists = {k: [] for k in ('grav_only', 'grav_coriolis', 'full_rnea')}
        with torch.no_grad():
            for t in range(total_steps_p1):
                obs_p4k = {'actor_obs': obs['actor_obs'], 'proprio_history': obs['proprio_history_71']}
                est_p4k = runner1.predict_estimator(obs_p4k)
                gt_f = (obs['estimator_target'][:, 3:6] / 0.02).cpu().numpy().astype(np.float64)
                p4k_f = (est_p4k[:, 3:6] / 0.02).cpu().numpy().astype(np.float64)
                v_out = _eval_variants_on_step(env1)
                assert finite_tree((est_p4k, obs['f_phys_yaw_N']))

                gt_list.append(gt_f)
                p4k_list.append(p4k_f)
                for k in var_lists:
                    var_lists[k].append(v_out[k])

                act = pol1(obs_p4k)
                obs, _, _, _ = env1.step(act)

        gt_arr = np.stack(gt_list, axis=0)      # (T, N, 3)
        p4k_arr = np.stack(p4k_list, axis=0)
        var_arrs = {k: np.stack(v, axis=0) for k, v in var_lists.items()}

        # Steady window [onset+50 : total_steps_p1]
        w = slice(onset + 50, total_steps_p1)
        p1_variants = {}
        for name, arr in [('polish4k_blackbox', p4k_arr)] + list(var_arrs.items()):
            overall = _err_summary(arr[w], gt_arr[w])
            per_probe = {}
            for idx, (rname, f_xyz, p_ax) in enumerate(ORTHO_PROBES):
                sl = slice(idx * per_reg, (idx + 1) * per_reg)
                st = _err_summary(arr[w, sl], gt_arr[w, sl])
                st['mean_pred_N'] = [round(float(arr[w, sl, i].mean()), 3) for i in range(3)]
                st['mean_gt_N'] = [round(float(gt_arr[w, sl, i].mean()), 3) for i in range(3)]
                per_probe[rname] = st
            p1_variants[name] = {'overall': overall, 'per_probe': per_probe}

        report['part1_nodr_noiseless_ortho'] = {
            'num_envs': n_env_p1,
            'steps': total_steps_p1,
            'steady_window': [onset + 50, total_steps_p1],
            'variants': p1_variants,
        }
    finally:
        env1.gym.destroy_sim(env1.sim)

    # --- PART 2: Full-DR Noisy 64 envs x 500 steps full [60,30,40] N ---
    n_env_p2 = 64
    total_steps_p2 = 500
    warmup_p2 = 100
    env2, _ = _build_probe_env(n_env_p2, seed + 1, nodr_noiseless=False)
    try:
        train_p4k = class_to_dict(A2WStage2Clean60nH043Kd15PolishTrainCfg())
        runner2 = Stage2Runner(env2, train_p4k, device='cuda:0')
        runner2.load(str(base_ckpt), load_optimizer=False, restore_rng=False)
        pol2 = runner2.get_inference_policy()

        env2.low_speed_wheel_ramp = 1.0
        env2.set_force_curriculum_for_update(10000)
        obs = env2.reset_all_and_fill_obs()
        all_ids = torch.arange(n_env_p2, device=env2.device)
        env2._resample_force_targets(all_ids)
        env2.update_curr_ee_goal(allow_resample=False)
        env2.compute_observations()
        obs = env2.get_observations()

        gt_list2 = []
        p4k_list2 = []
        var_lists2 = {k: [] for k in ('grav_only', 'grav_coriolis', 'full_rnea')}
        with torch.no_grad():
            for t in range(total_steps_p2):
                obs_p4k = {'actor_obs': obs['actor_obs'], 'proprio_history': obs['proprio_history_71']}
                est_p4k = runner2.predict_estimator(obs_p4k)
                gt_f = (obs['estimator_target'][:, 3:6] / 0.02).cpu().numpy().astype(np.float64)
                p4k_f = (est_p4k[:, 3:6] / 0.02).cpu().numpy().astype(np.float64)
                v_out = _eval_variants_on_step(env2)
                assert finite_tree((est_p4k, obs['f_phys_yaw_N']))

                gt_list2.append(gt_f)
                p4k_list2.append(p4k_f)
                for k in var_lists2:
                    var_lists2[k].append(v_out[k])

                act = pol2(obs_p4k)
                obs, _, _, _ = env2.step(act)

        gt2 = np.stack(gt_list2, axis=0)[warmup_p2:]
        p4k2 = np.stack(p4k_list2, axis=0)[warmup_p2:]
        nz_mask = np.linalg.norm(gt2, axis=-1) > 1e-6
        z_mask = ~nz_mask

        p2_variants = {}
        for name, arr in [('polish4k_blackbox', p4k2)] + [(k, np.stack(v, axis=0)[warmup_p2:]) for k, v in var_lists2.items()]:
            p2_variants[name] = {
                'all': _err_summary(arr, gt2),
                'zero_external': _err_summary(arr[z_mask], gt2[z_mask]) if z_mask.any() else None,
                'nonzero_external': _err_summary(arr[nz_mask], gt2[nz_mask]) if nz_mask.any() else None,
            }

        report['part2_fulldr_noisy_60n'] = {
            'num_envs': n_env_p2,
            'steps': total_steps_p2,
            'warmup_steps': warmup_p2,
            'nonzero_frac': round(float(nz_mask.mean()), 4),
            'variants': p2_variants,
        }
    finally:
        env2.gym.destroy_sim(env2.sim)

    # Check sign consistency on No-DR noiseless probe
    best_nodr = report['part1_nodr_noiseless_ortho']['variants']['grav_coriolis']['overall']
    corrs = best_nodr['axis_corr']
    sign_ok = all((c is not None and c > 0.95) for c in corrs)
    best_noisy_name = min(
        ('grav_only', 'grav_coriolis', 'full_rnea'),
        key=lambda k: report['part2_fulldr_noisy_60n']['variants'][k]['all']['vector_rmse_N'],
    )
    report['recommendation'] = {
        'sign_consistency_passed': sign_ok,
        'nodr_grav_coriolis_axis_corr': corrs,
        'best_noisy_fulldr_variant': best_noisy_name,
        'noisy_all_rmse_N': {
            k: report['part2_fulldr_noisy_60n']['variants'][k]['all']['vector_rmse_N']
            for k in ('polish4k_blackbox', 'grav_only', 'grav_coriolis', 'full_rnea')
        },
        'nodr_all_rmse_N': {
            k: report['part1_nodr_noiseless_ortho']['variants'][k]['overall']['vector_rmse_N']
            for k in ('polish4k_blackbox', 'grav_only', 'grav_coriolis', 'full_rnea')
        },
    }
    report['elapsed_s'] = round(time.monotonic() - t0, 2)
    report['passed'] = bool(sign_ok)
    write_json(run / 'physics_probe.json', report)
    print(
        'STAGE3A_PHYSICS_PROBE_DONE passed=%s corr=%s best_noisy=%s nodr_rmse=%s noisy_rmse=%s elapsed=%.1fs'
        % (
            report['passed'],
            corrs,
            best_noisy_name,
            report['recommendation']['nodr_all_rmse_N'],
            report['recommendation']['noisy_all_rmse_N'],
            report['elapsed_s'],
        ),
        flush=True,
    )
    assert sign_ok, 'STOP CONDITION: F_phys sign consistency check failed! corrs=%s' % (corrs,)


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.exit(1)
