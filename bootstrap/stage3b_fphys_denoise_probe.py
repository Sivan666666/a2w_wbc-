#!/usr/bin/env python3
"""Stage 3B Pre-Training 2-Minute GPU F_phys Denoising Ablation Probe (zero training, frozen Polish4K Actor).

Compares Stage 3A baseline F_phys vs Stage 3B candidate denoised F_phys variants on the EXACT SAME rollouts:
1. Part 1: No-DR noiseless orthogonal static/rolling probe INCLUDING +80 N X DC gain check!
2. Part 2A: Full-DR noisy [60, 30, 40] N force rollout (64 envs x 500 steps)
3. Part 2B: Full-DR noisy zero-force (noforce) rollout (64 envs x 500 steps)

Measures for EVERY candidate:
- Static DC gain at 20 N, 40 N, 80 N & 3-axis correlation (> 0.98)
- Full-DR force & noforce RMSE, mean_l2, p95, p99, |F_phys| > 20 N frac, |F_phys| > 50 N frac, clip% (>=150 N)
"""
# IMPORTANT: import isaacgym before torch!
import isaacgym
import legged_gym.envs  # noqa: F401
from isaacgym import gymapi, gymutil
from isaacgym.torch_utils import quat_apply

import json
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
from bootstrap.stage3b_fphys_denoise_train import (
    EXPECTED_POLISH4K_BYTES,
    EXPECTED_POLISH4K_ITER,
    EXPECTED_POLISH4K_SHA256,
    PLAN_ID,
    seed_all,
)
from legged_gym.b2_gym_learn.rsl_rl_stage2 import Stage2Runner
from legged_gym.envs.a2w.stage2_clean60n_h043_kd15_polish_config import A2WStage2Clean60nH043Kd15PolishTrainCfg
from legged_gym.envs.a2w.stage3b_fphys_denoise_config import A2WStage3bFphysDenoiseCfg
from legged_gym.envs.a2w.stage3b_fphys_denoise_task import A2WStage3bFphysDenoiseTask
from legged_gym.utils import class_to_dict


ORTHO_PROBES = [
    ('P00_zero',       (0.0,   0.0,   0.0),  None),
    ('P01_posX_20N',   (20.0,  0.0,   0.0),  0),
    ('P02_negX_20N',   (-20.0, 0.0,   0.0),  0),
    ('P03_posX_40N',   (40.0,  0.0,   0.0),  0),
    ('P04_posX_80N',   (80.0,  0.0,   0.0),  0),  # 80 N DC gain check (ramp 0.4s)
    ('P05_posY_20N',   (0.0,   20.0,  0.0),  1),
    ('P06_negY_20N',   (0.0,  -20.0,  0.0),  1),
    ('P07_posZ_20N',   (0.0,   0.0,   20.0), 2),
    ('P08_negZ_20N',   (0.0,   0.0,  -20.0), 2),
    ('P09_negZ_40N',   (0.0,   0.0,  -40.0), 2),
    ('P10_roll_X20',   (20.0,  0.0,   0.0),  0),
    ('P11_roll_Z_m20', (0.0,   0.0,  -20.0), 2),
]

# Candidate denoising grid:
# (name, use_direct_dq, lam, use_coriolis, use_inertia, skip_lpf_alpha, tau_lpf_alpha)
CANDIDATES = [
    ('C0_3A_baseline',          False, 0.02, True,  True,  1.00, 1.00),
    ('C1_dirDQ_lam02_inerT',    True,  0.02, True,  True,  1.00, 1.00),
    ('C2_dirDQ_lam02_inerF',    True,  0.02, True,  False, 1.00, 1.00),
    ('C3_dirDQ_lam04_inerF',    True,  0.04, True,  False, 1.00, 1.00),
    ('C4_dirDQ_lam06_inerF',    True,  0.06, True,  False, 1.00, 1.00),
    ('C5_dirDQ_lam08_inerF',    True,  0.08, True,  False, 1.00, 1.00),
    ('C6_dirDQ_lam05_lpf050',   True,  0.05, True,  False, 0.50, 1.00),
    ('C7_dirDQ_lam05_lpf035',   True,  0.05, True,  False, 0.35, 1.00),
    ('C8_dirDQ_lam06_lpf040',   True,  0.06, True,  False, 0.40, 1.00),
    ('C9_dirDQ_lam06_lpf030',   True,  0.06, True,  False, 0.30, 1.00),
    ('C10_dirDQ_lam06_gravOnly_lpf040', True, 0.06, False, False, 0.40, 1.00),
    ('C11_dirDQ_lam06_tauLPF040',       True, 0.06, True,  False, 1.00, 0.40),
]


def _build_env(num_envs, seed, nodr_noiseless):
    seed_all(seed)
    cfg = A2WStage3bFphysDenoiseCfg()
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
    return A2WStage3bFphysDenoiseTask(cfg, sim_params, gymapi.SIM_PHYSX, 'cuda:0', headless=True)


class _CandidateEvaluator:
    """Maintains causal per-candidate filter states over identical noisy proprioception & tau_arm streams."""

    def __init__(self, env):
        self.env = env
        N = env.num_envs
        dev = env.device
        self.prev_q_arm = torch.zeros(N, 6, device=dev)
        self.prev_q_g = torch.zeros(N, 1, device=dev)
        self.prev_omega = torch.zeros(N, 3, device=dev)
        self.prev_domega = torch.zeros(N, 3, device=dev)
        # Two kinematics streams: q-diff (Stage 3A) and direct-dq (Stage 3B)
        self.prev_dq_qdiff = torch.zeros(N, 6, device=dev)
        self.prev_ddq_qdiff = torch.zeros(N, 6, device=dev)
        self.prev_dqg_qdiff = torch.zeros(N, 1, device=dev)
        self.prev_ddqg_qdiff = torch.zeros(N, 1, device=dev)

        self.prev_dq_dir = torch.zeros(N, 6, device=dev)
        self.prev_ddq_dir = torch.zeros(N, 6, device=dev)
        self.prev_dqg_dir = torch.zeros(N, 1, device=dev)
        self.prev_ddqg_dir = torch.zeros(N, 1, device=dev)

        self.prev_skip = {c[0]: torch.zeros(N, 3, device=dev) for c in CANDIDATES}
        self.prev_tau_lpf = {c[0]: torch.zeros(N, 6, device=dev) for c in CANDIDATES}

    def step_eval(self):
        e = self.env
        p71 = e.proprio_obs_history[:, -1, :]
        omega = p71[:, 0:3] / float(e.obs_scales.ang_vel)
        pg = p71[:, 3:6]
        q_arm = p71[:, 18:24] + e.default_dof_pos[:, e.ari]
        dq_arm_direct = p71[:, 36:42] / float(e.obs_scales.dof_vel)
        q_g = p71[:, 68:69]
        dq_g_direct = p71[:, 69:70] / float(e.obs_scales.dof_vel)

        if e._arm_torque_step_count > 0:
            tau_raw = e._arm_torque_step_sum / float(e._arm_torque_step_count)
        else:
            tau_raw = e.torques[:, e.ari].detach().clone()

        zmask = (e.episode_length_buf == 0)
        first_mask = (e.episode_length_buf == 1)
        if bool(zmask.any()):
            tau_raw = tau_raw.clone()
            tau_raw[zmask] = 0.0

        dt = float(e.dt)
        # Stage 3A q-diff kinematics
        dq_qd = 0.35 * ((q_arm - self.prev_q_arm) / dt) + 0.65 * self.prev_dq_qdiff
        ddq_qd = 0.20 * ((dq_qd - self.prev_dq_qdiff) / dt) + 0.80 * self.prev_ddq_qdiff
        dqg_qd = 0.35 * ((q_g - self.prev_q_g) / dt) + 0.65 * self.prev_dqg_qdiff
        ddqg_qd = 0.20 * ((dqg_qd - self.prev_dqg_qdiff) / dt) + 0.80 * self.prev_ddqg_qdiff

        # Stage 3B direct-dq kinematics
        dq_dr = 0.35 * dq_arm_direct + 0.65 * self.prev_dq_dir
        ddq_dr = 0.20 * ((dq_dr - self.prev_dq_dir) / dt) + 0.80 * self.prev_ddq_dir
        dqg_dr = 0.35 * dq_g_direct + 0.65 * self.prev_dqg_dir
        ddqg_dr = 0.20 * ((dqg_dr - self.prev_dqg_dir) / dt) + 0.80 * self.prev_ddqg_dir

        domega = 0.25 * ((omega - self.prev_omega) / dt) + 0.75 * self.prev_domega

        if bool(zmask.any()):
            for buf in (dq_qd, ddq_qd, dqg_qd, ddqg_qd, dq_dr, ddq_dr, dqg_dr, ddqg_dr, domega):
                buf[zmask] = 0.0

        self.prev_q_arm = q_arm.clone()
        self.prev_q_g = q_g.clone()
        self.prev_omega = omega.clone()
        self.prev_domega = domega.clone()
        self.prev_dq_qdiff, self.prev_ddq_qdiff = dq_qd.clone(), ddq_qd.clone()
        self.prev_dqg_qdiff, self.prev_ddqg_qdiff = dqg_qd.clone(), ddqg_qd.clone()
        self.prev_dq_dir, self.prev_ddq_dir = dq_dr.clone(), ddq_dr.clone()
        self.prev_dqg_dir, self.prev_ddqg_dir = dqg_dr.clone(), ddqg_dr.clone()

        out = {}
        for name, use_dir, lam, u_cor, u_iner, a_skip, a_tau in CANDIDATES:
            if a_tau < 1.0:
                tau_in = a_tau * tau_raw + (1.0 - a_tau) * self.prev_tau_lpf[name]
                if bool(first_mask.any()):
                    tau_in[first_mask] = tau_raw[first_mask]
                if bool(zmask.any()):
                    tau_in[zmask] = 0.0
                self.prev_tau_lpf[name] = tau_in.clone()
            else:
                tau_in = tau_raw

            d = e.z1_dyn.compute_f_phys(
                q_arm=q_arm,
                tau_arm=tau_in,
                projected_gravity=pg,
                dq_arm=dq_dr if use_dir else dq_qd,
                ddq_arm=ddq_dr if use_dir else ddq_qd,
                q_g=q_g,
                dq_g=dqg_dr if use_dir else dqg_qd,
                ddq_g=ddqg_dr if use_dir else ddqg_qd,
                base_ang_vel=omega,
                base_ang_acc=domega,
                damping_lambda=lam,
                f_clip_n=150.0,
                use_coriolis=u_cor,
                use_inertia=u_iner,
            )
            fp = d['f_phys_yaw'].detach()
            if a_skip < 1.0:
                fp_s = a_skip * fp + (1.0 - a_skip) * self.prev_skip[name]
                if bool(first_mask.any()):
                    fp_s[first_mask] = fp[first_mask]
                if bool(zmask.any()):
                    fp_s[zmask] = 0.0
                self.prev_skip[name] = fp_s.clone()
            else:
                fp_s = fp.clone()
                if bool(zmask.any()):
                    fp_s[zmask] = 0.0
            out[name] = fp_s.cpu().numpy().astype(np.float64)
        return out


def _stats(pred, gt):
    err = pred - gt
    l2 = np.linalg.norm(err, axis=-1)
    fp_n = np.linalg.norm(pred, axis=-1)
    clip_frac = float(np.any(np.abs(pred) >= 149.99, axis=-1).mean())
    corrs = []
    for i in range(3):
        x, y = gt[..., i].reshape(-1), pred[..., i].reshape(-1)
        corrs.append(round(float(np.corrcoef(x, y)[0, 1]), 5) if (np.std(x) > 1e-6 and np.std(y) > 1e-6) else None)
    return {
        'vector_rmse_N': round(float(np.sqrt(np.mean(np.sum(err * err, axis=-1)))), 4),
        'mean_l2_N': round(float(l2.mean()), 4),
        'p50_l2_N': round(float(np.percentile(l2, 50)), 4),
        'p95_l2_N': round(float(np.percentile(l2, 95)), 4),
        'p99_l2_N': round(float(np.percentile(l2, 99)), 4),
        'gt20_frac': round(float((fp_n > 20.0).mean()), 5),
        'gt50_frac': round(float((fp_n > 50.0).mean()), 5),
        'clip_frac': round(clip_frac, 6),
        'axis_corr': corrs,
    }


def _run_random_part(seed, base_ckpt, force_enabled):
    n_env, steps, warmup = 64, 500, 100
    env = _build_env(n_env, seed, nodr_noiseless=False)
    try:
        runner = Stage2Runner(env, class_to_dict(A2WStage2Clean60nH043Kd15PolishTrainCfg()), device='cuda:0')
        runner.load(str(base_ckpt), load_optimizer=False, restore_rng=False)
        pol = runner.get_inference_policy()

        env.low_speed_wheel_ramp = 1.0
        if force_enabled:
            env.set_force_curriculum_for_update(10000)
        else:
            env.force_curriculum_scale = 0.0
            env.force_axis_limit_xyz_n = (0.0, 0.0, 0.0)
            env.force_norm_limit_n = 0.0
            env.target_f_ext_world[:] = 0.0
            env.current_f_ext_world[:] = 0.0
            env.target_f_cmd_local[:] = 0.0
            env.current_f_cmd_local[:] = 0.0

        obs = env.reset_all_and_fill_obs()
        if force_enabled:
            all_ids = torch.arange(n_env, device=env.device)
            env._resample_force_targets(all_ids)
            env.update_curr_ee_goal(allow_resample=False)
            env.compute_observations()
            obs = env.get_observations()

        ev = _CandidateEvaluator(env)
        gt_l = []
        valid_l = []
        cand_l = {c[0]: [] for c in CANDIDATES}
        with torch.no_grad():
            for _t in range(steps):
                obs_p4k = {'actor_obs': obs['actor_obs'], 'proprio_history': obs['proprio_history_71']}
                gt_l.append((obs['estimator_target'][:, 3:6] / 0.02).cpu().numpy().astype(np.float64))
                valid_l.append(obs['valid_est_mask'].cpu().numpy().astype(bool))
                res = ev.step_eval()
                for k in cand_l:
                    cand_l[k].append(res[k])
                act = pol(obs_p4k)
                obs, _, _, _ = env.step(act)

        gt = np.stack(gt_l, axis=0)[warmup:]
        vm = np.stack(valid_l, axis=0)[warmup:]
        nz = (np.linalg.norm(gt, axis=-1) > 1e-6) & vm
        zm = (np.linalg.norm(gt, axis=-1) <= 1e-6) & vm

        summary = {}
        for k, lst in cand_l.items():
            arr = np.stack(lst, axis=0)[warmup:]
            summary[k] = {
                'all_valid': _stats(arr[vm], gt[vm]),
                'zero_valid': _stats(arr[zm], gt[zm]) if zm.any() else None,
                'nonzero_valid': _stats(arr[nz], gt[nz]) if nz.any() else None,
            }
        return summary
    finally:
        env.gym.destroy_sim(env.sim)


def main():
    run = Path(os.environ['UNIFP_RUN']).resolve(strict=True)
    seed = int(os.environ.get('UNIFP_SEED', '42'))
    base_ckpt = Path(os.environ['UNIFP_BASE_POLISH4K']).resolve(strict=True)
    base_sha = sha256_file(base_ckpt)
    assert base_sha == EXPECTED_POLISH4K_SHA256 and int(base_ckpt.stat().st_size) == EXPECTED_POLISH4K_BYTES

    t0 = time.monotonic()
    # --- PART 1: No-DR noiseless static/rolling + 80N X DC gain check ---
    per_reg = 4
    n_env1 = len(ORTHO_PROBES) * per_reg
    env1 = _build_env(n_env1, seed, nodr_noiseless=True)
    try:
        runner1 = Stage2Runner(env1, class_to_dict(A2WStage2Clean60nH043Kd15PolishTrainCfg()), device='cuda:0')
        loaded1 = runner1.load(str(base_ckpt), load_optimizer=False, restore_rng=False)
        assert int(loaded1.get('iter', -1)) == EXPECTED_POLISH4K_ITER
        pol1 = runner1.get_inference_policy()

        onset = 100
        steps1 = 350

        def _ov1(e, step_i):
            e.commands[:, :] = 0.0
            e.ee_goal_hybrid[:, 0] = 0.55
            e.ee_goal_hybrid[:, 1] = 0.00
            e.ee_goal_hybrid[:, 2] = 0.50
            e.ee_goal_orn_local_quat[:, :] = 0.0
            e.ee_goal_orn_local_quat[:, 3] = 1.0
            e.gripper_target[:, 0] = 0.0
            e.current_f_ext_world[:, :] = 0.0
            e.current_f_cmd_local[:, :] = 0.0
            g_hi = min(max((step_i - onset) / 20.0, 0.0), 1.0)
            for idx, (rname, f_xyz, _) in enumerate(ORTHO_PROBES):
                sl = slice(idx * per_reg, (idx + 1) * per_reg)
                if rname.startswith('P10_') or rname.startswith('P11_'):
                    e.commands[sl, 0] = 0.35
                    e.commands[sl, 2] = 0.25
                if step_i >= onset:
                    g = g_hi if rname == 'P04_posX_80N' else 1.0
                    fl = torch.tensor(f_xyz, dtype=torch.float32, device=e.device).unsqueeze(0).expand(per_reg, 3) * g
                    e.current_f_ext_world[sl] = quat_apply(e.base_yaw_quat[sl], fl)

        env1.set_command_override_fn(_ov1)
        obs = env1.reset_all_and_fill_obs()
        ev1 = _CandidateEvaluator(env1)
        gt1_l = []
        c1_l = {c[0]: [] for c in CANDIDATES}
        with torch.no_grad():
            for _t in range(steps1):
                obs_p4k = {'actor_obs': obs['actor_obs'], 'proprio_history': obs['proprio_history_71']}
                gt1_l.append((obs['estimator_target'][:, 3:6] / 0.02).cpu().numpy().astype(np.float64))
                res = ev1.step_eval()
                for k in c1_l:
                    c1_l[k].append(res[k])
                act = pol1(obs_p4k)
                obs, _, _, _ = env1.step(act)

        gt1 = np.stack(gt1_l, axis=0)
        w = slice(onset + 60, steps1)
        p1_summary = {}
        for k, lst in c1_l.items():
            arr = np.stack(lst, axis=0)
            ov = _stats(arr[w], gt1[w])
            # Extract DC gains at +20N X (P01), +40N X (P03), +80N X (P04), +20N Y (P05), -40N Z (P09)
            gains = {}
            for idx, (rname, f_xyz, ax) in enumerate(ORTHO_PROBES):
                sl = slice(idx * per_reg, (idx + 1) * per_reg)
                if ax is not None and rname in ('P01_posX_20N', 'P03_posX_40N', 'P04_posX_80N', 'P05_posY_20N', 'P09_negZ_40N'):
                    m_gt = float(gt1[w, sl, ax].mean())
                    m_pr = float(arr[w, sl, ax].mean())
                    gains[rname] = round(m_pr / m_gt, 4) if abs(m_gt) > 1.0 else None
            p1_summary[k] = {
                'overall': ov,
                'P00_zero_rmse_N': _stats(arr[w, 0:4], gt1[w, 0:4])['vector_rmse_N'],
                'P10_roll_X20_rmse_N': _stats(arr[w, 40:44], gt1[w, 40:44])['vector_rmse_N'],
                'dc_gains': gains,
                'min_static_dc_gain': min(v for v in gains.values() if v is not None),
            }
    finally:
        env1.gym.destroy_sim(env1.sim)

    p2_force = _run_random_part(seed + 1, base_ckpt, force_enabled=True)
    p2_noforce = _run_random_part(seed + 2, base_ckpt, force_enabled=False)

    table = {}
    for c in CANDIDATES:
        name = c[0]
        table[name] = {
            'params': {
                'use_direct_dq': c[1], 'lambda': c[2], 'use_coriolis': c[3],
                'use_inertia': c[4], 'skip_lpf_alpha': c[5], 'tau_lpf_alpha': c[6],
            },
            'nodr_overall_rmse_N': p1_summary[name]['overall']['vector_rmse_N'],
            'nodr_axis_corr': p1_summary[name]['overall']['axis_corr'],
            'nodr_P00_zero_rmse_N': p1_summary[name]['P00_zero_rmse_N'],
            'nodr_P10_roll_rmse_N': p1_summary[name]['P10_roll_X20_rmse_N'],
            'nodr_dc_gains': p1_summary[name]['dc_gains'],
            'nodr_min_dc_gain': p1_summary[name]['min_static_dc_gain'],
            'fulldr_force_all_rmse_N': p2_force[name]['all_valid']['vector_rmse_N'],
            'fulldr_force_p99_N': p2_force[name]['all_valid']['p99_l2_N'],
            'fulldr_force_clip_frac': p2_force[name]['all_valid']['clip_frac'],
            'fulldr_noforce_rmse_N': p2_noforce[name]['all_valid']['vector_rmse_N'],
            'fulldr_noforce_p95_N': p2_noforce[name]['all_valid']['p95_l2_N'],
            'fulldr_noforce_p99_N': p2_noforce[name]['all_valid']['p99_l2_N'],
            'fulldr_noforce_gt20_frac': p2_noforce[name]['all_valid']['gt20_frac'],
            'fulldr_noforce_gt50_frac': p2_noforce[name]['all_valid']['gt50_frac'],
            'fulldr_noforce_clip_frac': p2_noforce[name]['all_valid']['clip_frac'],
        }

    # Check sign consistency on all candidates
    all_sign_ok = all(all(v is not None and v > 0.95 for v in table[c[0]]['nodr_axis_corr']) for c in CANDIDATES)
    report = {
        'plan_id': PLAN_ID,
        'probe': 'stage3b_fphys_denoise_ablation_probe',
        'seed': seed,
        'base_polish4k_sha256': base_sha,
        'gpu_uuid': os.environ.get('UNIFP_GPU_UUID', ''),
        'all_sign_ok': all_sign_ok,
        'elapsed_s': round(time.monotonic() - t0, 2),
        'comparison_table': table,
        'part1_nodr': p1_summary,
        'part2_fulldr_force': p2_force,
        'part2_fulldr_noforce': p2_noforce,
    }
    write_json(run / 'denoise_probe.json', report)
    print('STAGE3B_DENOISE_PROBE_DONE all_sign_ok=%s elapsed=%.1fs' % (all_sign_ok, report['elapsed_s']), flush=True)
    for name, row in table.items():
        print(
            '  %-30s | nodr=%.2fN gainMin=%.3f roll=%.2fN | F_all=%.2fN clip=%.4f | NF=%.2fN p99=%.1fN >20=%.3f >50=%.4f clip=%.5f'
            % (
                name,
                row['nodr_overall_rmse_N'],
                row['nodr_min_dc_gain'],
                row['nodr_P10_roll_rmse_N'],
                row['fulldr_force_all_rmse_N'],
                row['fulldr_force_clip_frac'],
                row['fulldr_noforce_rmse_N'],
                row['fulldr_noforce_p99_N'],
                row['fulldr_noforce_gt20_frac'],
                row['fulldr_noforce_gt50_frac'],
                row['fulldr_noforce_clip_frac'],
            ),
            flush=True,
        )
    assert all_sign_ok, 'STOP CONDITION: Sign consistency failed in Stage 3B denoising probe!'


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.exit(1)
