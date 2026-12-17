#!/usr/bin/env python3
"""4K Stage 2 Clean 60N H043 KD15 Polish training:
Zero new Task code / zero new reward methods (reuses A2WStage2Clean60nTask verbatim).
Direct isomorphic warm-start from H043_KD15 model_8000.pt at full [60, 30, 40] N from u=0.
Adjusts strictly 6 pre-existing reward parameters:
- hip_comfort_limit_rad: 0.25 -> 0.08, hip_comfort: -1.0 -> -8.0, hip_mirror: -0.2 -> -1.0, hip_deviation: -0.3 -> -0.6
- ang_vel_xy: -0.05 -> -0.25, wheel_acc: -5.0e-6 -> -1.5e-5
Preserves control.damping['wheel'] = 1.5 and feet_contact_number = +1.0."""
# IMPORTANT: import isaacgym before torch!
import isaacgym
import legged_gym.envs  # noqa: F401
from isaacgym import gymapi, gymutil

import json
import math
import os
import random
import signal
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from bootstrap.full_task_utils import append, finite_tree
from bootstrap.isaaclab_bringup_common import sha256_file, write_json
from legged_gym.b2_gym_learn.rsl_rl_stage2 import Stage2Runner
from legged_gym.envs.a2w.stage2_clean60n_h043_kd15_polish_config import (
    A2WStage2Clean60nH043Kd15PolishCfg,
    A2WStage2Clean60nH043Kd15PolishTrainCfg,
    SOURCE_ACTIVE_JOINTS,
    STAGE2_ALL_DOFS,
)
from legged_gym.envs.a2w.stage2_clean60n_task import (
    A2WStage2Clean60nTask,
    compute_annealed_entropy_coef,
)
from legged_gym.utils import class_to_dict

PLAN_ID = 'a2wz1-stage2-clean60n-h043-kd15-polish-4k-20261212'
EXPECTED_KD15_SHA256 = '612a3f276c2ad18a9a5307ef48a62c304ec3853e45f49a1d4b8a233d06e90df5'
EXPECTED_KD15_BYTES = 18879332
NUM_ENVS = 4096
STEPS_PER_UPDATE = 24
TOTAL_UPDATES = 4000
SAVE_UPDATES = {0, 200, 1000, 2000, 3000, 4000}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_stage2_clean60n_h043_kd15_polish(num_envs, seed, mode='train'):
    torch.set_num_threads(2)
    seed_all(seed)
    cfg = A2WStage2Clean60nH043Kd15PolishCfg()
    cfg.env.num_envs = int(num_envs)
    cfg.env.send_timeouts = True
    cfg.seed = int(seed)

    if mode == 'train':
        cfg.env.teleop_mode = False
    elif mode == 'nodr_eval':
        cfg.env.episode_length_s = 31.0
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
    elif mode == 'playdr_eval':
        cfg.env.episode_length_s = 31.0
        cfg.env.teleop_mode = True
        cfg.noise.add_noise = False
        cfg.domain_rand.randomize_pd_gains = True
        cfg.domain_rand.randomize_action_delay = True
        cfg.domain_rand.randomize_friction = True
        cfg.domain_rand.randomize_restitution = True
    elif mode == 'video':
        cfg.env.episode_length_s = 65.0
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
        raise ValueError('Unknown Stage 2 Clean 60N H043 KD15 Polish build mode: ' + mode)

    train = A2WStage2Clean60nH043Kd15PolishTrainCfg()
    train.seed = int(seed)
    train.runner.experiment_name = PLAN_ID
    train.runner.max_iterations = TOTAL_UPDATES

    sim_params = gymapi.SimParams()
    gymutil.parse_sim_config(class_to_dict(cfg.sim), sim_params)
    sim_params.use_gpu_pipeline = True
    sim_params.physx.use_gpu = True
    sim_params.physx.num_threads = 2

    env = A2WStage2Clean60nTask(cfg, sim_params, gymapi.SIM_PHYSX, 'cuda:0', headless=True)
    assert env.num_dofs == 23 and env.num_bodies == 32
    assert env.num_actor_obs == 252 and env.num_proprio_history == 1704 and env.num_privileged_obs == 131
    assert env.cfg.domain_rand.push_robots is False
    wheel_kd_vals = env.d_gains[env.wi].detach().cpu().numpy().tolist()
    assert all(abs(v - 1.5) < 1e-5 for v in wheel_kd_vals), 'Expected wheel d_gains==1.5, got %s' % wheel_kd_vals
    return env, train


def main():
    run = Path(os.environ['UNIFP_RUN']).resolve(strict=True)
    seed = int(os.environ.get('UNIFP_SEED', '42'))
    warmstart_kd15 = os.environ.get('UNIFP_WARMSTART_KD15', '').strip()
    resume_ckpt = os.environ.get('UNIFP_RESUME_KD15_POLISH', '').strip()

    models = run / 'models'
    models.mkdir(parents=True, exist_ok=True)
    log_path = run / 'training.jsonl'

    stop_flag = {'requested': False, 'signal': None}

    def _handle_sig(sig, _frame):
        stop_flag['requested'] = True
        stop_flag['signal'] = int(sig)

    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, _handle_sig)

    status = {'plan_id': PLAN_ID, 'seed': seed, 'started': time.time(), 'completed_updates': 0}
    done_updates = 0
    runner = None
    env = None

    try:
        env, train = build_stage2_clean60n_h043_kd15_polish(NUM_ENVS, seed, mode='train')
        train_dict = class_to_dict(train)
        runner = Stage2Runner(env, train_dict, device='cuda:0')

        def save_cp(path, u_done):
            runner.current_learning_iteration = int(u_done)
            runner.completed_updates = int(u_done)
            tmp = path.with_suffix('.tmp')
            runner.save(str(tmp), extra={'plan_id': PLAN_ID, 'stage2_clean60n_h043_kd15_polish': True})
            os.replace(tmp, path)
            return {'path': str(path), 'bytes': int(path.stat().st_size), 'sha256': sha256_file(path)}

        if resume_ckpt:
            res_p = Path(resume_ckpt).resolve(strict=True)
            runner.load(str(res_p), load_optimizer=True, restore_rng=True)
            start_update = int(runner.current_learning_iteration)
            done_updates = start_update
            init_info = {
                'mode': 'resume_clean60n_h043_kd15_polish',
                'checkpoint': str(res_p),
                'sha256': sha256_file(res_p),
                'start_update': start_update,
            }
        else:
            ws_p = Path(warmstart_kd15).resolve(strict=True)
            ws_sha = sha256_file(ws_p)
            ws_bytes = int(ws_p.stat().st_size)
            assert ws_sha == EXPECTED_KD15_SHA256 and ws_bytes == EXPECTED_KD15_BYTES, (
                'STOP CONDITION: H043_KD15 M8K warmstart SHA256/bytes mismatch: sha=%s bytes=%d' % (ws_sha, ws_bytes)
            )
            loaded = runner.load(str(ws_p), load_optimizer=False, restore_rng=False)
            assert int(loaded.get('iter', -1)) == 8000, 'Expected H043_KD15 iter 8000, got %s' % loaded.get('iter')
            runner.current_learning_iteration = 0
            runner.completed_updates = 0
            runner.unfroze_actor = False
            start_update = 0
            done_updates = 0
            init_info = {
                'mode': 'isomorphic_warmstart_h043_kd15_m8k',
                'checkpoint': str(ws_p),
                'sha256': ws_sha,
                'bytes': ws_bytes,
                'source_iter': int(loaded.get('iter', -1)),
            }
            init_info['model_0'] = save_cp(models / 'model_0.pt', 0)

        eff = {
            'plan_id': PLAN_ID,
            'seed': seed,
            'num_envs': NUM_ENVS,
            'steps_per_update': STEPS_PER_UPDATE,
            'total_updates': TOTAL_UPDATES,
            'init_info': init_info,
            'active_policy_joints_22d': list(SOURCE_ACTIVE_JOINTS),
            'all_dofs_contract_23d': list(STAGE2_ALL_DOFS),
            'actor_freeze_updates': int(train.runner.actor_freeze_updates),
            'unfreeze_min_std': float(train.runner.unfreeze_min_std),
            'polish_6param_changes_vs_kd15': {
                'hip_comfort_limit_rad': float(env.cfg.rewards.hip_comfort_limit_rad),
                'hip_comfort': float(env.cfg.rewards.scales.hip_comfort),
                'hip_mirror': float(env.cfg.rewards.scales.hip_mirror),
                'hip_deviation': float(env.cfg.rewards.scales.hip_deviation),
                'ang_vel_xy': float(env.cfg.rewards.scales.ang_vel_xy),
                'wheel_acc': float(env.cfg.rewards.scales.wheel_acc),
                'task_class': env.__class__.__name__,
            },
            'preserved_settings': {
                'control_damping_wheel': float(env.cfg.control.damping['wheel']),
                'runtime_wheel_d_gains': [round(float(v), 4) for v in env.d_gains[env.wi].detach().cpu().numpy().tolist()],
                'feet_contact_number': float(env.cfg.rewards.scales.feet_contact_number),
                'action_rate_wheel': float(env.cfg.rewards.scales.action_rate_wheel),
                'base_height_target_m': float(env.cfg.rewards.base_height_target),
                'force_warmup_end_update': int(env.cfg.commands.force_warmup_end_update),
                'force_ramp_end_update': int(env.cfg.commands.force_ramp_end_update),
                'end_axis_xyz_n': list(env.cfg.commands.force_per_axis_max_xyz_n),
                'end_norm_n': float(env.cfg.commands.force_norm_max_n),
                'entropy_coef_start': float(train.algorithm.entropy_coef_start),
                'entropy_coef_end': float(train.algorithm.entropy_coef_end),
                'entropy_anneal_start_update': int(train.algorithm.entropy_anneal_start_update),
                'entropy_anneal_end_update': int(train.algorithm.entropy_anneal_end_update),
                'max_log_std': float(train.algorithm.max_log_std),
            },
            'reward_scales': {k: v for k, v in class_to_dict(env.cfg.rewards.scales).items() if v != 0},
            'gpu_uuid': os.environ.get('UNIFP_GPU_UUID', ''),
        }
        write_json(run / 'effective-config.json', eff)

        freeze_end = int(train.runner.actor_freeze_updates)
        min_std = float(train.runner.unfreeze_min_std)
        ent_start = float(train.algorithm.entropy_coef_start)
        ent_end = float(train.algorithm.entropy_coef_end)
        ent_u0 = int(train.algorithm.entropy_anneal_start_update)
        ent_u1 = int(train.algorithm.entropy_anneal_end_update)
        t_start = time.monotonic()

        obs = env.reset_all_and_fill_obs()
        all_ids = torch.arange(NUM_ENVS, device=env.device)
        env.set_force_curriculum_for_update(start_update)
        env._resample_force_targets(all_ids)
        env.update_curr_ee_goal(allow_resample=False)
        env.compute_observations()
        obs = env.get_observations()

        for update in range(start_update, TOTAL_UPDATES):
            if stop_flag['requested']:
                yield_cp = models / ('model_yield_u%d.pt' % done_updates)
                save_cp(yield_cp, done_updates)
                status['yield_checkpoint'] = str(yield_cp)
                status['signal'] = stop_flag['signal']
                print('GRACEFUL_SAVE_ON_SIGNAL update=%d path=%s' % (done_updates, yield_cp), flush=True)
                raise InterruptedError('Stopped gracefully on signal %s at update %d' % (stop_flag['signal'], done_updates))

            cur_ent_coef = compute_annealed_entropy_coef(update, ent_start, ent_end, ent_u0, ent_u1)
            runner.alg.set_entropy_coef(cur_ent_coef)

            if update < freeze_end:
                runner.alg.set_actor_frozen(True)
            else:
                if not runner.unfroze_actor:
                    pre_std_min = float(torch.exp(runner.alg.actor_critic.log_std).min().item())
                    runner.alg.set_actor_frozen(False)
                    runner.alg.apply_unfreeze_std_floor(min_std)
                    runner.alg.set_learning_rate(runner.alg.lr_min)
                    post_std_min = float(torch.exp(runner.alg.actor_critic.log_std).min().item())
                    post_lstd_max = float(runner.alg.actor_critic.log_std.max().item())
                    runner.unfroze_actor = True
                    print(
                        'UNFROZE_ACTOR update=%d pre_min_std=%.4f post_min_std=%.4f post_max_log_std=%.4f ent_coef=%.5f reset_lr=%.2e'
                        % (update, pre_std_min, post_std_min, post_lstd_max, cur_ent_coef, runner.alg.learning_rate),
                        flush=True,
                    )
                else:
                    runner.alg.set_actor_frozen(False)

            f_scale = env.set_force_curriculum_for_update(update)

            rew_sum = 0.0
            h_sum = 0.0
            h_lt40_sum = 0.0
            h_lt35_sum = 0.0
            h_min_global = 99.0
            pitch_sum = 0.0
            roll_sum = 0.0
            roll_abs_p95_sum = 0.0
            roll_abs_max_val = 0.0
            hi_pitch_sum = 0.0
            hi_pitch_cnt = 0
            mid_pitch_sum = 0.0
            mid_pitch_cnt = 0
            lo_pitch_sum = 0.0
            lo_pitch_cnt = 0
            tilt_p95_sum = 0.0
            tilt_max_val = 0.0
            nw_sum = 0.0
            ee_err_sum = 0.0
            fext_sum = 0.0
            fcmd_sum = 0.0
            adm_sum = 0.0
            g_err_sum = 0.0
            dof_acc_arm_sq_sum = 0.0
            dof_acc_arm_rms_sum = 0.0
            act_rate_sq_sum = 0.0
            act_rate_arm_sq_sum = 0.0
            wheel_acc_sq_sum = 0.0
            feet_contact_sum = 0.0
            ang_vel_xy_sq_sum = 0.0
            fl_hip_sum = 0.0
            fl_hip_min_global = 99.0
            fl_hip_lt_m8_sum = 0.0
            hip_front_mir_sum = 0.0
            fth_min_global = 99.0
            fth_mean_sum = 0.0
            fth_lt0_sum = 0.0
            fth_lt045_sum = 0.0
            fth_diff_all_sum = 0.0
            fth_diff_ctr_sum = 0.0
            fth_diff_ctr_cnt = 0
            rwx_min_global = 99.0
            rwx_mean_sum = 0.0
            rwx_lt42_sum = 0.0
            rcf_mean_sum = 0.0
            rcf_max_global = -99.0
            rcf_stop_sum = 0.0
            bad_ori_cnt = 0
            base_c_cnt = 0

            with torch.no_grad():
                for _ in range(STEPS_PER_UPDATE):
                    actions = runner.alg.act(obs)
                    obs, rewards, dones, infos = env.step(actions)
                    assert finite_tree((rewards, actions, env.root_states, env.dof_state))
                    runner.alg.process_env_step(rewards, dones, infos)

                    cap = env.capture
                    rew_sum += float(rewards.mean().item())
                    h_t = cap['base_relative_height']
                    h_sum += float(h_t.mean().item())
                    h_lt40_sum += float((h_t < 0.40).float().mean().item())
                    h_lt35_sum += float((h_t < 0.35).float().mean().item())
                    h_mn = float(h_t.min().item())
                    if h_mn < h_min_global:
                        h_min_global = h_mn

                    rp_deg = cap['roll_pitch'] * (180.0 / math.pi)
                    roll_deg = rp_deg[:, 0]
                    pitch_deg = rp_deg[:, 1]
                    roll_sum += float(roll_deg.mean().item())
                    roll_abs = roll_deg.abs()
                    roll_abs_p95_sum += float(torch.quantile(roll_abs, 0.95).item())
                    r_mx = float(roll_abs.max().item())
                    if r_mx > roll_abs_max_val:
                        roll_abs_max_val = r_mx
                    pitch_sum += float(pitch_deg.mean().item())

                    z_tgt = cap['ee_target_hybrid'][:, 2]
                    f_ext_n = torch.norm(cap['f_ext_world'], dim=1)
                    f_cmd_n = torch.norm(cap['f_cmd_local'], dim=1)
                    f_dem = torch.maximum(f_ext_n, f_cmd_n)
                    m_hi = (z_tgt >= 0.70) & (f_dem < 5.0)
                    m_mid = (z_tgt >= 0.45) & (z_tgt < 0.70) & (f_dem < 5.0)
                    m_lo = (z_tgt <= 0.35) | (f_dem >= 30.0)
                    if bool(m_hi.any()):
                        hi_pitch_sum += float(pitch_deg[m_hi].sum().item())
                        hi_pitch_cnt += int(m_hi.sum().item())
                    if bool(m_mid.any()):
                        mid_pitch_sum += float(pitch_deg[m_mid].sum().item())
                        mid_pitch_cnt += int(m_mid.sum().item())
                    if bool(m_lo.any()):
                        lo_pitch_sum += float(pitch_deg[m_lo].sum().item())
                        lo_pitch_cnt += int(m_lo.sum().item())

                    tilt_deg = torch.acos((-cap['projected_gravity'][:, 2]).clamp(-1.0, 1.0)) * (180.0 / math.pi)
                    tilt_p95_sum += float(torch.quantile(tilt_deg, 0.95).item())
                    t_mx = float(tilt_deg.max().item())
                    if t_mx > tilt_max_val:
                        tilt_max_val = t_mx
                    nw_sum += float((cap['non_wheel_contact_count'] > 0.5).float().mean().item())
                    ee_err_sum += float(torch.norm(cap['ee_hybrid'] - cap['ee_target_hybrid'], dim=1).mean().item()) * 100.0
                    fext_sum += float(f_ext_n.mean().item())
                    fcmd_sum += float(f_cmd_n.mean().item())
                    adm_sum += float(torch.norm(cap['admittance_delta_hybrid'], dim=1).mean().item()) * 100.0
                    g_err_sum += float((cap['gripper_q'] - cap['gripper_target']).abs().mean().item())
                    dof_acc_arm_sq_sum += float(cap['dof_acc_arm_sq'].mean().item())
                    dof_acc_arm_rms_sum += float(cap['dof_acc_arm_rms'].mean().item())
                    act_rate_sq_sum += float(cap['action_rate_sq'].mean().item())
                    act_rate_arm_sq_sum += float(cap['action_rate_arm_sq'].mean().item())

                    m_alive = ~cap['done']
                    if bool(m_alive.any()):
                        wacc_t = ((env.pre_substep_dof_vel[m_alive][:, env.wi] - env.dof_vel[m_alive][:, env.wi]) / env.sim_params.dt).square().sum(dim=1)
                        wheel_acc_sq_sum += float(wacc_t.mean().item())
                    feet_contact_sum += float((cap['wheel_contact'][:, :, 2] > 5.0).float().mean().item())
                    ang_vel_xy_sq_sum += float(cap['base_ang_vel'][:, :2].square().sum(dim=1).mean().item())

                    hip_deg = cap['q'][:, env.hip_indices] * (180.0 / math.pi)  # [FR, FL, RR, RL]
                    fl_deg = hip_deg[:, 1]
                    fl_hip_sum += float(fl_deg.mean().item())
                    fl_mn = float(fl_deg.min().item())
                    if fl_mn < fl_hip_min_global:
                        fl_hip_min_global = fl_mn
                    fl_hip_lt_m8_sum += float((fl_deg < -8.0).float().mean().item())
                    hip_front_mir_sum += float((hip_deg[:, 0] + hip_deg[:, 1]).abs().mean().item())

                    fth = cap['front_thigh_fr_fl']
                    mn_step = float(fth.min().item())
                    if mn_step < fth_min_global:
                        fth_min_global = mn_step
                    fth_mean_sum += float(fth.mean().item())
                    fth_lt0_sum += float((fth < 0.0).float().mean().item())
                    fth_lt045_sum += float((fth < 0.45).float().mean().item())
                    diff_deg = (fth[:, 0] - fth[:, 1]).abs() * (180.0 / math.pi)
                    fth_diff_all_sum += float(diff_deg.mean().item())

                    y_dem = torch.maximum(cap['target_hybrid'][:, 1].abs(), cap['ee_target_hybrid'][:, 1].abs())
                    fy_dem = torch.maximum(cap['f_ext_local'][:, 1].abs(), cap['f_cmd_local'][:, 1].abs())
                    wz_abs = cap['commands'][:, 2].abs()
                    m_ctr = (y_dem < 0.05) & (fy_dem < 2.0) & (wz_abs < 0.05)
                    if bool(m_ctr.any()):
                        fth_diff_ctr_sum += float(diff_deg[m_ctr].sum().item())
                        fth_diff_ctr_cnt += int(m_ctr.sum().item())

                    rwx = cap['rear_wheel_x_yaw']
                    rwx_mn = float(rwx.min().item())
                    if rwx_mn < rwx_min_global:
                        rwx_min_global = rwx_mn
                    rwx_mean_sum += float(rwx.mean().item())
                    rwx_lt42_sum += float((rwx < -0.42).float().mean().item())
                    rcf = cap['rear_calf_rr_rl']
                    rcf_mean_sum += float(rcf.mean().item())
                    rcf_mx = float(rcf.max().item())
                    if rcf_mx > rcf_max_global:
                        rcf_max_global = rcf_mx
                    rcf_stop_sum += float((rcf > -0.56).float().mean().item())

                    bad_ori_cnt += int(cap['bad_orientation'].sum().item())
                    base_c_cnt += int(cap['base_contact'].sum().item())

                runner.alg.compute_returns(obs['critic_obs'])

            upd_stats = runner.alg.update()
            runner.tot_timesteps += NUM_ENVS * STEPS_PER_UPDATE
            done_updates = update + 1
            runner.current_learning_iteration = done_updates
            runner.completed_updates = done_updates

            std_t = torch.exp(runner.alg.actor_critic.log_std).detach()
            wacc_sq_mean = wheel_acc_sq_sum / STEPS_PER_UPDATE
            avxy_sq_mean = ang_vel_xy_sq_sum / STEPS_PER_UPDATE
            rec = {
                'update': done_updates,
                'force_scale': round(float(f_scale), 4),
                'force_axis_limit_xyz_n': [round(float(v), 2) for v in env.force_axis_limit_xyz_n],
                'force_norm_limit_n': round(float(env.force_norm_limit_n), 2),
                'entropy_coef': round(float(upd_stats['entropy_coef']), 6),
                'mean_reward': round(rew_sum / STEPS_PER_UPDATE, 5),
                'mean_height_m': round(h_sum / STEPS_PER_UPDATE, 5),
                'height_min_m': round(h_min_global, 4),
                'height_lt_0p40_frac': round(h_lt40_sum / STEPS_PER_UPDATE, 5),
                'height_lt_0p35_frac': round(h_lt35_sum / STEPS_PER_UPDATE, 5),
                'pitch_mean_deg': round(pitch_sum / STEPS_PER_UPDATE, 3),
                'pitch_highz_unloaded_deg': round(hi_pitch_sum / hi_pitch_cnt, 3) if hi_pitch_cnt > 0 else None,
                'pitch_midz_unloaded_deg': round(mid_pitch_sum / mid_pitch_cnt, 3) if mid_pitch_cnt > 0 else None,
                'pitch_low_or_heavy_deg': round(lo_pitch_sum / lo_pitch_cnt, 3) if lo_pitch_cnt > 0 else None,
                'roll_mean_deg': round(roll_sum / STEPS_PER_UPDATE, 3),
                'roll_abs_p95_deg': round(roll_abs_p95_sum / STEPS_PER_UPDATE, 3),
                'roll_abs_max_deg': round(roll_abs_max_val, 3),
                'tilt_p95_deg': round(tilt_p95_sum / STEPS_PER_UPDATE, 3),
                'tilt_max_deg': round(tilt_max_val, 3),
                'bad_ori_resets': bad_ori_cnt,
                'base_contact_resets': base_c_cnt,
                'non_wheel_contact_rate': round(nw_sum / STEPS_PER_UPDATE, 5),
                'feet_contact_frac': round(feet_contact_sum / STEPS_PER_UPDATE, 5),
                'wheel_acc_sq': round(wacc_sq_mean, 1),
                'wheel_acc_rms': round(math.sqrt(max(wacc_sq_mean / 4.0, 0.0)), 2),
                'ang_vel_xy_rms': round(math.sqrt(max(avxy_sq_mean, 0.0)), 4),
                'fl_hip_mean_deg': round(fl_hip_sum / STEPS_PER_UPDATE, 3),
                'fl_hip_min_deg': round(fl_hip_min_global, 3),
                'fl_hip_lt_m8_frac': round(fl_hip_lt_m8_sum / STEPS_PER_UPDATE, 5),
                'hip_front_mirror_deg': round(hip_front_mir_sum / STEPS_PER_UPDATE, 3),
                'ee_err_cm': round(ee_err_sum / STEPS_PER_UPDATE, 3),
                'mean_f_ext_N': round(fext_sum / STEPS_PER_UPDATE, 3),
                'mean_f_cmd_N': round(fcmd_sum / STEPS_PER_UPDATE, 3),
                'mean_admittance_cm': round(adm_sum / STEPS_PER_UPDATE, 3),
                'gripper_err_rad': round(g_err_sum / STEPS_PER_UPDATE, 4),
                'dof_acc_arm_sq': round(dof_acc_arm_sq_sum / STEPS_PER_UPDATE, 2),
                'dof_acc_arm_rms': round(dof_acc_arm_rms_sum / STEPS_PER_UPDATE, 3),
                'action_rate': round(act_rate_sq_sum / STEPS_PER_UPDATE, 4),
                'action_rate_arm': round(act_rate_arm_sq_sum / STEPS_PER_UPDATE, 4),
                'front_thigh_min': round(fth_min_global, 4),
                'front_thigh_mean': round(fth_mean_sum / STEPS_PER_UPDATE, 4),
                'front_thigh_lt_0_frac': round(fth_lt0_sum / STEPS_PER_UPDATE, 5),
                'front_thigh_lt_0p45_frac': round(fth_lt045_sum / STEPS_PER_UPDATE, 5),
                'front_thigh_abs_diff_deg_all': round(fth_diff_all_sum / STEPS_PER_UPDATE, 3),
                'front_thigh_abs_diff_deg_centered': round(fth_diff_ctr_sum / fth_diff_ctr_cnt, 3) if fth_diff_ctr_cnt > 0 else None,
                'rear_wheel_x_yaw_min': round(rwx_min_global, 4),
                'rear_wheel_x_yaw_mean': round(rwx_mean_sum / STEPS_PER_UPDATE, 4),
                'rear_wheel_x_lt_m0p42_frac': round(rwx_lt42_sum / STEPS_PER_UPDATE, 5),
                'rear_calf_mean': round(rcf_mean_sum / STEPS_PER_UPDATE, 4),
                'rear_calf_max': round(rcf_max_global, 4),
                'rear_calf_at_stop_frac': round(rcf_stop_sum / STEPS_PER_UPDATE, 5),
                'mean_value_loss': round(float(upd_stats['mean_value_loss']), 5),
                'mean_surrogate_loss': round(float(upd_stats['mean_surrogate_loss']), 5),
                'mean_estimator_loss': round(float(upd_stats['mean_estimator_loss']), 5),
                'est_v_base_rmse_m_s': round(float(upd_stats['est_v_base_rmse_m_s']), 6),
                'est_f_ee_rmse_N': round(float(upd_stats['est_f_ee_rmse_N']), 6),
                'mean_kl': round(float(upd_stats['mean_kl']), 5),
                'mean_entropy': round(float(upd_stats['mean_entropy']), 4),
                'learning_rate': float(upd_stats['learning_rate']),
                'actor_frozen': bool(upd_stats['actor_frozen']),
                'std_leg_mean': round(float(std_t[:12].mean().item()), 4),
                'std_arm_mean': round(float(std_t[12:18].mean().item()), 4),
                'std_wheel_mean': round(float(std_t[18:22].mean().item()), 4),
                'log_std_max': round(float(runner.alg.actor_critic.log_std.max().item()), 4),
                'elapsed_s': round(time.monotonic() - t_start, 2),
            }
            append(log_path, rec)
            status['completed_updates'] = done_updates

            if done_updates in SAVE_UPDATES:
                save_cp(models / ('model_%d.pt' % done_updates), done_updates)
            if done_updates % 500 == 0:
                save_cp(models / 'model_latest.pt', done_updates)

            if done_updates in (1, 100, 200, 201, 205, 300, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000):
                print(
                    'U=%d frz=%d rew=%.4f h=%.3f fc=%.4f wAcc=%.1f avXY=%.3f flHip=%.1f(<-8:%.3f) hMir=%.1f nw=%.4f ee=%.2fcm estF=%.2fN stdW=%.3f ent=%.2f kl=%.4f'
                    % (
                        done_updates,
                        int(rec['actor_frozen']),
                        rec['mean_reward'],
                        rec['mean_height_m'],
                        rec['feet_contact_frac'],
                        rec['wheel_acc_rms'],
                        rec['ang_vel_xy_rms'],
                        rec['fl_hip_mean_deg'],
                        rec['fl_hip_lt_m8_frac'],
                        rec['hip_front_mirror_deg'],
                        rec['non_wheel_contact_rate'],
                        rec['ee_err_cm'],
                        rec['est_f_ee_rmse_N'],
                        rec['std_wheel_mean'],
                        rec['mean_entropy'],
                        rec['mean_kl'],
                    ),
                    flush=True,
                )

        status['ok'] = True
        status['finished'] = time.time()
        status['elapsed_s'] = round(time.monotonic() - t_start, 2)
        write_json(run / 'result.json', status)
        print('STAGE2_CLEAN60N_H043_KD15_POLISH_TRAIN_COMPLETE updates=%d elapsed=%.1fs' % (done_updates, status['elapsed_s']), flush=True)
    except InterruptedError as exc:
        status['ok'] = False
        status['yielded'] = True
        status['error'] = str(exc)
        status['finished'] = time.time()
        write_json(run / 'result.json', status)
        raise SystemExit(0)
    except Exception as exc:
        status['ok'] = False
        status['error'] = repr(exc)
        status['traceback'] = traceback.format_exc()
        status['finished'] = time.time()
        write_json(run / 'result.json', status)
        raise


if __name__ == '__main__':
    main()
