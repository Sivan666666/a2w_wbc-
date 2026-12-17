#!/usr/bin/env python3
"""10K Stage 2.2 training: isomorphic warm-start from Stage 2.1 M5K + task-conditioned orientation + smooth 40N -> 100N force expansion."""
# IMPORTANT: import isaacgym before torch!
import isaacgym
import legged_gym.envs  # noqa: F401
from isaacgym import gymapi, gymutil

import json
import math
import os
import random
import shutil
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
from legged_gym.envs.a2w.stage2p2_force_config import (
    A2WStage2p2ForceCfg,
    A2WStage2p2ForceTrainCfg,
    SOURCE_ACTIVE_JOINTS,
    STAGE2_ALL_DOFS,
)
from legged_gym.envs.a2w.stage2p2_force_task import A2WStage2p2ForceTask
from legged_gym.utils import class_to_dict

PLAN_ID = 'a2wz1-stage2p2-condpose-force100n-10k-20261206'
EXPECTED_STAGE2P1_SHA256 = 'e25fdf8cfb2c231b9db525fdb88eaf72cbca5346bcb9875cf34da400e05bae1e'
EXPECTED_STAGE2P1_BYTES = 18879140
NUM_ENVS = 4096
STEPS_PER_UPDATE = 24
TOTAL_UPDATES = 10000
SAVE_UPDATES = {0, 200, 1500, 3200, 6000, 10000}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_stage2p2(num_envs, seed, mode='train'):
    torch.set_num_threads(2)
    seed_all(seed)
    cfg = A2WStage2p2ForceCfg()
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
        raise ValueError('Unknown Stage 2.2 build mode: ' + mode)

    train = A2WStage2p2ForceTrainCfg()
    train.seed = int(seed)
    train.runner.experiment_name = PLAN_ID
    train.runner.max_iterations = TOTAL_UPDATES

    sim_params = gymapi.SimParams()
    gymutil.parse_sim_config(class_to_dict(cfg.sim), sim_params)
    sim_params.use_gpu_pipeline = True
    sim_params.physx.use_gpu = True
    sim_params.physx.num_threads = 2

    env = A2WStage2p2ForceTask(cfg, sim_params, gymapi.SIM_PHYSX, 'cuda:0', headless=True)
    assert env.num_dofs == 23 and env.num_bodies == 32
    assert env.num_actor_obs == 252 and env.num_proprio_history == 1704 and env.num_privileged_obs == 131
    assert env.cfg.domain_rand.push_robots is False
    return env, train


def main():
    run = Path(os.environ['UNIFP_RUN']).resolve(strict=True)
    seed = int(os.environ.get('UNIFP_SEED', '42'))
    warmstart_s2p1 = os.environ.get('UNIFP_WARMSTART_STAGE2P1', '').strip()
    resume_s2p2 = os.environ.get('UNIFP_RESUME_STAGE2P2', '').strip()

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

    try:
        env, train = build_stage2p2(NUM_ENVS, seed, mode='train')
        train_dict = class_to_dict(train)
        runner = Stage2Runner(env, train_dict, device='cuda:0')

        def save_cp(path, u_done):
            runner.current_learning_iteration = int(u_done)
            runner.completed_updates = int(u_done)
            runner.save(str(path), extra={'plan_id': PLAN_ID, 'stage2p2': True})
            return {'path': str(path), 'bytes': int(path.stat().st_size), 'sha256': sha256_file(path)}

        if resume_s2p2:
            res_p = Path(resume_s2p2).resolve(strict=True)
            runner.load(str(res_p), load_optimizer=True, restore_rng=True)
            start_update = int(runner.current_learning_iteration)
            done_updates = start_update
            init_info = {'mode': 'resume_stage2p2', 'checkpoint': str(res_p), 'sha256': sha256_file(res_p), 'start_update': start_update}
        else:
            ws_p = Path(warmstart_s2p1).resolve(strict=True)
            ws_sha = sha256_file(ws_p)
            ws_bytes = int(ws_p.stat().st_size)
            assert ws_sha == EXPECTED_STAGE2P1_SHA256 and ws_bytes == EXPECTED_STAGE2P1_BYTES, (
                'STOP CONDITION: Stage 2.1 warmstart SHA256 mismatch: %s' % ws_sha
            )
            loaded = runner.load(str(ws_p), load_optimizer=False, restore_rng=False)
            assert int(loaded.get('iter', -1)) == 5000, 'Expected Stage 2.1 iter 5000, got %s' % loaded.get('iter')
            runner.current_learning_iteration = 0
            runner.completed_updates = 0
            runner.unfroze_actor = False
            start_update = 0
            done_updates = 0
            init_info = {
                'mode': 'isomorphic_warmstart_stage2p1_m5k',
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
            'cond_orientation': {
                'base_scale': float(env.cfg.rewards.scales.orientation),
                'extra_scale': float(env.cfg.rewards.cond_ori_extra_scale),
                'z_low_m': float(env.cfg.rewards.cond_ori_z_low),
                'z_high_m': float(env.cfg.rewards.cond_ori_z_high),
                'force_sigma_n': float(env.cfg.rewards.cond_ori_force_sigma_n),
            },
            'force_curriculum_100n': {
                'warmup_end_update': int(env.cfg.commands.force_warmup_end_update),
                'ramp_end_update': int(env.cfg.commands.force_ramp_end_update),
                'start_axis_n': float(env.cfg.commands.force_start_per_axis_max_n),
                'start_norm_n': float(env.cfg.commands.force_start_norm_max_n),
                'end_axis_n': float(env.cfg.commands.force_per_axis_max_n),
                'end_norm_n': float(env.cfg.commands.force_norm_max_n),
                'force_ramp_s': float(env.cfg.commands.force_ramp_s),
                'force_duration_range_s': list(env.cfg.commands.force_duration_range_s),
                'band_probs': list(env.cfg.commands.force_band_probs),
                'band_ranges_n': [list(r) for r in env.cfg.commands.force_band_ranges_n],
                'single_axis_prob': float(env.cfg.commands.force_single_axis_prob),
                'regime_probs': {
                    'zero': float(env.cfg.commands.force_zero_prob),
                    'passive': float(env.cfg.commands.force_regime_passive_prob),
                    'active': float(env.cfg.commands.force_regime_active_prob),
                    'combined': float(env.cfg.commands.force_regime_combined_prob),
                    'equilibrium': float(env.cfg.commands.force_regime_equilibrium_prob),
                },
            },
            'guardrails': {
                'base_height_target': float(env.cfg.rewards.base_height_target),
                'base_height_sigma': float(env.cfg.rewards.base_height_sigma),
                'tilt_comfort_limit_rad': float(env.cfg.rewards.tilt_comfort_limit_rad),
                'tilt_comfort_scale': float(env.cfg.rewards.scales.tilt_comfort),
                'admittance_kp': float(env.cfg.commands.admittance_kp),
            },
            'reward_scales': {k: v for k, v in class_to_dict(env.cfg.rewards.scales).items() if v != 0},
            'gpu_uuid': os.environ.get('UNIFP_GPU_UUID', ''),
        }
        write_json(run / 'effective-config.json', eff)

        freeze_end = int(train.runner.actor_freeze_updates)
        min_std = float(train.runner.unfreeze_min_std)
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

            if update < freeze_end:
                runner.alg.set_actor_frozen(True)
            else:
                if not runner.unfroze_actor:
                    pre_std_min = float(torch.exp(runner.alg.actor_critic.log_std).min().item())
                    runner.alg.set_actor_frozen(False)
                    runner.alg.apply_unfreeze_std_floor(min_std)
                    runner.alg.set_learning_rate(runner.alg.lr_min)
                    post_std_min = float(torch.exp(runner.alg.actor_critic.log_std).min().item())
                    runner.unfroze_actor = True
                    print(
                        'UNFROZE_ACTOR update=%d pre_min_std=%.4f post_min_std=%.4f reset_lr=%.2e'
                        % (update, pre_std_min, post_std_min, runner.alg.learning_rate),
                        flush=True,
                    )
                else:
                    runner.alg.set_actor_frozen(False)

            f_scale = env.set_force_curriculum_for_update(update)

            rew_sum = 0.0
            h_sum = 0.0
            pitch_sum = 0.0
            roll_sum = 0.0
            hi_pitch_sum = 0.0
            hi_pitch_cnt = 0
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
                    h_sum += float(cap['base_relative_height'].mean().item())
                    rp_deg = cap['roll_pitch'] * (180.0 / math.pi)
                    roll_sum += float(rp_deg[:, 0].mean().item())
                    pitch_deg = rp_deg[:, 1]
                    pitch_sum += float(pitch_deg.mean().item())

                    z_tgt = cap['ee_target_hybrid'][:, 2]
                    f_ext_n = torch.norm(cap['f_ext_world'], dim=1)
                    f_cmd_n = torch.norm(cap['f_cmd_local'], dim=1)
                    f_dem = torch.maximum(f_ext_n, f_cmd_n)
                    m_hi = (z_tgt >= 0.70) & (f_dem < 5.0)
                    m_lo = (z_tgt <= 0.40) | (f_dem >= 30.0)
                    if bool(m_hi.any()):
                        hi_pitch_sum += float(pitch_deg[m_hi].sum().item())
                        hi_pitch_cnt += int(m_hi.sum().item())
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
                    bad_ori_cnt += int(cap['bad_orientation'].sum().item())
                    base_c_cnt += int(cap['base_contact'].sum().item())

                runner.alg.compute_returns(obs['critic_obs'])

            upd_stats = runner.alg.update()
            runner.tot_timesteps += NUM_ENVS * STEPS_PER_UPDATE
            done_updates = update + 1
            runner.current_learning_iteration = done_updates
            runner.completed_updates = done_updates

            std_t = torch.exp(runner.alg.actor_critic.log_std).detach()
            rec = {
                'update': done_updates,
                'force_scale': round(float(f_scale), 4),
                'force_norm_limit_n': round(float(env.force_norm_limit_n), 2),
                'mean_reward': round(rew_sum / STEPS_PER_UPDATE, 5),
                'mean_height_m': round(h_sum / STEPS_PER_UPDATE, 5),
                'pitch_mean_deg': round(pitch_sum / STEPS_PER_UPDATE, 3),
                'pitch_highz_unloaded_deg': round(hi_pitch_sum / hi_pitch_cnt, 3) if hi_pitch_cnt > 0 else None,
                'pitch_low_or_heavy_deg': round(lo_pitch_sum / lo_pitch_cnt, 3) if lo_pitch_cnt > 0 else None,
                'roll_mean_deg': round(roll_sum / STEPS_PER_UPDATE, 3),
                'tilt_p95_deg': round(tilt_p95_sum / STEPS_PER_UPDATE, 3),
                'tilt_max_deg': round(tilt_max_val, 3),
                'bad_ori_resets': bad_ori_cnt,
                'base_contact_resets': base_c_cnt,
                'non_wheel_contact_rate': round(nw_sum / STEPS_PER_UPDATE, 5),
                'ee_err_cm': round(ee_err_sum / STEPS_PER_UPDATE, 3),
                'mean_f_ext_N': round(fext_sum / STEPS_PER_UPDATE, 3),
                'mean_f_cmd_N': round(fcmd_sum / STEPS_PER_UPDATE, 3),
                'mean_admittance_cm': round(adm_sum / STEPS_PER_UPDATE, 3),
                'gripper_err_rad': round(g_err_sum / STEPS_PER_UPDATE, 4),
                'elapsed_s': round(time.monotonic() - t_start, 2),
                'actor_frozen': bool(upd_stats['actor_frozen']),
                'mean_value_loss': round(float(upd_stats['mean_value_loss']), 6),
                'mean_surrogate_loss': round(float(upd_stats['mean_surrogate_loss']), 6),
                'mean_entropy': round(float(upd_stats['mean_entropy']), 6),
                'mean_kl': round(float(upd_stats['mean_kl']), 6),
                'mean_estimator_loss': round(float(upd_stats['mean_estimator_loss']), 6),
                'est_v_base_rmse_m_s': round(float(upd_stats['est_v_base_rmse_m_s']), 6),
                'est_f_ee_rmse_N': round(float(upd_stats['est_f_ee_rmse_N']), 6),
                'learning_rate': float(upd_stats['learning_rate']),
                'std_leg_mean': round(float(std_t[:12].mean().item()), 6),
                'std_arm_mean': round(float(std_t[12:18].mean().item()), 6),
                'std_wheel_mean': round(float(std_t[18:22].mean().item()), 6),
                'log_std_min': round(float(runner.alg.actor_critic.log_std.min().item()), 6),
                'log_std_max': round(float(runner.alg.actor_critic.log_std.max().item()), 6),
            }
            append(log_path, rec)

            if done_updates in SAVE_UPDATES:
                save_cp(models / ('model_%d.pt' % done_updates), done_updates)
                shutil.copy2(models / ('model_%d.pt' % done_updates), models / 'model_latest.pt')
            elif done_updates % 500 == 0:
                save_cp(models / 'model_latest.pt', done_updates)

            if done_updates in (1, 100, 200, 201, 205, 300, 500, 1000, 1500, 2000, 3200, 4500, 6000, 8000, 10000) or done_updates % 1000 == 0:
                print(
                    'U=%d lim=%.0fN frz=%d rew=%.4f ee=%.2fcm pHi=%.1f pLo=%.1f t95=%.1f badO=%d nw=%.4f estF=%.2fN kl=%.4f lr=%.1e'
                    % (
                        done_updates, rec['force_norm_limit_n'], int(rec['actor_frozen']),
                        rec['mean_reward'], rec['ee_err_cm'],
                        rec['pitch_highz_unloaded_deg'] if rec['pitch_highz_unloaded_deg'] is not None else -99.0,
                        rec['pitch_low_or_heavy_deg'] if rec['pitch_low_or_heavy_deg'] is not None else -99.0,
                        rec['tilt_p95_deg'], bad_ori_cnt, rec['non_wheel_contact_rate'],
                        rec['est_f_ee_rmse_N'], rec['mean_kl'], rec['learning_rate'],
                    ),
                    flush=True,
                )

        status.update(completed_updates=done_updates, elapsed_s=round(time.monotonic() - t_start, 2), reason='completed')
        write_json(run / 'result.json', status)
        print('STAGE2P2_TRAIN_COMPLETE updates=%d elapsed=%.1fs' % (done_updates, status['elapsed_s']), flush=True)
    except InterruptedError as exc:
        status.update(completed_updates=done_updates, reason='graceful_yield', error=str(exc))
        write_json(run / 'result.json', status)
        sys.exit(0)
    except BaseException as exc:
        status.update(completed_updates=done_updates, reason='error', error=repr(exc))
        write_json(run / 'result.json', status)
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
