#!/usr/bin/env python3
"""5K Stage 2.1 polish training: isomorphic warm-start from Stage 2 M10K + 200-update Actor freeze + orthogonal base_yaw EE/admittance + tilt_comfort + stratified small-force sampling."""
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
from legged_gym.envs.a2w.stage2p1_force_config import (
    A2WStage2p1ForceCfg,
    A2WStage2p1ForceTrainCfg,
    SOURCE_ACTIVE_JOINTS,
    STAGE2_ALL_DOFS,
)
from legged_gym.envs.a2w.stage2p1_force_task import A2WStage2p1ForceTask
from legged_gym.utils import class_to_dict

PLAN_ID = 'a2wz1-stage2p1-force-polish-5k-20261205'
EXPECTED_STAGE2_SHA256 = '2b7bdbb064fe966f93f5664ac962f24de07abbdda21e53b1c044a6ca2737e75d'
EXPECTED_STAGE2_BYTES = 18879374
NUM_ENVS = 4096
STEPS_PER_UPDATE = 24
TOTAL_UPDATES = 5000
SAVE_UPDATES = {0, 200, 1000, 2500, 5000}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_stage2p1(num_envs, seed, mode='train'):
    torch.set_num_threads(2)
    seed_all(seed)
    cfg = A2WStage2p1ForceCfg()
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
        raise ValueError('Unknown Stage 2.1 build mode: ' + mode)

    train = A2WStage2p1ForceTrainCfg()
    train.seed = int(seed)
    train.runner.experiment_name = PLAN_ID
    train.runner.max_iterations = TOTAL_UPDATES

    sim_params = gymapi.SimParams()
    gymutil.parse_sim_config(class_to_dict(cfg.sim), sim_params)
    sim_params.use_gpu_pipeline = True
    sim_params.physx.use_gpu = True
    sim_params.physx.num_threads = 2

    env = A2WStage2p1ForceTask(cfg, sim_params, gymapi.SIM_PHYSX, 'cuda:0', headless=True)
    assert env.num_dofs == 23 and env.num_bodies == 32
    assert env.num_actor_obs == 252 and env.num_proprio_history == 1704 and env.num_privileged_obs == 131
    assert env.cfg.domain_rand.push_robots is False
    return env, train


def main():
    run = Path(os.environ['UNIFP_RUN']).resolve(strict=True)
    seed = int(os.environ.get('UNIFP_SEED', '42'))
    warmstart_stage2 = os.environ.get('UNIFP_WARMSTART_STAGE2', '').strip()
    resume_stage2p1 = os.environ.get('UNIFP_RESUME_STAGE2P1', '').strip()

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
        env, train = build_stage2p1(NUM_ENVS, seed)
        train_dict = class_to_dict(train)
        runner = Stage2Runner(env, train_dict, device='cuda:0')

        def save_cp(path, u_done):
            runner.current_learning_iteration = int(u_done)
            runner.completed_updates = int(u_done)
            runner.save(str(path), extra={'plan_id': PLAN_ID, 'stage2p1': True})
            return {'path': str(path), 'bytes': int(path.stat().st_size), 'sha256': sha256_file(path)}

        if resume_stage2p1:
            res_p = Path(resume_stage2p1).resolve(strict=True)
            runner.load(str(res_p), load_optimizer=True, restore_rng=True)
            start_update = int(runner.current_learning_iteration)
            done_updates = start_update
            init_info = {'mode': 'resume_stage2p1', 'checkpoint': str(res_p), 'sha256': sha256_file(res_p), 'start_update': start_update}
        else:
            ws_p = Path(warmstart_stage2).resolve(strict=True)
            ws_sha = sha256_file(ws_p)
            ws_bytes = int(ws_p.stat().st_size)
            assert ws_sha == EXPECTED_STAGE2_SHA256 and ws_bytes == EXPECTED_STAGE2_BYTES, (
                'STOP CONDITION: Stage 2 warmstart SHA256 mismatch: %s' % ws_sha
            )
            # Isomorphic load of Actor, Critic, and Estimator (fresh Adam optimizers for Stage 2.1 polish)
            loaded = runner.load(str(ws_p), load_optimizer=False, restore_rng=False)
            assert int(loaded.get('iter', -1)) == 10000
            runner.current_learning_iteration = 0
            runner.completed_updates = 0
            runner.unfroze_actor = False
            start_update = 0
            done_updates = 0
            init_info = {
                'mode': 'isomorphic_warmstart_stage2_m10k',
                'checkpoint': str(ws_p),
                'sha256': ws_sha,
                'bytes': ws_bytes,
                'source_iter': int(loaded.get('iter', -1)),
            }
            cp0 = save_cp(models / 'model_0.pt', 0)
            init_info['model_0'] = cp0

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
            'tilt_comfort_limit_rad': float(env.cfg.rewards.tilt_comfort_limit_rad),
            'force_sampling': {
                'force_curriculum_scale_from_u0': 1.0,
                'small_band_prob': float(env.cfg.commands.force_small_band_prob),
                'small_band_range_n': list(env.cfg.commands.force_small_band_range_n),
                'high_band_range_n': list(env.cfg.commands.force_high_band_range_n),
                'single_axis_prob': float(env.cfg.commands.force_single_axis_prob),
                'per_axis_max_n': float(env.cfg.commands.force_per_axis_max_n),
                'norm_max_n': float(env.cfg.commands.force_norm_max_n),
            },
            'guardrails': {
                'base_height_target': float(env.cfg.rewards.base_height_target),
                'base_height_sigma': float(env.cfg.rewards.base_height_sigma),
                'orientation_scale': float(env.cfg.rewards.scales.orientation),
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
                    pitch_sum += float(rp_deg[:, 1].mean().item())
                    tilt_deg = torch.acos((-cap['projected_gravity'][:, 2]).clamp(-1.0, 1.0)) * (180.0 / math.pi)
                    tilt_p95_sum += float(torch.quantile(tilt_deg, 0.95).item())
                    t_mx = float(tilt_deg.max().item())
                    if t_mx > tilt_max_val:
                        tilt_max_val = t_mx
                    nw_sum += float((cap['non_wheel_contact_count'] > 0.5).float().mean().item())
                    ee_err_sum += float(torch.norm(cap['ee_hybrid'] - cap['ee_target_hybrid'], dim=1).mean().item()) * 100.0
                    fext_sum += float(torch.norm(cap['f_ext_world'], dim=1).mean().item())
                    fcmd_sum += float(torch.norm(cap['f_cmd_local'], dim=1).mean().item())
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
                'mean_reward': round(rew_sum / STEPS_PER_UPDATE, 5),
                'mean_height_m': round(h_sum / STEPS_PER_UPDATE, 5),
                'pitch_mean_deg': round(pitch_sum / STEPS_PER_UPDATE, 3),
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

            if done_updates in (1, 100, 200, 201, 205, 250, 500, 1000, 2000, 2500, 3500, 5000) or done_updates % 500 == 0:
                print(
                    'U=%d frz=%d rew=%.4f ee=%.2fcm h=%.3f p=%.1f t95=%.1f badO=%d estV=%.3f estF=%.2fN kl=%.4f lr=%.1e'
                    % (
                        done_updates, int(rec['actor_frozen']), rec['mean_reward'], rec['ee_err_cm'],
                        rec['mean_height_m'], rec['pitch_mean_deg'], rec['tilt_p95_deg'], bad_ori_cnt,
                        rec['est_v_base_rmse_m_s'], rec['est_f_ee_rmse_N'], rec['mean_kl'], rec['learning_rate'],
                    ),
                    flush=True,
                )

        status.update(completed_updates=done_updates, elapsed_s=round(time.monotonic() - t_start, 2), reason='completed')
        write_json(run / 'result.json', status)
        print('STAGE2P1_TRAIN_COMPLETE updates=%d elapsed=%.1fs' % (done_updates, status['elapsed_s']), flush=True)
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
