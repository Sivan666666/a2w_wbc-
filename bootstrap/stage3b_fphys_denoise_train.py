#!/usr/bin/env python3
"""Stage 3B: 4K Frozen-Base Denoised F_phys + Frame-Stacked Residual MLP Estimator training.

- 100% freezes Polish4K model_4000.pt Actor, Critic, and log_std (ppo_policy_updates = 0).
- Verifies bit-exact 17/17 Actor-Critic tensor SHA256 before training, at every milestone, and after training.
- Trains ONLY ResidualForceEstimatorStage3A with denoised direct-dq F_phys skip, outlier-robust Huber+MSE
  loss, smooth zero/small-force sample weighting (zero deadzone), post-reset transient masking, and
  4,000-update cosine LR (1.0e-3 -> 5.0e-5) under full [60, 30, 40] N + full Stage 2 DR + sensor noise.
"""
# IMPORTANT: import isaacgym before torch!
import isaacgym
import legged_gym.envs  # noqa: F401
from isaacgym import gymapi, gymutil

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
from legged_gym.b2_gym_learn.rsl_rl_stage3b import Stage3BFrozenRunner
from legged_gym.envs.a2w.stage3b_fphys_denoise_config import (
    A2WStage3bFphysDenoiseCfg,
    A2WStage3bFphysDenoiseTrainCfg,
    SOURCE_ACTIVE_JOINTS,
    STAGE2_ALL_DOFS,
)
from legged_gym.envs.a2w.stage3b_fphys_denoise_task import A2WStage3bFphysDenoiseTask
from legged_gym.utils import class_to_dict

PLAN_ID = 'a2wz1-stage3b-fphys-denoise-frozen-4k-20261215'
EXPECTED_POLISH4K_SHA256 = '60eaa4f679e981ce7507129e8143f85a161d21bc9de7a2be937549bf020f36c5'
EXPECTED_POLISH4K_BYTES = 18879140
EXPECTED_POLISH4K_ITER = 4000

NUM_ENVS = 4096
STEPS_PER_UPDATE = 24
TOTAL_UPDATES = 4000
SAVE_UPDATES = {0, 1000, 2000, 3000, 4000}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_cosine_lr(update_idx, total_updates, lr_start, lr_min):
    if total_updates <= 1:
        return float(lr_min)
    progress = min(max(float(update_idx) / float(total_updates - 1), 0.0), 1.0)
    return float(lr_min + 0.5 * (lr_start - lr_min) * (1.0 + math.cos(math.pi * progress)))


def build_stage3b_fphys_denoise(num_envs, seed, mode='train'):
    torch.set_num_threads(2)
    seed_all(seed)
    cfg = A2WStage3bFphysDenoiseCfg()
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
        raise ValueError('Unknown Stage 3B build mode: ' + mode)

    train = A2WStage3bFphysDenoiseTrainCfg()
    train.seed = int(seed)
    train.runner.experiment_name = PLAN_ID
    train.runner.max_iterations = TOTAL_UPDATES

    sim_params = gymapi.SimParams()
    gymutil.parse_sim_config(class_to_dict(cfg.sim), sim_params)
    sim_params.use_gpu_pipeline = True
    sim_params.physx.use_gpu = True
    sim_params.physx.num_threads = 2

    env = A2WStage3bFphysDenoiseTask(cfg, sim_params, gymapi.SIM_PHYSX, 'cuda:0', headless=True)
    assert env.num_dofs == 23 and env.num_bodies == 32
    assert env.num_actor_obs == 252 and env.num_proprio_history == 1704 and env.num_privileged_obs == 131
    assert env.stage3_proprio_single_dim == 86 and env.stage3_num_proprio_history == 2064
    assert env.cfg.domain_rand.push_robots is False
    wheel_kd_vals = env.d_gains[env.wi].detach().cpu().numpy().tolist()
    assert all(abs(v - 1.5) < 1e-5 for v in wheel_kd_vals), 'Expected wheel d_gains==1.5, got %s' % wheel_kd_vals
    leg_kd_vals = env.d_gains[env.li].detach().cpu().numpy().tolist()
    assert all(abs(v - 3.0) < 1e-5 for v in leg_kd_vals), 'Expected leg d_gains==3.0, got %s' % leg_kd_vals
    return env, train


def main():
    run = Path(os.environ['UNIFP_RUN']).resolve(strict=True)
    seed = int(os.environ.get('UNIFP_SEED', '42'))
    base_polish4k = os.environ.get('UNIFP_BASE_POLISH4K', '').strip()
    resume_ckpt = os.environ.get('UNIFP_RESUME_STAGE3B', '').strip()
    total_updates = int(os.environ.get('UNIFP_TOTAL_UPDATES', str(TOTAL_UPDATES)))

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
        env, train = build_stage3b_fphys_denoise(NUM_ENVS, seed, mode='train')
        train.runner.max_iterations = total_updates
        train_dict = class_to_dict(train)
        runner = Stage3BFrozenRunner(env, train_dict, device='cuda:0')

        base_p = Path(base_polish4k).resolve(strict=True)
        base_sha = sha256_file(base_p)
        base_bytes = int(base_p.stat().st_size)
        assert base_sha == EXPECTED_POLISH4K_SHA256 and base_bytes == EXPECTED_POLISH4K_BYTES, (
            'STOP CONDITION: Polish4K base checkpoint mismatch: sha=%s bytes=%d' % (base_sha, base_bytes)
        )
        base_loaded = runner.load_frozen_base_polish4k(str(base_p))
        assert int(base_loaded.get('iter', -1)) == EXPECTED_POLISH4K_ITER
        ref_ac_hashes = runner.actor_critic_hashes()

        def verify_frozen_actor():
            cur = runner.actor_critic_hashes()
            changed = [k for k in ref_ac_hashes if ref_ac_hashes[k] != cur.get(k)]
            assert not changed, 'STOP CONDITION: Frozen Actor-Critic mutated! changed=%s' % changed
            assert all(not p.requires_grad for p in runner.actor_critic.parameters())
            return True

        def save_cp(path, u_done):
            verify_frozen_actor()
            runner.current_learning_iteration = int(u_done)
            runner.completed_updates = int(u_done)
            tmp = path.with_suffix('.tmp')
            runner.save(
                str(tmp),
                extra={
                    'plan_id': PLAN_ID,
                    'stage3b_fphys_denoise_frozen_base': True,
                    'base_polish4k_checkpoint': str(base_p),
                    'base_polish4k_sha256': base_sha,
                    'base_polish4k_iter': EXPECTED_POLISH4K_ITER,
                    'fphys_cfg': {
                        'use_direct_dq': bool(env.cfg.env.fphys_use_direct_dq),
                        'use_coriolis': bool(env.cfg.env.fphys_use_coriolis),
                        'use_inertia': bool(env.cfg.env.fphys_use_inertia),
                        'damping_lambda': float(env.cfg.env.fphys_damping_lambda),
                        'clip_n': float(env.cfg.env.fphys_clip_n),
                        'dq_ema_alpha': float(env.cfg.env.fphys_dq_ema_alpha),
                        'ddq_ema_alpha': float(env.cfg.env.fphys_ddq_ema_alpha),
                        'domega_ema_alpha': float(env.cfg.env.fphys_domega_ema_alpha),
                        'tau_lpf_alpha': float(env.cfg.env.fphys_tau_lpf_alpha),
                        'skip_lpf_alpha': float(env.cfg.env.fphys_skip_lpf_alpha),
                        'reset_ignore_steps': int(env.cfg.env.stage3b_reset_ignore_steps),
                    },
                },
            )
            os.replace(tmp, path)
            return {'path': str(path), 'bytes': int(path.stat().st_size), 'sha256': sha256_file(path)}

        if resume_ckpt:
            res_p = Path(resume_ckpt).resolve(strict=True)
            runner.load(str(res_p), load_optimizer=True, restore_rng=True)
            verify_frozen_actor()
            start_update = int(runner.current_learning_iteration)
            done_updates = start_update
            init_info = {
                'mode': 'resume_stage3b_fphys_denoise',
                'resume_checkpoint': str(res_p),
                'resume_sha256': sha256_file(res_p),
                'base_polish4k_checkpoint': str(base_p),
                'base_polish4k_sha256': base_sha,
                'start_update': start_update,
            }
        else:
            runner.current_learning_iteration = 0
            runner.completed_updates = 0
            start_update = 0
            done_updates = 0
            init_info = {
                'mode': 'frozen_polish4k_base_stage3b_denoised_resmlp',
                'base_polish4k_checkpoint': str(base_p),
                'base_polish4k_sha256': base_sha,
                'base_polish4k_bytes': base_bytes,
                'base_polish4k_iter': EXPECTED_POLISH4K_ITER,
                'actor_critic_tensor_count': len(ref_ac_hashes),
            }
            init_info['model_0'] = save_cp(models / 'model_0.pt', 0)

        write_json(run / 'frozen-actor-ref-hashes.json', {
            'base_polish4k_checkpoint': str(base_p),
            'base_polish4k_sha256': base_sha,
            'actor_critic_hashes': ref_ac_hashes,
        })

        eff = {
            'plan_id': PLAN_ID,
            'seed': seed,
            'num_envs': NUM_ENVS,
            'steps_per_update': STEPS_PER_UPDATE,
            'total_updates': total_updates,
            'ppo_policy_updates': 0,
            'actor_critic_frozen': True,
            'init_info': init_info,
            'active_policy_joints_22d': list(SOURCE_ACTIVE_JOINTS),
            'all_dofs_contract_23d': list(STAGE2_ALL_DOFS),
            'stage3_dims': {
                'actor_obs': int(env.num_actor_obs),
                'actor_input': int(runner.actor_input_dim),
                'proprio_single': int(env.stage3_proprio_single_dim),
                'proprio_frame_stack': int(env.stage3_proprio_frame_stack),
                'proprio_history': int(env.stage3_num_proprio_history),
                'estimator_output': int(env.num_estimator_output),
                'estimator_hidden_dims': list(train.policy.estimator_hidden_dims),
            },
            'fphys_denoise_settings': {
                'use_direct_dq': bool(env.cfg.env.fphys_use_direct_dq),
                'use_coriolis': bool(env.cfg.env.fphys_use_coriolis),
                'use_inertia': bool(env.cfg.env.fphys_use_inertia),
                'damping_lambda': float(env.cfg.env.fphys_damping_lambda),
                'clip_n': float(env.cfg.env.fphys_clip_n),
                'dq_ema_alpha': float(env.cfg.env.fphys_dq_ema_alpha),
                'ddq_ema_alpha': float(env.cfg.env.fphys_ddq_ema_alpha),
                'domega_ema_alpha': float(env.cfg.env.fphys_domega_ema_alpha),
                'tau_lpf_alpha': float(env.cfg.env.fphys_tau_lpf_alpha),
                'skip_lpf_alpha': float(env.cfg.env.fphys_skip_lpf_alpha),
                'reset_ignore_steps': int(env.cfg.env.stage3b_reset_ignore_steps),
            },
            'estimator_optimizer': {
                'lr_start': float(train.algorithm.estimator_learning_rate),
                'lr_min': float(train.algorithm.estimator_lr_min),
                'lr_schedule': str(getattr(train.algorithm, 'estimator_lr_schedule', 'cosine')),
                'epochs': int(train.algorithm.estimator_num_epochs),
                'mini_batches': int(train.algorithm.estimator_num_mini_batches),
                'max_grad_norm': float(train.algorithm.estimator_max_grad_norm),
                'force_loss_mse_weight': float(train.algorithm.force_loss_mse_weight),
                'force_loss_huber_weight': float(train.algorithm.force_loss_huber_weight),
                'force_loss_huber_beta_n': float(train.algorithm.force_loss_huber_beta_n),
                'force_zero_boost_weight': float(train.algorithm.force_zero_boost_weight),
                'force_zero_boost_decay_n': float(train.algorithm.force_zero_boost_decay_n),
            },
            'force_envelope': {
                'end_axis_xyz_n': list(env.cfg.commands.force_per_axis_max_xyz_n),
                'end_norm_n': float(env.cfg.commands.force_norm_max_n),
                'full_from_u0': True,
            },
            'gpu_uuid': os.environ.get('UNIFP_GPU_UUID', ''),
        }
        write_json(run / 'effective-config.json', eff)

        lr_start = float(train.algorithm.estimator_learning_rate)
        lr_min = float(train.algorithm.estimator_lr_min)
        t_start = time.monotonic()

        env.low_speed_wheel_ramp = 1.0
        env.set_force_curriculum_for_update(10000)
        obs = env.reset_all_and_fill_obs()
        all_ids = torch.arange(NUM_ENVS, device=env.device)
        env._resample_force_targets(all_ids)
        env.update_curr_ee_goal(allow_resample=False)
        env.compute_observations()
        obs = env.get_observations()

        for update in range(start_update, total_updates):
            if stop_flag['requested']:
                yield_cp = models / ('model_yield_u%d.pt' % done_updates)
                save_cp(yield_cp, done_updates)
                status['yield_checkpoint'] = str(yield_cp)
                status['signal'] = stop_flag['signal']
                print('GRACEFUL_SAVE_ON_SIGNAL update=%d path=%s' % (done_updates, yield_cp), flush=True)
                raise InterruptedError('Stopped gracefully on signal %s at update %d' % (stop_flag['signal'], done_updates))

            cur_lr = compute_cosine_lr(update, total_updates, lr_start, lr_min)
            runner.set_estimator_lr(cur_lr)
            f_scale = env.set_force_curriculum_for_update(10000)
            runner.reset_buffer()

            rew_sum = 0.0
            h_sum = 0.0
            nw_sum = 0.0
            ee_err_sum = 0.0
            fext_sum = 0.0
            fcmd_sum = 0.0
            fphys_norm_sum = 0.0
            fphys_clip_frac_sum = 0.0
            fphys_raw_clip_frac_sum = 0.0
            bad_ori_cnt = 0
            base_c_cnt = 0

            with torch.no_grad():
                for _ in range(STEPS_PER_UPDATE):
                    actions, _est_pred = runner.act_frozen_and_record(obs)
                    obs, rewards, dones, infos = env.step(actions)
                    assert finite_tree((rewards, actions, env.root_states, env.dof_state, obs['f_phys_yaw_N']))

                    cap = env.capture
                    rew_sum += float(rewards.mean().item())
                    h_sum += float(cap['base_relative_height'].mean().item())
                    nw_sum += float((cap['non_wheel_contact_count'] > 0.5).float().mean().item())
                    ee_err_sum += float(torch.norm(cap['ee_hybrid'] - cap['ee_target_hybrid'], dim=1).mean().item()) * 100.0
                    fext_sum += float(torch.norm(cap['f_ext_world'], dim=1).mean().item())
                    fcmd_sum += float(torch.norm(cap['f_cmd_local'], dim=1).mean().item())
                    fp = obs['f_phys_yaw_N']
                    fp_raw = obs['f_phys_raw_yaw_N']
                    clip_th = float(env.cfg.env.fphys_clip_n) - 1e-3
                    fphys_norm_sum += float(torch.norm(fp, dim=1).mean().item())
                    fphys_clip_frac_sum += float((fp.abs() >= clip_th).any(dim=1).float().mean().item())
                    fphys_raw_clip_frac_sum += float((fp_raw.abs() >= clip_th).any(dim=1).float().mean().item())
                    bad_ori_cnt += int(cap['bad_orientation'].sum().item())
                    base_c_cnt += int(cap['base_contact'].sum().item())

            upd_stats = runner.update_estimator()
            runner.tot_timesteps += NUM_ENVS * STEPS_PER_UPDATE
            done_updates = update + 1
            runner.current_learning_iteration = done_updates
            runner.completed_updates = done_updates

            rec = {
                'update': done_updates,
                'force_scale': round(float(f_scale), 4),
                'mean_reward': round(rew_sum / STEPS_PER_UPDATE, 5),
                'mean_height_m': round(h_sum / STEPS_PER_UPDATE, 5),
                'non_wheel_contact_rate': round(nw_sum / STEPS_PER_UPDATE, 5),
                'ee_err_cm': round(ee_err_sum / STEPS_PER_UPDATE, 3),
                'mean_f_ext_N': round(fext_sum / STEPS_PER_UPDATE, 3),
                'mean_f_cmd_N': round(fcmd_sum / STEPS_PER_UPDATE, 3),
                'mean_f_phys_norm_N': round(fphys_norm_sum / STEPS_PER_UPDATE, 3),
                'f_phys_clip_frac': round(fphys_clip_frac_sum / STEPS_PER_UPDATE, 6),
                'f_phys_raw_clip_frac': round(fphys_raw_clip_frac_sum / STEPS_PER_UPDATE, 6),
                'bad_ori_resets': bad_ori_cnt,
                'base_contact_resets': base_c_cnt,
                'mean_estimator_loss': round(float(upd_stats['mean_estimator_loss']), 6),
                'mean_v_loss': round(float(upd_stats['mean_v_loss']), 6),
                'mean_f_res_loss': round(float(upd_stats['mean_f_res_loss']), 6),
                'est_v_base_rmse_m_s': round(float(upd_stats['est_v_base_rmse_m_s']), 6),
                'f_phys_rmse_N': round(float(upd_stats['f_phys_rmse_N']), 6),
                'est_f_ee_rmse_N': round(float(upd_stats['est_f_ee_rmse_N']), 6),
                'est_f_zero_rmse_N': round(float(upd_stats['est_f_zero_rmse_N']), 6),
                'delta_f_rms_N': round(float(upd_stats['delta_f_rms_N']), 6),
                'valid_sample_frac': round(float(upd_stats['valid_sample_frac']), 5),
                'estimator_learning_rate': float(upd_stats['estimator_learning_rate']),
                'actor_frozen': True,
                'elapsed_s': round(time.monotonic() - t_start, 2),
            }
            append(log_path, rec)
            status['completed_updates'] = done_updates

            if done_updates in SAVE_UPDATES:
                save_cp(models / ('model_%d.pt' % done_updates), done_updates)
            if done_updates % 500 == 0:
                save_cp(models / 'model_latest.pt', done_updates)

            if done_updates in (1, 10, 50, 100, 250, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000) or done_updates == total_updates:
                print(
                    'U=%d fPhys=%.2fN estF=%.3fN estZ=%.3fN dF=%.2fN estV=%.4fm/s loss=%.5f lr=%.2e clip=%.5f rawClip=%.5f nw=%.4f'
                    % (
                        done_updates,
                        rec['f_phys_rmse_N'],
                        rec['est_f_ee_rmse_N'],
                        rec['est_f_zero_rmse_N'],
                        rec['delta_f_rms_N'],
                        rec['est_v_base_rmse_m_s'],
                        rec['mean_estimator_loss'],
                        rec['estimator_learning_rate'],
                        rec['f_phys_clip_frac'],
                        rec['f_phys_raw_clip_frac'],
                        rec['non_wheel_contact_rate'],
                    ),
                    flush=True,
                )

        verify_frozen_actor()
        write_json(run / 'frozen-actor-post-check.json', {
            'base_polish4k_checkpoint': str(base_p),
            'base_polish4k_sha256_before': base_sha,
            'base_polish4k_sha256_after': sha256_file(base_p),
            'actor_critic_tensor_count': len(ref_ac_hashes),
            'actor_critic_all_unchanged': True,
            'ppo_policy_updates': 0,
            'completed_updates': done_updates,
        })

        status['ok'] = True
        status['actor_frozen_verified'] = True
        status['finished'] = time.time()
        status['elapsed_s'] = round(time.monotonic() - t_start, 2)
        write_json(run / 'result.json', status)
        print('STAGE3B_FPHYS_DENOISE_TRAIN_COMPLETE updates=%d elapsed=%.1fs' % (done_updates, status['elapsed_s']), flush=True)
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
