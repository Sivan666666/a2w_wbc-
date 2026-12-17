#!/usr/bin/env python3
"""Stage 4 Smooth-Turn Reward Tuning Trainer:
- Phase 'ppo_4k' (Stage 1): 4,000-update PPO on Arm A or Arm B from Stage 3B model_4000.pt.
  Critic warmup u=0..199 (Actor frozen) -> full PPO u=200..3999, with Stage 3B Estimator 100% bit-exact frozen.
- Phase 'coadapt_1k' (Stage 3): 1,000-update supervised estimator co-adaptation on the winning arm's M4K,
  with winning 17/17 Actor-Critic tensors 100% bit-exact frozen (ppo_policy_updates = 0), saving model_final.pt.
"""
# IMPORTANT: import isaacgym before torch!
import isaacgym
import legged_gym.envs  # noqa: F401
from isaacgym import gymapi, gymutil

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
from legged_gym.b2_gym_learn.rsl_rl_stage4 import Stage4DualModeRunner
from legged_gym.envs.a2w.stage2_clean60n_task import compute_annealed_entropy_coef
from legged_gym.envs.a2w.stage3b_fphys_denoise_task import A2WStage3bFphysDenoiseTask
from legged_gym.envs.a2w.stage4_smooth_turn_config import (
    SOURCE_ACTIVE_JOINTS,
    STAGE2_ALL_DOFS,
    STAGE4_ARMS,
)
from legged_gym.utils import class_to_dict

PLAN_ID = 'a2wz1-stage4-smooth-turn-reward-tuning-20261215'
EXPECTED_STAGE3B_SHA256 = '44791902068b69a08e173f2b2563f847227ec209964773b1c456656f97fd711b'
EXPECTED_STAGE3B_BYTES = 16824290
EXPECTED_STAGE3B_ITER = 4000

NUM_ENVS = 4096
STEPS_PER_UPDATE = 24
PPO_TOTAL_UPDATES = 4000
PPO_SAVE_UPDATES = {0, 1000, 2000, 3000, 4000}
COADAPT_TOTAL_UPDATES = 1000
COADAPT_SAVE_UPDATES = {0, 500, 1000}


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


def build_stage4(arm, num_envs, seed, mode='train'):
    assert arm in STAGE4_ARMS, 'Unknown Stage 4 arm: %s' % arm
    spec = STAGE4_ARMS[arm]
    torch.set_num_threads(2)
    seed_all(seed)
    cfg = spec['cfg_cls']()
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
        raise ValueError('Unknown Stage 4 build mode: ' + mode)

    train = spec['train_cls']()
    train.seed = int(seed)

    sim_params = gymapi.SimParams()
    gymutil.parse_sim_config(class_to_dict(cfg.sim), sim_params)
    sim_params.use_gpu_pipeline = True
    sim_params.physx.use_gpu = True
    sim_params.physx.num_threads = 2

    # Strictly reuse A2WStage3bFphysDenoiseTask verbatim (zero new _reward_* methods)
    env = A2WStage3bFphysDenoiseTask(cfg, sim_params, gymapi.SIM_PHYSX, 'cuda:0', headless=True)
    assert env.num_dofs == 23 and env.num_bodies == 32
    assert env.num_actor_obs == 252 and env.stage3_num_proprio_history == 2064 and env.num_privileged_obs == 131
    assert env.cfg.domain_rand.push_robots is False
    exp_kd_w = float(spec['expected_kd_wheel'])
    wheel_kd_vals = env.d_gains[env.wi].detach().cpu().numpy().tolist()
    assert all(abs(v - exp_kd_w) < 1e-5 for v in wheel_kd_vals), 'Expected wheel d_gains==%s, got %s' % (exp_kd_w, wheel_kd_vals)
    leg_kd_vals = env.d_gains[env.li].detach().cpu().numpy().tolist()
    assert all(abs(v - 3.0) < 1e-5 for v in leg_kd_vals), 'Expected leg d_gains==3.0, got %s' % leg_kd_vals
    assert abs(float(env.cfg.rewards.base_height_target) - float(spec['expected_height_target'])) < 1e-6
    return env, train


def _run_ppo_4k(run: Path, arm: str, seed: int, warmstart_s3b: str, resume_ckpt: str, total_updates: int, stop_flag: dict):
    models = run / 'models'
    models.mkdir(parents=True, exist_ok=True)
    log_path = run / 'training.jsonl'
    spec = STAGE4_ARMS[arm]

    env, train = build_stage4(arm, NUM_ENVS, seed, mode='train')
    train.runner.max_iterations = total_updates
    runner = Stage4DualModeRunner(env, class_to_dict(train), mode='ppo_frozen_estimator', device='cuda:0')

    ws_p = Path(warmstart_s3b).resolve(strict=True)
    ws_sha = sha256_file(ws_p)
    ws_bytes = int(ws_p.stat().st_size)
    assert ws_sha == EXPECTED_STAGE3B_SHA256 and ws_bytes == EXPECTED_STAGE3B_BYTES, (
        'STOP CONDITION: Stage 3B warmstart SHA256/bytes mismatch: sha=%s bytes=%d' % (ws_sha, ws_bytes)
    )
    loaded_ws = runner.warm_start_from_stage3b(str(ws_p))
    assert int(loaded_ws.get('iter', -1)) == EXPECTED_STAGE3B_ITER
    ref_est_hashes = runner.estimator_hashes()

    def verify_frozen_estimator():
        cur = runner.estimator_hashes()
        changed = [k for k in ref_est_hashes if ref_est_hashes[k] != cur.get(k)]
        assert not changed, 'STOP CONDITION: Frozen Stage 3B Estimator mutated during Stage 1 PPO! changed=%s' % changed
        assert all(not p.requires_grad for p in runner.estimator.parameters())
        return True

    def save_cp(path, u_done):
        verify_frozen_estimator()
        runner.current_learning_iteration = int(u_done)
        runner.completed_updates = int(u_done)
        tmp = path.with_suffix('.tmp')
        runner.save(
            str(tmp),
            extra={
                'plan_id': PLAN_ID,
                'stage4_phase': 'ppo_4k',
                'stage4_arm': arm,
                'stage4_arm_id': spec['arm_id'],
                'warmstart_stage3b_ckpt': str(ws_p),
                'warmstart_stage3b_sha256': ws_sha,
            },
        )
        os.replace(tmp, path)
        return {'path': str(path), 'bytes': int(path.stat().st_size), 'sha256': sha256_file(path)}

    if resume_ckpt:
        res_p = Path(resume_ckpt).resolve(strict=True)
        runner.load(str(res_p), load_optimizer=True, restore_rng=True)
        verify_frozen_estimator()
        start_update = int(runner.current_learning_iteration)
        done_updates = start_update
        init_info = {'mode': 'resume_stage4_ppo', 'resume_ckpt': str(res_p), 'start_update': start_update}
    else:
        runner.current_learning_iteration = 0
        runner.completed_updates = 0
        runner.unfroze_actor = False
        start_update = 0
        done_updates = 0
        init_info = {
            'mode': 'warmstart_stage3b_m4k_frozen_estimator',
            'warmstart_stage3b_ckpt': str(ws_p),
            'warmstart_stage3b_sha256': ws_sha,
            'warmstart_stage3b_bytes': ws_bytes,
            'estimator_tensor_count': len(ref_est_hashes),
        }
        init_info['model_0'] = save_cp(models / 'model_0.pt', 0)

    write_json(run / 'frozen-estimator-ref-hashes.json', {
        'warmstart_stage3b_ckpt': str(ws_p),
        'warmstart_stage3b_sha256': ws_sha,
        'estimator_hashes': ref_est_hashes,
    })

    eff = {
        'plan_id': PLAN_ID,
        'phase': 'stage1_ppo_4k_frozen_estimator',
        'arm': arm,
        'arm_id': spec['arm_id'],
        'seed': seed,
        'num_envs': NUM_ENVS,
        'steps_per_update': STEPS_PER_UPDATE,
        'total_updates': total_updates,
        'estimator_frozen': True,
        'init_info': init_info,
        'base_height_target_m': float(env.cfg.rewards.base_height_target),
        'control_damping_wheel': float(env.cfg.control.damping['wheel']),
        'runtime_wheel_d_gains': [round(float(v), 4) for v in env.d_gains[env.wi].detach().cpu().numpy().tolist()],
        'stage4_5_reward_overrides': {
            'ang_vel_xy': float(env.cfg.rewards.scales.ang_vel_xy),
            'dof_acc': float(env.cfg.rewards.scales.dof_acc),
            'leg_power': float(env.cfg.rewards.scales.leg_power),
            'wheel_acc': float(env.cfg.rewards.scales.wheel_acc),
            'tracking_ang_vel': float(env.cfg.rewards.scales.tracking_ang_vel),
        },
        'preserved_invariants': {
            'action_rate': float(env.cfg.rewards.scales.action_rate),
            'action_rate_wheel': float(env.cfg.rewards.scales.action_rate_wheel),
            'dof_vel': float(env.cfg.rewards.scales.dof_vel),
            'thigh_calf_mirror': float(env.cfg.rewards.scales.thigh_calf_mirror),
            'feet_contact_number': float(env.cfg.rewards.scales.feet_contact_number),
            'hip_comfort_limit_rad': float(env.cfg.rewards.hip_comfort_limit_rad),
            'hip_comfort': float(env.cfg.rewards.scales.hip_comfort),
            'hip_mirror': float(env.cfg.rewards.scales.hip_mirror),
            'hip_deviation': float(env.cfg.rewards.scales.hip_deviation),
            'tilt_comfort': float(env.cfg.rewards.scales.tilt_comfort),
        },
        'task_class': env.__class__.__name__,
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
            print('GRACEFUL_SAVE_ON_SIGNAL update=%d path=%s' % (done_updates, yield_cp), flush=True)
            raise InterruptedError('Stopped gracefully on signal %s at update %d' % (stop_flag['signal'], done_updates))

        cur_ent = compute_annealed_entropy_coef(update, ent_start, ent_end, ent_u0, ent_u1)
        runner.alg.set_entropy_coef(cur_ent)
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
                    'UNFROZE_ACTOR arm=%s update=%d pre_min_std=%.4f post_min_std=%.4f ent=%.5f reset_lr=%.2e'
                    % (arm, update, pre_std_min, post_std_min, cur_ent, runner.alg.learning_rate),
                    flush=True,
                )
            else:
                runner.alg.set_actor_frozen(False)

        env.set_force_curriculum_for_update(10000)

        rew_sum = 0.0
        h_sum = 0.0
        nw_sum = 0.0
        ee_err_sum = 0.0
        feet_c_sum = 0.0
        wacc_sq_sum = 0.0
        avxy_sq_sum = 0.0
        fl_hip_sum = 0.0
        fl_hip_lt_m8_sum = 0.0
        hip_mir_sum = 0.0
        yaw_err_sq_sum = 0.0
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
                nw_sum += float((cap['non_wheel_contact_count'] > 0.5).float().mean().item())
                ee_err_sum += float(torch.norm(cap['ee_hybrid'] - cap['ee_target_hybrid'], dim=1).mean().item()) * 100.0
                feet_c_sum += float((cap['wheel_contact'][:, :, 2] > 5.0).float().mean().item())
                avxy_sq_sum += float(cap['base_ang_vel'][:, :2].square().sum(dim=1).mean().item())
                yaw_err_sq_sum += float((cap['base_ang_vel'][:, 2] - cap['commands'][:, 2]).square().mean().item())
                m_alive = ~cap['done']
                if bool(m_alive.any()):
                    wacc_t = ((env.pre_substep_dof_vel[m_alive][:, env.wi] - env.dof_vel[m_alive][:, env.wi]) / env.sim_params.dt).square().sum(dim=1)
                    wacc_sq_sum += float(wacc_t.mean().item())
                hip_deg = cap['q'][:, env.hip_indices] * (180.0 / math.pi)
                fl_hip_sum += float(hip_deg[:, 1].mean().item())
                fl_hip_lt_m8_sum += float((hip_deg[:, 1] < -8.0).float().mean().item())
                hip_mir_sum += float((hip_deg[:, 0] + hip_deg[:, 1]).abs().mean().item())
                bad_ori_cnt += int(cap['bad_orientation'].sum().item())
                base_c_cnt += int(cap['base_contact'].sum().item())

            runner.alg.compute_returns(obs['critic_obs'])

        upd = runner.alg.update()
        runner.tot_timesteps += NUM_ENVS * STEPS_PER_UPDATE
        done_updates = update + 1
        runner.current_learning_iteration = done_updates
        runner.completed_updates = done_updates

        rec = {
            'update': done_updates,
            'arm': arm,
            'mean_reward': round(rew_sum / STEPS_PER_UPDATE, 5),
            'mean_height_m': round(h_sum / STEPS_PER_UPDATE, 5),
            'non_wheel_contact_rate': round(nw_sum / STEPS_PER_UPDATE, 5),
            'feet_contact_frac': round(feet_c_sum / STEPS_PER_UPDATE, 5),
            'ee_err_cm': round(ee_err_sum / STEPS_PER_UPDATE, 3),
            'ang_vel_xy_rms': round(math.sqrt(max(avxy_sq_sum / STEPS_PER_UPDATE, 0.0)), 4),
            'yaw_track_rmse': round(math.sqrt(max(yaw_err_sq_sum / STEPS_PER_UPDATE, 0.0)), 4),
            'wheel_acc_rms': round(math.sqrt(max((wacc_sq_sum / STEPS_PER_UPDATE) / 4.0, 0.0)), 2),
            'fl_hip_mean_deg': round(fl_hip_sum / STEPS_PER_UPDATE, 3),
            'fl_hip_lt_m8_frac': round(fl_hip_lt_m8_sum / STEPS_PER_UPDATE, 5),
            'hip_front_mirror_deg': round(hip_mir_sum / STEPS_PER_UPDATE, 3),
            'bad_ori_resets': bad_ori_cnt,
            'base_contact_resets': base_c_cnt,
            'mean_value_loss': round(float(upd['mean_value_loss']), 5),
            'mean_surrogate_loss': round(float(upd['mean_surrogate_loss']), 5),
            'mean_kl': round(float(upd['mean_kl']), 5),
            'mean_entropy': round(float(upd['mean_entropy']), 4),
            'entropy_coef': round(float(upd['entropy_coef']), 6),
            'learning_rate': float(upd['learning_rate']),
            'actor_frozen': bool(upd['actor_frozen']),
            'estimator_frozen': True,
            'est_f_ee_rmse_N': round(float(upd['est_f_ee_rmse_N']), 4),
            'est_f_zero_rmse_N': round(float(upd['est_f_zero_rmse_N']), 4),
            'est_v_base_rmse_m_s': round(float(upd['est_v_base_rmse_m_s']), 5),
            'std_leg_mean': round(float(upd['std_leg_mean']), 4),
            'std_arm_mean': round(float(upd['std_arm_mean']), 4),
            'std_wheel_mean': round(float(upd['std_wheel_mean']), 4),
            'log_std_max': round(float(upd['log_std_max']), 4),
            'elapsed_s': round(time.monotonic() - t_start, 2),
        }
        append(log_path, rec)

        if done_updates in PPO_SAVE_UPDATES:
            save_cp(models / ('model_%d.pt' % done_updates), done_updates)
        if done_updates % 500 == 0:
            save_cp(models / 'model_latest.pt', done_updates)

        if done_updates in (1, 100, 200, 205, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000) or done_updates == total_updates:
            print(
                'ARM=%s U=%d frz=%d rew=%.4f h=%.3f fc=%.4f avXY=%.3f yawE=%.3f wAcc=%.1f flHip=%.1f nw=%.4f ee=%.2fcm estF=%.2fN estZ=%.2fN kl=%.4f'
                % (
                    arm, done_updates, int(rec['actor_frozen']), rec['mean_reward'], rec['mean_height_m'],
                    rec['feet_contact_frac'], rec['ang_vel_xy_rms'], rec['yaw_track_rmse'], rec['wheel_acc_rms'],
                    rec['fl_hip_mean_deg'], rec['non_wheel_contact_rate'], rec['ee_err_cm'],
                    rec['est_f_ee_rmse_N'], rec['est_f_zero_rmse_N'], rec['mean_kl'],
                ),
                flush=True,
            )

    verify_frozen_estimator()
    write_json(run / 'frozen-estimator-post-check.json', {
        'warmstart_stage3b_ckpt': str(ws_p),
        'warmstart_stage3b_sha256': ws_sha,
        'estimator_tensor_count': len(ref_est_hashes),
        'estimator_all_unchanged': True,
        'completed_updates': done_updates,
    })
    return done_updates, round(time.monotonic() - t_start, 2)


def _run_coadapt_1k(run: Path, arm: str, seed: int, winner_m4k_ckpt: str, resume_ckpt: str, total_updates: int, stop_flag: dict):
    models = run / 'models'
    models.mkdir(parents=True, exist_ok=True)
    log_path = run / 'training.jsonl'
    spec = STAGE4_ARMS[arm]

    env, train = build_stage4(arm, NUM_ENVS, seed, mode='train')
    runner = Stage4DualModeRunner(env, class_to_dict(train), mode='coadapt_frozen_actor', device='cuda:0')

    win_p = Path(winner_m4k_ckpt).resolve(strict=True)
    win_sha = sha256_file(win_p)
    loaded = runner.warm_start_from_stage4(str(win_p))
    assert int(loaded.get('iter', -1)) == 4000
    ref_ac_hashes = runner.actor_critic_hashes()

    def verify_frozen_actor():
        cur = runner.actor_critic_hashes()
        changed = [k for k in ref_ac_hashes if ref_ac_hashes[k] != cur.get(k)]
        assert not changed, 'STOP CONDITION: Frozen Winner Actor-Critic mutated during Stage 3 coadapt! changed=%s' % changed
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
                'stage4_phase': 'coadapt_1k',
                'stage4_arm': arm,
                'stage4_arm_id': spec['arm_id'],
                'winner_m4k_ckpt': str(win_p),
                'winner_m4k_sha256': win_sha,
                'ppo_policy_updates': 0,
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
    else:
        runner.current_learning_iteration = 0
        runner.completed_updates = 0
        start_update = 0
        done_updates = 0
        save_cp(models / 'model_0.pt', 0)
    write_json(run / 'frozen-actor-ref-hashes.json', {
        'winner_m4k_ckpt': str(win_p),
        'winner_m4k_sha256': win_sha,
        'actor_critic_hashes': ref_ac_hashes,
    })

    lr_start = float(train.algorithm.coadapt_lr_start)
    lr_min = float(train.algorithm.coadapt_lr_min)
    write_json(run / 'effective-config.json', {
        'plan_id': PLAN_ID,
        'phase': 'stage3_coadapt_1k_frozen_actor',
        'arm': arm,
        'arm_id': spec['arm_id'],
        'seed': seed,
        'total_updates': total_updates,
        'ppo_policy_updates': 0,
        'actor_critic_frozen': True,
        'winner_m4k_ckpt': str(win_p),
        'winner_m4k_sha256': win_sha,
        'coadapt_lr_start': lr_start,
        'coadapt_lr_min': lr_min,
        'base_height_target_m': float(env.cfg.rewards.base_height_target),
        'control_damping_wheel': float(env.cfg.control.damping['wheel']),
        'gpu_uuid': os.environ.get('UNIFP_GPU_UUID', ''),
    })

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
            print('GRACEFUL_SAVE_ON_SIGNAL coadapt update=%d path=%s' % (done_updates, yield_cp), flush=True)
            raise InterruptedError('Stopped gracefully on signal %s at coadapt update %d' % (stop_flag['signal'], done_updates))

        cur_lr = compute_cosine_lr(update, total_updates, lr_start, lr_min)
        runner.set_estimator_lr(cur_lr)
        env.set_force_curriculum_for_update(10000)
        runner.reset_coadapt_buffer()

        h_sum = 0.0
        nw_sum = 0.0
        ee_sum = 0.0
        clip_sum = 0.0
        with torch.no_grad():
            for _ in range(STEPS_PER_UPDATE):
                actions, _ = runner.act_frozen_and_record(obs)
                obs, rewards, dones, infos = env.step(actions)
                assert finite_tree((rewards, actions, env.root_states, env.dof_state, obs['f_phys_yaw_N']))
                cap = env.capture
                h_sum += float(cap['base_relative_height'].mean().item())
                nw_sum += float((cap['non_wheel_contact_count'] > 0.5).float().mean().item())
                ee_sum += float(torch.norm(cap['ee_hybrid'] - cap['ee_target_hybrid'], dim=1).mean().item()) * 100.0
                clip_sum += float((obs['f_phys_yaw_N'].abs() >= (float(env.cfg.env.fphys_clip_n) - 1e-3)).any(dim=1).float().mean().item())

        st = runner.update_estimator_coadapt()
        runner.tot_timesteps += NUM_ENVS * STEPS_PER_UPDATE
        done_updates = update + 1
        runner.current_learning_iteration = done_updates
        runner.completed_updates = done_updates

        rec = {
            'update': done_updates,
            'arm': arm,
            'mean_height_m': round(h_sum / STEPS_PER_UPDATE, 5),
            'non_wheel_contact_rate': round(nw_sum / STEPS_PER_UPDATE, 5),
            'ee_err_cm': round(ee_sum / STEPS_PER_UPDATE, 3),
            'f_phys_clip_frac': round(clip_sum / STEPS_PER_UPDATE, 6),
            'mean_estimator_loss': round(float(st['mean_estimator_loss']), 6),
            'est_v_base_rmse_m_s': round(float(st['est_v_base_rmse_m_s']), 6),
            'f_phys_rmse_N': round(float(st['f_phys_rmse_N']), 6),
            'est_f_ee_rmse_N': round(float(st['est_f_ee_rmse_N']), 6),
            'est_f_zero_rmse_N': round(float(st['est_f_zero_rmse_N']), 6),
            'estimator_learning_rate': float(st['estimator_learning_rate']),
            'actor_frozen': True,
            'elapsed_s': round(time.monotonic() - t_start, 2),
        }
        append(log_path, rec)

        if done_updates in COADAPT_SAVE_UPDATES:
            save_cp(models / ('model_%d.pt' % done_updates), done_updates)
        if done_updates in (1, 50, 100, 250, 500, 750, 1000) or done_updates == total_updates:
            print(
                'COADAPT arm=%s U=%d fPhys=%.2fN estF=%.3fN estZ=%.3fN estV=%.4fm/s loss=%.5f lr=%.2e h=%.3f nw=%.4f'
                % (
                    arm, done_updates, rec['f_phys_rmse_N'], rec['est_f_ee_rmse_N'], rec['est_f_zero_rmse_N'],
                    rec['est_v_base_rmse_m_s'], rec['mean_estimator_loss'], rec['estimator_learning_rate'],
                    rec['mean_height_m'], rec['non_wheel_contact_rate'],
                ),
                flush=True,
            )

    verify_frozen_actor()
    final_info = save_cp(models / 'model_final.pt', done_updates)
    write_json(run / 'frozen-actor-post-check.json', {
        'winner_m4k_ckpt': str(win_p),
        'winner_m4k_sha256_before': win_sha,
        'winner_m4k_sha256_after': sha256_file(win_p),
        'actor_critic_tensor_count': len(ref_ac_hashes),
        'actor_critic_all_unchanged': True,
        'ppo_policy_updates': 0,
        'completed_updates': done_updates,
        'model_final': final_info,
    })
    return done_updates, round(time.monotonic() - t_start, 2)


def main():
    run = Path(os.environ['UNIFP_RUN']).resolve(strict=True)
    phase = os.environ['UNIFP_STAGE4_PHASE'].strip()
    arm = os.environ['UNIFP_STAGE4_ARM'].strip()
    seed = int(os.environ.get('UNIFP_SEED', '42'))

    stop_flag = {'requested': False, 'signal': None}

    def _handle_sig(sig, _frame):
        stop_flag['requested'] = True
        stop_flag['signal'] = int(sig)

    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, _handle_sig)

    status = {'plan_id': PLAN_ID, 'phase': phase, 'arm': arm, 'seed': seed, 'started': time.time(), 'completed_updates': 0}
    try:
        if phase == 'ppo_4k':
            total_u = int(os.environ.get('UNIFP_TOTAL_UPDATES', str(PPO_TOTAL_UPDATES)))
            done_u, elapsed = _run_ppo_4k(
                run, arm, seed,
                warmstart_s3b=os.environ['UNIFP_WARMSTART_STAGE3B'],
                resume_ckpt=os.environ.get('UNIFP_RESUME_STAGE4', '').strip(),
                total_updates=total_u,
                stop_flag=stop_flag,
            )
            print('STAGE4_PPO_4K_COMPLETE arm=%s updates=%d elapsed=%.1fs' % (arm, done_u, elapsed), flush=True)
        elif phase == 'coadapt_1k':
            total_u = int(os.environ.get('UNIFP_TOTAL_UPDATES', str(COADAPT_TOTAL_UPDATES)))
            done_u, elapsed = _run_coadapt_1k(
                run, arm, seed,
                winner_m4k_ckpt=os.environ['UNIFP_WINNER_M4K_CKPT'],
                resume_ckpt=os.environ.get('UNIFP_RESUME_STAGE4', '').strip(),
                total_updates=total_u,
                stop_flag=stop_flag,
            )
            print('STAGE4_COADAPT_1K_COMPLETE arm=%s updates=%d elapsed=%.1fs' % (arm, done_u, elapsed), flush=True)
        else:
            raise ValueError('Unknown Stage 4 phase: ' + phase)

        status['ok'] = True
        status['completed_updates'] = done_u
        status['elapsed_s'] = elapsed
        status['finished'] = time.time()
        write_json(run / 'result.json', status)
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
