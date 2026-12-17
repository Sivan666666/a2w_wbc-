#!/usr/bin/env python3
"""Stage 4.1 Wheel-Chatter Polish Trainer:
- Phase 'ppo_3k' (Stage 1): 3,000-update gentle PPO polish from Stage 4 Final (model_final.pt).
  Critic warmup u=0..149 (Actor frozen) -> full PPO u=150..2999, with Stage 4 Estimator 100% bit-exact frozen.
- Phase 'coadapt_1k' (Stage 3): 1,000-update supervised estimator co-adaptation from Stage 4.1 M3K,
  with 17/17 Actor-Critic tensors 100% bit-exact frozen (ppo_policy_updates = 0), saving model_final.pt.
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
from legged_gym.b2_gym_learn.rsl_rl_stage4 import Stage4DualModeRunner
from legged_gym.envs.a2w.stage2_clean60n_task import compute_annealed_entropy_coef
from legged_gym.envs.a2w.stage4p1_wheel_polish_config import (
    A2WStage4p1WheelPolishCfg,
    A2WStage4p1WheelPolishTrainCfg,
)
from legged_gym.envs.a2w.stage4p1_wheel_polish_task import A2WStage4p1WheelPolishTask
from legged_gym.utils import class_to_dict

PLAN_ID = 'a2wz1-stage4p1-wheel-chatter-polish-20261216'
EXPECTED_STAGE4_SHA256 = '4b7c10f3cfbcf23c145d866cb0ea3fc8d1b1b82a4f37ac0c60a1a7ea7b3fe4bc'
EXPECTED_STAGE4_BYTES = 16824089
EXPECTED_STAGE4_ITER = 1000

NUM_ENVS = 4096
STEPS_PER_UPDATE = 24
PPO_TOTAL_UPDATES = 3000
PPO_SAVE_UPDATES = {0, 1000, 2000, 3000}
COADAPT_TOTAL_UPDATES = 1000
COADAPT_SAVE_UPDATES = {0, 1000}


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


def build_stage4p1(num_envs, seed, mode='train'):
    torch.set_num_threads(2)
    seed_all(seed)
    cfg = A2WStage4p1WheelPolishCfg()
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
        raise ValueError('Unknown Stage 4.1 build mode: ' + mode)

    sim_params = gymapi.SimParams()
    gymutil.parse_sim_config(class_to_dict(cfg.sim), sim_params)
    sim_params.use_gpu_pipeline = True
    sim_params.physx.use_gpu = True
    env = A2WStage4p1WheelPolishTask(cfg, sim_params, gymapi.SIM_PHYSX, 'cuda:0', headless=True)
    return env, A2WStage4p1WheelPolishTrainCfg()


def _run_ppo_3k(run: Path, seed: int, warmstart_s4: str, resume_ckpt: str, total_updates: int, stop_flag: dict):
    models = run / 'models'
    models.mkdir(parents=True, exist_ok=True)
    log_path = run / 'training.jsonl'

    env, train = build_stage4p1(NUM_ENVS, seed, mode='train')
    runner = Stage4DualModeRunner(env, class_to_dict(train), mode='ppo_frozen_estimator', device='cuda:0')

    ws_p = Path(warmstart_s4).resolve(strict=True)
    ws_sha = sha256_file(ws_p)
    ws_bytes = int(ws_p.stat().st_size)
    assert ws_sha == EXPECTED_STAGE4_SHA256 and ws_bytes == EXPECTED_STAGE4_BYTES, (
        'Stage 4 warmstart mismatch: sha=%s bytes=%d' % (ws_sha, ws_bytes)
    )
    loaded_ws = runner.load(str(ws_p), load_optimizer=False, restore_rng=False)
    assert int(loaded_ws.get('iter', -1)) == EXPECTED_STAGE4_ITER
    ref_est_hashes = runner.estimator_hashes()

    def verify_frozen_estimator():
        cur = runner.estimator_hashes()
        changed = [k for k in ref_est_hashes if ref_est_hashes[k] != cur.get(k)]
        assert not changed, 'STOP CONDITION: Frozen Stage 4 Estimator mutated during Stage 4.1 PPO! changed=%s' % changed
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
                'stage4p1_phase': 'ppo_3k',
                'warmstart_stage4_ckpt': str(ws_p),
                'warmstart_stage4_sha256': ws_sha,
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
        init_info = {'mode': 'resume_stage4p1_ppo', 'resume_ckpt': str(res_p), 'start_update': start_update}
    else:
        runner.current_learning_iteration = 0
        runner.completed_updates = 0
        runner.unfroze_actor = False
        start_update = 0
        done_updates = 0
        init_info = {
            'mode': 'warmstart_stage4_final_frozen_estimator',
            'warmstart_stage4_ckpt': str(ws_p),
            'warmstart_stage4_sha256': ws_sha,
            'warmstart_stage4_bytes': ws_bytes,
            'estimator_tensor_count': len(ref_est_hashes),
        }
        init_info['model_0'] = save_cp(models / 'model_0.pt', 0)

    write_json(run / 'frozen-estimator-ref-hashes.json', {
        'warmstart_stage4_ckpt': str(ws_p),
        'warmstart_stage4_sha256': ws_sha,
        'estimator_hashes': ref_est_hashes,
    })

    write_json(run / 'effective-config.json', {
        'plan_id': PLAN_ID,
        'phase': 'stage1_ppo_3k_frozen_estimator',
        'seed': seed,
        'num_envs': NUM_ENVS,
        'steps_per_update': STEPS_PER_UPDATE,
        'total_updates': total_updates,
        'estimator_frozen': True,
        'init_info': init_info,
        'base_height_target_m': float(env.cfg.rewards.base_height_target),
        'control_damping_wheel': float(env.cfg.control.damping['wheel']),
        'stage4p1_4_reward_overrides': {
            'wheel_acc': float(env.cfg.rewards.scales.wheel_acc),
            'action_rate_wheel': float(env.cfg.rewards.scales.action_rate_wheel),
            'ang_vel_xy': float(env.cfg.rewards.scales.ang_vel_xy),
            'base_height': float(env.cfg.rewards.scales.base_height),
        },
        'task_class': env.__class__.__name__,
        'gpu_uuid': os.environ.get('UNIFP_GPU_UUID', ''),
    })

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
                    'UNFROZE_ACTOR stage4p1 update=%d pre_min_std=%.4f post_min_std=%.4f ent=%.5f reset_lr=%.2e'
                    % (update, pre_std_min, post_std_min, cur_ent, runner.alg.learning_rate),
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
        arw_sq_sum = 0.0
        avxy_sq_sum = 0.0
        fl_hip_sum = 0.0
        yaw_err_sq_sum = 0.0
        bad_ori_cnt = 0
        base_c_cnt = 0

        with torch.no_grad():
            for _ in range(STEPS_PER_UPDATE):
                prev_w_act = env.last_actions[:, 18:22].clone()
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
                    arw_sq_sum += float((actions[m_alive, 18:22] - prev_w_act[m_alive]).square().sum(dim=1).mean().item())
                    wacc_t = ((env.pre_substep_dof_vel[m_alive][:, env.wi] - env.dof_vel[m_alive][:, env.wi]) / env.sim_params.dt).square().sum(dim=1)
                    wacc_sq_sum += float(wacc_t.mean().item())
                hip_deg = cap['q'][:, env.hip_indices] * (180.0 / math.pi)
                fl_hip_sum += float(hip_deg[:, 1].mean().item())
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
            'mean_reward': round(rew_sum / STEPS_PER_UPDATE, 5),
            'mean_height_m': round(h_sum / STEPS_PER_UPDATE, 5),
            'non_wheel_contact_rate': round(nw_sum / STEPS_PER_UPDATE, 5),
            'feet_contact_frac': round(feet_c_sum / STEPS_PER_UPDATE, 5),
            'ee_err_cm': round(ee_err_sum / STEPS_PER_UPDATE, 3),
            'ang_vel_xy_rms': round(math.sqrt(max(avxy_sq_sum / STEPS_PER_UPDATE, 0.0)), 4),
            'yaw_track_rmse': round(math.sqrt(max(yaw_err_sq_sum / STEPS_PER_UPDATE, 0.0)), 4),
            'wheel_acc_rms': round(math.sqrt(max((wacc_sq_sum / STEPS_PER_UPDATE) / 4.0, 0.0)), 2),
            'action_rate_wheel_rms': round(math.sqrt(max((arw_sq_sum / STEPS_PER_UPDATE) / 4.0, 0.0)), 4),
            'fl_hip_mean_deg': round(fl_hip_sum / STEPS_PER_UPDATE, 3),
            'bad_ori_resets': bad_ori_cnt,
            'base_contact_resets': base_c_cnt,
            'mean_value_loss': round(float(upd['mean_value_loss']), 5),
            'mean_surrogate_loss': round(float(upd['mean_surrogate_loss']), 5),
            'mean_kl': round(float(upd['mean_kl']), 5),
            'mean_entropy': round(float(upd['mean_entropy']), 4),
            'entropy_coef': round(float(cur_ent), 6),
            'learning_rate': float(upd['learning_rate']),
            'actor_frozen': bool(update < freeze_end),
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
        if done_updates in (1, 100, 150, 155, 500, 1000, 1500, 2000, 2500, 3000) or done_updates == total_updates:
            print(
                'S4P1 U=%d frz=%d rew=%.4f h=%.3f fc=%.4f avXY=%.3f yawE=%.3f wAcc=%.1f arw=%.3f flHip=%.1f nw=%.4f ee=%.2fcm estF=%.2fN estZ=%.2fN kl=%.4f'
                % (
                    done_updates, int(rec['actor_frozen']), rec['mean_reward'], rec['mean_height_m'],
                    rec['feet_contact_frac'], rec['ang_vel_xy_rms'], rec['yaw_track_rmse'],
                    rec['wheel_acc_rms'], rec['action_rate_wheel_rms'], rec['fl_hip_mean_deg'],
                    rec['non_wheel_contact_rate'], rec['ee_err_cm'], rec['est_f_ee_rmse_N'],
                    rec['est_f_zero_rmse_N'], rec['mean_kl'],
                ),
                flush=True,
            )

    verify_frozen_estimator()
    save_cp(models / ('model_%d.pt' % done_updates), done_updates)
    write_json(run / 'frozen-estimator-post-check.json', {
        'warmstart_stage4_ckpt': str(ws_p),
        'warmstart_stage4_sha256': ws_sha,
        'estimator_tensor_count': len(ref_est_hashes),
        'estimator_all_unchanged': True,
        'completed_updates': done_updates,
    })
    return done_updates, round(time.monotonic() - t_start, 2)


def _run_coadapt_1k(run: Path, seed: int, m3k_ckpt: str, resume_ckpt: str, total_updates: int, stop_flag: dict):
    models = run / 'models'
    models.mkdir(parents=True, exist_ok=True)
    log_path = run / 'training.jsonl'

    env, train = build_stage4p1(NUM_ENVS, seed, mode='train')
    runner = Stage4DualModeRunner(env, class_to_dict(train), mode='coadapt_frozen_actor', device='cuda:0')

    m3k_p = Path(m3k_ckpt).resolve(strict=True)
    m3k_sha = sha256_file(m3k_p)
    loaded = runner.load(str(m3k_p), load_optimizer=False, restore_rng=False)
    assert int(loaded.get('iter', -1)) == 3000
    ref_ac_hashes = runner.actor_critic_hashes()

    def verify_frozen_actor():
        cur = runner.actor_critic_hashes()
        changed = [k for k in ref_ac_hashes if ref_ac_hashes[k] != cur.get(k)]
        assert not changed, 'STOP CONDITION: Frozen Stage 4.1 Actor-Critic mutated during Stage 3 coadapt! changed=%s' % changed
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
                'stage4p1_phase': 'coadapt_1k',
                'm3k_ckpt': str(m3k_p),
                'm3k_sha256': m3k_sha,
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
        'm3k_ckpt': str(m3k_p),
        'm3k_sha256': m3k_sha,
        'actor_critic_hashes': ref_ac_hashes,
    })

    lr_start = float(train.algorithm.coadapt_lr_start)
    lr_min = float(train.algorithm.coadapt_lr_min)
    write_json(run / 'effective-config.json', {
        'plan_id': PLAN_ID,
        'phase': 'stage3_coadapt_1k_frozen_actor',
        'seed': seed,
        'total_updates': total_updates,
        'ppo_policy_updates': 0,
        'actor_critic_frozen': True,
        'm3k_ckpt': str(m3k_p),
        'm3k_sha256': m3k_sha,
        'coadapt_lr_start': lr_start,
        'coadapt_lr_min': lr_min,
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
                'S4P1_COADAPT U=%d fPhys=%.2fN estF=%.3fN estZ=%.3fN estV=%.4fm/s loss=%.5f lr=%.2e h=%.3f nw=%.4f'
                % (
                    done_updates, rec['f_phys_rmse_N'], rec['est_f_ee_rmse_N'], rec['est_f_zero_rmse_N'],
                    rec['est_v_base_rmse_m_s'], rec['mean_estimator_loss'], rec['estimator_learning_rate'],
                    rec['mean_height_m'], rec['non_wheel_contact_rate'],
                ),
                flush=True,
            )

    verify_frozen_actor()
    final_info = save_cp(models / 'model_final.pt', done_updates)
    write_json(run / 'frozen-actor-post-check.json', {
        'm3k_ckpt': str(m3k_p),
        'm3k_sha256_before': m3k_sha,
        'm3k_sha256_after': sha256_file(m3k_p),
        'actor_critic_tensor_count': len(ref_ac_hashes),
        'actor_critic_all_unchanged': True,
        'ppo_policy_updates': 0,
        'completed_updates': done_updates,
        'model_final': final_info,
    })
    return done_updates, round(time.monotonic() - t_start, 2)


def main():
    run = Path(os.environ['UNIFP_RUN']).resolve(strict=True)
    phase = os.environ['UNIFP_STAGE4P1_PHASE'].strip()
    seed = int(os.environ.get('UNIFP_SEED', '42'))

    stop_flag = {'requested': False, 'signal': None}

    def _handle_sig(sig, _frame):
        stop_flag['requested'] = True
        stop_flag['signal'] = int(sig)

    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, _handle_sig)

    status = {'plan_id': PLAN_ID, 'phase': phase, 'seed': seed, 'started': time.time(), 'completed_updates': 0}
    try:
        if phase == 'ppo_3k':
            total_u = int(os.environ.get('UNIFP_TOTAL_UPDATES', str(PPO_TOTAL_UPDATES)))
            done_u, elapsed = _run_ppo_3k(
                run, seed,
                warmstart_s4=os.environ['UNIFP_WARMSTART_STAGE4'],
                resume_ckpt=os.environ.get('UNIFP_RESUME_STAGE4P1', '').strip(),
                total_updates=total_u,
                stop_flag=stop_flag,
            )
            print('STAGE4P1_PPO_3K_COMPLETE updates=%d elapsed=%.1fs' % (done_u, elapsed), flush=True)
        elif phase == 'coadapt_1k':
            total_u = int(os.environ.get('UNIFP_TOTAL_UPDATES', str(COADAPT_TOTAL_UPDATES)))
            done_u, elapsed = _run_coadapt_1k(
                run, seed,
                m3k_ckpt=os.environ['UNIFP_M3K_CKPT'],
                resume_ckpt=os.environ.get('UNIFP_RESUME_STAGE4P1', '').strip(),
                total_updates=total_u,
                stop_flag=stop_flag,
            )
            print('STAGE4P1_COADAPT_1K_COMPLETE updates=%d elapsed=%.1fs' % (done_u, elapsed), flush=True)
        else:
            raise ValueError('Unknown Stage 4.1 phase: ' + phase)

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
