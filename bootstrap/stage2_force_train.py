#!/usr/bin/env python3
"""10K Stage 2 training: zero-init warm-start from TurnParity M10000 + 500-update Actor freeze + .detach() 24x71D Estimator + 3D EE Force/Compliance."""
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
from bootstrap.hipa_turn_contract import EXPECTED_ACTIVE_REWARDS
from bootstrap.isaaclab_bringup_common import sha256_file, write_json
from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.b2_gym_learn.rsl_rl_stage2 import Stage2Runner
from legged_gym.envs.a2w.stage2_force_config import (
    A2WStage2ForceCfg,
    A2WStage2ForceTrainCfg,
    SOURCE_ACTIVE_JOINTS,
    STAGE2_ALL_DOFS,
)
from legged_gym.envs.a2w.stage2_force_task import A2WStage2ForceTask
from legged_gym.utils import class_to_dict

PLAN_ID = 'a2wz1-stage2-force-compliance-10k-20261204'
TOTAL_UPDATES = 10000
NUM_ENVS = 4096
STEPS_PER_UPDATE = 24
KEY_CHECKPOINTS = (0, 500, 1000, 2000, 5000, 8000, 10000)


def build_stage2(num_envs, seed, mode='train'):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    cfg = A2WStage2ForceCfg()
    cfg.env.num_envs = int(num_envs)
    cfg.seed = int(seed)

    if mode == 'train':
        pass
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
        raise ValueError('Unknown Stage 2 build mode: ' + mode)

    train = A2WStage2ForceTrainCfg()
    train.seed = int(seed)
    train.runner.experiment_name = PLAN_ID
    train.runner.max_iterations = TOTAL_UPDATES

    sim = gymapi.SimParams()
    gymutil.parse_sim_config(class_to_dict(cfg.sim), sim)
    sim.use_gpu_pipeline = True
    sim.physx.use_gpu = True
    sim.physx.num_threads = 2

    env = A2WStage2ForceTask(cfg, sim, gymapi.SIM_PHYSX, 'cuda:0', True)
    assert env.num_dofs == 23 and env.num_bodies == 32
    assert env.num_actor_obs == 252 and env.num_proprio_history == 1704 and env.num_privileged_obs == 131
    assert env.cfg.domain_rand.push_robots is False
    expected = {k: v for k, v in class_to_dict(env.cfg.rewards.scales).items() if v != 0}
    assert expected == EXPECTED_ACTIVE_REWARDS and set(env.reward_names) == set(expected), (
        'Stage 2 reward mismatch vs Stage 1 30 verified terms!'
    )
    return env, train


def main():
    run = Path(os.environ['UNIFP_RUN'])
    models = run / 'models'
    models.mkdir(parents=True, exist_ok=True)
    seed = int(os.environ.get('UNIFP_SEED', '42'))
    ws_stage1 = os.environ['UNIFP_WARMSTART_STAGE1']
    resume_stage2 = os.environ.get('UNIFP_RESUME_STAGE2', '')

    env = None
    runner = None
    done_updates = 0
    started = time.monotonic()
    status = {'plan_id': PLAN_ID, 'passed': False, 'completed_updates': 0, 'target_updates': TOTAL_UPDATES}
    log_path = run / 'training.jsonl'
    stop_flag = {'requested': False, 'signal': None}

    def on_signal(signum, frame):
        stop_flag['requested'] = True
        stop_flag['signal'] = int(signum)

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    def save_cp(path: Path, update: int):
        runner.completed_updates = update
        runner.current_learning_iteration = update
        tmp = path.with_suffix('.tmp')
        runner.save(str(tmp), extra={
            'plan_id': PLAN_ID,
            'update': update,
            'samples': update * NUM_ENVS * STEPS_PER_UPDATE,
            'seed': seed,
            'warmstart_stage1': ws_stage1,
        })
        os.replace(tmp, path)

    try:
        env, train = build_stage2(NUM_ENVS, seed, mode='train')
        runner = Stage2Runner(env, class_to_dict(train), device=env.device)

        if resume_stage2:
            loaded = runner.load(resume_stage2, load_optimizer=True, restore_rng=True)
            start_update = int(runner.completed_updates)
            ws_info = {'resumed_from': resume_stage2, 'start_update': start_update}
        else:
            ws_info = runner.warm_start_from_stage1(ws_stage1)
            start_update = 0
            env.set_force_curriculum_for_update(0)
            save_cp(models / 'model_0.pt', 0)

        done_updates = start_update
        status['start_update'] = start_update
        status['completed_updates'] = done_updates

        urdf_path = Path(env.cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR)).resolve()
        eff = {
            'plan_id': PLAN_ID,
            'seed': seed,
            'num_envs': NUM_ENVS,
            'steps_per_update': STEPS_PER_UPDATE,
            'total_updates': TOTAL_UPDATES,
            'start_update': start_update,
            'warmstart_stage1': ws_stage1,
            'warmstart_stage1_sha256': sha256_file(ws_stage1),
            'warmstart_mapping': ws_info,
            'resume_stage2': resume_stage2 or None,
            'urdf_path': str(urdf_path),
            'urdf_sha256': sha256_file(urdf_path),
            'dof_names_23d': list(env.dof_names),
            'active_policy_joints_22d': list(SOURCE_ACTIVE_JOINTS),
            'all_dofs_contract_23d': list(STAGE2_ALL_DOFS),
            'body_names_32': list(env.body_names),
            'nominal_total_mass_kg': round(float(env.nominal_total_mass_kg), 6),
            'kp': [round(float(x), 4) for x in env.p_gains.cpu().numpy().tolist()],
            'kd': [round(float(x), 4) for x in env.d_gains.cpu().numpy().tolist()],
            'physics_material_audit': env.physics_material_audit,
            'physx_audit': env.physx_audit,
            'actor_freeze_updates': int(train.runner.actor_freeze_updates),
            'unfreeze_min_std': float(train.runner.unfreeze_min_std),
            'force_curriculum': {
                'warmup_zero_updates': [0, int(env.cfg.commands.force_warmup_end_update) - 1],
                'ramp_updates': [int(env.cfg.commands.force_warmup_end_update), int(env.cfg.commands.force_ramp_end_update)],
                'full_updates': [int(env.cfg.commands.force_ramp_end_update), TOTAL_UPDATES],
                'per_axis_max_n': float(env.cfg.commands.force_per_axis_max_n),
                'norm_max_n': float(env.cfg.commands.force_norm_max_n),
                'admittance_kp': float(env.cfg.commands.admittance_kp),
            },
            'reward_scales': {k: v for k, v in class_to_dict(env.cfg.rewards.scales).items() if v != 0},
            'gpu_uuid': os.environ.get('UNIFP_GPU_UUID', ''),
        }
        write_json(run / 'effective-config.json', eff)

        freeze_end = int(train.runner.actor_freeze_updates)
        min_std = float(train.runner.unfreeze_min_std)

        obs = env.reset_all_and_fill_obs()
        for update in range(start_update, TOTAL_UPDATES):
            if stop_flag['requested']:
                yield_cp = models / ('model_yield_u%d.pt' % done_updates)
                save_cp(yield_cp, done_updates)
                status['yield_checkpoint'] = str(yield_cp)
                status['signal'] = stop_flag['signal']
                print('GRACEFUL_SAVE_ON_SIGNAL update=%d path=%s' % (done_updates, yield_cp), flush=True)
                raise InterruptedError('Stopped gracefully on signal %s at update %d' % (stop_flag['signal'], done_updates))

            # 1. Freeze / unfreeze schedule
            if update < freeze_end:
                runner.alg.set_actor_frozen(True)
            else:
                if not runner.unfroze_actor:
                    pre_std_min = float(torch.exp(runner.alg.actor_critic.log_std).min().item())
                    runner.alg.set_actor_frozen(False)
                    runner.alg.apply_unfreeze_std_floor(min_std)
                    # Smooth warm-start unfreeze: drop LR from critic-warmup 1e-3 to lr_min (1e-5) before first unfrozen Actor step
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

            # 2. 3-stage force curriculum
            f_scale = env.set_force_curriculum_for_update(update)

            t_u0 = time.monotonic()
            rew_sum = 0.0
            h_sum = 0.0
            pitch_sum = 0.0
            roll_sum = 0.0
            nw_sum = 0.0
            ee_err_sum = 0.0
            fext_sum = 0.0
            fcmd_sum = 0.0
            adm_sum = 0.0
            g_err_sum = 0.0
            g_closed_sum = 0.0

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
                    nw_sum += float((cap['non_wheel_contact_count'] > 0.5).float().mean().item())
                    ee_err_sum += float(torch.norm(cap['ee_hybrid'] - cap['ee_target_hybrid'], dim=1).mean().item()) * 100.0
                    fext_sum += float(torch.norm(cap['f_ext_world'], dim=1).mean().item())
                    fcmd_sum += float(torch.norm(cap['f_cmd_local'], dim=1).mean().item())
                    adm_sum += float(torch.norm(cap['admittance_delta_hybrid'], dim=1).mean().item()) * 100.0
                    g_err_sum += float((cap['gripper_q'] - cap['gripper_target']).abs().mean().item())
                    g_closed_sum += float((cap['gripper_target'].abs() < 1e-4).float().mean().item())

                runner.alg.compute_returns(obs['critic_obs'])

            stats = runner.alg.update()
            done_updates = update + 1
            runner.current_learning_iteration = done_updates
            runner.completed_updates = done_updates
            runner.tot_timesteps += NUM_ENVS * STEPS_PER_UPDATE
            runner.tot_time += time.monotonic() - t_u0
            status['completed_updates'] = done_updates

            rec = {
                'update': done_updates,
                'force_scale': round(float(f_scale), 5),
                'mean_reward': round(rew_sum / STEPS_PER_UPDATE, 5),
                'mean_height_m': round(h_sum / STEPS_PER_UPDATE, 5),
                'pitch_mean_deg': round(pitch_sum / STEPS_PER_UPDATE, 3),
                'roll_mean_deg': round(roll_sum / STEPS_PER_UPDATE, 3),
                'non_wheel_contact_rate': round(nw_sum / STEPS_PER_UPDATE, 5),
                'ee_err_cm': round(ee_err_sum / STEPS_PER_UPDATE, 3),
                'mean_f_ext_N': round(fext_sum / STEPS_PER_UPDATE, 3),
                'mean_f_cmd_N': round(fcmd_sum / STEPS_PER_UPDATE, 3),
                'mean_admittance_cm': round(adm_sum / STEPS_PER_UPDATE, 3),
                'gripper_err_rad': round(g_err_sum / STEPS_PER_UPDATE, 4),
                'gripper_closed_frac': round(g_closed_sum / STEPS_PER_UPDATE, 4),
                'elapsed_s': round(time.monotonic() - started, 2),
            }
            rec.update({k: (round(v, 6) if isinstance(v, float) else v) for k, v in stats.items()})
            append(log_path, rec)

            if done_updates in KEY_CHECKPOINTS:
                save_cp(models / ('model_%d.pt' % done_updates), done_updates)
            if done_updates % 500 == 0:
                save_cp(models / 'model_latest.pt', done_updates)
            if done_updates % 100 == 0 or done_updates in (1, 500, 501, 1000, 1001, 3000, 10000):
                print(
                    'UPD %5d/%d | frz=%d fs=%.2f | rew=%+6.3f ee=%.2fcm | Fhat=%.2fN Vhat=%.3f | nw=%.3f p=%+.1fd | std=%.2f/%.2f/%.2f | lr=%.1e | %.0fs'
                    % (
                        done_updates, TOTAL_UPDATES, int(stats['actor_frozen']), f_scale,
                        rec['mean_reward'], rec['ee_err_cm'], rec['est_f_ee_rmse_N'], rec['est_v_base_rmse_m_s'],
                        rec['non_wheel_contact_rate'], rec['pitch_mean_deg'],
                        rec['std_leg_mean'], rec['std_arm_mean'], rec['std_wheel_mean'],
                        rec['learning_rate'], rec['elapsed_s'],
                    ),
                    flush=True,
                )

        # Record SHA256s of all milestone checkpoints
        ckpt_hashes = {}
        for k in KEY_CHECKPOINTS:
            p = models / ('model_%d.pt' % k)
            if p.is_file():
                ckpt_hashes['model_%d.pt' % k] = {'bytes': int(p.stat().st_size), 'sha256': sha256_file(p)}
        status['checkpoint_hashes'] = ckpt_hashes
        status['passed'] = (done_updates == TOTAL_UPDATES)
    except BaseException as exc:
        status['error'] = repr(exc)
        status['traceback'] = traceback.format_exc()
        raise
    finally:
        if env is not None:
            env.gym.destroy_sim(env.sim)
        status['wall_seconds'] = round(time.monotonic() - started, 2)
        status['disk_root_free_bytes_after'] = shutil.disk_usage('/').free
        status['disk_data_free_bytes_after'] = shutil.disk_usage('/data').free
        write_json(run / 'result.json', status)


if __name__ == '__main__':
    main()
