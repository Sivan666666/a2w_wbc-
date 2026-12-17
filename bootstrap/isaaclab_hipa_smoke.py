#!/usr/bin/env python3
"""Native Isaac Lab Hip-A training smoke (32 envs x 5 updates + reload parity) & 4096 envs x 10 updates benchmark."""
import argparse
import copy
import importlib.metadata
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from bootstrap.isaaclab_bringup_common import (
    PLAN_ID,
    kit_args_from_env,
    prepare_training_urdf,
    sha256_file,
    write_json,
)


def main():
    run = Path(os.environ['UNIFP_RUN'])
    mode = os.environ['UNIFP_MODE']
    seed = int(os.environ['UNIFP_SEED'])
    num_envs_env = int(os.environ.get('UNIFP_NUM_ENVS', '0') or '0')
    iters_env = int(os.environ.get('UNIFP_ITERATIONS', '0') or '0')
    a2w_root = Path(os.environ['UNIFP_A2W_WBC_ROOT'])
    usd_cache = Path(os.environ['UNIFP_ISAACLAB_USD_CACHE'])
    kit_args = kit_args_from_env()

    assert mode in ('hipa_sanity', 'hipa_bench4096'), f'Unsupported mode: {mode}'
    num_envs = num_envs_env if num_envs_env > 0 else (32 if mode == 'hipa_sanity' else 4096)
    iterations = iters_env if iters_env > 0 else (5 if mode == 'hipa_sanity' else 10)
    assert iterations <= 20, f'Smoke/benchmark guard: iterations={iterations} exceeds 20'

    relocated_urdf, usd_dir, usd_file_name, urdf_info = prepare_training_urdf(a2w_root, usd_cache)

    result = {
        'plan_id': PLAN_ID,
        'mode': mode,
        'seed': seed,
        'num_envs': num_envs,
        'iterations': iterations,
        'stage': 'starting',
        'passed': False,
        'disk_root_free_bytes_before': shutil.disk_usage('/').free,
    }
    write_json(run / 'result.json', result)

    from isaaclab.app import AppLauncher
    ap = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(ap)
    app_args = ap.parse_args(['--headless', '--device', 'cuda:0', '--kit_args', kit_args])
    app = AppLauncher(app_args).app

    try:
        import gymnasium as gym
        import numpy as np
        import torch
        from isaaclab.managers import RewardTermCfg, SceneEntityCfg
        from isaaclab.utils.io import dump_yaml
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
        from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg
        from rsl_rl.runners import OnPolicyRunner
        import LeggedManip_Lab.tasks  # noqa: F401

        # Import upstream Hip-A scheme and low-speed mixture command/terms
        sys.path.insert(0, str(a2w_root / 'reproduction/hip_a'))
        from hip_schemes import HIP_NAMES, WHEEL_ACTUAL_WEIGHT, WHEEL_TARGET_WEIGHT, apply_hip_scheme
        from low_speed_math import ramp
        from low_speed_terms import LowSpeedMixtureCommand, low_speed_wheel_actual_l2, low_speed_wheel_target_l2

        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        task = 'A2W-Z1-WBC-WheelV2-Precision'
        cfg = parse_env_cfg(task, device='cuda:0', num_envs=num_envs)
        cfg.seed = seed
        hip_weights = apply_hip_scheme(cfg, 'a')
        actual = -WHEEL_ACTUAL_WEIGHT   # +0.05
        target = -WHEEL_TARGET_WEIGHT   # +0.01

        cfg.commands.base_velocity.class_type = LowSpeedMixtureCommand
        cfg.commands.base_velocity.rel_standing_envs = 0.0
        cfg.commands.base_velocity.heading_command = False
        cfg.commands.base_velocity.ranges = copy.deepcopy(cfg.commands.base_velocity.limit_ranges)
        cfg.commands.ee_pose.ranges = copy.deepcopy(cfg.commands.ee_pose.limit_ranges)
        cfg.commands.base_velocity.curriculum_enabled = False
        cfg.commands.ee_pose.curriculum_enabled = False
        cfg.commands.base_velocity.debug_vis = False
        cfg.commands.ee_pose.debug_vis = False
        cfg.scene.terrain.visual_material = None
        cfg.scene.sky_light.spawn.texture_file = None
        cfg.scene.robot.spawn.asset_path = str(relocated_urdf)
        cfg.scene.robot.spawn.usd_dir = str(usd_dir)
        cfg.scene.robot.spawn.usd_file_name = usd_file_name
        cfg.log_dir = str(run)

        wheels = [f'{leg}_wheel_joint' for leg in ('FR', 'FL', 'RR', 'RL')]
        cfg.rewards.low_speed_wheel_actual = RewardTermCfg(
            func=low_speed_wheel_actual_l2,
            weight=-actual,
            params={'final_actual': actual, 'asset_cfg': SceneEntityCfg('robot', joint_names=wheels, preserve_order=True)},
        )
        cfg.rewards.low_speed_wheel_target = RewardTermCfg(
            func=low_speed_wheel_target_l2,
            weight=-target,
        )

        agent = load_cfg_from_registry(task, 'rsl_rl_cfg_entry_point')
        agent = handle_deprecated_rsl_rl_cfg(agent, importlib.metadata.version('rsl-rl-lib'))
        agent.seed = seed
        agent.device = 'cuda:0'
        agent.max_iterations = iterations
        agent.save_interval = iterations + 100
        agent.logger = 'tensorboard'

        dump_yaml(str(run / 'env.yaml'), cfg)
        dump_yaml(str(run / 'agent.yaml'), agent)

        t_build = time.monotonic()
        env = RslRlVecEnvWrapper(gym.make(task, cfg=cfg), clip_actions=agent.clip_actions)
        u = env.unwrapped
        build_s = round(time.monotonic() - t_build, 2)

        active_rewards = {
            name: float(u.reward_manager.get_term_cfg(name).weight)
            for name in u.reward_manager.active_terms
        }

        runner = OnPolicyRunner(env, agent.to_dict(), log_dir=str(run / 'tensorboard'), device='cuda:0')
        assert runner.current_learning_iteration == 0

        term = u.command_manager.get_term('base_velocity')
        frame_counts = torch.zeros(3, device='cuda:0', dtype=torch.long)
        original_reward_compute = u.reward_manager.compute
        nonfinite_reward_steps = 0

        def count_and_check_rewards(dt):
            nonlocal nonfinite_reward_steps
            cmd = term.command
            frame_counts[0] += ((cmd.abs() < 0.1).all(-1)).sum()
            frame_counts[1] += ((cmd == 0).all(-1)).sum()
            frame_counts[2] += cmd.shape[0]
            rew = original_reward_compute(dt)
            if not torch.isfinite(rew).all():
                nonfinite_reward_steps += 1
            return rew

        u.reward_manager.compute = count_and_check_rewards

        update_records = []
        original_log = runner.logger.log
        last_ts = None

        def log_hook(*args, **kwargs):
            nonlocal last_ts
            now = time.monotonic()
            original_log(*args, **kwargs)
            it = int(kwargs['it'])
            completed = it + 1
            dt_u = (now - last_ts) if last_ts is not None else float(kwargs.get('collection_time', 0.0) + kwargs.get('learn_time', 0.0))
            last_ts = now
            steps_per_update = num_envs * agent.num_steps_per_env
            rec = {
                'completed_updates': completed,
                'wall_dt_s': round(dt_u, 4),
                'collection_time_s': round(float(kwargs.get('collection_time', 0.0)), 4),
                'learn_time_s': round(float(kwargs.get('learn_time', 0.0)), 4),
                'steps_per_sec': round(steps_per_update / max(dt_u, 1e-6), 1),
                'losses': {k: float(v) for k, v in kwargs.get('loss_dict', {}).items()},
                'learning_rate': float(runner.alg.learning_rate),
                'command_sample_counts': term.sample_counts.detach().cpu().tolist(),
            }
            update_records.append(rec)
            with (run / 'progress.jsonl').open('a') as f:
                f.write(json.dumps(rec) + '\n')
            print(f'UPDATE {completed}/{iterations} dt={dt_u:.3f}s fps={rec["steps_per_sec"]:.1f}', flush=True)

        runner.logger.log = log_hook

        torch.cuda.reset_peak_memory_stats()
        last_ts = time.monotonic()
        t_learn = last_ts
        runner.learn(num_learning_iterations=iterations, init_at_random_ep_len=True)
        torch.cuda.synchronize()
        total_learn_s = time.monotonic() - t_learn

        assert nonfinite_reward_steps == 0, f'Detected {nonfinite_reward_steps} non-finite reward steps'

        # Save final checkpoint + JIT actor
        stages_dir = run / 'stages'
        stages_dir.mkdir(exist_ok=True)
        ckpt_path = stages_dir / f'checkpoint_{iterations:07d}.pt'
        runner.current_learning_iteration = iterations
        runner.save(str(ckpt_path), {'completed_updates': iterations, 'mode': mode})
        runner.export_policy_to_jit(str(stages_dir), f'actor_{iterations:07d}.jit')
        jit_path = stages_dir / f'actor_{iterations:07d}.jit'
        assert ckpt_path.is_file() and jit_path.is_file()

        # Verify checkpoint save/reload parity in sanity mode
        reload_verify = None
        if mode == 'hipa_sanity':
            obs_before = env.get_observations()
            policy_before = runner.get_inference_policy(device='cuda:0')
            with torch.inference_mode():
                act_before = policy_before(obs_before).detach().clone()
                jit_actor = torch.jit.load(str(jit_path), map_location='cuda:0').eval()
                act_jit = jit_actor(obs_before['policy']).detach().clone()

            runner2 = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device='cuda:0')
            runner2.load(str(ckpt_path))
            policy_after = runner2.get_inference_policy(device='cuda:0')
            with torch.inference_mode():
                act_after = policy_after(obs_before).detach().clone()

            reload_max_err = float((act_before - act_after).abs().max().item())
            jit_max_err = float((act_before - act_jit).abs().max().item())
            reload_verify = {
                'reloaded_iteration': int(runner2.current_learning_iteration),
                'optimizer_state_entries': int(len(runner2.alg.optimizer.state)),
                'reload_action_max_abs_err': reload_max_err,
                'jit_action_max_abs_err': jit_max_err,
                'passed': bool(
                    runner2.current_learning_iteration == iterations
                    and len(runner2.alg.optimizer.state) > 0
                    and reload_max_err == 0.0
                    and jit_max_err < 1e-5
                ),
            }
            assert reload_verify['passed'], f'Checkpoint reload parity failed: {reload_verify}'
            print('HIPA_RELOAD_PARITY_OK', json.dumps(reload_verify), flush=True)

        # Compute throughput stats
        steps_per_update = num_envs * agent.num_steps_per_env
        all_dts = [r['wall_dt_s'] for r in update_records]
        steady_dts = all_dts[2:] if len(all_dts) >= 5 else all_dts
        mean_all_dt = float(np.mean(all_dts))
        mean_steady_dt = float(np.mean(steady_dts))
        steady_fps = steps_per_update / max(mean_steady_dt, 1e-6)
        all_fps = steps_per_update / max(mean_all_dt, 1e-6)

        sample_counts = term.sample_counts.detach().cpu().tolist()
        total_samples = max(sum(sample_counts), 1)

        summary = {
            'plan_id': PLAN_ID,
            'mode': mode,
            'task': task,
            'seed': seed,
            'num_envs': num_envs,
            'num_steps_per_env': int(agent.num_steps_per_env),
            'iterations': iterations,
            'env_build_s': build_s,
            'total_learn_s': round(total_learn_s, 3),
            'active_reward_count': len(active_rewards),
            'active_rewards': active_rewards,
            'hip_weights': hip_weights,
            'training_urdf': urdf_info,
            'low_speed_mixture': {
                'sample_counts_zero_slow_normal': sample_counts,
                'sample_fractions_zero_slow_normal': [round(c / total_samples, 4) for c in sample_counts],
                'cumulative_low_frame_fraction': round(float(frame_counts[0].item() / max(frame_counts[2].item(), 1)), 4),
                'cumulative_zero_frame_fraction': round(float(frame_counts[1].item() / max(frame_counts[2].item(), 1)), 4),
            },
            'throughput': {
                'steps_per_update': int(steps_per_update),
                'mean_update_s_all': round(mean_all_dt, 4),
                'mean_update_s_steady': round(mean_steady_dt, 4),
                'fps_steps_per_sec_all': round(all_fps, 1),
                'fps_steps_per_sec_steady': round(steady_fps, 1),
                'estimated_10k_wall_hours_steady': round(10000.0 * mean_steady_dt / 3600.0, 2),
                'estimated_10k_wall_hours_all': round(10000.0 * mean_all_dt / 3600.0, 2),
            },
            'peak_torch_allocated_mib': round(torch.cuda.max_memory_allocated() / (1024**2), 1),
            'peak_torch_reserved_mib': round(torch.cuda.max_memory_reserved() / (1024**2), 1),
            'checkpoint_path': str(ckpt_path),
            'checkpoint_bytes': int(ckpt_path.stat().st_size),
            'checkpoint_sha256': sha256_file(ckpt_path),
            'jit_actor_path': str(jit_path),
            'jit_actor_sha256': sha256_file(jit_path),
            'reload_verify': reload_verify,
            'updates': update_records,
        }
        write_json(run / 'summary.json', summary)
        env.close()

        result['stage'] = 'complete'
        result['passed'] = True
        result['summary_sha256'] = sha256_file(run / 'summary.json')
        result['throughput'] = summary['throughput']
        result['active_reward_count'] = summary['active_reward_count']
        result['peak_torch_allocated_mib'] = summary['peak_torch_allocated_mib']
        print('HIPA_SMOKE_PASS', json.dumps(result['throughput']), flush=True)
    except BaseException as exc:
        result['stage'] = 'failed'
        result['error'] = repr(exc)
        result['traceback'] = traceback.format_exc()
        raise
    finally:
        result['disk_root_free_bytes_after'] = shutil.disk_usage('/').free
        result['disk_data_free_bytes_after'] = shutil.disk_usage('/data').free
        write_json(run / 'result.json', result)
        app.close()


if __name__ == '__main__':
    main()
