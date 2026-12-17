#!/usr/bin/env python3
"""Blackwell sm_120 CUDA + Isaac Sim 5.1.0 + Isaac Lab + training URDF USD bringup verification."""
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from bootstrap.isaaclab_bringup_common import (
    A2W_WBC_EXPECTED_COMMIT,
    ISAACLAB_EXPECTED_COMMIT,
    PLAN_ID,
    kit_args_from_env,
    prepare_training_urdf,
    sha256_file,
    write_json,
)


def _pkg_ver(name: str):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def main():
    run = Path(os.environ['UNIFP_RUN'])
    a2w_root = Path(os.environ['UNIFP_A2W_WBC_ROOT'])
    lab_root = Path(os.environ['UNIFP_ISAACLAB_ROOT'])
    usd_cache = Path(os.environ['UNIFP_ISAACLAB_USD_CACHE'])
    kit_args = kit_args_from_env()

    result = {
        'plan_id': PLAN_ID,
        'stage': 'cuda_and_isaacsim_smoke',
        'python_executable': sys.executable,
        'python_version': sys.version,
        'kit_args': kit_args,
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'phys_gpu_index': os.environ.get('UNIFP_PHYS_GPU_INDEX'),
        'disk_root_free_bytes_before': shutil.disk_usage('/').free,
        'disk_data_free_bytes_before': shutil.disk_usage('/data').free,
        'passed': False,
    }
    write_json(run / 'result.json', result)

    # 1. Verify third_party repo commits
    lab_head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=lab_root, text=True).strip()
    a2w_head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=a2w_root, text=True).strip()
    assert lab_head == ISAACLAB_EXPECTED_COMMIT, f'IsaacLab HEAD mismatch: {lab_head}'
    assert a2w_head == A2W_WBC_EXPECTED_COMMIT, f'a2w_wbc HEAD mismatch: {a2w_head}'
    result['isaaclab_commit'] = lab_head
    result['a2w_wbc_commit'] = a2w_head

    # 2. Verify PyTorch CUDA on Blackwell sm_120 BEFORE starting SimulationApp
    import torch
    result['torch'] = {
        'version': torch.__version__,
        'file': torch.__file__,
        'cuda_version': torch.version.cuda,
        'cuda_available': bool(torch.cuda.is_available()),
        'device_count': int(torch.cuda.device_count()),
        'arch_list': list(torch.cuda.get_arch_list()),
    }
    assert torch.cuda.is_available(), 'CUDA not available'
    assert torch.cuda.device_count() == 1, f'Expected 1 visible GPU, got {torch.cuda.device_count()}'
    prop = torch.cuda.get_device_properties(0)
    result['torch']['device_name'] = prop.name
    result['torch']['capability'] = f'sm_{prop.major}{prop.minor}'
    result['torch']['total_memory_mib'] = round(prop.total_memory / (1024**2), 1)

    # Execute actual CUDA kernel (matmul + backward + sin/cos) to verify sm_120 kernel execution
    t0 = time.monotonic()
    x = torch.randn(512, 512, device='cuda:0', requires_grad=True)
    y = (x @ x.T).sin().sum()
    y.backward()
    torch.cuda.synchronize()
    result['torch']['sm120_kernel_ok'] = bool(torch.isfinite(y).item() and torch.isfinite(x.grad).all().item())
    result['torch']['sm120_kernel_ms'] = round((time.monotonic() - t0) * 1000.0, 2)
    assert result['torch']['sm120_kernel_ok'], 'Blackwell sm_120 CUDA kernel check failed'
    print('TORCH_CUDA_SM120_OK', json.dumps(result['torch']), flush=True)

    # 3. Prepare relocated training URDF in isolated USD cache
    relocated_urdf, usd_dir, usd_file_name, urdf_info = prepare_training_urdf(a2w_root, usd_cache)
    result['training_urdf'] = urdf_info

    # 4. Launch Isaac Sim 5.1.0 via Isaac Lab AppLauncher
    from isaaclab.app import AppLauncher
    import argparse
    ap = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(ap)
    app_args = ap.parse_args(['--headless', '--device', 'cuda:0', '--kit_args', kit_args])
    t_app = time.monotonic()
    app = AppLauncher(app_args).app
    try:
        result['app_launch_s'] = round(time.monotonic() - t_app, 2)
        import gymnasium as gym
        from isaaclab_tasks.utils import parse_env_cfg
        import LeggedManip_Lab.tasks  # noqa: F401

        result['packages'] = {
            pkg: _pkg_ver(pkg) for pkg in (
                'isaacsim', 'isaaclab', 'isaaclab-assets', 'isaaclab-tasks', 'isaaclab-rl',
                'LeggedManip_Lab', 'rsl-rl-lib', 'gymnasium', 'tensordict', 'hydra-core',
                'omegaconf', 'torch', 'torchvision', 'numpy', 'warp-lang', 'imageio',
                'imageio-ffmpeg', 'matplotlib', 'scipy', 'tensorboard', 'wandb',
            )
        }

        # 5. Create 4-env A2W-Z1-WBC-WheelV2-Precision-Play using relocated a2wz1_wbc.training.urdf
        #    and isolated USD cache; step 20 physics frames to confirm PhysX 5 + USD build.
        task = 'A2W-Z1-WBC-WheelV2-Precision-Play'
        cfg = parse_env_cfg(task, device='cuda:0', num_envs=4)
        cfg.seed = 42
        cfg.scene.terrain.visual_material = None
        cfg.scene.sky_light.spawn.texture_file = None
        cfg.commands.ee_pose.debug_vis = False
        cfg.commands.base_velocity.debug_vis = False
        cfg.scene.robot.spawn.asset_path = str(relocated_urdf)
        cfg.scene.robot.spawn.usd_dir = str(usd_dir)
        cfg.scene.robot.spawn.usd_file_name = usd_file_name
        cfg.log_dir = str(run)

        t_env = time.monotonic()
        env = gym.make(task, cfg=cfg)
        u = env.unwrapped
        obs, _ = env.reset(seed=42)
        zero_act = torch.zeros((4, u.action_manager.total_action_dim), device='cuda:0')
        for _ in range(20):
            obs, rew, term, trunc, _ = env.step(zero_act)
        torch.cuda.synchronize()

        robot = u.scene['robot']
        j4_idx = robot.find_joints(['joint4'], preserve_order=True)[0][0]
        j4_lim = robot.data.joint_pos_limits[0, j4_idx].detach().cpu().tolist()
        total_mass = float(robot.data.default_mass[0].sum().item())
        usd_path = Path(usd_dir) / usd_file_name
        assert usd_path.is_file(), f'Expected USD file not generated: {usd_path}'

        result['sim_verify'] = {
            'task': task,
            'env_build_and_20steps_s': round(time.monotonic() - t_env, 2),
            'num_envs': int(u.num_envs),
            'policy_obs_dim': int(obs['policy'].shape[-1]),
            'critic_obs_dim': int(obs['critic'].shape[-1]),
            'action_dim': int(u.action_manager.total_action_dim),
            'step_dt': float(u.step_dt),
            'robot_total_mass_kg': round(total_mass, 5),
            'joint4_limits_rad': [round(x, 5) for x in j4_lim],
            'wheel_damping': float(cfg.scene.robot.actuators['wheels'].damping),
            'wheel_action_scale': float(cfg.actions.wheel_vel.scale),
            'solver_vel_iters': int(cfg.scene.robot.spawn.articulation_props.solver_velocity_iteration_count),
            'usd_path': str(usd_path),
            'usd_bytes': int(usd_path.stat().st_size),
            'usd_sha256': sha256_file(usd_path),
            'finite_obs': bool(torch.isfinite(obs['policy']).all().item()),
            'peak_torch_cuda_mib': round(torch.cuda.max_memory_allocated() / (1024**2), 1),
        }
        assert result['sim_verify']['policy_obs_dim'] == 234
        assert result['sim_verify']['critic_obs_dim'] == 114
        assert result['sim_verify']['action_dim'] == 22
        assert result['sim_verify']['finite_obs']
        env.close()
        result['passed'] = True
    except BaseException as exc:
        result['error'] = repr(exc)
        result['traceback'] = traceback.format_exc()
        raise
    finally:
        result['disk_root_free_bytes_after'] = shutil.disk_usage('/').free
        result['disk_data_free_bytes_after'] = shutil.disk_usage('/data').free
        write_json(run / 'result.json', result)
        app.close()
    print('ISAACLAB_BRINGUP_SMOKE_PASS', json.dumps(result['sim_verify']), flush=True)


if __name__ == '__main__':
    main()
