#!/usr/bin/env python3
"""Headless closed-loop camera recording with original B2+Z1 control logic."""
import hashlib
import json
import os
from pathlib import Path
import sys

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))


def main():
    import isaacgym
    from isaacgym import gymapi
    import imageio.v2 as imageio
    import imageio_ffmpeg
    import numpy as np
    import torch
    from legged_gym.envs import task_registry
    from legged_gym.envs.b2.legged_robot_b2z1_pos_force import LeggedRobot_b2z1_pos_force
    from legged_gym.utils import class_to_dict, get_args

    run = Path(os.environ['UNIFP_RUN'])
    checkpoint = Path(os.environ['UNIFP_RESUME_CHECKPOINT'])
    seconds = int(os.environ['UNIFP_RECORD_SECONDS'])
    args = get_args()
    assert args.task == 'b2z1_pos_force' and args.num_envs == 1 and args.headless
    cfg, train_cfg = task_registry.get_cfgs(args.task)
    cfg.seed = train_cfg.seed = args.seed
    cfg.env.num_envs = 1
    train_cfg.runner.resume = False

    class CameraEnvironment(LeggedRobot_b2z1_pos_force):
        def create_sim(self):
            # BaseTask disables graphics in headless mode. Enable the matched
            # graphics device just for camera rendering, while keeping no viewer.
            self.graphics_device_id = int(os.environ['UNIFP_GRAPHICS_DEVICE_ID'])
            super().create_sim()

    task_registry.task_classes[args.task] = CameraEnvironment
    (run / 'effective-config.json').write_text(json.dumps(
        {'env': class_to_dict(cfg), 'train': class_to_dict(train_cfg),
         'headless_camera_graphics_device': 0, 'policy_uses_original_control_logic': True,
         'evaluation_randomization': 'original training defaults; only num_envs and seed set'}, indent=2) + '\n')
    env = None
    camera = None
    writer = None
    try:
        env, _ = task_registry.make_env(args.task, args=args, env_cfg=cfg)
        runner, _ = task_registry.make_alg_runner(env=env, name=args.task, args=args,
                                                 train_cfg=train_cfg, log_root=None)
        runner.load(str(checkpoint), load_optimizer=False)
        policy = runner.get_inference_policy(device=env.device)
        camera_cfg = gymapi.CameraProperties()
        camera_cfg.width, camera_cfg.height = 1280, 720
        camera_cfg.horizontal_fov = 60.0
        camera = env.gym.create_camera_sensor(env.envs[0], camera_cfg)
        if camera < 0:
            raise RuntimeError('Headless camera creation failed')
        capture_every = round(1.0 / (25.0 * env.dt))
        if capture_every < 1 or not np.isclose(capture_every * env.dt, 1 / 25.0):
            raise RuntimeError('Camera clock cannot provide exactly 25 fps at current control dt')
        steps = round(seconds / env.dt)
        video = run / 'rollout.mp4'
        writer = imageio.get_writer(str(video), fps=25, codec='libx264',
                                    pixelformat='yuv420p', quality=8, macro_block_size=16)
        obs = env.get_observations()
        rows = []
        frames = 0
        resets = 0
        for step in range(steps):
            with torch.inference_mode():
                actions = policy(obs, {})
            if not torch.isfinite(actions).all().item():
                raise RuntimeError('Policy produced nonfinite actions')
            obs, reward, done, info = env.step(actions)
            resets += int(done[0].item())
            if not torch.isfinite(env.root_states).all().item():
                raise RuntimeError('Simulator produced nonfinite state')
            if (step + 1) % capture_every == 0:
                env.gym.fetch_results(env.sim, True)
                base = env.root_states[0, :3].detach().cpu().numpy()
                eye = base + np.array([3.0, -3.0, 1.8])
                target = base + np.array([0.3, 0.0, -0.1])
                env.gym.set_camera_location(camera, env.envs[0], gymapi.Vec3(*eye), gymapi.Vec3(*target))
                env.gym.step_graphics(env.sim)
                env.gym.render_all_camera_sensors(env.sim)
                rgba = env.gym.get_camera_image(env.sim, env.envs[0], camera, gymapi.IMAGE_COLOR)
                rgb = np.asarray(rgba).reshape(camera_cfg.height, camera_cfg.width, 4)[:, :, :3].copy()
                writer.append_data(rgb)
                frames += 1
                rows.append({'frame': frames - 1, 'control_step': step + 1,
                             'simulation_seconds': (step + 1) * env.dt,
                             'global_steps': env.global_steps, 'resets_so_far': resets})
        writer.close()
        writer = None
        decoded_frames, decoded_seconds = imageio_ffmpeg.count_frames_and_secs(str(video))
        assert decoded_frames == frames == seconds * 25, (decoded_frames, frames)
        assert abs(decoded_seconds - seconds) <= 1 / 25.0
        metadata = {'checkpoint': str(checkpoint),
                    'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                    'seed': args.seed, 'video': str(video), 'frames': frames,
                    'fps': 25, 'decoded_seconds': decoded_seconds, 'closed_loop_steps': steps,
                    'resets': resets, 'dof_names': env.dof_names,
                    'policy_dof_names': env.dof_wo_gripper_names,
                    'action_dimensions': env.num_actions, 'force_curriculum_steps': env.global_steps,
                    'limitations': 'Short-trained baseline, not force-control performance validation; no human visual review yet.'}
        (run / 'recording.json').write_text(json.dumps(metadata, indent=2) + '\n')
        (run / 'frame-index.json').write_text(json.dumps(rows, indent=2) + '\n')
        print(json.dumps(metadata, indent=2))
    finally:
        if writer is not None:
            writer.close()
        if env is not None:
            if camera is not None and camera >= 0:
                env.gym.destroy_camera_sensor(env.sim, env.envs[0], camera)
            env.gym.destroy_sim(env.sim)


if __name__ == '__main__':
    main()
