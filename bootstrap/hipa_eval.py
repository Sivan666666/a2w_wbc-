#!/usr/bin/env python3
"""6-group Stage A evaluation runner: Group A (steady M5000 & M10000), Group B (random 3 seeds), Group C (60s sequence + video)."""
import json
import os
import signal
import sys
import time
import traceback
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from bootstrap.hipa_train import build, sha, write


def main():
    import isaacgym
    import legged_gym.envs  # noqa: F401
    from isaacgym import gymapi
    from isaacgym.torch_utils import quat_from_euler_xyz
    import numpy as np
    import torch
    from legged_gym.b2_gym_learn.ppo_cse_pf.on_policy_runner import OnPolicyRunner
    from legged_gym.utils import class_to_dict
    from bootstrap.full_task_utils import finite_tree, model_hash
    from bootstrap.hipa_contract import PLAN_ID, STEADY_REGIMES, sequence60_targets, steady_targets

    run = Path(os.environ['UNIFP_RUN'])
    mode = os.environ['UNIFP_MODE']  # 'steady' | 'random' | 'sequence'
    seed = int(os.environ['UNIFP_SEED'])

    if mode == 'steady':
        num_envs, steps, warmup = 32, 1500, 1250
    elif mode == 'random':
        num_envs, steps, warmup = 64, 3000, 250
    elif mode == 'sequence':
        num_envs, steps, warmup = 32, 3000, 0
    else:
        raise ValueError(f'Unsupported eval mode: {mode}')

    env = None
    video = None
    video_frames = 0
    buffer = []
    status = {'passed': False, 'steps': 0}
    clock = time.monotonic()

    def interrupted(signum, frame):
        raise InterruptedError(f'Evaluation interrupted by signal {signum}')

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)

    def flush():
        if buffer:
            np.savez_compressed(
                run / f'raw-{status["steps"]:05d}.npz',
                **{k: np.stack([r[k] for r in buffer]) for k in buffer[0]},
            )
            buffer.clear()

    try:
        env, train = build(num_envs, seed, mode=mode)
        env.low_speed_wheel_ramp = 1.0
        runner = OnPolicyRunner(env, class_to_dict(train), log_dir=None, device=env.device)
        checkpoint = os.environ['UNIFP_RESUME_CHECKPOINT']
        cp = torch.load(checkpoint, map_location='cpu')
        runner.load(checkpoint, load_optimizer=False)
        policy = runner.get_inference_policy()
        before = model_hash(runner.alg.actor_critic)

        wheel_body_names = [
            next(name for name, i in env.body_names_to_idx.items() if i == int(idx))
            for idx in env.feet_indices
        ]
        np.savez_compressed(
            run / 'initialization.npz',
            dof_names=np.array(env.dof_names),
            wheel_indices=env.wi.cpu().numpy(),
            leg_indices=env.li.cpu().numpy(),
            arm_indices=env.ari.cpu().numpy(),
            hip_indices=env.hip_indices.cpu().numpy(),
            wheel_body_names=np.array(wheel_body_names),
            default_q=env.default_dof_pos.cpu().numpy(),
            kp=env.p_gains.cpu().numpy(),
            kd=env.d_gains.cpu().numpy(),
            root_state=env.root_states.cpu().numpy(),
            dof_state=env.dof_state.cpu().numpy(),
        )
        eff = {
            'plan_id': PLAN_ID,
            'env': class_to_dict(env.cfg),
            'checkpoint': checkpoint,
            'checkpoint_sha256': sha(checkpoint),
            'model_iteration': cp.get('iter'),
            'mode': mode,
            'seed': seed,
            'num_envs': num_envs,
            'steps': steps,
            'warmup': warmup,
            'dt': env.dt,
        }
        if mode == 'steady':
            eff['steady_regimes'] = STEADY_REGIMES
        write(run / 'effective-config.json', eff)

        if mode == 'sequence':
            import imageio.v2 as imageio
            import matplotlib
            from PIL import Image, ImageDraw, ImageFont

            font = ImageFont.truetype(str(Path(matplotlib.get_data_path()) / 'fonts/ttf/DejaVuSans.ttf'), 19)
            cam_props = gymapi.CameraProperties()
            cam_props.width = 1280
            cam_props.height = 720
            cam = env.gym.create_camera_sensor(env.envs[0], cam_props)
            assert cam >= 0
            video = imageio.get_writer(str(run / 'sequence60s.mp4'), fps=25, codec='libx264', quality=7)
            write(run / 'sequence.json', {
                'duration_s': 60.0,
                'episode_length_s': 65.0,
                'stages': [
                    '0-15s: S1_park_multi_ee',
                    '15-30s: S2_fwd_rev_roll_arm',
                    '30-45s: S3_turn_and_arc',
                    '45-60s: S4_lateral_to_park',
                ],
                'gripper_rad': 0.0,
            })

        obs = env.get_observations()
        last_reset_t = -100.0
        reset_reason = ''
        regime_ids = [i // 4 for i in range(num_envs)] if mode == 'steady' else None

        for step in range(steps):
            t = step / 50.0 if mode in ('steady', 'sequence') else step * env.dt
            stage_label = ''

            if mode == 'steady':
                cmds_l, ee_l, eu_l = [], [], []
                for ei in range(num_envs):
                    c_i, ee_i, eu_i = steady_targets(t, regime_ids[ei])
                    cmds_l.append(c_i)
                    ee_l.append(ee_i)
                    eu_l.append(eu_i)
                env.commands[:, :3] = torch.tensor(cmds_l, dtype=torch.float32, device=env.device)
                env.ee_goal_hybrid[:] = torch.tensor(ee_l, dtype=torch.float32, device=env.device)
                eu_t = torch.tensor(eu_l, dtype=torch.float32, device=env.device)
                env.ee_goal_orn_local_quat[:] = quat_from_euler_xyz(eu_t[:, 0], eu_t[:, 1], eu_t[:, 2])
                env.update_curr_ee_goal()
                env.obs_history.pop()
                env.critic_history.pop()
                env.compute_observations()
                obs = env.get_observations()
            elif mode == 'sequence':
                stage_label, c_v, ee_v, eu_v = sequence60_targets(t)
                env.commands[:, :3] = torch.tensor(c_v, dtype=torch.float32, device=env.device)
                env.ee_goal_hybrid[:] = torch.tensor(ee_v, dtype=torch.float32, device=env.device)
                eu_t = torch.tensor([eu_v], dtype=torch.float32, device=env.device).expand(num_envs, 3)
                env.ee_goal_orn_local_quat[:] = quat_from_euler_xyz(eu_t[:, 0], eu_t[:, 1], eu_t[:, 2])
                env.update_curr_ee_goal()
                env.obs_history.pop()
                env.critic_history.pop()
                env.compute_observations()
                obs = env.get_observations()

            with torch.no_grad():
                command = env.commands[:, :3].clone()
                truth = obs['obs_pred'].clone()
                estimate = runner.alg.actor_critic.get_student_latent(obs['obs'])
                action = policy(obs)
                obs, reward, done, info = env.step(action)
                assert finite_tree((obs, reward, action, estimate, truth, env.capture, env.root_states, env.dof_state))

            row = {k: v.cpu().numpy().copy() for k, v in env.capture.items()}
            row.update(
                actual_reset=done.cpu().numpy().astype(bool),
                wheel_target_rad_s=env.wheel_targets.cpu().numpy().copy(),
                gripper_target_rad=env.gripper_target.cpu().numpy().copy(),
                input_command=command.cpu().numpy(),
                input_prediction_truth=truth.cpu().numpy(),
                input_prediction=estimate.cpu().numpy(),
                reward=reward.cpu().numpy(),
                step=np.array(step),
                time=np.array(t),
            )
            if bool(row['done'][0]):
                last_reset_t = t
                reasons = []
                if bool(row['base_contact'][0]):
                    reasons.append('base_contact')
                if bool(row['bad_orientation'][0]):
                    reasons.append('bad_ori')
                if bool(row['timeout'][0]):
                    reasons.append('timeout')
                reset_reason = '+'.join(reasons) if reasons else 'other'

            buffer.append(row)
            status['steps'] = step + 1

            if mode == 'sequence' and step % 2 == 0:
                root_p = env.root_states[0, :3].cpu().numpy()
                env.gym.set_camera_location(
                    cam, env.envs[0],
                    gymapi.Vec3(float(root_p[0] + 2.4), float(root_p[1] - 2.4), float(root_p[2] + 1.45)),
                    gymapi.Vec3(float(root_p[0]), float(root_p[1]), float(root_p[2] + 0.15)),
                )
                env.gym.fetch_results(env.sim, True)
                env.gym.step_graphics(env.sim)
                env.gym.render_all_camera_sensors(env.sim)
                frame = env.gym.get_camera_image(env.sim, env.envs[0], cam, gymapi.IMAGE_COLOR).reshape(720, 1280, 4)
                picture = Image.fromarray(frame[:, :, :3])
                draw = ImageDraw.Draw(picture)
                ee_h_err = float(np.linalg.norm(row['ee_hybrid'][0] - row['target_hybrid'][0])) * 100.0
                dot_q = float(np.clip(abs(np.dot(row['ee_quat'][0], row['target_quat'][0])), 0.0, 1.0))
                orn_deg = float(np.degrees(2.0 * np.arccos(dot_q)))
                fz = row['wheel_contact'][0, :, 2]
                contact_cnt = int((fz > 5.0).sum())
                dq_w = row['dq'][0, env.wi.cpu().numpy()]
                reset_str = f' | RESET: {reset_reason}' if (t - last_reset_t < 0.8) else ''
                text = (
                    f't={t:5.2f}s | Hip-A Stage A | {stage_label} | env0{reset_str}\n'
                    f'cmd vx/vy/yaw: {row["input_command"][0,0]:+.2f}, {row["input_command"][0,1]:+.2f}, {row["input_command"][0,2]:+.2f} | '
                    f'act: {row["base_lin_vel"][0,0]:+.2f}, {row["base_lin_vel"][0,1]:+.2f}, {row["base_ang_vel"][0,2]:+.2f}\n'
                    f'EE hybrid err: {ee_h_err:.2f} cm | orn err: {orn_deg:.1f} deg | height: {row["base_relative_height"][0]:.3f} m\n'
                    f'Fz>5N: {contact_cnt}/4 ({fz[0]:.0f},{fz[1]:.0f},{fz[2]:.0f},{fz[3]:.0f} N) | '
                    f'wheel dq: ({dq_w[0]:+.1f},{dq_w[1]:+.1f},{dq_w[2]:+.1f},{dq_w[3]:+.1f}) rad/s'
                )
                draw.rectangle((8, 8, 1230, 130), fill=(12, 16, 22))
                draw.multiline_text((18, 14), text, font=font, fill=(240, 240, 240), spacing=5)
                video.append_data(np.asarray(picture))
                video_frames += 1

            if (step + 1) % 100 == 0:
                flush()
                write(run / 'progress.json', {'steps': step + 1, 'target_steps': steps})

        assert model_hash(runner.alg.actor_critic) == before
        if mode == 'sequence':
            assert video_frames == 1500
        write(run / 'summary.json', {
            'mode': mode, 'seed': seed, 'steps': steps, 'warmup': warmup,
            'video_frames': video_frames if mode == 'sequence' else None,
            'video_duration_seconds': video_frames / 25.0 if mode == 'sequence' else None,
            'model_unchanged': True,
        })
        status['passed'] = True
    except BaseException:
        status['error'] = traceback.format_exc()
        raise
    finally:
        flush()
        if video:
            video.close()
        if env is not None:
            env.gym.destroy_sim(env.sim)
        status['wall_seconds'] = time.monotonic() - clock
        write(run / 'result.json', status)


if __name__ == '__main__':
    main()
