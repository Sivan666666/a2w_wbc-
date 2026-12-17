#!/usr/bin/env python3
"""9-group evaluation runner: Group A (6 original random), Group B (2 steady-state), Group C (90s sequence + video)."""
import json
import os
import signal
import sys
import time
import traceback
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from bootstrap.flat_i_train import build, sha, write


def main():
    import isaacgym
    import legged_gym.envs  # noqa: F401
    from isaacgym import gymapi
    import numpy as np
    import torch
    from legged_gym.b2_gym_learn.ppo_cse_pf.on_policy_runner import OnPolicyRunner
    from legged_gym.utils import class_to_dict
    from bootstrap.flat_i_contract import (
        PLAN_ID,
        STEADY_FORCE_RAMP_END_S,
        STEADY_FORCE_RAMP_START_S,
        STEADY_FORCE_WORLD_N,
        STEADY_REGIMES,
        sequence90_targets,
        steady_targets,
    )
    from bootstrap.full_task_utils import finite_tree, model_hash

    run = Path(os.environ['UNIFP_RUN'])
    mode = os.environ['UNIFP_MODE']  # 'eval' | 'steady' | 'sequence'
    seed = int(os.environ['UNIFP_SEED'])
    condition = os.environ.get('UNIFP_EVAL_CONDITION', 'noforce')  # 'noforce' | 'force'

    if mode == 'eval':
        num_envs, steps, warmup = 64, 3000, 250
    elif mode == 'steady':
        num_envs, steps, warmup = 32, 1500, 1250  # last 5s = steps 1250..1499
    elif mode == 'sequence':
        num_envs, steps, warmup = 32, 4500, 0
    else:
        raise ValueError(f'Unsupported mode: {mode}')

    env = None
    video = None
    video_frames = 0
    video_force_frames = 0
    buffer = []
    metrics = []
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
        runner = OnPolicyRunner(env, class_to_dict(train), log_dir=None, device=env.device)
        checkpoint = os.environ['UNIFP_RESUME_CHECKPOINT']
        cp = torch.load(checkpoint, map_location='cpu')
        runner.load(checkpoint, load_optimizer=False)
        policy = runner.get_inference_policy()
        before = model_hash(runner.alg.actor_critic)

        if mode == 'eval':
            env.global_steps = 192001 if condition == 'force' else 0
        else:
            env.global_steps = 0

        wheel_body_names = [
            next(name for name, i in env.body_names_to_idx.items() if i == int(idx))
            for idx in env.feet_indices
        ]
        write(run / 'randomization-samples.json', {'samples': env.randomization_samples})
        np.savez_compressed(
            run / 'initialization.npz',
            dof_names=np.array(env.dof_names),
            wheel_indices=env.wi.cpu().numpy(),
            wheel_body_names=np.array(wheel_body_names),
            motor_strength=env.motor_strength.cpu().numpy(),
            mass_parameters=env.mass_params_tensor.cpu().numpy(),
            friction=env.friction_coeffs_tensor.cpu().numpy(),
            root_state=env.root_states.cpu().numpy(),
            dof_state=env.dof_state.cpu().numpy(),
            commands=env.commands.cpu().numpy(),
            default_q=env.default_dof_pos.cpu().numpy(),
            kp=env.p_gains.cpu().numpy(),
            kd=env.d_gains.cpu().numpy(),
            initial_obs=env.get_observations()['obs'].cpu().numpy(),
            initial_privileged=env.get_observations()['privileged_obs'].cpu().numpy(),
        )
        eff = {
            'plan_id': PLAN_ID,
            'env': class_to_dict(env.cfg),
            'checkpoint': checkpoint,
            'checkpoint_sha256': sha(checkpoint),
            'seed': seed,
            'model_iteration': cp.get('iter'),
            'mode': mode,
            'condition': condition,
            'num_envs': num_envs,
            'steps': steps,
            'warmup': warmup,
            'dt': env.dt,
            'estimation_alignment': 'input obs_pred, same time as input obs',
            'force_truth': 'injected external force in yaw frame; not contact or commanded force',
            'position': 'pre-reset world raw and compliance targets',
            'loaded_properties': env.actor_properties,
        }
        if mode == 'steady':
            eff['steady_regimes'] = STEADY_REGIMES
            eff['steady_force_world_N'] = STEADY_FORCE_WORLD_N if condition == 'force' else [0.0, 0.0, 0.0]
            eff['steady_force_ramp_s'] = [STEADY_FORCE_RAMP_START_S, STEADY_FORCE_RAMP_END_S]
        write(run / 'effective-config.json', eff)

        if mode == 'sequence':
            import imageio.v2 as imageio
            import matplotlib
            from PIL import Image, ImageDraw, ImageFont

            font = ImageFont.truetype(str(Path(matplotlib.get_data_path()) / 'fonts/ttf/DejaVuSans.ttf'), 19)
            camera_props = gymapi.CameraProperties()
            camera_props.width = 1280
            camera_props.height = 720
            camera = env.gym.create_camera_sensor(env.envs[0], camera_props)
            assert camera >= 0
            video = imageio.get_writer(str(run / 'sequence90s.mp4'), fps=25, codec='libx264', quality=7)
            write(run / 'sequence.json', {
                'duration_s': 90.0,
                'episode_length_s': 95.0,
                'force': 'off 0-45s, original _push_gripper sampler on 45-90s (step>=2250 -> global_steps=192001)',
                'stages': [
                    '0-12s: S1_park_ee_reach',
                    '12-24s: S2_fwd_roll_smooth',
                    '24-35s: S3_arc_turn_roll',
                    '35-45s: S4_lateral_to_park',
                    '45-60s: S5_force_park_comply',
                    '60-75s: S6_force_rev_arc',
                    '75-90s: S7_force_crawl_park',
                ],
                'gripper_rad': -0.785,
            })

        obs = env.get_observations()
        last_reset_t = -100.0
        reset_reason = ''
        regime_ids = [i // 4 for i in range(num_envs)] if mode == 'steady' else None

        for step in range(steps):
            t = step / 50.0 if mode in ('steady', 'sequence') else step * env.dt
            stage_label = ''

            if mode == 'steady':
                with_force = (condition == 'force')
                cmds_list, ee_list, orn_list, f_list = [], [], [], []
                for env_i in range(num_envs):
                    c_i, ee_i, orn_i, f_i = steady_targets(t, regime_ids[env_i], with_force=with_force)
                    cmds_list.append(c_i)
                    ee_list.append(ee_i)
                    orn_list.append(orn_i)
                    f_list.append(f_i)
                env.commands[:, :3] = torch.tensor(cmds_list, dtype=torch.float32, device=env.device)
                env.curr_ee_goal_sphere[:] = torch.tensor(ee_list, dtype=torch.float32, device=env.device)
                env.commands[:, 3:6] = env.curr_ee_goal_sphere
                env.ee_goal_orn_delta_rpy[:] = torch.tensor(orn_list, dtype=torch.float32, device=env.device)
                env.forces[:, env.gripper_idx, :3] = torch.tensor(f_list, dtype=torch.float32, device=env.device)
                env.current_Fxyz_gripper_cmd[:, :3] = 0.0
                env.commands[:, 6:9] = 0.0
                env.update_curr_ee_goal()
                env.obs_history.pop()
                env.critic_history.pop()
                env.compute_observations()
                obs = env.get_observations()
            elif mode == 'sequence':
                stage_label, c_v, ee_v, orn_v = sequence90_targets(t)
                env.commands[:, :3] = torch.tensor(c_v, dtype=torch.float32, device=env.device)
                env.curr_ee_goal_sphere[:] = torch.tensor(ee_v, dtype=torch.float32, device=env.device)
                env.commands[:, 3:6] = env.curr_ee_goal_sphere
                env.ee_goal_orn_delta_rpy[:] = torch.tensor(orn_v, dtype=torch.float32, device=env.device)
                env.update_curr_ee_goal()
                env.obs_history.pop()
                env.critic_history.pop()
                env.compute_observations()
                obs = env.get_observations()
                if step == 2250:
                    env.global_steps = 192001

            with torch.no_grad():
                command = env.commands[:, :3].clone()
                truth = obs['obs_pred'].clone()
                input_quat = env.base_quat.clone()
                input_force = env.forces[:, env.gripper_idx].clone()
                input_base_force = env.forces[:, env.robot_base_idx].clone()
                estimate = runner.alg.actor_critic.get_student_latent(obs['obs'])
                action = policy(obs)
                obs, reward, done, info = env.step(action)
                assert finite_tree((obs, reward, action, estimate, truth, env.capture, env.root_states, env.dof_state))

            row = {k: v.cpu().numpy().copy() for k, v in env.capture.items()}
            row.update(
                input_base_quat=input_quat.cpu().numpy(),
                input_force_world=input_force.cpu().numpy(),
                input_base_force_world=input_base_force.cpu().numpy(),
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
                if abs(row['roll_pitch'][0, 0]) > 0.8 or abs(row['roll_pitch'][0, 1]) > 1.0:
                    reasons.append('tilt')
                if bool(row['timeout'][0]):
                    reasons.append('timeout')
                reset_reason = '+'.join(reasons) if reasons else 'contact_or_other'

            buffer.append(row)
            metrics.append({k: row[k] for k in (
                'base_lin_vel', 'base_ang_vel', 'input_command', 'ee', 'target', 'offset_target',
                'ee_quat', 'target_quat', 'input_prediction', 'input_prediction_truth',
                'done', 'timeout', 'roll_pitch', 'wheel_contact', 'wheel_gap_lower',
                'base_relative_height', 'episode_steps',
            )})
            status['steps'] = step + 1

            if mode == 'sequence' and step % 2 == 0:
                root = env.root_states[0, :3].cpu().numpy()
                env.gym.set_camera_location(
                    camera, env.envs[0],
                    gymapi.Vec3(float(root[0] + 2.8), float(root[1] - 2.8), float(root[2] + 1.65)),
                    gymapi.Vec3(float(root[0]), float(root[1]), float(root[2] + 0.15)),
                )
                env.gym.fetch_results(env.sim, True)
                env.gym.step_graphics(env.sim)
                env.gym.render_all_camera_sensors(env.sim)
                frame = env.gym.get_camera_image(env.sim, env.envs[0], camera, gymapi.IMAGE_COLOR).reshape(720, 1280, 4)
                picture = Image.fromarray(frame[:, :, :3])
                draw = ImageDraw.Draw(picture)
                force = row['force'][0]
                fcmd = row['force_cmd'][0]
                raw_error = float(np.linalg.norm(row['ee'][0] - row['target'][0]))
                offset_error = float(np.linalg.norm(row['ee'][0] - row['offset_target'][0]))
                fz = row['wheel_contact'][0, :, 2]
                contact_cnt = int((fz > 5.0).sum())
                air_cnt = int((row['wheel_gap_lower'][0] > env.cfg.rewards.wheel_air_gap_m).sum())
                phase = 'NO FORCE' if t < 45.0 else 'FORCE ON'
                reset_str = f' | RESET: {reset_reason}' if (t - last_reset_t < 0.8) else ''
                text = (
                    f't={t:5.2f}s | {phase} | {stage_label} | env0{reset_str}\n'
                    f'cmd vx/vy/yaw: {row["input_command"][0,0]:+.2f}, {row["input_command"][0,1]:+.2f}, {row["input_command"][0,2]:+.2f}\n'
                    f'ext world N: {force[0]:+.1f}, {force[1]:+.1f}, {force[2]:+.1f} | cmd yaw N: {fcmd[0]:+.1f}, {fcmd[1]:+.1f}, {fcmd[2]:+.1f}\n'
                    f'EE raw / offset err: {raw_error:.3f} / {offset_error:.3f} m\n'
                    f'height: {row["base_relative_height"][0]:.3f} m | air(>25mm): {air_cnt}/4 | Fz>5N: {contact_cnt}/4 ({fz[0]:.0f},{fz[1]:.0f},{fz[2]:.0f},{fz[3]:.0f} N)'
                )
                draw.rectangle((8, 8, 1230, 154), fill=(12, 16, 22))
                draw.multiline_text((18, 14), text, font=font, fill=(240, 240, 240), spacing=5)
                video.append_data(np.asarray(picture))
                video_frames += 1
                video_force_frames += int(np.linalg.norm(force) > 1e-6)

            if (step + 1) % 100 == 0:
                flush()
                write(run / 'progress.json', {'steps': step + 1, 'target_steps': steps})

        assert model_hash(runner.alg.actor_critic) == before

        full = {k: np.stack([r[k] for r in metrics]) for k in metrics[0]}
        raw = {k: v[warmup:] for k, v in full.items()}

        def rmse(x):
            return float(np.sqrt(np.mean(np.sum(x * x, axis=-1))))

        angle = 2 * np.arccos(np.clip(np.abs((raw['ee_quat'] * raw['target_quat']).sum(-1)), 0, 1))
        full_end = full['done'].astype(bool)
        full_timeout = full['timeout'].astype(bool)
        full_non_timeout = full_end & (~full_timeout)

        summary = {
            'mode': mode,
            'condition': condition,
            'seed': seed,
            'xy_vector_RMSE': rmse(raw['base_lin_vel'][..., :2] - raw['input_command'][..., :2]),
            'yaw_RMSE': float(np.sqrt(np.mean((raw['base_ang_vel'][..., 2] - raw['input_command'][..., 2]) ** 2))),
            'raw_position_vector_RMSE': rmse(raw['ee'] - raw['target']),
            'offset_position_vector_RMSE': rmse(raw['ee'] - raw['offset_target']),
            'orientation_angle_RMSE': float(np.sqrt(np.mean(angle ** 2))),
            'force_vector_RMSE_N': rmse((raw['input_prediction'][..., 6:9] - raw['input_prediction_truth'][..., 6:9]) / 0.01),
            'full_window_ended': int(full_end.sum()),
            'full_window_non_timeout_failures': int(full_non_timeout.sum()),
            'four_wheel_contact_fraction': float(np.mean((raw['wheel_contact'][..., 2] > 5.0).all(-1))),
            'four_wheel_low_gap_fraction': float(np.mean((raw['wheel_gap_lower'] <= 0.025).all(-1))),
            'base_height_mean_m': float(np.mean(raw['base_relative_height'])),
            'scored_rows': int((steps - warmup) * num_envs),
            'model_unchanged': True,
        }
        for name, mask in [
            ('zero', np.linalg.norm(raw['input_prediction_truth'][..., 6:9], axis=-1) <= 1e-8),
            ('nonzero', np.linalg.norm(raw['input_prediction_truth'][..., 6:9], axis=-1) > 1e-8),
        ]:
            err = (raw['input_prediction'][..., 6:9] - raw['input_prediction_truth'][..., 6:9]) / 0.01
            summary[name + '_force_rows'] = int(mask.sum())
            summary[name + '_force_RMSE_N'] = rmse(err[mask]) if mask.any() else None
        if mode == 'sequence':
            assert video_frames == 2250
            summary.update(
                video_frames=video_frames,
                video_nonzero_external_force_frames=video_force_frames,
                video_duration_seconds=video_frames / 25.0,
            )
        write(run / 'summary.json', summary)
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
