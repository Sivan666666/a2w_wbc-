#!/usr/bin/env python3
"""Dual-baseline steady (U0..U6 + L0/L2) + PLAY DR + 3-seed random + 60s video + 4-stage collage runner."""
import json
import math
import os
import signal
import sys
import time
import traceback
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from bootstrap.hipa_sym_train import build, sha, write


def _apply_u0_park(env, step_idx):
    import torch
    from isaacgym.torch_utils import quat_from_euler_xyz
    from bootstrap.hipa_sym_contract import NEUTRAL_EULER, UPSTREAM_NEUTRAL_EE

    env.commands[:, :3] = 0.0
    env.ee_goal_hybrid[:] = torch.tensor(UPSTREAM_NEUTRAL_EE, dtype=torch.float32, device=env.device)
    eu = torch.tensor(NEUTRAL_EULER, dtype=torch.float32, device=env.device).unsqueeze(0).expand(env.num_envs, 3)
    env.ee_goal_orn_local_quat[:] = quat_from_euler_xyz(eu[:, 0], eu[:, 1], eu[:, 2])


def render_collage(run: Path, checkpoints_json: str):
    import isaacgym
    import legged_gym.envs  # noqa: F401
    from isaacgym import gymapi
    import matplotlib
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    import torch
    from legged_gym.b2_gym_learn.rsl_rl_source import SourceRunner
    from legged_gym.utils import class_to_dict
    from bootstrap.hipa_sym_contract import COLLAGE_STAGES

    cp_map = json.loads(checkpoints_json)
    font = ImageFont.truetype(str(Path(matplotlib.get_data_path()) / 'fonts/ttf/DejaVuSans.ttf'), 17)
    panels = []
    panel_metrics = {}
    env, train = build(1, 1, mode='collage')
    try:
        env.low_speed_wheel_ramp = 1.0
        env.set_command_override_fn(_apply_u0_park)
        cam_props = gymapi.CameraProperties()
        cam_props.width = 640
        cam_props.height = 360
        cam = env.gym.create_camera_sensor(env.envs[0], cam_props)
        assert cam >= 0
        runner = SourceRunner(env, class_to_dict(train), device=env.device)

        for stage in COLLAGE_STAGES:
            label = f'M{stage}'
            cp = cp_map[label]
            runner.load(cp, load_optimizer=False)
            policy = runner.get_inference_policy()
            torch.manual_seed(1)
            obs = env.reset_all_and_fill_obs()
            for _ in range(150):
                with torch.no_grad():
                    obs, _, _, _ = env.step(policy(obs))
            root_p = env.root_states[0, :3].cpu().numpy()
            env.gym.set_camera_location(
                cam, env.envs[0],
                gymapi.Vec3(float(root_p[0] + 1.85), float(root_p[1] - 1.85), float(root_p[2] + 0.95)),
                gymapi.Vec3(float(root_p[0]), float(root_p[1]), float(root_p[2] + 0.08)),
            )
            env.gym.fetch_results(env.sim, True)
            env.gym.step_graphics(env.sim)
            env.gym.render_all_camera_sensors(env.sim)
            frame = env.gym.get_camera_image(env.sim, env.envs[0], cam, gymapi.IMAGE_COLOR).reshape(360, 640, 4)
            img = Image.fromarray(frame[:, :, :3])
            draw = ImageDraw.Draw(img)
            h = float(env.capture['base_relative_height'][0])
            roll_deg = math.degrees(float(env.capture['roll_pitch'][0, 0]))
            pitch_deg = math.degrees(float(env.capture['roll_pitch'][0, 1]))
            fz = env.capture['wheel_contact'][0, :, 2].cpu().numpy()
            cnt = int((fz > 5.0).sum())
            nw = int(env.capture['non_wheel_contact_count'][0].item())
            ee_err = float(torch.norm(env.capture['ee_hybrid'][0] - env.capture['target_hybrid'][0]).item()) * 100.0
            draw.rectangle((6, 6, 634, 42), fill=(12, 16, 22))
            draw.text(
                (10, 13),
                f'{label}(U0) | h={h:.3f}m | p={pitch_deg:+.1f} r={roll_deg:+.1f} | Fz>5:{cnt}/4 | nw:{nw} | ee:{ee_err:.1f}cm',
                font=font,
                fill=(240, 240, 240),
            )
            panels.append(img)
            panel_metrics[label] = {
                'height_m': h,
                'roll_deg': roll_deg,
                'pitch_deg': pitch_deg,
                'fz_gt_5N_count': cnt,
                'non_wheel_contacts': nw,
                'ee_err_cm': ee_err,
            }

        grid = Image.new('RGB', (1280, 720))
        grid.paste(panels[0], (0, 0))
        grid.paste(panels[1], (640, 0))
        grid.paste(panels[2], (0, 360))
        grid.paste(panels[3], (640, 360))
        out_png = run / 'stage_posture_collage.png'
        grid.save(out_png)
        write(run / 'result.json', {
            'passed': True,
            'collage': str(out_png),
            'sha256': sha(out_png),
            'panel_metrics': panel_metrics,
        })
    finally:
        env.gym.destroy_sim(env.sim)


def main():
    mode = os.environ['UNIFP_MODE']  # 'steady' | 'steady_play_dr' | 'random' | 'sequence' | 'collage'
    run = Path(os.environ['UNIFP_RUN'])
    if mode == 'collage':
        render_collage(run, os.environ['UNIFP_COLLAGE_CHECKPOINTS'])
        return

    import isaacgym
    import legged_gym.envs  # noqa: F401
    from isaacgym import gymapi
    from isaacgym.torch_utils import quat_from_euler_xyz
    import numpy as np
    import torch
    from legged_gym.b2_gym_learn.rsl_rl_source import SourceRunner
    from legged_gym.utils import class_to_dict
    from bootstrap.full_task_utils import finite_tree, model_hash
    from bootstrap.hipa_sym_contract import (
        PLAN_ID,
        STEADY_REGIMES_9,
        UPSTREAM_7_REGIMES,
        sequence60_targets,
        steady_targets,
    )

    seed = int(os.environ['UNIFP_SEED'])
    if mode == 'steady':
        regimes = STEADY_REGIMES_9
        num_envs, steps, warmup = len(regimes) * 4, 1500, 1250  # 36 envs x 30s
    elif mode == 'steady_play_dr':
        regimes = UPSTREAM_7_REGIMES
        num_envs, steps, warmup = len(regimes) * 4, 1500, 1250  # 28 envs x 30s (exact eval_stage.py)
    elif mode == 'random':
        regimes = None
        num_envs, steps, warmup = 64, 3000, 250
    elif mode == 'sequence':
        regimes = None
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
        assert env.add_noise is False, 'Evaluation must run with add_noise=False'

        if mode in ('steady', 'steady_play_dr'):
            regime_ids = [i // 4 for i in range(num_envs)]

            def _steady_override(e, step_idx):
                t_s = step_idx / 50.0
                cmds_l, ee_l, eu_l = [], [], []
                for ei in range(e.num_envs):
                    c_i, ee_i, eu_i = steady_targets(t_s, regime_ids[ei], regimes=regimes)
                    cmds_l.append(c_i)
                    ee_l.append(ee_i)
                    eu_l.append(eu_i)
                e.commands[:, :3] = torch.tensor(cmds_l, dtype=torch.float32, device=e.device)
                e.ee_goal_hybrid[:] = torch.tensor(ee_l, dtype=torch.float32, device=e.device)
                eu_t = torch.tensor(eu_l, dtype=torch.float32, device=e.device)
                e.ee_goal_orn_local_quat[:] = quat_from_euler_xyz(eu_t[:, 0], eu_t[:, 1], eu_t[:, 2])

            env.set_command_override_fn(_steady_override)
        elif mode == 'sequence':
            def _seq_override(e, step_idx):
                t_s = step_idx / 50.0
                _, c_v, ee_v, eu_v = sequence60_targets(t_s)
                e.commands[:, :3] = torch.tensor(c_v, dtype=torch.float32, device=e.device)
                e.ee_goal_hybrid[:] = torch.tensor(ee_v, dtype=torch.float32, device=e.device)
                eu_t = torch.tensor([eu_v], dtype=torch.float32, device=e.device).expand(e.num_envs, 3)
                e.ee_goal_orn_local_quat[:] = quat_from_euler_xyz(eu_t[:, 0], eu_t[:, 1], eu_t[:, 2])

            env.set_command_override_fn(_seq_override)

        obs = env.reset_all_and_fill_obs()

        runner = SourceRunner(env, class_to_dict(train), device=env.device)
        checkpoint = os.environ['UNIFP_RESUME_CHECKPOINT']
        cp = torch.load(checkpoint, map_location='cpu')
        runner.load(checkpoint, load_optimizer=False)
        policy = runner.get_inference_policy()
        before_ac = model_hash(runner.alg.actor_critic)

        wheel_body_names = [
            next(name for name, i in env.body_names_to_idx.items() if i == int(idx))
            for idx in env.feet_indices
        ]
        np.savez_compressed(
            run / 'initialization.npz',
            dof_names=np.array(env.dof_names),
            body_names=np.array(env.body_names),
            non_wheel_body_names=np.array(env.non_wheel_body_names),
            wheel_indices=env.wi.cpu().numpy(),
            leg_indices=env.li.cpu().numpy(),
            arm_indices=env.ari.cpu().numpy(),
            hip_indices=env.hip_indices.cpu().numpy(),
            wheel_body_names=np.array(wheel_body_names),
            wheel_target_order=np.array(['FR_wheel', 'FL_wheel', 'RR_wheel', 'RL_wheel']),
            hard_lower=env.hard_lower.cpu().numpy(),
            hard_upper=env.hard_upper.cpu().numpy(),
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
            'add_noise': env.add_noise,
            'randomize_pd_gains': env.cfg.domain_rand.randomize_pd_gains,
            'randomize_action_delay': env.cfg.domain_rand.randomize_action_delay,
            'physx_num_velocity_iterations': env.sim_params.physx.num_velocity_iterations,
            'command_injection': 'in_step_after_reward_before_compute_observations',
        }
        if regimes is not None:
            eff['steady_regimes'] = regimes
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
                    '0-15s: S1_park_multi_ee (low [0.35,0,0.20]+60d -> high/side -> U0)',
                    '15-30s: S2_fwd_rev_roll_arm',
                    '30-45s: S3_turn_and_arc',
                    '45-60s: S4_park_settle (U0)',
                ],
                'wheel_debug_spheres': 'retained',
            })

        last_reset_t = -100.0
        reset_reason = ''

        for step in range(steps):
            t = step / 50.0 if mode in ('steady', 'steady_play_dr', 'sequence') else step * env.dt
            stage_label = sequence60_targets(t)[0] if mode == 'sequence' else ''

            with torch.no_grad():
                command = env.commands[:, :3].clone()
                action = policy(obs)
                obs, reward, done, info = env.step(action)
                assert finite_tree((obs, reward, action, env.capture, env.root_states, env.dof_state))

            row = {k: v.cpu().numpy().copy() for k, v in env.capture.items()}
            row.update(
                actual_reset=done.cpu().numpy().astype(bool),
                wheel_target_rad_s=env.wheel_targets.cpu().numpy().copy(),
                input_command=command.cpu().numpy(),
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
                nw_cnt = int(row['non_wheel_contact_count'][0])
                roll_deg = math.degrees(float(row['roll_pitch'][0, 0]))
                pitch_deg = math.degrees(float(row['roll_pitch'][0, 1]))
                dq_w = row['dq'][0, env.wi.cpu().numpy()]
                reset_str = f' | RESET: {reset_reason}' if (t - last_reset_t < 0.8) else ''
                text = (
                    f't={t:5.2f}s | Hip-A Gym Sym+Contact (M10000) | {stage_label} | env0{reset_str}\n'
                    f'cmd vx/vy/yaw: {row["input_command"][0,0]:+.2f}, {row["input_command"][0,1]:+.2f}, {row["input_command"][0,2]:+.2f} | '
                    f'act: {row["base_lin_vel"][0,0]:+.2f}, {row["base_lin_vel"][0,1]:+.2f}, {row["base_ang_vel"][0,2]:+.2f}\n'
                    f'EE hybrid: {ee_h_err:.2f} cm | orn: {orn_deg:.1f} deg | h: {row["base_relative_height"][0]:.3f} m | '
                    f'p/r: {pitch_deg:+.1f}/{roll_deg:+.1f} deg | nw: {nw_cnt}\n'
                    f'Fz>5N: {contact_cnt}/4 ({fz[0]:.0f},{fz[1]:.0f},{fz[2]:.0f},{fz[3]:.0f} N) | '
                    f'wheel dq(FR,FL,RR,RL): ({dq_w[0]:+.2f},{dq_w[1]:+.2f},{dq_w[2]:+.2f},{dq_w[3]:+.2f}) rad/s'
                )
                draw.rectangle((8, 8, 1265, 130), fill=(12, 16, 22))
                draw.multiline_text((18, 14), text, font=font, fill=(240, 240, 240), spacing=5)
                video.append_data(np.asarray(picture))
                video_frames += 1

            if (step + 1) % 100 == 0:
                flush()
                write(run / 'progress.json', {'steps': step + 1, 'target_steps': steps})

        assert model_hash(runner.alg.actor_critic) == before_ac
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
