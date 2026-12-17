#!/usr/bin/env python3
"""Evaluate Precision PPO10K inside Isaac Gym A2WHipATurnTask via Lab->Gym adapter (No-DR 9, PLAY-DR 7, sequence60, optional hull U6/S3)."""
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

from bootstrap.hipa_turn_train import sha, write
from bootstrap.hipa_turn_eval import _project_world_to_pixel
from bootstrap.ppo10k_lab_adapter import (
    LabToGymPPO10KPolicy,
    PLAN_ID,
    PPO10K_EXPECTED_SHA256,
    make_wheel_variant_urdf,
)


def _hull_s3_targets(t_s):
    """Short turning profile for convex-hull cross-validation (20s):
    0-4s settle U0 -> 4-6s ramp S3a (wz=+0.55) -> 6-11.5s hold S3a ->
    11.5-13.5s ramp S3b (vx=+0.35, wz=-0.45) -> 13.5-19s hold S3b -> 19-20s park.
    """
    from bootstrap.hipa_turn_contract import NEUTRAL_EULER, UPSTREAM_NEUTRAL_EE, _lerp

    ee = UPSTREAM_NEUTRAL_EE
    eu = NEUTRAL_EULER
    if t_s < 4.0:
        return 'H0_settle', [0.0, 0.0, 0.0], ee, eu
    if t_s < 6.0:
        s = (t_s - 4.0) / 2.0
        return 'H_S3a_ramp', _lerp([0.0, 0.0, 0.0], [0.0, 0.0, 0.55], s), ee, eu
    if t_s < 11.5:
        return 'H_S3a_turn_inplace', [0.0, 0.0, 0.55], ee, eu
    if t_s < 13.5:
        s = (t_s - 11.5) / 2.0
        return 'H_S3b_ramp', _lerp([0.0, 0.0, 0.55], [0.35, 0.0, -0.45], s), ee, eu
    if t_s < 19.0:
        return 'H_S3b_arc_right', [0.35, 0.0, -0.45], ee, eu
    s = min(1.0, (t_s - 19.0) / 1.0)
    return 'H_S4_park', _lerp([0.35, 0.0, -0.45], [0.0, 0.0, 0.0], s), ee, eu


def build_with_urdf(num_envs: int, seed: int, mode: str, urdf_override: str = ''):
    import isaacgym
    import legged_gym.envs  # noqa: F401
    from isaacgym import gymapi, gymutil
    import numpy as np
    import torch
    from legged_gym.envs.a2w.hipa_turn_config import A2WHipATurnCfg
    from legged_gym.envs.a2w.hipa_turn_task import A2WHipATurnTask
    from legged_gym.utils import class_to_dict

    torch.set_num_threads(2)
    torch.manual_seed(seed)
    np.random.seed(seed)

    cfg = A2WHipATurnCfg()
    cfg.env.num_envs = num_envs
    if mode in ('steady', 'steady_play_dr', 'hull_u6_s3'):
        cfg.env.episode_length_s = 30.0
    elif mode == 'sequence':
        cfg.env.episode_length_s = 65.0
    cfg.env.teleop_mode = True
    cfg.noise.add_noise = False

    if mode == 'steady_play_dr':
        cfg.domain_rand.randomize_pd_gains = True
        cfg.domain_rand.randomize_action_delay = True
        cfg.domain_rand.randomize_all_body_mass = True
        cfg.domain_rand.randomize_all_body_inertia = True
        cfg.domain_rand.randomize_base_com = True
        cfg.domain_rand.randomize_friction = True
        cfg.domain_rand.randomize_restitution = True
        cfg.init_state.origin_perturb_range = 0.0
        cfg.init_state.rand_yaw_range = 0.0
    else:
        cfg.domain_rand.randomize_pd_gains = False
        cfg.domain_rand.randomize_action_delay = False
        cfg.domain_rand.randomize_all_body_mass = False
        cfg.domain_rand.randomize_all_body_inertia = False
        cfg.domain_rand.randomize_base_com = False
        cfg.domain_rand.randomize_friction = False
        cfg.domain_rand.randomize_restitution = False
        cfg.init_state.origin_perturb_range = 0.0
        cfg.init_state.rand_yaw_range = 0.0

    if urdf_override:
        cfg.asset.file = urdf_override

    sim = gymapi.SimParams()
    gymutil.parse_sim_config(class_to_dict(cfg.sim), sim)
    sim.use_gpu_pipeline = True
    sim.physx.use_gpu = True
    sim.physx.num_threads = 2
    env = A2WHipATurnTask(cfg, sim, gymapi.SIM_PHYSX, 'cuda:0', True)
    return env


def main():
    import isaacgym
    import legged_gym.envs  # noqa: F401
    from isaacgym import gymapi
    from isaacgym.torch_utils import quat_from_euler_xyz
    import numpy as np
    import torch
    from legged_gym.utils import class_to_dict
    from bootstrap.hipa_turn_contract import (
        STEADY_REGIMES_9,
        UPSTREAM_7_REGIMES,
        sequence60_targets,
        steady_targets,
    )
    from bootstrap.full_task_utils import finite_tree

    run = Path(os.environ['UNIFP_RUN'])
    mode = os.environ['UNIFP_MODE']
    seed = int(os.environ['UNIFP_SEED'])
    checkpoint = os.environ['UNIFP_RESUME_CHECKPOINT']

    ckpt_sha = sha(checkpoint)
    assert ckpt_sha == PPO10K_EXPECTED_SHA256, f'PPO10K SHA256 mismatch: {ckpt_sha}'

    regimes = None
    urdf_override = ''
    if mode == 'steady':
        num_envs, steps, warmup = 36, 1500, 1250
        regimes = STEADY_REGIMES_9
    elif mode == 'steady_play_dr':
        num_envs, steps, warmup = 28, 1500, 1250
        regimes = UPSTREAM_7_REGIMES
    elif mode == 'sequence':
        num_envs, steps, warmup = 4, 3000, 0
    elif mode == 'hull_u6_s3':
        # 12 envs x 30s: envs 0-3 = U0 sanity, envs 4-7 = U6_turn, envs 8-11 = S3a/S3b turning sequence (last 10s = U0 park)
        num_envs, steps, warmup = 12, 1500, 1250
        src_urdf = (CODE / 'resources/robots/a2wz1/urdf/a2wz1_hipa_turn.urdf').resolve()
        urdf_override = str(make_wheel_variant_urdf(src_urdf, 'mesh_link4', Path('/data/zyf/unifp/tmp/a2wz1_probe_mesh_link4.urdf')))
        regimes = [
            STEADY_REGIMES_9[0],  # U0
            STEADY_REGIMES_9[6],  # U6_turn
            {'id': 2, 'group': 'hull_s3', 'name': 'H_S3a_S3b_turn_seq', 'cmd': [0.35, 0.0, -0.45]},
        ]
    else:
        raise ValueError(f'Unsupported mode: {mode}')

    def stop(signum, _):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)

    status = {'mode': mode, 'seed': seed, 'steps': 0, 'passed': False}
    clock = time.monotonic()
    env = None
    video = None
    buffer = []
    chunk = 0
    video_frames = 0

    def flush():
        nonlocal chunk
        if not buffer:
            return
        np.savez(run / f'raw-{chunk:04d}.npz', **{k: np.stack([row[k] for row in buffer]) for k in buffer[0]})
        buffer.clear()
        chunk += 1

    try:
        env = build_with_urdf(num_envs, seed, mode, urdf_override=urdf_override)
        env.low_speed_wheel_ramp = 1.0

        # Active joint ordering inside Gym env.step(action) is SOURCE_ACTIVE_JOINTS
        from legged_gym.envs.a2w.hipa_turn_config import SOURCE_ACTIVE_JOINTS
        policy = LabToGymPPO10KPolicy(Path(checkpoint), gym_active_joints=SOURCE_ACTIVE_JOINTS, device=env.device)
        before_hash = policy.param_sha256()

        if mode in ('steady', 'steady_play_dr'):
            active_regs = regimes

            def override(e, step_idx):
                t = step_idx / 50.0
                for ri in range(len(active_regs)):
                    sl = slice(ri * 4, (ri + 1) * 4)
                    cmd, ee, eu = steady_targets(t, ri, active_regs)
                    e.commands[sl, 0] = cmd[0]
                    e.commands[sl, 1] = cmd[1]
                    e.commands[sl, 2] = cmd[2]
                    e.ee_goal_hybrid[sl, 0] = ee[0]
                    e.ee_goal_hybrid[sl, 1] = ee[1]
                    e.ee_goal_hybrid[sl, 2] = ee[2]
                    r = torch.full((4,), eu[0], device=e.device)
                    p_ = torch.full((4,), eu[1], device=e.device)
                    y = torch.full((4,), eu[2], device=e.device)
                    e.ee_goal_orn_local_quat[sl] = quat_from_euler_xyz(r, p_, y)

            env.set_command_override_fn(override)
        elif mode == 'sequence':
            def override(e, step_idx):
                t = step_idx / 50.0
                _, cmd, ee, eu = sequence60_targets(t)
                e.commands[:, 0] = cmd[0]
                e.commands[:, 1] = cmd[1]
                e.commands[:, 2] = cmd[2]
                e.ee_goal_hybrid[:, 0] = ee[0]
                e.ee_goal_hybrid[:, 1] = ee[1]
                e.ee_goal_hybrid[:, 2] = ee[2]
                r = torch.full((e.num_envs,), eu[0], device=e.device)
                p_ = torch.full((e.num_envs,), eu[1], device=e.device)
                y = torch.full((e.num_envs,), eu[2], device=e.device)
                e.ee_goal_orn_local_quat[:] = quat_from_euler_xyz(r, p_, y)

            env.set_command_override_fn(override)
        elif mode == 'hull_u6_s3':
            def override(e, step_idx):
                t = step_idx / 50.0
                # envs 0-3: U0, envs 4-7: U6_turn
                for ri, reg_idx in ((0, 0), (1, 6)):
                    sl = slice(ri * 4, (ri + 1) * 4)
                    cmd, ee, eu = steady_targets(t, reg_idx, STEADY_REGIMES_9)
                    e.commands[sl, 0] = cmd[0]
                    e.commands[sl, 1] = cmd[1]
                    e.commands[sl, 2] = cmd[2]
                    e.ee_goal_hybrid[sl, 0] = ee[0]
                    e.ee_goal_hybrid[sl, 1] = ee[1]
                    e.ee_goal_hybrid[sl, 2] = ee[2]
                    r = torch.full((4,), eu[0], device=e.device)
                    p_ = torch.full((4,), eu[1], device=e.device)
                    y = torch.full((4,), eu[2], device=e.device)
                    e.ee_goal_orn_local_quat[sl] = quat_from_euler_xyz(r, p_, y)
                # envs 8-11: S3a/S3b short turning sequence
                _, cmd, ee, eu = _hull_s3_targets(t)
                sl = slice(8, 12)
                e.commands[sl, 0] = cmd[0]
                e.commands[sl, 1] = cmd[1]
                e.commands[sl, 2] = cmd[2]
                e.ee_goal_hybrid[sl, 0] = ee[0]
                e.ee_goal_hybrid[sl, 1] = ee[1]
                e.ee_goal_hybrid[sl, 2] = ee[2]
                r = torch.full((4,), eu[0], device=e.device)
                p_ = torch.full((4,), eu[1], device=e.device)
                y = torch.full((4,), eu[2], device=e.device)
                e.ee_goal_orn_local_quat[sl] = quat_from_euler_xyz(r, p_, y)

            env.set_command_override_fn(override)

        obs = env.reset_all_and_fill_obs()
        wheel_body_names = [env.body_names[int(i)] for i in env.feet_indices.cpu().tolist()]
        wb_fr_fl_rr_rl = [wheel_body_names.index(f'{l}_wheel') for l in ('FR', 'FL', 'RR', 'RL')]

        np.savez(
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
            'policy_type': 'precision_ppo10k_lab_to_gym_adapter',
            'adapter_meta': policy.meta,
            'adapter_identity_joint_order': policy.identity_joint_order,
            'urdf_file': env.cfg.asset.file,
            'env': class_to_dict(env.cfg),
            'checkpoint': checkpoint,
            'checkpoint_sha256': ckpt_sha,
            'mode': mode,
            'seed': seed,
            'num_envs': num_envs,
            'steps': steps,
            'warmup': warmup,
            'dt': env.dt,
            'add_noise': env.add_noise,
            'randomize_friction': env.cfg.domain_rand.randomize_friction,
            'randomize_restitution': env.cfg.domain_rand.randomize_restitution,
            'randomize_pd_gains': env.cfg.domain_rand.randomize_pd_gains,
            'randomize_action_delay': env.cfg.domain_rand.randomize_action_delay,
            'physics_material_audit': env.physics_material_audit,
            'physx_audit': env.physx_audit,
            'nominal_total_mass_kg': env.nominal_total_mass_kg,
            'hud_wheel_order': ['FR', 'FL', 'RR', 'RL'],
        }
        if regimes is not None:
            eff['steady_regimes'] = regimes
        write(run / 'effective-config.json', eff)

        if mode == 'sequence':
            import imageio.v2 as imageio
            import matplotlib
            from PIL import Image, ImageDraw, ImageFont

            font = ImageFont.truetype(str(Path(matplotlib.get_data_path()) / 'fonts/ttf/DejaVuSans.ttf'), 18)
            font_sm = ImageFont.truetype(str(Path(matplotlib.get_data_path()) / 'fonts/ttf/DejaVuSans.ttf'), 14)
            cam_props = gymapi.CameraProperties()
            cam_props.width = 1280
            cam_props.height = 720
            cam = env.gym.create_camera_sensor(env.envs[0], cam_props)
            assert cam >= 0
            video = imageio.get_writer(str(run / 'sequence60s.mp4'), fps=25, codec='libx264', quality=7)
            write(run / 'sequence.json', {
                'policy': 'Precision PPO10K (Lab->Gym Adapter)',
                'duration_s': 60.0,
                'episode_length_s': 65.0,
                'env0_fixed_init_yaw_rad': 0.0,
                'camera_mode': 'close_yaw_following_front_right_3_4_view_with_2d_projected_ee_markers',
                'hud_wheel_order': ['FR', 'FL', 'RR', 'RL'],
                'wrist_visual_rpy_fixed': True,
            })

        last_reset_t = -100.0
        reset_reason = ''
        u0_non_timeout_falls = 0
        u0_heights = []
        u0_pitches = []

        for step in range(steps):
            t = step / 50.0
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
            if mode in ('steady', 'steady_play_dr', 'hull_u6_s3'):
                # Track U0 sanity on envs 0..3
                u0_fail = row['done'][:4] & (~row['timeout'][:4])
                u0_non_timeout_falls += int(u0_fail.sum())
                if step >= 1250:
                    u0_heights.append(float(row['base_relative_height'][:4].mean()))
                    u0_pitches.append(float(np.degrees(row['roll_pitch'][:4, 1]).mean()))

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
                yaw = float(env.base_yaw_euler[0, 2].item())
                cy, sy = math.cos(yaw), math.sin(yaw)
                cx_off = 1.75 * cy - (-1.75) * sy
                cy_off = 1.75 * sy + (-1.75) * cy
                lx_off = 0.15 * cy
                ly_off = 0.15 * sy
                env.gym.set_camera_location(
                    cam, env.envs[0],
                    gymapi.Vec3(float(root_p[0] + cx_off), float(root_p[1] + cy_off), float(root_p[2] + 0.92)),
                    gymapi.Vec3(float(root_p[0] + lx_off), float(root_p[1] + ly_off), float(root_p[2] + 0.14)),
                )
                env.gym.fetch_results(env.sim, True)
                env.gym.step_graphics(env.sim)
                env.gym.render_all_camera_sensors(env.sim)
                frame = env.gym.get_camera_image(env.sim, env.envs[0], cam, gymapi.IMAGE_COLOR).reshape(720, 1280, 4)
                picture = Image.fromarray(frame[:, :, :3])
                draw = ImageDraw.Draw(picture)

                vmat = env.gym.get_camera_view_matrix(env.sim, env.envs[0], cam)
                pmat = env.gym.get_camera_proj_matrix(env.sim, env.envs[0], cam)
                tgt_px = _project_world_to_pixel(row['target'][0], vmat, pmat, 1280, 720)
                ee_px = _project_world_to_pixel(row['ee'][0], vmat, pmat, 1280, 720)
                if tgt_px is not None:
                    tx, ty = tgt_px
                    r_t = 12
                    draw.ellipse((tx - r_t, ty - r_t, tx + r_t, ty + r_t), outline=(60, 255, 110), width=3)
                    draw.line((tx - 16, ty, tx + 16, ty), fill=(60, 255, 110), width=2)
                    draw.line((tx, ty - 16, tx, ty + 16), fill=(60, 255, 110), width=2)
                if ee_px is not None:
                    ex, ey = ee_px
                    r_e = 6
                    draw.ellipse((ex - r_e, ey - r_e, ex + r_e, ey + r_e), fill=(0, 230, 255), outline=(255, 255, 255), width=2)
                if tgt_px is not None and ee_px is not None:
                    draw.line((tgt_px[0], tgt_px[1], ee_px[0], ee_px[1]), fill=(255, 230, 80), width=2)

                ee_h_err = float(np.linalg.norm(row['ee_hybrid'][0] - row['target_hybrid'][0])) * 100.0
                dot_q = float(np.clip(abs(np.dot(row['ee_quat'][0], row['target_quat'][0])), 0.0, 1.0))
                orn_deg = float(np.degrees(2.0 * np.arccos(dot_q)))
                fz = row['wheel_contact'][0, wb_fr_fl_rr_rl, 2]
                contact_cnt = int((fz > 5.0).sum())
                nw_cnt = int(row['non_wheel_contact_count'][0])
                roll_deg = math.degrees(float(row['roll_pitch'][0, 0]))
                pitch_deg = math.degrees(float(row['roll_pitch'][0, 1]))
                dq_w = row['dq'][0, env.wi.cpu().numpy()]
                reset_str = f' | RESET: {reset_reason}' if (t - last_reset_t < 0.8) else ''
                text = (
                    f't={t:5.2f}s | Precision PPO10K (Lab->Gym Replay) | {stage_label} | env0 yaw-follow{reset_str}\n'
                    f'cmd vx/vy/yaw: {row["input_command"][0,0]:+.2f}, {row["input_command"][0,1]:+.2f}, {row["input_command"][0,2]:+.2f} | '
                    f'act: {row["base_lin_vel"][0,0]:+.2f}, {row["base_lin_vel"][0,1]:+.2f}, {row["base_ang_vel"][0,2]:+.2f}\n'
                    f'EE hybrid: {ee_h_err:.2f} cm | orn: {orn_deg:.1f} deg | h: {row["base_relative_height"][0]:.3f} m | '
                    f'p/r: {pitch_deg:+.1f}/{roll_deg:+.1f} deg | nw: {nw_cnt}\n'
                    f'Fz>5N(FR,FL,RR,RL): {contact_cnt}/4 ({fz[0]:.0f},{fz[1]:.0f},{fz[2]:.0f},{fz[3]:.0f} N) | '
                    f'wheel dq(FR,FL,RR,RL): ({dq_w[0]:+.2f},{dq_w[1]:+.2f},{dq_w[2]:+.2f},{dq_w[3]:+.2f}) rad/s'
                )
                draw.rectangle((8, 8, 1270, 126), fill=(12, 16, 22))
                draw.multiline_text((18, 14), text, font=font, fill=(240, 240, 240), spacing=5)
                draw.rectangle((980, 678, 1268, 712), fill=(12, 16, 22))
                draw.ellipse((992, 687, 1008, 703), outline=(60, 255, 110), width=3)
                draw.text((1016, 687), 'EE Target', font=font_sm, fill=(60, 255, 110))
                draw.ellipse((1125, 689, 1139, 703), fill=(0, 230, 255), outline=(255, 255, 255), width=2)
                draw.text((1148, 687), 'EE Actual', font=font_sm, fill=(0, 230, 255))

                video.append_data(np.asarray(picture))
                video_frames += 1

            if (step + 1) % 100 == 0:
                flush()
                write(run / 'progress.json', {'steps': step + 1, 'target_steps': steps})

        assert policy.param_sha256() == before_hash
        if mode == 'sequence':
            assert video_frames == 1500
        u0_sanity = None
        if mode in ('steady', 'steady_play_dr', 'hull_u6_s3'):
            u0_sanity = {
                'u0_non_timeout_falls': u0_non_timeout_falls,
                'u0_mean_height_m': float(np.mean(u0_heights)) if u0_heights else None,
                'u0_mean_pitch_deg': float(np.mean(u0_pitches)) if u0_pitches else None,
                'stable_standing': (u0_non_timeout_falls == 0) and (len(u0_heights) > 0) and (0.35 <= float(np.mean(u0_heights)) <= 0.65),
            }
        write(run / 'summary.json', {
            'mode': mode,
            'seed': seed,
            'steps': steps,
            'warmup': warmup,
            'urdf': env.cfg.asset.file,
            'video_frames': video_frames if mode == 'sequence' else None,
            'video_duration_seconds': video_frames / 25.0 if mode == 'sequence' else None,
            'model_unchanged': True,
            'u0_sanity': u0_sanity,
        })
        status['u0_sanity'] = u0_sanity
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
