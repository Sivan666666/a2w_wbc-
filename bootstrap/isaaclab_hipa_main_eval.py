#!/usr/bin/env python3
"""Native Isaac Lab (PhysX 5) stage evaluator (2K/5K/10K PLAY-DR 7 regimes) & M10000 sequence60 renderer for upstream main Hip-A."""
import argparse
import json
import math
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from bootstrap.hipa_turn_contract import sequence60_targets
from bootstrap.isaaclab_bringup_common import (
    LEGS,
    UPSTREAM_7_CASES,
    analyze_lab_window,
    kit_args_from_env,
    sha256_file,
    write_json,
)

PLAN_ID = 'a2wz1-isaaclab-hipa-main-10k-20261204'


def _longest_false_run_s(mask_1d, dt=0.02) -> float:
    best = cur = 0
    for v in mask_1d:
        if not bool(v):
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return round(best * dt, 4)


def main():
    run = Path(os.environ['UNIFP_RUN'])
    mode = os.environ['UNIFP_MODE']
    seed = int(os.environ['UNIFP_SEED'])
    train_run = Path(os.environ['UNIFP_TRAIN_RUN']).resolve(strict=True)
    step_num = int(os.environ['UNIFP_EVAL_STEP'])
    a2w_root = Path(os.environ['UNIFP_A2W_WBC_ROOT'])
    kit_args = kit_args_from_env()

    assert mode in ('eval_stage', 'sequence60'), f'Unsupported mode: {mode}'
    actor_jit = train_run / 'train_out' / 'stages' / f'actor_{step_num:07d}.jit'
    ckpt_pt = train_run / 'train_out' / 'stages' / f'checkpoint_{step_num:07d}.pt'
    assert actor_jit.is_file(), f'Missing actor JIT: {actor_jit}'
    actor_sha = sha256_file(actor_jit)
    ckpt_sha = sha256_file(ckpt_pt) if ckpt_pt.is_file() else None

    status = {
        'plan_id': PLAN_ID,
        'mode': mode,
        'seed': seed,
        'step': step_num,
        'train_run': str(train_run),
        'actor_jit': str(actor_jit),
        'actor_sha256': actor_sha,
        'checkpoint_pt': str(ckpt_pt) if ckpt_pt.is_file() else None,
        'checkpoint_sha256': ckpt_sha,
        'stage': 'starting',
        'passed': False,
        'disk_root_free_bytes_before': shutil.disk_usage('/').free,
    }
    write_json(run / 'result.json', status)

    from isaaclab.app import AppLauncher
    ap = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(ap)
    launch_cli = ['--headless', '--device', 'cuda:0', '--kit_args', kit_args]
    if mode == 'sequence60':
        launch_cli.append('--enable_cameras')
    app_args = ap.parse_args(launch_cli)
    app = AppLauncher(app_args).app

    try:
        import gymnasium as gym
        import numpy as np
        import torch
        from isaaclab.envs.mdp.commands import UniformVelocityCommand
        from isaaclab.utils.io import dump_yaml
        from isaaclab.utils.math import (
            quat_apply,
            quat_apply_inverse,
            quat_error_magnitude,
            quat_from_euler_xyz,
            quat_mul,
        )
        from isaaclab_tasks.utils import parse_env_cfg
        import LeggedManip_Lab.tasks  # noqa: F401
        from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.mdp.pose_command_wbc import UniformPoseWBCCommand

        sys.path.insert(0, str(a2w_root / 'reproduction/hip_a'))
        from hip_schemes import apply_hip_scheme

        torch.set_num_threads(2)
        task = 'A2W-Z1-WBC-WheelV2-Precision-Play'
        clock_t = 0.0

        if mode == 'eval_stage':
            num_envs = len(UPSTREAM_7_CASES) * 4  # 28
            total_steps = 1500                    # 30s at 50Hz
            episode_len_s = 31.0

            class EvalPose(UniformPoseWBCCommand):
                def _resample_command(self, env_ids):
                    self._update_command()

                def _update_command(self):
                    alpha = min(max((clock_t - 8.0) / 4.0, 0.0), 1.0)
                    for j, (_, x, z, pitch, vx, yaw) in enumerate(UPSTREAM_7_CASES):
                        ang = math.radians(pitch) * alpha
                        self.pose_command[j * 4:(j + 1) * 4] = torch.tensor(
                            [0.6 + (x - 0.6) * alpha, 0.0, 0.5 + (z - 0.5) * alpha,
                             math.cos(ang / 2.0), 0.0, math.sin(ang / 2.0), 0.0],
                            device=self.device,
                        )

            class EvalVelocity(UniformVelocityCommand):
                def _resample_command(self, env_ids):
                    self._update_command()

                def _update_command(self):
                    alpha = min(max((clock_t - 8.0) / 4.0, 0.0), 1.0)
                    for j, (_, x, z, pitch, vx, yaw) in enumerate(UPSTREAM_7_CASES):
                        self.vel_command_b[j * 4:(j + 1) * 4] = torch.tensor(
                            [vx * alpha, 0.0, yaw * alpha], device=self.device,
                        )

            pose_cls, vel_cls = EvalPose, EvalVelocity
        else:
            num_envs = 4
            total_steps = 3000                    # 60s at 50Hz
            episode_len_s = 65.0

            class Seq60Pose(UniformPoseWBCCommand):
                def _resample_command(self, env_ids):
                    self._update_command()

                def _update_command(self):
                    _, _, ee, eu = sequence60_targets(clock_t)
                    r = torch.tensor([eu[0]], device=self.device, dtype=torch.float32)
                    p_ = torch.tensor([eu[1]], device=self.device, dtype=torch.float32)
                    y = torch.tensor([eu[2]], device=self.device, dtype=torch.float32)
                    q_wxyz = quat_from_euler_xyz(r, p_, y)[0]
                    if float(q_wxyz[0].item()) < 0.0:
                        q_wxyz = -q_wxyz
                    cmd_vec = torch.tensor(
                        [ee[0], ee[1], ee[2],
                         float(q_wxyz[0]), float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3])],
                        device=self.device, dtype=torch.float32,
                    )
                    self.pose_command[:] = cmd_vec

            class Seq60Velocity(UniformVelocityCommand):
                def _resample_command(self, env_ids):
                    self._update_command()

                def _update_command(self):
                    _, cmd, _, _ = sequence60_targets(clock_t)
                    self.vel_command_b[:] = torch.tensor(cmd, device=self.device, dtype=torch.float32)

            pose_cls, vel_cls = Seq60Pose, Seq60Velocity

        # Strictly use upstream main no_camera_mounts_sdk_limits URDF & isolated USD cache
        cfg = parse_env_cfg(task, device='cuda:0', num_envs=num_envs)
        cfg.seed = seed
        apply_hip_scheme(cfg, 'a')
        cfg.commands.ee_pose.class_type = pose_cls
        cfg.commands.base_velocity.class_type = vel_cls
        cfg.commands.ee_pose.debug_vis = False
        cfg.commands.base_velocity.debug_vis = False
        cfg.commands.base_velocity.rel_standing_envs = 0.0
        cfg.commands.base_velocity.heading_command = False
        cfg.scene.terrain.visual_material = None
        cfg.scene.sky_light.spawn.texture_file = None
        # Reuse the isolated USD built by train_hips.py (or build fresh under run/usd_no_camera_mounts_sdk_limits)
        train_usd_dir = train_run / 'train_out' / 'usd_no_camera_mounts_sdk_limits'
        cfg.scene.robot.spawn.usd_dir = str(train_usd_dir if train_usd_dir.is_dir() else (run / 'usd_no_camera_mounts_sdk_limits'))
        cfg.episode_length_s = episode_len_s
        cfg.log_dir = str(run)
        if mode == 'sequence60':
            cfg.scene.env_spacing = 12.0
            cfg.viewer.resolution = (1280, 720)

        dump_yaml(str(run / 'env.yaml'), cfg)

        env = gym.make(task, cfg=cfg, render_mode='rgb_array' if mode == 'sequence60' else None)
        u = env.unwrapped
        assert u.num_envs == num_envs and u.action_manager.total_action_dim == 22

        robot = u.scene['robot']
        pose = u.command_manager.get_term('ee_pose')
        sensor = u.scene['contact_forces']

        # Verify SDK-limits + no wrist mounts geometry
        body_names = list(robot.body_names)
        wrist_mounts = [b for b in body_names if 'wrist' in b and 'mount' in b]
        assert not wrist_mounts, f'Unexpected wrist mounts in SDK URDF: {wrist_mounts}'
        j4_idx = robot.find_joints(['joint4'], preserve_order=True)[0][0]
        j4_lo = float(robot.data.joint_pos_limits[0, j4_idx, 0].item())
        j4_hi = float(robot.data.joint_pos_limits[0, j4_idx, 1].item())
        assert abs(j4_lo - (-1.5184364)) < 1e-3 and abs(j4_hi - 1.5184364) < 1e-3, (
            f'Expected SDK joint4 limits [-1.518436, +1.518436], got [{j4_lo}, {j4_hi}]'
        )
        total_mass = float(robot.data.default_mass[0].sum().item())

        hip_idx = robot.find_joints([f'{l}_hip_joint' for l in LEGS], preserve_order=True)[0]
        thigh_idx = robot.find_joints([f'{l}_thigh_joint' for l in LEGS], preserve_order=True)[0]
        calf_idx = robot.find_joints([f'{l}_calf_joint' for l in LEGS], preserve_order=True)[0]
        wi_idx = robot.find_joints([f'{l}_wheel_joint' for l in LEGS], preserve_order=True)[0]
        wb_idx = robot.find_bodies([f'{l}_wheel' for l in LEGS], preserve_order=True)[0]
        ci_idx = sensor.find_bodies([f'{l}_wheel' for l in LEGS], preserve_order=True)[0]
        ci_set = set(ci_idx)
        non_wheel_ci = [i for i in range(sensor.num_bodies) if i not in ci_set]

        actor = torch.jit.load(str(actor_jit), map_location='cuda:0').eval()

        rows = []
        step_counter = 0
        original_compute = u.reward_manager.compute

        def capture(dt):
            nonlocal step_counter
            rew = original_compute(dt)
            ee = robot.data.body_pos_w[:, pose.body_idx]
            link = robot.data.body_pos_w[:, pose.link0_idx]
            lq = robot.data.body_quat_w[:, pose.link0_idx]
            ee_cmd = pose.command
            local = quat_apply_inverse(lq, ee - link)
            mixed = torch.cat([local[:, :2] - ee_cmd[:, :2], ee[:, 2:3] - ee_cmd[:, 2:3]], dim=-1)
            delta = torch.zeros_like(ee)
            delta[:, :2] = ee_cmd[:, :2]
            visual_goal = link + quat_apply(lq, delta)
            visual_goal[:, 2] = ee_cmd[:, 2]
            ee_orn_deg = quat_error_magnitude(
                robot.data.body_quat_w[:, pose.body_idx], quat_mul(lq, ee_cmd[:, 3:])
            ) * (180.0 / math.pi)

            q = robot.data.root_quat_w  # wxyz
            sinr_cosp = 2.0 * (q[:, 0] * q[:, 1] + q[:, 2] * q[:, 3])
            cosr_cosp = 1.0 - 2.0 * (q[:, 1] * q[:, 1] + q[:, 2] * q[:, 2])
            roll_deg = torch.atan2(sinr_cosp, cosr_cosp) * (180.0 / math.pi)
            pitch_deg = torch.asin((2.0 * (q[:, 0] * q[:, 2] - q[:, 3] * q[:, 1])).clamp(-1.0, 1.0)) * (180.0 / math.pi)

            nf = sensor.data.net_forces_w
            nw_cnt = (nf[:, non_wheel_ci].norm(dim=-1) > 1.0).sum(dim=-1).to(torch.float32)

            vals = {
                'hip_q': robot.data.joint_pos[:, hip_idx],
                'thigh_q': robot.data.joint_pos[:, thigh_idx],
                'calf_q': robot.data.joint_pos[:, calf_idx],
                'j4_q': robot.data.joint_pos[:, j4_idx],
                'wheel_q': robot.data.joint_pos[:, wi_idx],
                'wheel_dq': robot.data.joint_vel[:, wi_idx],
                'wheel_target': u.action_manager.get_term('wheel_vel').processed_actions,
                'wheel_torque': robot.data.applied_torque[:, wi_idx],
                'root_pos': robot.data.root_pos_w,
                'root_quat': q,
                'base_lin_vel_b': robot.data.root_lin_vel_b,
                'base_ang_vel_b': robot.data.root_ang_vel_b,
                'roll_pitch_deg': torch.stack([roll_deg, pitch_deg], dim=-1),
                'base_rel_height': robot.data.root_pos_w[:, 2] - u.scene.env_origins[:, 2],
                'wheel_pos_w': robot.data.body_pos_w[:, wb_idx],
                'wheel_contact_w': nf[:, ci_idx],
                'wheel_contact_hist_w': sensor.data.net_forces_w_history[:, :, ci_idx],
                'non_wheel_contact_count': nw_cnt,
                'vel_command': u.command_manager.get_command('base_velocity'),
                'ee_command': ee_cmd,
                'ee_hybrid_cm': mixed.norm(dim=-1) * 100.0,
                'ee_world_cm': (ee - visual_goal).norm(dim=-1) * 100.0,
                'ee_orn_deg': ee_orn_deg,
                'terminated': u.termination_manager.terminated,
                'timeout': u.termination_manager.time_outs,
                'base_contact': u.termination_manager.get_term('base_contact'),
                'bad_orientation': u.termination_manager.get_term('bad_orientation'),
            }
            row = {k: v.detach().cpu().numpy().copy() for k, v in vals.items()}
            row['step'] = np.int32(step_counter)
            row['time'] = np.float32((step_counter + 1) * u.step_dt)
            rows.append(row)
            step_counter += 1
            return rew

        u.reward_manager.compute = capture

        markers = None
        writer = None
        font = small = None
        if mode == 'sequence60':
            import imageio.v2 as imageio
            from PIL import Image, ImageDraw, ImageFont
            import isaaclab.sim as sim_utils
            from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

            markers = VisualizationMarkers(VisualizationMarkersCfg(
                prim_path='/Visuals/EEPositionSpheres',
                markers={
                    'target': sim_utils.SphereCfg(
                        radius=0.04,
                        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.9, 1.0)),
                    ),
                    'actual': sim_utils.SphereCfg(
                        radius=0.03,
                        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.4, 0.02)),
                    ),
                },
            ))
            writer = imageio.get_writer(
                str(run / 'sequence60s.mp4'), fps=25, codec='libx264', quality=8, macro_block_size=1
            )
            try:
                font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 20)
                small = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf', 16)
            except Exception:
                font = ImageFont.load_default()
                small = font

        clock_t = 0.0
        obs, _ = env.reset(seed=seed)
        rows.clear()
        step_counter = 0

        video_frames = 0
        t_start = time.monotonic()
        preview_frames = {250, 500, 850, 1050, 1300}  # t=10s, 20s, 34s(S3a), 42s(S3b), 52s(S4)

        with torch.inference_mode():
            for step in range(total_steps):
                clock_t = (step + 1) * u.step_dt
                actions = actor(obs['policy'])
                if not torch.isfinite(actions).all():
                    raise RuntimeError(f'Nonfinite actor actions at step {step}')
                obs, _, _, _, _ = env.step(actions)

                if mode == 'sequence60' and (step % 2 == 0):
                    base = robot.data.root_pos_w[0].detach().cpu().numpy()
                    u.sim.set_camera_view(
                        eye=base + np.array([2.2, -3.0, 1.6]),
                        target=base + np.array([0.35, 0.0, 0.15]),
                    )
                    ee_now = robot.data.body_pos_w[0, pose.body_idx]
                    link_now = robot.data.body_pos_w[0, pose.link0_idx]
                    q_now = robot.data.body_quat_w[0, pose.link0_idx]
                    delta = torch.zeros((1, 3), device=u.device)
                    delta[0, :2] = pose.command[0, :2]
                    goal_now = link_now + quat_apply(q_now.unsqueeze(0), delta)[0]
                    goal_now[2] = pose.command[0, 2]
                    markers.visualize(translations=torch.stack((goal_now, ee_now)), marker_indices=[0, 1])

                    rgb = env.render()
                    im = Image.fromarray(rgb)
                    draw = ImageDraw.Draw(im)
                    r0 = rows[-1]
                    t_cur = float(r0['time'])
                    stage_name, _, _, _ = sequence60_targets(t_cur)
                    draw.rectangle((0, 0, 1280, 134), fill=(18, 22, 30))
                    cmd0 = r0['vel_command'][0]
                    lv0 = r0['base_lin_vel_b'][0]
                    av0 = r0['base_ang_vel_b'][0]
                    rp0 = r0['roll_pitch_deg'][0]
                    fz0 = r0['wheel_contact_w'][0, :, 2]
                    dq0 = r0['wheel_dq'][0]
                    hq0 = np.degrees(r0['hip_q'][0])
                    fails_so_far = int(sum(int(rr['terminated'][0] and not rr['timeout'][0]) for rr in rows))
                    draw.text(
                        (14, 8),
                        f'Hip-A M{step_num} (Isaac Sim 5.1 / SDK URDF) | {stage_name} | t={t_cur:05.2f}s | pitch={rp0[1]:+.1f} deg | fails={fails_so_far}',
                        font=font, fill='white',
                    )
                    draw.text(
                        (14, 38),
                        f'CMD vx={cmd0[0]:+.2f} vy={cmd0[1]:+.2f} wz={cmd0[2]:+.2f}  |  ACT vx={lv0[0]:+.2f} vy={lv0[1]:+.2f} wz={av0[2]:+.2f}  |  EE h={r0["ee_hybrid_cm"][0]:.2f}cm w={r0["ee_world_cm"][0]:.2f}cm orn={r0["ee_orn_deg"][0]:.2f}deg',
                        font=small, fill='#d8f3ff',
                    )
                    draw.text(
                        (14, 68),
                        f'Fz(FR/FL/RR/RL): {fz0[0]:5.1f} / {fz0[1]:5.1f} / {fz0[2]:5.1f} / {fz0[3]:5.1f} N   |   dq: {dq0[0]:+5.1f} / {dq0[1]:+5.1f} / {dq0[2]:+5.1f} / {dq0[3]:+5.1f} rad/s',
                        font=small, fill='#ffe6b3',
                    )
                    draw.text(
                        (14, 98),
                        f'hip(FR/FL/RR/RL): {hq0[0]:+5.1f} / {hq0[1]:+5.1f} / {hq0[2]:+5.1f} / {hq0[3]:+5.1f} deg   |   CYAN=Target EE   ORANGE=Actual EE',
                        font=small, fill='#c5f7c5',
                    )
                    writer.append_data(np.asarray(im))
                    if video_frames in preview_frames:
                        im.save(run / f'preview_{video_frames:04d}.jpg', quality=92)
                    video_frames += 1

                if (step + 1) % 500 == 0:
                    print(f'STEP {step + 1}/{total_steps} elapsed={time.monotonic() - t_start:.1f}s', flush=True)

        if writer is not None:
            writer.close()

        assert len(rows) == total_steps, f'Captured {len(rows)} != {total_steps}'
        D = {k: np.stack([r[k] for r in rows], axis=0) for k in rows[0]}
        for k, arr in D.items():
            if np.issubdtype(arr.dtype, np.floating):
                assert np.isfinite(arr).all(), f'Non-finite values in {k}'
        trace_path = run / 'trace.npz'
        np.savez_compressed(trace_path, **D)

        summary = {
            'plan_id': PLAN_ID,
            'mode': mode,
            'task': task,
            'step': step_num,
            'seed': seed,
            'num_envs': num_envs,
            'steps': total_steps,
            'step_dt': float(u.step_dt),
            'elapsed_s': round(time.monotonic() - t_start, 2),
            'actor_jit': str(actor_jit),
            'actor_sha256': actor_sha,
            'checkpoint_sha256': ckpt_sha,
            'urdf_asset_path': str(cfg.scene.robot.spawn.asset_path),
            'urdf_sha256': sha256_file(cfg.scene.robot.spawn.asset_path),
            'usd_dir': str(cfg.scene.robot.spawn.usd_dir),
            'robot_total_mass_kg': round(total_mass, 6),
            'wrist_mounts_present': wrist_mounts,
            'joint4_limits_rad': [round(j4_lo, 6), round(j4_hi, 6)],
            'wheel_damping': float(cfg.scene.robot.actuators['wheels'].damping),
            'wheel_action_scale': float(cfg.actions.wheel_vel.scale),
            'solver_vel_iters': int(cfg.scene.robot.spawn.articulation_props.solver_velocity_iteration_count),
            'trace_sha256': sha256_file(trace_path),
            'trace_bytes': int(trace_path.stat().st_size),
        }

        if mode == 'eval_stage':
            regimes = {}
            for ri, (rname, *_) in enumerate(UPSTREAM_7_CASES):
                reg_m = analyze_lab_window(D, range(ri * 4, (ri + 1) * 4), 1250, 1500, j4_lo, dt=u.step_dt)
                # Upstream hip comfort outside fraction (>0.25 rad) & RR per-env contact diagnostics
                hips = D['hip_q'][1250:1500, ri * 4:(ri + 1) * 4]
                reg_m['hip_outside_0p25_frac_FR_FL_RR_RL'] = [round(float((np.abs(hips[..., i]) > 0.25).mean()), 4) for i in range(4)]
                if rname == 'U6_turn_0p50':
                    hc = np.linalg.norm(D['wheel_contact_hist_w'][1250:1500, ri * 4:(ri + 1) * 4], axis=-1).max(axis=2) > 1.0
                    reg_m['rr_contact_per_env'] = [round(float(hc[:, e, 2].mean()), 4) for e in range(4)]
                    reg_m['rr_longest_no_contact_s_per_env'] = [_longest_false_run_s(hc[:, e, 2], dt=u.step_dt) for e in range(4)]
                regimes[rname] = reg_m

            ee_mean = float(np.mean([v['ee_hybrid_cm'] for v in regimes.values()]))
            ee_w_mean = float(np.mean([v['ee_world_cm'] for v in regimes.values()]))
            orn_mean = float(np.mean([v['ee_orn_deg'] for v in regimes.values()]))
            fails_sum = int(sum(v['fails_full_ep'] for v in regimes.values()))
            nw_max = float(max(v['non_wheel_contact_rate'] for v in regimes.values()))
            summary['overall_7_regimes'] = {
                'ee_hybrid_cm': round(ee_mean, 3),
                'ee_world_cm': round(ee_w_mean, 3),
                'ee_orn_deg': round(orn_mean, 3),
                'fails': fails_sum,
                'max_non_wheel_contact_rate': round(nw_max, 5),
            }
            summary['regimes'] = regimes
            u0 = regimes['U0_stand_0p60_0p50']
            u6 = regimes['U6_turn_0p50']
            print('HIPA_STAGE_EVAL_SUMMARY', json.dumps({
                'step': step_num,
                'overall': summary['overall_7_regimes'],
                'u0_rot_deg': u0['cum_wheel_rot_deg'],
                'u6_wz': u6['wz_mean'],
                'u6_vx': u6['vx_mean'],
                'u6_rr_hist_contact': u6['hist_contact_gt_1N_frac_FR_FL_RR_RL'][2],
                'u6_hip_mir': u6['hip_mirror_front_rear_deg'],
            }), flush=True)
        else:
            video_path = run / 'sequence60s.mp4'
            assert video_path.is_file(), 'Missing sequence60s.mp4'
            summary['video'] = {
                'file': str(video_path),
                'bytes': int(video_path.stat().st_size),
                'sha256': sha256_file(video_path),
                'frames': video_frames,
                'fps': 25,
                'duration_s': round(video_frames / 25.0, 2),
            }
            summary['windows_all4_envs'] = {
                'full_60s': analyze_lab_window(D, range(num_envs), 0, 3000, j4_lo, dt=u.step_dt),
                'S1_park_0_15s': analyze_lab_window(D, range(num_envs), 0, 750, j4_lo, dt=u.step_dt),
                'S2_fwd_rev_15_30s': analyze_lab_window(D, range(num_envs), 750, 1500, j4_lo, dt=u.step_dt),
                'S3a_turn_inplace_32p0_37p5s': analyze_lab_window(
                    D, range(num_envs), 1600, 1875, j4_lo, dt=u.step_dt, cmd_override=[0.0, 0.0, 0.55]
                ),
                'S3b_arc_right_39p5_45p0s': analyze_lab_window(
                    D, range(num_envs), 1975, 2250, j4_lo, dt=u.step_dt, cmd_override=[0.35, 0.0, -0.45]
                ),
                'S4_park_47p0_60p0s': analyze_lab_window(
                    D, range(num_envs), 2350, 3000, j4_lo, dt=u.step_dt, cmd_override=[0.0, 0.0, 0.0]
                ),
            }
            summary['windows_env0'] = {
                'full_60s': analyze_lab_window(D, [0], 0, 3000, j4_lo, dt=u.step_dt),
                'S3a_turn_inplace_32p0_37p5s': analyze_lab_window(
                    D, [0], 1600, 1875, j4_lo, dt=u.step_dt, cmd_override=[0.0, 0.0, 0.55]
                ),
                'S3b_arc_right_39p5_45p0s': analyze_lab_window(
                    D, [0], 1975, 2250, j4_lo, dt=u.step_dt, cmd_override=[0.35, 0.0, -0.45]
                ),
                'S4_park_47p0_60p0s': analyze_lab_window(
                    D, [0], 2350, 3000, j4_lo, dt=u.step_dt, cmd_override=[0.0, 0.0, 0.0]
                ),
            }
            print('HIPA_SEQ60_SUMMARY', json.dumps({
                'video_frames': video_frames,
                'env0_ee_cm': summary['windows_env0']['full_60s']['ee_hybrid_cm'],
                's3a_wz': summary['windows_all4_envs']['S3a_turn_inplace_32p0_37p5s']['wz_mean'],
                's3a_hip_mir': summary['windows_all4_envs']['S3a_turn_inplace_32p0_37p5s']['hip_mirror_front_rear_deg'],
                's3b_wz': summary['windows_all4_envs']['S3b_arc_right_39p5_45p0s']['wz_mean'],
            }), flush=True)

        write_json(run / 'summary.json', summary)
        env.close()
        status['stage'] = 'complete'
        status['passed'] = True
        status['summary_sha256'] = sha256_file(run / 'summary.json')
        status['peak_torch_cuda_mib'] = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
    except BaseException as exc:
        status['stage'] = 'failed'
        status['error'] = repr(exc)
        status['traceback'] = traceback.format_exc()
        raise
    finally:
        status['disk_root_free_bytes_after'] = shutil.disk_usage('/').free
        status['disk_data_free_bytes_after'] = shutil.disk_usage('/data').free
        write_json(run / 'result.json', status)
        app.close()


if __name__ == '__main__':
    main()
