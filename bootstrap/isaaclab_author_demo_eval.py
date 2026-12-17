#!/usr/bin/env python3
"""Native Isaac Lab (PhysX 5) zero-training recorder & telemetry verifier for author's record_50k.py (48s) and sim_demo.py (60s) trajectories."""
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

from bootstrap.isaaclab_bringup_common import (
    LEGS,
    analyze_lab_window,
    kit_args_from_env,
    sha256_file,
    write_json,
)

PLAN_ID = 'a2wz1-isaaclab-hipa-m10k-author-demo-20261204'
EXPECTED_ACTOR_SHA256 = '8846aea4b18668f468cb810104b5dc6b2bcd571c0b79f2173688c249091cd27e'

# Trajectory 1: verbatim upstream reproduction/record_50k.py PHASES (6 x 8.0 s = 48.0 s)
RECORD48_PHASE_SECONDS = 8.0
RECORD48_PHASES = [
    ('P1_FORWARD_0_8s',       '1/6 FORWARD',       (1.0, 0.0, 0.0),    0.0,  8.0),
    ('P2_SIDE_POS_Y_8_16s',   '2/6 SIDE +Y',       (0.0, 0.2, 0.0),    8.0, 16.0),
    ('P3_SIDE_NEG_Y_16_24s',  '3/6 SIDE -Y',       (0.0, -0.2, 0.0),  16.0, 24.0),
    ('P4_TURN_POS_YAW_24_32s','4/6 TURN +YAW',     (0.0, 0.0, 0.5),   24.0, 32.0),
    ('P5_TURN_NEG_YAW_32_40s','5/6 TURN -YAW',     (0.0, 0.0, -0.5),  32.0, 40.0),
    ('P6_FWD_SIDE_TURN_40_48s','6/6 FWD+SIDE+TURN',(0.6, 0.15, 0.35), 40.0, 48.0),
]

RECORD48_KEYFRAMES = {
    100:  'record48_P1_forward_04s.jpg',
    300:  'record48_P2_side_pos_y_12s.jpg',
    500:  'record48_P3_side_neg_y_20s.jpg',
    700:  'record48_P4_turn_pos_yaw_28s.jpg',
    900:  'record48_P5_turn_neg_yaw_36s.jpg',
    1100: 'record48_P6_fwd_side_turn_44s.jpg',
}

# Trajectory 2: verbatim upstream deployment/ppo10k/a2w_deploy/sim_demo.py + deploy.json mapped into native Isaac Lab policy mode
# Initial 0-5s holds ee_home=[0.6, 0.0, 0.5, 1, 0, 0, 0] in policy mode (aligning t=5..60s 1:1 with sim_demo.py timestamps).
SIMDEMO60_PHASE_BOUNDS = [
    ('P0_stand_home_0_5s',          'P0: Stand settle / home',        0.0,  5.0),
    ('P1_roll_pos0p30_5_10s',       'P1: Roll +0.30 rad',             5.0, 10.0),
    ('P2_pitch_neg0p25_10_15s',     'P2: Pitch -0.25 rad',           10.0, 15.0),
    ('P3_yaw_pos0p25_xyz_15_20s',   'P3: Yaw +0.25 + XYZ',           15.0, 20.0),
    ('P4_near_reach_dx_m0p30_20_25s','P4: Near reach dx=-0.30',      20.0, 25.0),
    ('P5_fwd_turn_0p30_0p15_25_30s','P5: Forward + turn (0.30,0.15)',25.0, 30.0),
    ('P6_home_settle_30_35s',       'P6: Return home / settle',      30.0, 35.0),
    ('P7_vr_6d_ee_35_45s',          'P7: Continuous 6D EE (VR)',     35.0, 45.0),
    ('P8_vr_6d_ee_arc_45_55s',      'P8: 6D EE + mobile arc (VR)',   45.0, 55.0),
    ('P9_release_home_55_60s',      'P9: Release / return home',     55.0, 60.0),
]

SIMDEMO60_KEYFRAMES = {
    200:  'simdemo60_P1_roll_pos0p30_08s.jpg',
    450:  'simdemo60_P3_yaw_xyz_18s.jpg',
    575:  'simdemo60_P4_near_reach_23s.jpg',
    700:  'simdemo60_P5_fwd_turn_28s.jpg',
    1000: 'simdemo60_P7_vr_6d_ee_40s.jpg',
    1180: 'simdemo60_P8_vr_arc_right_47p2s.jpg',
    1295: 'simdemo60_P8_vr_arc_left_51p8s.jpg',
}


def euler_xyz_to_quat_wxyz(r: float, p: float, y: float):
    """Extrinsic XYZ (= Rz(y) @ Ry(p) @ Rx(r)) matching scipy Rotation.from_euler('xyz', [r, p, y]), quat_unique w>=0."""
    cr, sr = math.cos(0.5 * r), math.sin(0.5 * r)
    cp, sp = math.cos(0.5 * p), math.sin(0.5 * p)
    cy, sy = math.cos(0.5 * y), math.sin(0.5 * y)
    qw = cy * cp * cr + sy * sp * sr
    qx = cy * cp * sr - sy * sp * cr
    qy = cy * sp * cr + sy * cp * sr
    qz = sy * cp * cr - cy * sp * sr
    if qw < 0.0:
        qw, qx, qy, qz = -qw, -qx, -qy, -qz
    return (qw, qx, qy, qz)


def simdemo60_targets(t: float):
    """Exact mapping of upstream deployment/ppo10k/a2w_deploy/sim_demo.py + deploy.json at time t (seconds)."""
    ee_home = (0.6, 0.0, 0.5)
    t_eff = max(float(t), 0.0)
    if t_eff < 5.0 - 1e-9:
        key, label = SIMDEMO60_PHASE_BOUNDS[0][0], SIMDEMO60_PHASE_BOUNDS[0][1]
        vel, pos, rpy = (0.0, 0.0, 0.0), ee_home, (0.0, 0.0, 0.0)
    elif t_eff < 10.0 - 1e-9:
        key, label = SIMDEMO60_PHASE_BOUNDS[1][0], SIMDEMO60_PHASE_BOUNDS[1][1]
        vel, pos, rpy = (0.0, 0.0, 0.0), ee_home, (0.30, 0.0, 0.0)
    elif t_eff < 15.0 - 1e-9:
        key, label = SIMDEMO60_PHASE_BOUNDS[2][0], SIMDEMO60_PHASE_BOUNDS[2][1]
        vel, pos, rpy = (0.0, 0.0, 0.0), ee_home, (0.0, -0.25, 0.0)
    elif t_eff < 20.0 - 1e-9:
        key, label = SIMDEMO60_PHASE_BOUNDS[3][0], SIMDEMO60_PHASE_BOUNDS[3][1]
        # EVENTS[750] = 'h55555jjjjjjjjuuuuuu' -> yaw=+0.25, dy=+0.08, dz=+0.06
        vel, pos, rpy = (0.0, 0.0, 0.0), (0.6, 0.08, 0.56), (0.0, 0.0, 0.25)
    elif t_eff < 25.0 - 1e-9:
        key, label = SIMDEMO60_PHASE_BOUNDS[4][0], SIMDEMO60_PHASE_BOUNDS[4][1]
        # EVENTS[1000] = 'h' + 'k'*30 + 'j'*10 + 'u'*5 -> dx=-0.30, dy=+0.10, dz=+0.05
        vel, pos, rpy = (0.0, 0.0, 0.0), (0.30, 0.10, 0.55), (0.0, 0.0, 0.0)
    elif t_eff < 30.0 - 1e-9:
        key, label = SIMDEMO60_PHASE_BOUNDS[5][0], SIMDEMO60_PHASE_BOUNDS[5][1]
        # EVENTS[1250] = 'hwwwwwwqqq' -> vx=+0.30, wz=+0.15
        vel, pos, rpy = (0.30, 0.0, 0.15), ee_home, (0.0, 0.0, 0.0)
    elif t_eff < 35.0 - 1e-9:
        key, label = SIMDEMO60_PHASE_BOUNDS[6][0], SIMDEMO60_PHASE_BOUNDS[6][1]
        vel, pos, rpy = (0.0, 0.0, 0.0), ee_home, (0.0, 0.0, 0.0)
    elif t_eff < 45.0 - 1e-9:
        key, label = SIMDEMO60_PHASE_BOUNDS[7][0], SIMDEMO60_PHASE_BOUNDS[7][1]
        u = t_eff - 35.0
        pos = (
            0.6 + 0.12 * math.sin(0.55 * u),
            0.09 * math.sin(0.7 * u),
            0.5 + 0.08 * math.sin(0.4 * u),
        )
        rpy = (
            0.30 * math.sin(0.65 * u),
            -0.25 * math.sin(0.5 * u),
            0.20 * math.sin(0.4 * u),
        )
        vel = (0.0, 0.0, 0.0)
    elif t_eff < 55.0 - 1e-9:
        key, label = SIMDEMO60_PHASE_BOUNDS[8][0], SIMDEMO60_PHASE_BOUNDS[8][1]
        u = t_eff - 35.0
        v = t_eff - 45.0
        pos = (
            0.6 + 0.12 * math.sin(0.55 * u),
            0.09 * math.sin(0.7 * u),
            0.5 + 0.08 * math.sin(0.4 * u),
        )
        rpy = (
            0.30 * math.sin(0.65 * u),
            -0.25 * math.sin(0.5 * u),
            0.20 * math.sin(0.4 * u),
        )
        # deploy.json: vr_vx=0.8, vr_yaw=1.0; left axisY=0.30 -> vx=+0.24, axisX=0.18*sin(0.7*v) -> wz=-0.18*sin(0.7*v)
        vel = (0.24, 0.0, -0.18 * math.sin(0.7 * v))
    else:
        key, label = SIMDEMO60_PHASE_BOUNDS[9][0], SIMDEMO60_PHASE_BOUNDS[9][1]
        vel, pos, rpy = (0.0, 0.0, 0.0), ee_home, (0.0, 0.0, 0.0)

    q = euler_xyz_to_quat_wxyz(*rpy)
    pose7 = (pos[0], pos[1], pos[2], q[0], q[1], q[2], q[3])
    return key, label, vel, pose7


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


def _augment_window(D, win_dict, step_lo: int, step_hi: int, dt: float = 0.02):
    """Attach hip > 0.25 rad fraction and per-leg longest no-contact duration to a window dict."""
    import numpy as np
    steps = D['step']
    win = (steps >= step_lo) & (steps < step_hi)
    hips = D['hip_q'][win][:, [0]]
    win_dict['hip_outside_0p25_frac_FR_FL_RR_RL'] = [
        round(float((np.abs(hips[..., i]) > 0.25).mean()), 4) for i in range(4)
    ]
    fz = D['wheel_contact_w'][win][:, 0, :, 2]  # (T, 4)
    hc = np.linalg.norm(D['wheel_contact_hist_w'][win][:, 0], axis=-1).max(axis=1) > 1.0  # (T, 4)
    win_dict['fz_lt_1N_longest_s_FR_FL_RR_RL'] = [_longest_false_run_s(fz[:, i] >= 1.0, dt=dt) for i in range(4)]
    win_dict['hist_no_contact_longest_s_FR_FL_RR_RL'] = [_longest_false_run_s(hc[:, i], dt=dt) for i in range(4)]
    return win_dict


def main():
    run = Path(os.environ['UNIFP_RUN'])
    mode = os.environ['UNIFP_MODE']
    seed = int(os.environ['UNIFP_SEED'])
    actor_jit = Path(os.environ['UNIFP_ACTOR_JIT']).resolve(strict=True)
    usd_dir = Path(os.environ['UNIFP_USD_DIR']).resolve(strict=True)
    a2w_root = Path(os.environ['UNIFP_A2W_WBC_ROOT'])
    kit_args = kit_args_from_env()

    assert mode in ('record48', 'simdemo60'), f'Unsupported mode: {mode}'
    actor_sha = sha256_file(actor_jit)
    assert actor_sha == EXPECTED_ACTOR_SHA256, (
        f'Actor JIT SHA256 mismatch: {actor_sha} != {EXPECTED_ACTOR_SHA256}'
    )

    video_filename = 'author_record48s.mp4' if mode == 'record48' else 'author_simdemo60s.mp4'
    status = {
        'plan_id': PLAN_ID,
        'mode': mode,
        'seed': seed,
        'actor_jit': str(actor_jit),
        'actor_sha256': actor_sha,
        'usd_dir': str(usd_dir),
        'video_filename': video_filename,
        'stage': 'starting',
        'passed': False,
        'disk_root_free_bytes_before': shutil.disk_usage('/').free,
    }
    write_json(run / 'result.json', status)

    from isaaclab.app import AppLauncher
    ap = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(ap)
    launch_cli = ['--headless', '--device', 'cuda:0', '--kit_args', kit_args, '--enable_cameras']
    app_args = ap.parse_args(launch_cli)
    app = AppLauncher(app_args).app

    try:
        import gymnasium as gym
        import imageio.v2 as imageio
        import numpy as np
        import torch
        from PIL import Image, ImageDraw, ImageFont
        import isaaclab.sim as sim_utils
        from isaaclab.envs.mdp.commands import UniformVelocityCommand
        from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
        from isaaclab.utils.io import dump_yaml
        from isaaclab.utils.math import (
            quat_apply,
            quat_apply_inverse,
            quat_error_magnitude,
            quat_mul,
        )
        from isaaclab_tasks.utils import parse_env_cfg
        import LeggedManip_Lab.tasks  # noqa: F401
        from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.mdp.pose_command_wbc import UniformPoseWBCCommand

        sys.path.insert(0, str(a2w_root / 'reproduction/hip_a'))
        from hip_schemes import apply_hip_scheme

        torch.set_num_threads(2)
        task = 'A2W-Z1-WBC-WheelV2-Precision-Play'
        num_envs = 1

        if mode == 'record48':
            total_steps = 2400    # 48.0 s at 50 Hz
            episode_len_s = 60.0
            keyframe_map = RECORD48_KEYFRAMES

            class Record48VelocityCommand(UniformVelocityCommand):
                def _update_command(self):
                    super()._update_command()
                    t = self._env.common_step_counter * self._env.step_dt
                    p_idx = min(int((t + 1e-8) / RECORD48_PHASE_SECONDS), len(RECORD48_PHASES) - 1)
                    self.vel_command_b[:] = torch.tensor(RECORD48_PHASES[p_idx][2], device=self.device, dtype=torch.float32)

                def _resample_command(self, env_ids):
                    super()._resample_command(env_ids)
                    self._update_command()

            cfg = parse_env_cfg(task, device='cuda:0', num_envs=num_envs)
            cfg.seed = seed
            apply_hip_scheme(cfg, 'a')
            # Match reproduction/record_50k.py standard EE sampling range
            for r in (cfg.commands.ee_pose.ranges, cfg.commands.ee_pose.limit_ranges):
                r.pos_x = (0.55, 0.85)
            cfg.commands.base_velocity.class_type = Record48VelocityCommand
        else:
            total_steps = 3000    # 60.0 s at 50 Hz
            episode_len_s = 65.0
            keyframe_map = SIMDEMO60_KEYFRAMES

            class SimDemo60PoseCommand(UniformPoseWBCCommand):
                def _resample_command(self, env_ids):
                    self._update_command()

                def _update_command(self):
                    t = self._env.common_step_counter * self._env.step_dt
                    _, _, _, pose7 = simdemo60_targets(t)
                    self.pose_command[:] = torch.tensor(pose7, device=self.device, dtype=torch.float32)

            class SimDemo60VelocityCommand(UniformVelocityCommand):
                def _resample_command(self, env_ids):
                    self._update_command()

                def _update_command(self):
                    t = self._env.common_step_counter * self._env.step_dt
                    _, _, vel3, _ = simdemo60_targets(t)
                    self.vel_command_b[:] = torch.tensor(vel3, device=self.device, dtype=torch.float32)

            cfg = parse_env_cfg(task, device='cuda:0', num_envs=num_envs)
            cfg.seed = seed
            apply_hip_scheme(cfg, 'a')
            cfg.commands.ee_pose.class_type = SimDemo60PoseCommand
            cfg.commands.base_velocity.class_type = SimDemo60VelocityCommand

        cfg.commands.ee_pose.debug_vis = False
        cfg.commands.base_velocity.debug_vis = False
        cfg.commands.base_velocity.rel_standing_envs = 0.0
        cfg.commands.base_velocity.heading_command = False
        cfg.scene.terrain.visual_material = None
        cfg.scene.sky_light.spawn.texture_file = None
        cfg.scene.robot.spawn.usd_dir = str(usd_dir)
        cfg.episode_length_s = episode_len_s
        cfg.viewer.resolution = (1280, 720)
        cfg.log_dir = str(run)

        dump_yaml(str(run / 'env.yaml'), cfg)

        env = gym.make(task, cfg=cfg, render_mode='rgb_array')
        u = env.unwrapped
        assert u.num_envs == 1 and u.action_manager.total_action_dim == 22

        robot = u.scene['robot']
        pose = u.command_manager.get_term('ee_pose')
        sensor = u.scene['contact_forces']

        # Strictly verify 5d1555f default SDK limits URDF (no wrist camera mounts, joint4=[-1.518436, +1.518436])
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
            t_cmd = step_counter * u.step_dt
            ee = robot.data.body_pos_w[:, pose.body_idx]
            link = robot.data.body_pos_w[:, pose.link0_idx]
            lq = robot.data.body_quat_w[:, pose.link0_idx]
            ee_cmd = pose.command
            vel_cmd = u.command_manager.get_command('base_velocity')

            # Strict command alignment assertions
            if mode == 'record48':
                p_idx = min(int((t_cmd + 1e-8) / RECORD48_PHASE_SECONDS), len(RECORD48_PHASES) - 1)
                exp_v = vel_cmd.new_tensor(RECORD48_PHASES[p_idx][2]).expand_as(vel_cmd)
                assert torch.allclose(vel_cmd, exp_v, atol=1e-5), f'record48 vel mismatch at step {step_counter}'
            else:
                _, _, exp_vel, exp_pose7 = simdemo60_targets(t_cmd)
                exp_v = vel_cmd.new_tensor(exp_vel).expand_as(vel_cmd)
                exp_p = ee_cmd.new_tensor(exp_pose7).expand_as(ee_cmd)
                assert torch.allclose(vel_cmd, exp_v, atol=1e-5), f'simdemo60 vel mismatch at step {step_counter}'
                assert torch.allclose(ee_cmd, exp_p, atol=1e-5), f'simdemo60 pose mismatch at step {step_counter}'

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
                'vel_command': vel_cmd,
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

        video_path = run / video_filename
        writer = imageio.get_writer(
            str(video_path), fps=25, codec='libx264', quality=8, macro_block_size=1
        )
        try:
            font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 20)
            small = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf', 16)
        except Exception:
            font = ImageFont.load_default()
            small = font

        obs, _ = env.reset(seed=seed)
        assert u.common_step_counter == 0, f'Expected common_step_counter==0 after reset, got {u.common_step_counter}'
        rows.clear()
        step_counter = 0

        video_frames = 0
        saved_keyframes = []
        t_start = time.monotonic()
        mode_tag = 'Author Record48s' if mode == 'record48' else 'Author SimDemo60s'

        with torch.inference_mode():
            for step in range(total_steps):
                actions = actor(obs['policy'])
                if not torch.isfinite(actions).all():
                    raise RuntimeError(f'Nonfinite actor actions at step {step}')
                obs, _, _, _, _ = env.step(actions)

                if step % 2 == 0:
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
                    t_cmd = step * u.step_dt
                    if mode == 'record48':
                        p_idx = min(int((t_cmd + 1e-8) / RECORD48_PHASE_SECONDS), len(RECORD48_PHASES) - 1)
                        stage_label = RECORD48_PHASES[p_idx][1]
                    else:
                        _, stage_label, _, _ = simdemo60_targets(t_cmd)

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
                        f'Hip-A M10000 ({mode_tag}) | {stage_label} | t={t_cur:05.2f}s | pitch={rp0[1]:+.1f} deg | fails={fails_so_far}',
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
                    if video_frames in keyframe_map:
                        kf_name = keyframe_map[video_frames]
                        kf_path = run / kf_name
                        im.save(kf_path, quality=92)
                        saved_keyframes.append({
                            'frame': video_frames,
                            'time_s': round(t_cur, 2),
                            'stage': stage_label,
                            'file': kf_name,
                            'sha256': sha256_file(kf_path),
                        })
                    video_frames += 1

                if (step + 1) % 500 == 0:
                    print(f'STEP {step + 1}/{total_steps} elapsed={time.monotonic() - t_start:.1f}s', flush=True)

        writer.close()

        assert len(rows) == total_steps, f'Captured {len(rows)} != {total_steps}'
        D = {k: np.stack([r[k] for r in rows], axis=0) for k in rows[0]}
        for k, arr in D.items():
            if np.issubdtype(arr.dtype, np.floating):
                assert np.isfinite(arr).all(), f'Non-finite values in {k}'
        trace_path = run / 'trace.npz'
        np.savez_compressed(trace_path, **D)

        # Build per-phase + full-run telemetry
        full_metrics = _augment_window(D, analyze_lab_window(D, [0], 0, total_steps, j4_lo, dt=u.step_dt), 0, total_steps, dt=u.step_dt)
        phases_metrics = {}
        if mode == 'record48':
            for p_key, p_label, p_cmd, t0, t1 in RECORD48_PHASES:
                s0 = round(t0 / u.step_dt)
                s1 = round(t1 / u.step_dt)
                wm = _augment_window(D, analyze_lab_window(D, [0], s0, s1, j4_lo, dt=u.step_dt), s0, s1, dt=u.step_dt)
                wm['label'] = p_label
                wm['start_s'] = t0
                wm['end_s'] = t1
                wm['cmd_vx_vy_wz'] = list(p_cmd)
                phases_metrics[p_key] = wm
        else:
            for p_key, p_label, t0, t1 in SIMDEMO60_PHASE_BOUNDS:
                s0 = round(t0 / u.step_dt)
                s1 = round(t1 / u.step_dt)
                wm = _augment_window(D, analyze_lab_window(D, [0], s0, s1, j4_lo, dt=u.step_dt), s0, s1, dt=u.step_dt)
                wm['label'] = p_label
                wm['start_s'] = t0
                wm['end_s'] = t1
                cmd_slice = D['vel_command'][s0:s1, 0]
                wm['cmd_vx_vy_wz_mean'] = [round(float(cmd_slice[:, c].mean()), 4) for c in range(3)]
                phases_metrics[p_key] = wm

        summary = {
            'plan_id': PLAN_ID,
            'mode': mode,
            'task': task,
            'seed': seed,
            'num_envs': num_envs,
            'steps': total_steps,
            'step_dt': float(u.step_dt),
            'duration_s': round(total_steps * u.step_dt, 2),
            'elapsed_s': round(time.monotonic() - t_start, 2),
            'actor_jit': str(actor_jit),
            'actor_sha256': actor_sha,
            'urdf_asset_path': str(cfg.scene.robot.spawn.asset_path),
            'urdf_sha256': sha256_file(cfg.scene.robot.spawn.asset_path),
            'usd_dir': str(cfg.scene.robot.spawn.usd_dir),
            'robot_total_mass_kg': round(total_mass, 6),
            'wrist_mounts_present': wrist_mounts,
            'joint4_limits_rad': [round(j4_lo, 6), round(j4_hi, 6)],
            'ee_pos_x_range': list(cfg.commands.ee_pose.ranges.pos_x) if mode == 'record48' else None,
            'video': {
                'file': str(video_path),
                'filename': video_filename,
                'bytes': int(video_path.stat().st_size),
                'sha256': sha256_file(video_path),
                'frames': video_frames,
                'fps': 25,
                'duration_s': round(video_frames / 25.0, 2),
            },
            'keyframes': saved_keyframes,
            'trace': {
                'file': str(trace_path),
                'bytes': int(trace_path.stat().st_size),
                'sha256': sha256_file(trace_path),
            },
            'full_run': full_metrics,
            'phases': phases_metrics,
        }
        write_json(run / 'summary.json', summary)
        print('AUTHOR_DEMO_SUMMARY', json.dumps({
            'mode': mode,
            'video_frames': video_frames,
            'ee_hybrid_cm': full_metrics['ee_hybrid_cm'],
            'ee_orn_deg': full_metrics['ee_orn_deg'],
            'fails': full_metrics['fails_full_ep'],
            'fz_lt_1N': full_metrics['fz_lt_1N_frac_FR_FL_RR_RL'],
            'hip_mir': full_metrics['hip_mirror_front_rear_deg'],
        }), flush=True)

        env.close()
        status['stage'] = 'complete'
        status['passed'] = True
        status['summary_sha256'] = sha256_file(run / 'summary.json')
        status['video_sha256'] = summary['video']['sha256']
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
