#!/usr/bin/env python3
"""Isaac Gym 1.0rc3 zero-training author-demo (record_50k.py 48s & sim_demo.py 60s) recorder & telemetry verifier for TurnParity M10000."""
# IMPORTANT: import isaacgym before torch!
import isaacgym
import legged_gym.envs  # noqa: F401
from isaacgym import gymapi, gymutil

from collections import deque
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

import imageio.v2 as imageio
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from bootstrap.full_task_utils import finite_tree, model_hash
from bootstrap.hipa_turn_eval import _project_world_to_pixel
from bootstrap.isaaclab_author_demo_eval import (
    RECORD48_KEYFRAMES,
    RECORD48_PHASES,
    RECORD48_PHASE_SECONDS,
    SIMDEMO60_KEYFRAMES,
    SIMDEMO60_PHASE_BOUNDS,
    _augment_window,
    simdemo60_targets,
)
from bootstrap.isaaclab_bringup_common import (
    LEGS,
    analyze_lab_window,
    sha256_file,
    write_json,
)
from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.b2_gym_learn.rsl_rl_source import SourceRunner
from legged_gym.envs.a2w.hipa_turn_config import A2WHipATurnCfg, A2WHipATurnTrainCfg
from legged_gym.envs.a2w.hipa_turn_task import A2WHipATurnTask
from legged_gym.utils import class_to_dict

PLAN_ID = 'a2wz1-gym-turnparity-m10k-author-demo-20261204'
EXPECTED_CKPT_SHA256 = '9dd20c6ac3d3d79b012aeea00d2259b501f78acb5346236f712be935ff20f0b4'
EXPECTED_LAB_TRACE_SHA256 = 'ddb4af16c735cd9873c7c1fd73ed517077fa01e64c00e3e6afa4be518f8a91b9'


def _wxyz_to_xyzw_posw(q_wxyz):
    w, x, y, z = float(q_wxyz[0]), float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3])
    if w < 0.0:
        w, x, y, z = -w, -x, -y, -z
    return (x, y, z, w)


def build_nominal_nodr_env(seed, episode_length_s):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    cfg = A2WHipATurnCfg()
    cfg.env.num_envs = 1
    cfg.seed = seed
    cfg.env.episode_length_s = float(episode_length_s)
    cfg.env.teleop_mode = True
    cfg.noise.add_noise = False
    cfg.domain_rand.push_robots = False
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

    train = A2WHipATurnTrainCfg()
    train.seed = seed

    sim = gymapi.SimParams()
    gymutil.parse_sim_config(class_to_dict(cfg.sim), sim)
    sim.use_gpu_pipeline = True
    sim.physx.use_gpu = True
    sim.physx.num_threads = 2

    env = A2WHipATurnTask(cfg, sim, gymapi.SIM_PHYSX, 'cuda:0', True)
    assert Path(sys.modules[type(env).__module__].__file__).resolve() == CODE / 'legged_gym/envs/a2w/hipa_turn_task.py'
    assert env.cfg.terrain.mesh_type == 'plane' and env.terrain is None
    assert env.cfg.asset.self_collisions == 1 and env.cfg.asset.replace_cylinder_with_capsule is False
    assert env.cfg.asset.collapse_fixed_joints is False and float(env.cfg.asset.thickness) == 0.0
    assert env.cfg.asset.terminate_after_contacts_on == ['base_link']
    assert env.sim_params.physx.num_velocity_iterations == 2
    assert env.num_dofs == 22 and env.num_bodies == 32 and env.num_actor_obs == 234 and env.num_privileged_obs == 114
    assert env.add_noise is False
    return env, train


def main():
    run = Path(os.environ['UNIFP_RUN'])
    demo_mode = os.environ['UNIFP_DEMO_MODE']
    seed = int(os.environ['UNIFP_SEED'])
    ckpt_path = Path(os.environ['UNIFP_RESUME_CHECKPOINT']).resolve(strict=True)
    assert demo_mode in ('record48', 'simdemo60'), 'Unsupported demo mode: ' + demo_mode

    ckpt_sha = sha256_file(ckpt_path)
    assert ckpt_sha == EXPECTED_CKPT_SHA256, 'Checkpoint SHA256 mismatch: ' + ckpt_sha

    video_filename = 'author_record48s.mp4' if demo_mode == 'record48' else 'author_simdemo60s.mp4'
    status = {
        'plan_id': PLAN_ID,
        'mode': demo_mode,
        'seed': seed,
        'checkpoint': str(ckpt_path),
        'checkpoint_sha256': ckpt_sha,
        'video_filename': video_filename,
        'stage': 'starting',
        'passed': False,
        'disk_root_free_bytes_before': shutil.disk_usage('/').free,
    }
    write_json(run / 'result.json', status)

    def interrupted(signum, frame):
        raise InterruptedError('Interrupted by signal %d' % signum)

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)

    env = None
    writer = None
    t_start = time.monotonic()

    try:
        lab_trace_info = None
        if demo_mode == 'record48':
            total_steps = 2400
            episode_len_s = 60.0
            keyframe_map = RECORD48_KEYFRAMES
            lab_trace_path = Path(os.environ['UNIFP_LAB_RECORD48_TRACE']).resolve(strict=True)
            lab_trace_sha = sha256_file(lab_trace_path)
            assert lab_trace_sha == EXPECTED_LAB_TRACE_SHA256, 'Lab trace SHA256 mismatch: ' + lab_trace_sha
            lab_npz = np.load(lab_trace_path)
            lab_ee_cmd = lab_npz['ee_command'][:, 0, :].astype(np.float32)    # (2400, 7): [x_l0, y_l0, z_w, qw, qx, qy, qz]
            lab_vel_cmd = lab_npz['vel_command'][:, 0, :].astype(np.float32)  # (2400, 3)
            assert lab_ee_cmd.shape == (2400, 7), lab_ee_cmd.shape
            assert lab_vel_cmd.shape == (2400, 3), lab_vel_cmd.shape
            # Verify Lab vel_command aligns 100% with RECORD48_PHASES
            for i in range(2400):
                p_idx = min(int((i * 0.02 + 1e-8) / RECORD48_PHASE_SECONDS), len(RECORD48_PHASES) - 1)
                assert np.allclose(lab_vel_cmd[i], RECORD48_PHASES[p_idx][2], atol=1e-5), (i, lab_vel_cmd[i])
            lab_ee_quat_xyzw = np.empty((2400, 4), dtype=np.float32)
            for i in range(2400):
                lab_ee_quat_xyzw[i] = _wxyz_to_xyzw_posw(lab_ee_cmd[i, 3:7])
            lab_trace_info = {
                'server_path': str(lab_trace_path),
                'sha256': lab_trace_sha,
                'steps_loaded': 2400,
                'pos_frame_conversion': 'identical [x_link0, y_link0, z_world] (zero transform)',
                'quat_order_conversion': 'Isaac Lab [qw, qx, qy, qz] (qw>=0) -> Isaac Gym [qx, qy, qz, qw] (qw>=0)',
                'vel_command_exact_match_record48_phases': True,
            }
        else:
            total_steps = 3000
            episode_len_s = 65.0
            keyframe_map = SIMDEMO60_KEYFRAMES
            lab_ee_cmd = None
            lab_ee_quat_xyzw = None

        env, train = build_nominal_nodr_env(seed=seed, episode_length_s=episode_len_s)
        env.low_speed_wheel_ramp = 1.0

        # Exact command injection
        if demo_mode == 'record48':
            ee_pos_t = torch.from_numpy(lab_ee_cmd[:, :3]).to(env.device)
            ee_q_t = torch.from_numpy(lab_ee_quat_xyzw).to(env.device)
            vel_t = torch.from_numpy(lab_vel_cmd).to(env.device)

            def _override(e, step_idx):
                idx = min(int(step_idx), total_steps - 1)
                e.commands[:, :3] = vel_t[idx]
                e.ee_goal_hybrid[:] = ee_pos_t[idx]
                e.ee_goal_orn_local_quat[:] = ee_q_t[idx]
        else:
            def _override(e, step_idx):
                idx = min(int(step_idx), total_steps - 1)
                _, _, vel3, pose7 = simdemo60_targets(idx * 0.02)
                q_xyzw = _wxyz_to_xyzw_posw(pose7[3:7])
                e.commands[:, :3] = torch.tensor(vel3, dtype=torch.float32, device=e.device)
                e.ee_goal_hybrid[:] = torch.tensor(pose7[:3], dtype=torch.float32, device=e.device)
                e.ee_goal_orn_local_quat[:] = torch.tensor(q_xyzw, dtype=torch.float32, device=e.device)

        env.set_command_override_fn(_override)
        obs = env.reset_all_and_fill_obs()

        # Coordinate frame check: confirm base_link and link00 have identical orientation (angle < 0.1 deg)
        _, link0_q = env._get_link0_pose()
        dot_bl = float(torch.clamp(torch.abs((env.base_quat[0] * link0_q[0]).sum()), 0.0, 1.0).item())
        base_link0_angle_deg = round(math.degrees(2.0 * math.acos(dot_bl)), 5)
        assert base_link0_angle_deg < 0.1, 'base_quat vs link0_quat angle too large: %f deg' % base_link0_angle_deg

        # Load read-only checkpoint
        runner = SourceRunner(env, class_to_dict(train), device=env.device)
        cp = torch.load(str(ckpt_path), map_location='cpu')
        runner.load(str(ckpt_path), load_optimizer=False)
        policy = runner.get_inference_policy()
        before_ac_hash = model_hash(runner.alg.actor_critic)

        # Explicit FR, FL, RR, RL index maps
        dof_names = list(env.dof_names)
        hip_idx = [dof_names.index('%s_hip_joint' % l) for l in LEGS]
        thigh_idx = [dof_names.index('%s_thigh_joint' % l) for l in LEGS]
        calf_idx = [dof_names.index('%s_calf_joint' % l) for l in LEGS]
        wi_idx = [dof_names.index('%s_wheel_joint' % l) for l in LEGS]
        j4_idx = dof_names.index('joint4')
        j4_lo = float(env.hard_lower[j4_idx].item())
        j4_hi = float(env.hard_upper[j4_idx].item())

        wi_env_list = [int(x) for x in env.wi.cpu().numpy().tolist()]
        wt_order = [wi_env_list.index(i) for i in wi_idx]

        wheel_body_names = [
            next(name for name, i in env.body_names_to_idx.items() if i == int(idx))
            for idx in env.feet_indices
        ]
        wb_order = [wheel_body_names.index('%s_wheel' % l) for l in LEGS]

        urdf_path = Path(env.cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR)).resolve()
        env0_sample = env.randomization_samples[0]
        assert abs(env0_sample['effective_combined_friction'] - 0.85) < 1e-6, env0_sample['effective_combined_friction']
        assert abs(env0_sample['effective_combined_restitution'] - 0.0) < 1e-6, env0_sample['effective_combined_restitution']

        eff_cfg = {
            'plan_id': PLAN_ID,
            'mode': demo_mode,
            'seed': seed,
            'num_envs': 1,
            'steps': total_steps,
            'dt': float(env.dt),
            'episode_length_s': float(episode_len_s),
            'checkpoint': str(ckpt_path),
            'checkpoint_sha256': ckpt_sha,
            'checkpoint_iteration': cp.get('iter'),
            'urdf_path': str(urdf_path),
            'urdf_sha256': sha256_file(urdf_path),
            'nominal_total_mass_kg': round(float(env.nominal_total_mass_kg), 6),
            'env0_actual_total_mass_kg': round(float(sum(env0_sample['actual_mass'])), 6),
            'env0_effective_friction': env0_sample['effective_combined_friction'],
            'env0_effective_restitution': env0_sample['effective_combined_restitution'],
            'env0_kp': [round(float(x), 4) for x in env.p_gains.cpu().numpy().tolist()],
            'env0_kd': [round(float(x), 4) for x in env.d_gains.cpu().numpy().tolist()],
            'dof_names': dof_names,
            'body_names': list(env.body_names),
            'joint4_limits_rad': [round(j4_lo, 6), round(j4_hi, 6)],
            'wrist_mounts_present': [b for b in env.body_names if 'wrist' in b and 'mount' in b],
            'domain_rand_all_off': True,
            'add_noise': bool(env.add_noise),
            'env0_init_yaw_rad': 0.0,
            'physics_material_audit': env.physics_material_audit,
            'physx_audit': env.physx_audit,
            'base_link_vs_link00_angle_deg': base_link0_angle_deg,
            'lab_record48_trace_reuse': lab_trace_info,
            'camera_spec': {
                'mode': 'close_yaw_following_front_right_3_4_view',
                'offset_body_m': [1.75, -1.75, 0.92],
                'lookat_body_m': [0.15, 0.0, 0.14],
                'resolution': [1280, 720],
                'fps': 25,
            },
            'hist_contact_definition': '3-step rolling max ||F_wheel|| > 1.0 N (matching Isaac Lab ContactSensor history_length=3)',
        }
        write_json(run / 'effective-config.json', eff_cfg)

        # Camera + video writer
        cam_props = gymapi.CameraProperties()
        cam_props.width = 1280
        cam_props.height = 720
        cam = env.gym.create_camera_sensor(env.envs[0], cam_props)
        assert cam >= 0, 'Failed to create Isaac Gym Vulkan camera sensor'

        video_path = run / video_filename
        writer = imageio.get_writer(
            str(video_path), fps=25, codec='libx264', quality=8, macro_block_size=1
        )
        font_path = str(Path(matplotlib.get_data_path()) / 'fonts/ttf/DejaVuSans.ttf')
        mono_path = str(Path(matplotlib.get_data_path()) / 'fonts/ttf/DejaVuSansMono.ttf')
        font = ImageFont.truetype(font_path, 20)
        small = ImageFont.truetype(mono_path if Path(mono_path).is_file() else font_path, 16)

        rows = []
        contact_hist_q = deque(maxlen=3)
        video_frames = 0
        saved_keyframes = []
        fails_so_far = 0
        mode_tag = 'Author Record48s' if demo_mode == 'record48' else 'Author SimDemo60s'

        for step in range(total_steps):
            t_cmd = step * 0.02
            with torch.no_grad():
                cmd_before = env.commands[:, :3].clone()
                ee_h_before = env.ee_goal_hybrid.clone()
                ee_q_before = env.ee_goal_orn_local_quat.clone()  # xyzw
                action = policy(obs)
                obs, reward, done, info = env.step(action)
                assert finite_tree((obs, reward, action, env.capture, env.root_states, env.dof_state))

            cap = env.capture
            # Verify exact command alignment
            if demo_mode == 'record48':
                assert torch.allclose(cmd_before[0], vel_t[step], atol=1e-5), (step, cmd_before[0], vel_t[step])
                assert torch.allclose(cap['target_hybrid'][0], ee_pos_t[step], atol=1e-5), (step, cap['target_hybrid'][0])
            else:
                _, _, exp_v, exp_p7 = simdemo60_targets(t_cmd)
                assert torch.allclose(cmd_before[0], cmd_before.new_tensor(exp_v), atol=1e-5), (step, cmd_before[0], exp_v)
                assert torch.allclose(cap['target_hybrid'][0], ee_h_before.new_tensor(exp_p7[:3]), atol=1e-5), (step, cap['target_hybrid'][0])

            # Extract FR, FL, RR, RL ordered arrays matching analyze_lab_window schema
            q_np = cap['q'].cpu().numpy()                 # (1, 22)
            dq_np = cap['dq'].cpu().numpy()               # (1, 22)
            tau_np = cap['torques'].cpu().numpy()         # (1, 22)
            wt_np = env.wheel_targets.cpu().numpy()[:, wt_order]  # (1, 4) FR,FL,RR,RL
            root_np = cap['root'].cpu().numpy()           # (1, 13)
            root_quat_wxyz = root_np[:, [6, 3, 4, 5]]     # xyzw -> wxyz
            wp_np = cap['wheel_position'].cpu().numpy()[:, wb_order, :]  # (1, 4, 3)
            wc_np = cap['wheel_contact'].cpu().numpy()[:, wb_order, :]   # (1, 4, 3)

            if len(contact_hist_q) == 0:
                for _ in range(3):
                    contact_hist_q.append(wc_np.copy())
            else:
                contact_hist_q.append(wc_np.copy())
            wc_hist_np = np.stack(list(contact_hist_q), axis=1)  # (1, 3, 4, 3)

            ee_h_cm = np.linalg.norm(cap['ee_hybrid'].cpu().numpy() - cap['target_hybrid'].cpu().numpy(), axis=-1) * 100.0
            ee_w_cm = np.linalg.norm(cap['ee'].cpu().numpy() - cap['target'].cpu().numpy(), axis=-1) * 100.0
            dot_q = np.clip(np.abs((cap['ee_quat'].cpu().numpy() * cap['target_quat'].cpu().numpy()).sum(axis=-1)), 0.0, 1.0)
            ee_orn_deg = np.degrees(2.0 * np.arccos(dot_q))
            rp_deg = np.degrees(cap['roll_pitch'].cpu().numpy())  # (1, 2)

            ee_q_wxyz = ee_q_before.cpu().numpy()[:, [3, 0, 1, 2]]
            ee_cmd_wxyz = np.concatenate([ee_h_before.cpu().numpy(), ee_q_wxyz], axis=-1)  # (1, 7)

            term_np = cap['done'].cpu().numpy().astype(bool)
            to_np = cap['timeout'].cpu().numpy().astype(bool)
            bc_np = cap['base_contact'].cpu().numpy().astype(bool)
            bo_np = cap['bad_orientation'].cpu().numpy().astype(bool)
            if bool(term_np[0] and not to_np[0]):
                fails_so_far += 1
            if bool(term_np[0] or to_np[0]):
                contact_hist_q.clear()

            row = {
                'hip_q': q_np[:, hip_idx].astype(np.float32),
                'thigh_q': q_np[:, thigh_idx].astype(np.float32),
                'calf_q': q_np[:, calf_idx].astype(np.float32),
                'j4_q': q_np[:, j4_idx].astype(np.float32),
                'wheel_q': q_np[:, wi_idx].astype(np.float32),
                'wheel_dq': dq_np[:, wi_idx].astype(np.float32),
                'wheel_target': wt_np.astype(np.float32),
                'wheel_torque': tau_np[:, wi_idx].astype(np.float32),
                'root_pos': root_np[:, :3].astype(np.float32),
                'root_quat': root_quat_wxyz.astype(np.float32),
                'base_lin_vel_b': cap['base_lin_vel'].cpu().numpy().astype(np.float32),
                'base_ang_vel_b': cap['base_ang_vel'].cpu().numpy().astype(np.float32),
                'roll_pitch_deg': rp_deg.astype(np.float32),
                'base_rel_height': cap['base_relative_height'].cpu().numpy().astype(np.float32),
                'wheel_pos_w': wp_np.astype(np.float32),
                'wheel_contact_w': wc_np.astype(np.float32),
                'wheel_contact_hist_w': wc_hist_np.astype(np.float32),
                'non_wheel_contact_count': cap['non_wheel_contact_count'].cpu().numpy().astype(np.float32),
                'vel_command': cmd_before.cpu().numpy().astype(np.float32),
                'ee_command': ee_cmd_wxyz.astype(np.float32),
                'ee_hybrid_cm': ee_h_cm.astype(np.float32),
                'ee_world_cm': ee_w_cm.astype(np.float32),
                'ee_orn_deg': ee_orn_deg.astype(np.float32),
                'terminated': term_np,
                'timeout': to_np,
                'base_contact': bc_np,
                'bad_orientation': bo_np,
                'step': np.int32(step),
                'time': np.float32((step + 1) * 0.02),
            }
            rows.append(row)

            if step % 2 == 0:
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
                im = Image.fromarray(frame[:, :, :3])
                draw = ImageDraw.Draw(im)

                # Project 3D EE target (green ring+cross) & actual EE (cyan dot)
                vmat = env.gym.get_camera_view_matrix(env.sim, env.envs[0], cam)
                pmat = env.gym.get_camera_proj_matrix(env.sim, env.envs[0], cam)
                tgt_px = _project_world_to_pixel(cap['target'][0].cpu().numpy(), vmat, pmat, 1280, 720)
                ee_px = _project_world_to_pixel(cap['ee'][0].cpu().numpy(), vmat, pmat, 1280, 720)
                if tgt_px is not None:
                    tx, ty = tgt_px
                    draw.ellipse((tx - 12, ty - 12, tx + 12, ty + 12), outline=(60, 255, 110), width=3)
                    draw.line((tx - 16, ty, tx + 16, ty), fill=(60, 255, 110), width=2)
                    draw.line((tx, ty - 16, tx, ty + 16), fill=(60, 255, 110), width=2)
                if ee_px is not None:
                    ex, ey = ee_px
                    draw.ellipse((ex - 6, ey - 6, ex + 6, ey + 6), fill=(0, 230, 255), outline=(255, 255, 255), width=2)
                if tgt_px is not None and ee_px is not None:
                    draw.line((tgt_px[0], tgt_px[1], ee_px[0], ee_px[1]), fill=(255, 230, 80), width=2)

                t_cur = float(row['time'])
                if demo_mode == 'record48':
                    p_idx = min(int((t_cmd + 1e-8) / RECORD48_PHASE_SECONDS), len(RECORD48_PHASES) - 1)
                    stage_label = RECORD48_PHASES[p_idx][1]
                else:
                    _, stage_label, _, _ = simdemo60_targets(t_cmd)

                draw.rectangle((0, 0, 1280, 134), fill=(18, 22, 30))
                cmd0 = row['vel_command'][0]
                lv0 = row['base_lin_vel_b'][0]
                av0 = row['base_ang_vel_b'][0]
                rp0 = row['roll_pitch_deg'][0]
                fz0 = row['wheel_contact_w'][0, :, 2]
                dq0 = row['wheel_dq'][0]
                hq0 = np.degrees(row['hip_q'][0])
                nw0 = int(row['non_wheel_contact_count'][0])
                draw.text(
                    (14, 8),
                    'TurnParity M10000 (Gym 1.0rc3 | %s) | %s | t=%05.2fs | p=%+.1f r=%+.1f deg | fails=%d'
                    % (mode_tag, stage_label, t_cur, rp0[1], rp0[0], fails_so_far),
                    font=font, fill='white',
                )
                draw.text(
                    (14, 38),
                    'CMD vx=%+.2f vy=%+.2f wz=%+.2f  |  ACT vx=%+.2f vy=%+.2f wz=%+.2f  |  EE h=%.2fcm w=%.2fcm orn=%.2fdeg | nw=%d'
                    % (cmd0[0], cmd0[1], cmd0[2], lv0[0], lv0[1], av0[2], row['ee_hybrid_cm'][0], row['ee_world_cm'][0], row['ee_orn_deg'][0], nw0),
                    font=small, fill='#d8f3ff',
                )
                draw.text(
                    (14, 68),
                    'Fz(FR/FL/RR/RL): %5.1f / %5.1f / %5.1f / %5.1f N   |   dq: %+5.1f / %+5.1f / %+5.1f / %+5.1f rad/s'
                    % (fz0[0], fz0[1], fz0[2], fz0[3], dq0[0], dq0[1], dq0[2], dq0[3]),
                    font=small, fill='#ffe6b3',
                )
                draw.text(
                    (14, 98),
                    'hip(FR/FL/RR/RL): %+5.1f / %+5.1f / %+5.1f / %+5.1f deg   |   GREEN=Target EE   CYAN=Actual EE'
                    % (hq0[0], hq0[1], hq0[2], hq0[3]),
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
                print('STEP %d/%d elapsed=%.1fs' % (step + 1, total_steps, time.monotonic() - t_start), flush=True)

        assert model_hash(runner.alg.actor_critic) == before_ac_hash, 'Policy weights mutated!'
        writer.close()
        writer = None

        assert len(rows) == total_steps
        D = {k: np.stack([r[k] for r in rows], axis=0) for k in rows[0]}
        for k, arr in D.items():
            if np.issubdtype(arr.dtype, np.floating):
                assert np.isfinite(arr).all(), 'Non-finite values in ' + k
        trace_path = run / 'trace.npz'
        np.savez_compressed(trace_path, **D)

        # Compute identical telemetry via analyze_lab_window + _augment_window
        full_metrics = _augment_window(D, analyze_lab_window(D, [0], 0, total_steps, j4_lo, dt=0.02), 0, total_steps, dt=0.02)
        phases_metrics = {}
        if demo_mode == 'record48':
            for p_key, p_label, p_cmd, t0, t1 in RECORD48_PHASES:
                s0 = round(t0 / 0.02)
                s1 = round(t1 / 0.02)
                wm = _augment_window(D, analyze_lab_window(D, [0], s0, s1, j4_lo, dt=0.02), s0, s1, dt=0.02)
                wm['label'] = p_label
                wm['start_s'] = t0
                wm['end_s'] = t1
                wm['cmd_vx_vy_wz'] = list(p_cmd)
                phases_metrics[p_key] = wm
        else:
            for p_key, p_label, t0, t1 in SIMDEMO60_PHASE_BOUNDS:
                s0 = round(t0 / 0.02)
                s1 = round(t1 / 0.02)
                wm = _augment_window(D, analyze_lab_window(D, [0], s0, s1, j4_lo, dt=0.02), s0, s1, dt=0.02)
                wm['label'] = p_label
                wm['start_s'] = t0
                wm['end_s'] = t1
                cmd_slice = D['vel_command'][s0:s1, 0]
                wm['cmd_vx_vy_wz_mean'] = [round(float(cmd_slice[:, c].mean()), 4) for c in range(3)]
                phases_metrics[p_key] = wm

        # Capture exact failure event details if any
        fail_mask = D['terminated'][:, 0] & (~D['timeout'][:, 0])
        fail_events = []
        for idx in np.where(fail_mask)[0].tolist():
            fail_events.append({
                'step': int(idx),
                'time_s': round(float(D['time'][idx]), 2),
                'base_contact': bool(D['base_contact'][idx, 0]),
                'bad_orientation': bool(D['bad_orientation'][idx, 0]),
                'height_m': round(float(D['base_rel_height'][idx, 0]), 4),
                'roll_deg': round(float(D['roll_pitch_deg'][idx, 0, 0]), 2),
                'pitch_deg': round(float(D['roll_pitch_deg'][idx, 0, 1]), 2),
                'ee_cmd_xyz': [round(float(x), 4) for x in D['ee_command'][idx, 0, :3].tolist()],
                'vel_cmd': [round(float(x), 4) for x in D['vel_command'][idx, 0].tolist()],
                'non_wheel_contact_count': float(D['non_wheel_contact_count'][idx, 0]),
            })

        summary = {
            'plan_id': PLAN_ID,
            'mode': demo_mode,
            'simulator': 'Isaac Gym 1.0rc3 (PhysX 4)',
            'task_class': 'A2WHipATurnTask',
            'seed': seed,
            'num_envs': 1,
            'steps': total_steps,
            'step_dt': 0.02,
            'duration_s': round(total_steps * 0.02, 2),
            'elapsed_s': round(time.monotonic() - t_start, 2),
            'checkpoint': str(ckpt_path),
            'checkpoint_sha256': ckpt_sha,
            'model_unchanged': True,
            'urdf_asset_path': str(urdf_path),
            'urdf_sha256': sha256_file(urdf_path),
            'robot_total_mass_kg': round(float(env.nominal_total_mass_kg), 6),
            'wrist_mounts_present': [b for b in env.body_names if 'wrist' in b and 'mount' in b],
            'joint4_limits_rad': [round(j4_lo, 6), round(j4_hi, 6)],
            'lab_record48_trace_reuse': lab_trace_info,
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
            'fail_events': fail_events,
            'full_run': full_metrics,
            'phases': phases_metrics,
        }
        write_json(run / 'summary.json', summary)
        print('GYM_AUTHOR_DEMO_SUMMARY', json.dumps({
            'mode': demo_mode,
            'video_frames': video_frames,
            'ee_hybrid_cm': full_metrics['ee_hybrid_cm'],
            'ee_world_cm': full_metrics['ee_world_cm'],
            'ee_orn_deg': full_metrics['ee_orn_deg'],
            'pitch_deg': full_metrics['pitch_deg'],
            'fails': full_metrics['fails_full_ep'],
            'fz_lt_1N': full_metrics['fz_lt_1N_frac_FR_FL_RR_RL'],
            'histC': full_metrics['hist_contact_gt_1N_frac_FR_FL_RR_RL'],
            'hip_mir': full_metrics['hip_mirror_front_rear_deg'],
        }), flush=True)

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
        if writer is not None:
            writer.close()
        if env is not None:
            env.gym.destroy_sim(env.sim)
        status['disk_root_free_bytes_after'] = shutil.disk_usage('/').free
        status['disk_data_free_bytes_after'] = shutil.disk_usage('/data').free
        write_json(run / 'result.json', status)


if __name__ == '__main__':
    main()
