#!/usr/bin/env python3
"""Pre-train dual contact probe (static 0.5 Nm park + differential turn) & arm_wrist_mount_closeup.png renderer."""
import json
import math
import os
import re
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))


def _make_temp_narrow_urdf(src_urdf: Path, length_m: float, out_urdf: Path):
    text = src_urdf.read_text()
    mesh_dir = (src_urdf.parent / '../meshes').resolve()
    text = text.replace('../meshes/', str(mesh_dir) + '/')
    pattern = re.compile(
        r'<cylinder\s+(?:radius="0\.094861"\s+length="0\.050160"|length="0\.050160"\s+radius="0\.094861")\s*/>'
    )
    new_text, count = pattern.subn(
        f'<cylinder radius="0.094861" length="{length_m:.6f}" />',
        text,
    )
    assert count == 4, f'Expected 4 wheel cylinders replaced, got {count}'
    assert 'length="0.050160"' not in new_text, 'Residual 0.050160 wheel cylinder found after replacement'
    out_urdf.parent.mkdir(parents=True, exist_ok=True)
    out_urdf.write_text(new_text)
    return out_urdf


def _fft_dominant_hz(signal_1d, dt=0.02):
    import numpy as np
    x = np.asarray(signal_1d, dtype=np.float64)
    x = x - x.mean()
    if len(x) < 16 or float(np.std(x)) < 1e-6:
        return 0.0
    freqs = np.fft.rfftfreq(len(x), d=dt)
    mag = np.abs(np.fft.rfft(x))
    mask = freqs >= 1.0
    if not mask.any():
        return 0.0
    return float(freqs[mask][int(np.argmax(mag[mask]))])


def _run_probe_case(label: str, urdf_abs: str, plane_f: float, robot_f: float, thickness: float, torsion_f: float, vel_iter: int, render_closeup_path: Path = None):
    import isaacgym
    import legged_gym.envs  # noqa: F401
    from isaacgym import gymapi, gymutil
    from isaacgym.torch_utils import quat_conjugate, quat_mul, quat_rotate_inverse
    import numpy as np
    import torch
    from legged_gym.envs.a2w.hipa_turn_config import A2WHipATurnCfg
    from legged_gym.envs.a2w.hipa_turn_task import A2WHipATurnTask, z1_fk_in_link0
    from legged_gym.utils import class_to_dict

    torch.set_num_threads(2)
    torch.manual_seed(1)
    np.random.seed(1)

    cfg = A2WHipATurnCfg()
    cfg.env.num_envs = 8
    cfg.env.episode_length_s = 20.0
    cfg.env.teleop_mode = True
    cfg.noise.add_noise = False
    cfg.domain_rand.randomize_pd_gains = False
    cfg.domain_rand.randomize_action_delay = False
    cfg.domain_rand.randomize_all_body_mass = False
    cfg.domain_rand.randomize_all_body_inertia = False
    cfg.domain_rand.randomize_base_com = False
    cfg.domain_rand.randomize_friction = False
    cfg.domain_rand.randomize_restitution = False
    cfg.init_state.origin_perturb_range = 0.0
    cfg.init_state.rand_yaw_range = 0.0

    cfg.terrain.static_friction = plane_f
    cfg.terrain.dynamic_friction = plane_f
    cfg.terrain.restitution = 0.0
    cfg.domain_rand.nominal_robot_friction = robot_f
    cfg.domain_rand.nominal_robot_restitution = 0.0
    cfg.domain_rand.shape_torsion_friction = torsion_f
    cfg.domain_rand.shape_rolling_friction = 0.0
    cfg.asset.file = urdf_abs
    cfg.asset.thickness = thickness
    cfg.asset.density = 0.0
    cfg.asset.collapse_fixed_joints = False
    cfg.sim.physx.num_velocity_iterations = int(vel_iter)

    sim = gymapi.SimParams()
    gymutil.parse_sim_config(class_to_dict(cfg.sim), sim)
    sim.use_gpu_pipeline = True
    sim.physx.use_gpu = True
    sim.physx.num_threads = 2

    cfg.asset.allow_probe_thickness = True
    env = A2WHipATurnTask(cfg, sim, gymapi.SIM_PHYSX, 'cuda:0', True)
    try:
        # 1. Reset FK check & deterministic zero-pose settle (default joints, zero wheel torque)
        obs0 = env.reset_all_and_fill_obs()
        critic_ee0 = obs0['critic_obs'][:, -7:]
        p_fk0, q_fk0 = z1_fk_in_link0(env.dof_pos[:, env.ari])
        reset_fk_err = float((critic_ee0 - torch.cat((p_fk0, q_fk0), dim=1)).abs().max().item())

        # Force exact default joint pose for clean deterministic comparison across probe cases
        env.dof_pos[:] = env.default_dof_pos
        env.dof_vel[:] = 0.0
        all_ids = torch.arange(env.num_envs, dtype=torch.int32, device=env.device)
        from isaacgym import gymtorch
        env.gym.set_dof_state_tensor_indexed(env.sim, gymtorch.unwrap_tensor(env.dof_state), gymtorch.unwrap_tensor(all_ids), len(all_ids))

        zero_act = torch.zeros((env.num_envs, 22), device=env.device)
        for _ in range(75):  # 1.5s settle
            env.step(zero_act)

        nw_settle = float((env.non_wheel_contact_count > 0.5).float().mean().item())
        cf_norms = torch.norm(env.contact_forces, dim=-1).mean(dim=0).cpu().numpy()
        nw_hits = {
            env.body_names[int(idx)]: round(float(cf_norms[int(idx)]), 3)
            for idx in env.non_wheel_contact_indices.cpu().tolist()
            if float(cf_norms[int(idx)]) > 0.1
        }
        closeup_info = None

        # Live PhysX FK check (float64 atan2)
        l0_pos, l0_quat = env._get_link0_pose()
        ee_l0_physx = quat_rotate_inverse(l0_quat, env.ee_pos - l0_pos)
        ee_q_physx = quat_mul(quat_conjugate(l0_quat), env.ee_orn)
        p_fk1, q_fk1 = z1_fk_in_link0(env.dof_pos[:, env.ari])
        physx_fk_pos_err_mm = float((ee_l0_physx - p_fk1).norm(dim=-1).max().item()) * 1000.0
        q1 = ee_q_physx.double()
        q1 = q1 / q1.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        q2 = q_fk1.double()
        q2 = q2 / q2.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        q2 = q2 * torch.where((q1 * q2).sum(dim=-1, keepdim=True) < 0.0, -1.0, 1.0)
        physx_fk_orn_err_deg = float((2.0 * torch.atan2((q1 - q2).norm(dim=-1), (q1 + q2).norm(dim=-1))).max().item()) * (180.0 / math.pi)

        # (a) Static park probe: 0.5 Nm wheel torque for 3.0 s, score last 2.0 s
        park_act = torch.zeros((env.num_envs, 22), device=env.device)
        park_act[:, 18:22] = (0.5 / 0.6) / 5.0
        p_dq, p_q, p_fz = [], [], []
        root_xy0 = env.root_states[:, :2].clone()
        for step in range(150):
            env.step(park_act)
            if step >= 50:
                p_dq.append(env.dof_vel[:, env.wi].cpu().numpy().copy())
                p_q.append(env.dof_pos[:, env.wi].cpu().numpy().copy())
                p_fz.append(env.contact_forces[:, env.wheel_body_fr_fl_rr_rl_indices, 2].cpu().numpy().copy())
        p_dq = np.stack(p_dq)
        p_q = np.stack(p_q)
        p_fz = np.stack(p_fz)
        d_ang = (np.diff(p_q, axis=0) + np.pi) % (2.0 * np.pi) - np.pi
        park_net_rot_2s_deg = float(np.degrees(np.abs(d_ang.sum(axis=0)).mean()))
        park_cum_rot_2s_deg = float(np.degrees(np.abs(d_ang).sum(axis=0).mean()))
        park_dq_rms = float(np.sqrt(np.mean(p_dq ** 2)))
        park_xy_drift_mm = float((env.root_states[:, :2] - root_xy0).norm(dim=-1).mean().item()) * 1000.0

        # (b) Differential turn probes:
        #   - Realistic kd_wheel=0.6 differential torque (~3.6 Nm -> raw_action = +/- 1.2 => v_tgt = +/- 6.0 rad/s)
        #   - High differential torque (~9.0 Nm -> raw_action = +/- 3.0 => v_tgt = +/- 15.0 rad/s)
        # Note: env.wi order is [FR, FL, RR, RL]; positive yaw (+Z) drives right wheels (FR, RR) forward (+) and left (FL, RL) backward (-)
        turn_results = {}
        for tname, v_tgt in (('diff_v6_tau3p6', 6.0), ('diff_v15_tau9p0', 15.0)):
            # Re-settle cleanly
            env.reset_all_and_fill_obs()
            env.dof_pos[:] = env.default_dof_pos
            env.dof_vel[:] = 0.0
            env.gym.set_dof_state_tensor_indexed(env.sim, gymtorch.unwrap_tensor(env.dof_state), gymtorch.unwrap_tensor(all_ids), len(all_ids))
            for _ in range(50):
                env.step(zero_act)
            t_act = torch.zeros((env.num_envs, 22), device=env.device)
            a_val = v_tgt / 5.0
            t_act[:, 18] = +a_val  # FR
            t_act[:, 19] = -a_val  # FL
            t_act[:, 20] = +a_val  # RR
            t_act[:, 21] = -a_val  # RL
            wz_h, vy_h, dq_h, fz_h = [], [], [], []
            for step in range(250):  # 5.0 s (ramp 1s, score last 4s)
                ramp = min(1.0, (step + 1) / 50.0)
                env.step(t_act * ramp)
                if step >= 50:
                    wz_h.append(env.base_ang_vel[:, 2].cpu().numpy().copy())
                    vy_h.append(env.base_lin_vel[:, 1].cpu().numpy().copy())
                    dq_h.append(env.dof_vel[:, env.wi].cpu().numpy().copy())
                    fz_h.append(env.contact_forces[:, env.wheel_body_fr_fl_rr_rl_indices, 2].cpu().numpy().copy())
            wz_a = np.stack(wz_h)
            vy_a = np.stack(vy_h)
            dq_a = np.stack(dq_h)
            fz_a = np.stack(fz_h)
            ddq = np.abs(np.diff(dq_a, axis=0))
            flips = ((dq_a[:-1] * dq_a[1:]) < 0.0).sum(axis=0).mean()
            turn_results[tname] = {
                'wz_mean_rad_s': float(wz_a.mean()),
                'wz_std_t_rad_s': float(wz_a.std(axis=0).mean()),
                'vy_abs_mean_m_s': float(np.abs(vy_a).mean()),
                'wheel_fz_lt_1N_rate': float((fz_a < 1.0).mean()),
                'wheel_fz_max_N': float(fz_a.max()),
                'wheel_fz_fft_hz_mean': float(np.mean([_fft_dominant_hz(fz_a[:, 0, wi]) for wi in range(4)])),
                'wheel_dq_abs_mean_rad_s': float(np.abs(dq_a).mean()),
                'wheel_abs_ddq_p95_rad_s': float(np.quantile(ddq, 0.95)),
                'wheel_sign_flips_4s_mean': float(flips),
            }

        # Render arm_wrist_mount_closeup.png AFTER deterministic probes so all 4 cases share identical initial history
        if render_closeup_path is not None:
            import matplotlib
            from PIL import Image, ImageDraw, ImageFont

            env.reset_all_and_fill_obs()
            env.dof_pos[:] = env.default_dof_pos
            env.dof_vel[:] = 0.0
            env.gym.set_dof_state_tensor_indexed(env.sim, gymtorch.unwrap_tensor(env.dof_state), gymtorch.unwrap_tensor(all_ids), len(all_ids))
            arm_pose = torch.zeros((env.num_envs, 22), device=env.device)
            arm_pose[:, 13] = 5.6
            arm_pose[:, 14] = -4.4
            arm_pose[:, 15] = -1.2
            for _ in range(60):
                env.step(arm_pose)

            font = ImageFont.truetype(str(Path(matplotlib.get_data_path()) / 'fonts/ttf/DejaVuSans.ttf'), 18)
            cam_props = gymapi.CameraProperties()
            cam_props.width = 640
            cam_props.height = 720
            cam = env.gym.create_camera_sensor(env.envs[0], cam_props)
            assert cam >= 0

            l6_idx = env.body_names_to_idx['link06']
            l6_p = env.rigid_state[0, l6_idx, :3].cpu().numpy()
            env.gym.set_camera_location(
                cam, env.envs[0],
                gymapi.Vec3(float(l6_p[0] + 0.35), float(l6_p[1] - 0.52), float(l6_p[2] + 0.24)),
                gymapi.Vec3(float(l6_p[0] + 0.08), float(l6_p[1]), float(l6_p[2] + 0.06)),
            )
            env.gym.fetch_results(env.sim, True)
            env.gym.step_graphics(env.sim)
            env.gym.render_all_camera_sensors(env.sim)
            f_left = env.gym.get_camera_image(env.sim, env.envs[0], cam, gymapi.IMAGE_COLOR).reshape(720, 640, 4)
            img_l = Image.fromarray(f_left[:, :, :3])
            dl = ImageDraw.Draw(img_l)
            dl.rectangle((6, 6, 634, 42), fill=(12, 16, 22))
            dl.text((12, 13), 'Wrist Close-up: wrist_up_mount + wrist_down_mount + Gripper', font=font, fill=(240, 240, 240))

            rp = env.root_states[0, :3].cpu().numpy()
            env.gym.set_camera_location(
                cam, env.envs[0],
                gymapi.Vec3(float(rp[0] + 1.55), float(rp[1] - 1.55), float(rp[2] + 0.85)),
                gymapi.Vec3(float(rp[0] + 0.12), float(rp[1]), float(rp[2] + 0.16)),
            )
            env.gym.fetch_results(env.sim, True)
            env.gym.step_graphics(env.sim)
            env.gym.render_all_camera_sensors(env.sim)
            f_right = env.gym.get_camera_image(env.sim, env.envs[0], cam, gymapi.IMAGE_COLOR).reshape(720, 640, 4)
            img_r = Image.fromarray(f_right[:, :, :3])
            dr = ImageDraw.Draw(img_r)
            dr.rectangle((6, 6, 634, 42), fill=(12, 16, 22))
            dr.text((12, 13), f'Full View (32 bodies, {env.nominal_total_mass_kg:.5f} kg, 4 white spheres)', font=font, fill=(240, 240, 240))

            canvas = Image.new('RGB', (1280, 720))
            canvas.paste(img_l, (0, 0))
            canvas.paste(img_r, (640, 0))
            render_closeup_path.parent.mkdir(parents=True, exist_ok=True)
            canvas.save(render_closeup_path)
            closeup_info = {'path': str(render_closeup_path)}

        return {
            'label': label,
            'urdf': Path(urdf_abs).name,
            'plane_friction': plane_f,
            'robot_friction': robot_f,
            'effective_friction': 0.5 * (plane_f + robot_f),
            'thickness': thickness,
            'torsion_friction': torsion_f,
            'num_velocity_iterations': int(vel_iter),
            'num_bodies': int(env.num_bodies),
            'nominal_total_mass_kg': round(float(env.nominal_total_mass_kg), 6),
            'settle_non_wheel_contact_rate': nw_settle,
            'settle_non_wheel_hits_N': nw_hits,
            'reset_critic_fk_err': reset_fk_err,
            'live_physx_fk_pos_err_mm': physx_fk_pos_err_mm,
            'live_physx_fk_orn_err_deg': physx_fk_orn_err_deg,
            'static_park_0p5Nm': {
                'dof_pos_net_rot_2s_deg': park_net_rot_2s_deg,
                'dof_pos_cum_rot_2s_deg': park_cum_rot_2s_deg,
                'wheel_dq_rms_rad_s': park_dq_rms,
                'root_xy_drift_3s_mm': park_xy_drift_mm,
                'wheel_fz_mean_N': float(p_fz.mean()),
            },
            'differential_turn': turn_results,
            'closeup': closeup_info,
        }
    finally:
        env.gym.destroy_sim(env.sim)


def main():
    run = Path(os.environ['UNIFP_RUN'])
    t0 = time.monotonic()
    urdf_turn = (CODE / 'resources/robots/a2wz1/urdf/a2wz1_hipa_turn.urdf').resolve()
    narrow_urdf = _make_temp_narrow_urdf(urdf_turn, 0.020, Path('/data/zyf/unifp/tmp/a2wz1_hipa_turn_narrow20mm.urdf'))
    closeup_png = run / 'arm_wrist_mount_closeup.png'

    cases = [
        ('old_sym_f1p0_t0p01_c50_tf0', str(urdf_turn), 1.0, 1.0, 0.01, 0.0, 2, None),
        ('aligned_f0p85_t0p00_c50_tf0', str(urdf_turn), 0.5, 1.2, 0.0, 0.0, 2, closeup_png),
        ('aligned_f0p85_t0p00_c50_tf0005', str(urdf_turn), 0.5, 1.2, 0.0, 0.005, 2, None),
        ('aligned_f0p85_t0p00_c20_tf0', str(narrow_urdf), 0.5, 1.2, 0.0, 0.0, 2, None),
    ]
    results = []
    for args in cases:
        res = _run_probe_case(*args)
        results.append(res)
        print(json.dumps(res), flush=True)

    # Assert exact FK & zero false self-collision on uncollapsed arm/mount/gripper/chassis bodies
    primary = results[1]
    assert primary['num_bodies'] == 32
    assert abs(primary['nominal_total_mass_kg'] - 54.616971) < 1e-4
    forbidden_self_hits = {'wrist_up_mount', 'wrist_down_mount', 'gripperStator', 'gripperMover', 'link06', 'base', 'base_link', 'front_bumper', 'rear_bumper'}
    assert forbidden_self_hits.isdisjoint(set(primary['settle_non_wheel_hits_N'])), primary['settle_non_wheel_hits_N']
    assert primary['reset_critic_fk_err'] < 1e-6
    assert primary['live_physx_fk_pos_err_mm'] < 0.2
    assert primary['live_physx_fk_orn_err_deg'] < 0.05
    assert closeup_png.is_file()

    payload = {
        'passed': True,
        'wall_seconds': time.monotonic() - t0,
        'closeup_png': str(closeup_png),
        'selected_config': {
            'urdf': 'a2wz1_hipa_turn.urdf',
            'wheel_cylinder_length_m': 0.05016,
            'plane_friction': 0.5,
            'robot_friction_range': [0.5, 1.9],
            'nominal_robot_friction': 1.2,
            'effective_friction_range': [0.5, 1.2],
            'thickness': 0.0,
            'torsion_friction': 0.0,
            'num_velocity_iterations': 2,
        },
        'cases': results,
    }
    (run / 'result.json').write_text(json.dumps(payload, indent=2) + '\n')


if __name__ == '__main__':
    main()
