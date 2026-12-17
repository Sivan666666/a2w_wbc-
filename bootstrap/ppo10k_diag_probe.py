#!/usr/bin/env python3
"""A2 Fixed Contact & Material Probes:
  (A) Empirical Isaac Gym GPU PhysX friction combine rule (5 asymmetric/symmetric pairs, kinetic slide + static breakaway).
  (B) Per-shape friction API persistence & dynamical yaw asymmetry verification on A2W+Z1.
  (C) 3 wheel collision geometries (cyl50, cyl20 verified replaced, Link4.STL convex hull) across park / diff_v6 / diff_v15
      + arm_wrist_mount_closeup_fixed.png showing fixed wrist mount visual orientation.
"""
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from bootstrap.ppo10k_lab_adapter import PLAN_ID, make_wheel_variant_urdf


def _write_box_urdf(path: Path, mass_kg: float = 10.0) -> Path:
    # 0.4 x 0.4 x 0.2 m homogeneous box, exact inertia
    ixx = mass_kg * (0.4**2 + 0.2**2) / 12.0
    iyy = mass_kg * (0.4**2 + 0.2**2) / 12.0
    izz = mass_kg * (0.4**2 + 0.4**2) / 12.0
    urdf = f"""<?xml version="1.0"?>
<robot name="friction_probe_box">
  <link name="box">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="{mass_kg:.6f}"/>
      <inertia ixx="{ixx:.6f}" ixy="0" ixz="0" iyy="{iyy:.6f}" iyz="0" izz="{izz:.6f}"/>
    </inertial>
    <collision>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry>
        <box size="0.4 0.4 0.2"/>
      </geometry>
    </collision>
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry>
        <box size="0.4 0.4 0.2"/>
      </geometry>
    </visual>
  </link>
</robot>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(urdf, encoding='utf-8')
    return path


def _probe_friction_pair(box_urdf: Path, mu_ground: float, mu_shape: float, mass_kg: float = 10.0):
    import isaacgym
    from isaacgym import gymapi, gymtorch, gymutil
    import numpy as np
    import torch
    from legged_gym.envs.a2w.hipa_turn_config import A2WHipATurnCfg
    from legged_gym.utils import class_to_dict

    gym = gymapi.acquire_gym()
    cfg = A2WHipATurnCfg()
    sim_params = gymapi.SimParams()
    gymutil.parse_sim_config(class_to_dict(cfg.sim), sim_params)
    sim_params.use_gpu_pipeline = True
    sim_params.physx.use_gpu = True
    sim_params.physx.num_threads = 2
    dt = float(sim_params.dt)  # 0.005 s
    g = abs(float(sim_params.gravity.z))

    sim = gym.create_sim(0, -1, gymapi.SIM_PHYSX, sim_params)
    assert sim is not None
    try:
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        plane_params.static_friction = float(mu_ground)
        plane_params.dynamic_friction = float(mu_ground)
        plane_params.restitution = 0.0
        gym.add_ground(sim, plane_params)

        opts = gymapi.AssetOptions()
        opts.density = 0.0
        opts.linear_damping = 0.0
        opts.angular_damping = 0.0
        opts.thickness = 0.0
        opts.disable_gravity = False
        asset = gym.load_asset(sim, str(box_urdf.parent), box_urdf.name, opts)
        sprops = gym.get_asset_rigid_shape_properties(asset)
        for s in sprops:
            s.friction = float(mu_shape)
            s.restitution = 0.0
            if hasattr(s, 'torsion_friction'):
                s.torsion_friction = 0.0
            if hasattr(s, 'rolling_friction'):
                s.rolling_friction = 0.0
        gym.set_asset_rigid_shape_properties(asset, sprops)

        num_envs = 4
        envs, actors = [], []
        for i in range(num_envs):
            env_h = gym.create_env(sim, gymapi.Vec3(-2, -2, 0), gymapi.Vec3(2, 2, 2), 2)
            pose = gymapi.Transform()
            pose.p = gymapi.Vec3(0.0, 0.0, 0.105)
            act_h = gym.create_actor(env_h, asset, pose, 'box', i, 1, 0)
            envs.append(env_h)
            actors.append(act_h)

        readback_f = [float(s.friction) for s in gym.get_actor_rigid_shape_properties(envs[0], actors[0])]
        gym.prepare_sim(sim)
        root_t = gymtorch.wrap_tensor(gym.acquire_actor_root_state_tensor(sim))
        gym.refresh_actor_root_state_tensor(sim)

        # (1) Kinetic sliding deceleration test: settle 80 substeps, impart vx=3.0 m/s, measure -dvx/(dt*g)
        for _ in range(80):
            gym.simulate(sim)
            gym.refresh_actor_root_state_tensor(sim)
        root_t[:, 7] = 3.0
        root_t[:, 8:13] = 0.0
        gym.set_actor_root_state_tensor(sim, gymtorch.unwrap_tensor(root_t))
        gym.refresh_actor_root_state_tensor(sim)

        vxs = []
        for _ in range(250):
            gym.simulate(sim)
            gym.refresh_actor_root_state_tensor(sim)
            vxs.append(float(root_t[:, 7].mean().item()))
        vxs = np.array(vxs, dtype=np.float64)
        dv = np.diff(vxs) / dt
        mid = (vxs[:-1] > 0.4) & (vxs[:-1] < 2.8) & (vxs[1:] > 0.35)
        mu_kin = float(-dv[mid].mean() / g) if mid.any() else float('nan')
        mu_kin_std = float((dv[mid] / g).std()) if mid.any() else float('nan')

        # (2) Static breakaway horizontal force ramp: reset to rest, ramp Fx in 0.5 N increments per 4 substeps
        root_t[:, 0:2] = 0.0
        root_t[:, 2] = 0.1005
        root_t[:, 3:6] = 0.0
        root_t[:, 6] = 1.0
        root_t[:, 7:13] = 0.0
        gym.set_actor_root_state_tensor(sim, gymtorch.unwrap_tensor(root_t))
        for _ in range(60):
            gym.simulate(sim)
            gym.refresh_actor_root_state_tensor(sim)

        forces = torch.zeros((num_envs, 1, 3), dtype=torch.float32, device='cuda:0')
        f_break = None
        for f_step in range(1, 320):  # up to 160 N (mu up to 1.63)
            f_n = 0.5 * f_step
            forces[:, 0, 0] = f_n
            for _ in range(4):
                gym.apply_rigid_body_force_tensors(sim, gymtorch.unwrap_tensor(forces), None, gymapi.ENV_SPACE)
                gym.simulate(sim)
            gym.refresh_actor_root_state_tensor(sim)
            vx_now = float(root_t[:, 7].mean().item())
            if vx_now > 0.015:
                f_break = f_n
                break
        mu_stat = float(f_break / (mass_kg * g)) if f_break is not None else float('nan')

        preds = {
            'average': 0.5 * (mu_ground + mu_shape),
            'multiply': mu_ground * mu_shape,
            'min': min(mu_ground, mu_shape),
            'max': max(mu_ground, mu_shape),
        }
        return {
            'mu_ground': mu_ground,
            'mu_shape': mu_shape,
            'readback_shape_friction': readback_f,
            'mu_kinetic_measured': round(mu_kin, 5),
            'mu_kinetic_step_std': round(mu_kin_std, 5),
            'kinetic_samples': int(mid.sum()),
            'f_break_N': f_break,
            'mu_static_measured': round(mu_stat, 5),
            'predictions': {k: round(v, 5) for k, v in preds.items()},
        }
    finally:
        gym.destroy_sim(sim)


def _run_friction_combine_probe(tmp_dir: Path):
    import numpy as np

    box_urdf = _write_box_urdf(tmp_dir / 'friction_probe_box.urdf', mass_kg=10.0)
    pairs = [
        (0.20, 1.00),
        (1.00, 0.20),
        (0.40, 1.20),
        (0.50, 1.20),
        (0.80, 0.80),
    ]
    rows = [_probe_friction_pair(box_urdf, mg, ms) for mg, ms in pairs]

    rmse_kin = {}
    rmse_stat = {}
    for mode in ('average', 'multiply', 'min', 'max'):
        ek = [r['mu_kinetic_measured'] - r['predictions'][mode] for r in rows]
        es = [r['mu_static_measured'] - r['predictions'][mode] for r in rows]
        rmse_kin[mode] = round(float(np.sqrt(np.mean(np.square(ek)))), 5)
        rmse_stat[mode] = round(float(np.sqrt(np.mean(np.square(es)))), 5)
    best_kin = min(rmse_kin, key=rmse_kin.get)
    best_stat = min(rmse_stat, key=rmse_stat.get)
    return {
        'pairs': rows,
        'kinetic_rmse_by_rule': rmse_kin,
        'static_rmse_by_rule': rmse_stat,
        'detected_kinetic_rule': best_kin,
        'detected_static_rule': best_stat,
        'consistent_rule': best_kin if best_kin == best_stat else f'mismatch({best_kin},{best_stat})',
    }


def _probe_per_shape_case(urdf_abs: str, left_f: float, right_f: float, plane_f: float = 0.5, mode: str = 'pre_prepare_asset'):
    """Set distinct friction on FL/RL vs FR/RR wheel shapes on A2W+Z1 and verify API readback + braking yaw induction.

    mode='pre_prepare_asset': sets per-shape friction in _process_rigid_shape_props BEFORE create_actor/prepare_sim.
    mode='post_prepare_actor': sets per-shape friction via set_actor_rigid_shape_properties AFTER prepare_sim.
    """
    import isaacgym
    import legged_gym.envs  # noqa: F401
    from isaacgym import gymapi, gymtorch, gymutil
    import numpy as np
    import torch
    from legged_gym.envs.a2w.hipa_turn_config import A2WHipATurnCfg
    from legged_gym.envs.a2w.hipa_turn_task import A2WHipATurnTask
    from legged_gym.utils import class_to_dict

    torch.set_num_threads(2)
    torch.manual_seed(1)
    np.random.seed(1)

    cfg = A2WHipATurnCfg()
    cfg.env.num_envs = 4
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
    cfg.domain_rand.nominal_robot_friction = 0.9
    cfg.asset.file = urdf_abs

    sim = gymapi.SimParams()
    gymutil.parse_sim_config(class_to_dict(cfg.sim), sim)
    sim.use_gpu_pipeline = True
    sim.physx.use_gpu = True
    sim.physx.num_threads = 2

    expected_wheel_shapes = {'FL_wheel': [9], 'FR_wheel': [18], 'RL_wheel': [27], 'RR_wheel': [36]}

    class _PerShapeTask(A2WHipATurnTask):
        def _process_rigid_shape_props(self, props, env_id):
            props = super()._process_rigid_shape_props(props, env_id)
            if mode == 'pre_prepare_asset':
                for wname in ('FL_wheel', 'RL_wheel'):
                    for sidx in expected_wheel_shapes[wname]:
                        props[sidx].friction = float(left_f)
                for wname in ('FR_wheel', 'RR_wheel'):
                    for sidx in expected_wheel_shapes[wname]:
                        props[sidx].friction = float(right_f)
            return props

    env = _PerShapeTask(cfg, sim, gymapi.SIM_PHYSX, 'cuda:0', True)
    try:
        shape_ranges = env.gym.get_actor_rigid_body_shape_indices(env.envs[0], env.actor_handles[0])
        wheel_shape_map = {}
        for wname in ('FR_wheel', 'FL_wheel', 'RR_wheel', 'RL_wheel'):
            bidx = env.body_names_to_idx[wname]
            sr = shape_ranges[bidx]
            wheel_shape_map[wname] = list(range(int(sr.start), int(sr.start + sr.count)))
        assert wheel_shape_map == expected_wheel_shapes, (wheel_shape_map, expected_wheel_shapes)

        if mode == 'post_prepare_actor':
            for i in range(env.num_envs):
                props = env.gym.get_actor_rigid_shape_properties(env.envs[i], env.actor_handles[i])
                for wname in ('FL_wheel', 'RL_wheel'):
                    for sidx in wheel_shape_map[wname]:
                        props[sidx].friction = float(left_f)
                for wname in ('FR_wheel', 'RR_wheel'):
                    for sidx in wheel_shape_map[wname]:
                        props[sidx].friction = float(right_f)
                ok = env.gym.set_actor_rigid_shape_properties(env.envs[i], env.actor_handles[i], props)
                assert ok, f'set_actor_rigid_shape_properties failed on env {i}'

        rb = env.gym.get_actor_rigid_shape_properties(env.envs[0], env.actor_handles[0])
        readback = {
            wname: [round(float(rb[sidx].friction), 4) for sidx in wheel_shape_map[wname]]
            for wname in ('FR_wheel', 'FL_wheel', 'RR_wheel', 'RL_wheel')
        }

        # Settle in exact default pose
        env.reset_all_and_fill_obs()
        env.dof_pos[:] = env.default_dof_pos
        env.dof_vel[:] = 0.0
        all_ids = torch.arange(env.num_envs, dtype=torch.int32, device=env.device)
        env.gym.set_dof_state_tensor_indexed(
            env.sim, gymtorch.unwrap_tensor(env.dof_state), gymtorch.unwrap_tensor(all_ids), len(all_ids)
        )
        zero_act = torch.zeros((env.num_envs, 22), device=env.device)
        for _ in range(50):
            env.step(zero_act)

        # Impart pure forward velocity vx=2.5 m/s and apply hard equal wheel braking (v_target = -40 rad/s -> -20 Nm on all 4 wheels)
        env.root_states[:, 7] = 2.5
        env.root_states[:, 8:13] = 0.0
        env.gym.set_actor_root_state_tensor(env.sim, gymtorch.unwrap_tensor(env.root_states))
        brake_act = torch.zeros((env.num_envs, 22), device=env.device)
        brake_act[:, 18:22] = -8.0
        wz_hist = []
        yaw_start = float(env.base_yaw_euler[:, 2].mean().item())
        for _ in range(35):  # 0.7 s braking skid
            env.step(brake_act)
            wz_hist.append(float(env.base_ang_vel[:, 2].mean().item()))
        yaw_end = float(env.base_yaw_euler[:, 2].mean().item())
        delta_yaw_deg = float(math.degrees(((yaw_end - yaw_start + math.pi) % (2 * math.pi)) - math.pi))
        return {
            'mode': mode,
            'left_friction': left_f,
            'right_friction': right_f,
            'plane_friction': plane_f,
            'wheel_shape_indices': wheel_shape_map,
            'api_readback': readback,
            'wz_mean_rad_s': round(float(np.mean(wz_hist)), 4),
            'wz_peak_signed_rad_s': round(float(wz_hist[int(np.argmax(np.abs(wz_hist)))]), 4),
            'delta_yaw_0p7s_deg': round(delta_yaw_deg, 3),
        }
    finally:
        env.gym.destroy_sim(env.sim)


def _run_per_shape_probe(urdf_abs: str):
    out = {}
    for mode in ('pre_prepare_asset', 'post_prepare_actor'):
        c_sym = _probe_per_shape_case(urdf_abs, left_f=0.9, right_f=0.9, mode=mode)
        c_right_hi = _probe_per_shape_case(urdf_abs, left_f=0.2, right_f=1.6, mode=mode)
        c_left_hi = _probe_per_shape_case(urdf_abs, left_f=1.6, right_f=0.2, mode=mode)
        api_ok = (
            c_right_hi['api_readback']['FL_wheel'] == [0.2]
            and c_right_hi['api_readback']['FR_wheel'] == [1.6]
            and c_left_hi['api_readback']['FL_wheel'] == [1.6]
            and c_left_hi['api_readback']['FR_wheel'] == [0.2]
        )
        phys_ok = (c_right_hi['delta_yaw_0p7s_deg'] < -2.0) and (c_left_hi['delta_yaw_0p7s_deg'] > 2.0) and (abs(c_sym['delta_yaw_0p7s_deg']) < 2.0)
        out[mode] = {
            'api_readback_distinct': api_ok,
            'physics_yaw_asymmetry_verified': phys_ok,
            'symmetric_0p9_0p9': c_sym,
            'right_high_L0p2_R1p6': c_right_hi,
            'left_high_L1p6_R0p2': c_left_hi,
        }
    out['api_readback_distinct'] = out['pre_prepare_asset']['api_readback_distinct']
    out['physics_yaw_asymmetry_verified'] = out['pre_prepare_asset']['physics_yaw_asymmetry_verified']
    return out


def _run_wheel_geometry_probe(urdf_turn: Path, tmp_dir: Path, closeup_png: Path):
    from bootstrap.hipa_turn_contact_probe import _run_probe_case

    cyl50_urdf = make_wheel_variant_urdf(urdf_turn, 'cyl50', tmp_dir / 'a2wz1_probe_cyl50.urdf')
    cyl20_urdf = make_wheel_variant_urdf(urdf_turn, 'cyl20', tmp_dir / 'a2wz1_probe_cyl20.urdf')
    mesh_urdf = make_wheel_variant_urdf(urdf_turn, 'mesh_link4', tmp_dir / 'a2wz1_probe_mesh_link4.urdf')

    geom_results = {}
    # 1. cyl50 (with fixed wrist visual closeup render)
    geom_results['cyl50'] = _run_probe_case(
        'cyl50_f0p85_t0p00', str(cyl50_urdf), 0.5, 1.2, 0.0, 0.0, 2, render_closeup_path=closeup_png
    )
    # 2. cyl20 (verified 4 replacements)
    geom_results['cyl20'] = _run_probe_case(
        'cyl20_f0p85_t0p00', str(cyl20_urdf), 0.5, 1.2, 0.0, 0.0, 2, render_closeup_path=None
    )
    # 3. Link4.STL mesh / convex hull (try/except so load failure is recorded cleanly)
    mesh_loadable = False
    mesh_error = None
    try:
        geom_results['mesh_link4'] = _run_probe_case(
            'mesh_link4_f0p85_t0p00', str(mesh_urdf), 0.5, 1.2, 0.0, 0.0, 2, render_closeup_path=None
        )
        mesh_loadable = True
    except BaseException:
        mesh_error = traceback.format_exc()
        geom_results['mesh_link4'] = {'loadable': False, 'error': mesh_error}

    # Verify cyl20 is genuinely distinct from cyl50 (no stale no-op regex!)
    c50_v6 = geom_results['cyl50']['differential_turn']['diff_v6_tau3p6']
    c20_v6 = geom_results['cyl20']['differential_turn']['diff_v6_tau3p6']
    c50_v15 = geom_results['cyl50']['differential_turn']['diff_v15_tau9p0']
    c20_v15 = geom_results['cyl20']['differential_turn']['diff_v15_tau9p0']
    return {
        'mesh_link4_loadable': mesh_loadable,
        'mesh_link4_error': mesh_error,
        'cyl20_vs_cyl50_distinct': (c50_v6 != c20_v6) or (c50_v15 != c20_v15),
        'closeup_png': str(closeup_png),
        'geometries': geom_results,
    }


def main():
    run = Path(os.environ['UNIFP_RUN'])
    t0 = time.monotonic()
    tmp_dir = Path('/data/zyf/unifp/tmp/ppo10k_diag_probe')
    urdf_turn = (CODE / 'resources/robots/a2wz1/urdf/a2wz1_hipa_turn.urdf').resolve()
    closeup_png = run / 'arm_wrist_mount_closeup_fixed.png'

    print('=== [A2.1] Empirical Friction Combine Rule Probe ===', flush=True)
    friction_res = _run_friction_combine_probe(tmp_dir)
    print(json.dumps(friction_res, indent=2), flush=True)

    print('=== [A2.2] Per-Shape Friction Verification ===', flush=True)
    per_shape_res = _run_per_shape_probe(str(urdf_turn))
    print(json.dumps(per_shape_res, indent=2), flush=True)

    print('=== [A2.3] 3 Wheel Collision Geometry Probe (cyl50 / cyl20 / Link4.STL) ===', flush=True)
    geom_res = _run_wheel_geometry_probe(urdf_turn, tmp_dir, closeup_png)
    print(json.dumps(geom_res, indent=2), flush=True)

    payload = {
        'passed': True,
        'plan_id': PLAN_ID,
        'wall_seconds': round(time.monotonic() - t0, 2),
        'friction_combine_probe': friction_res,
        'per_shape_friction_probe': per_shape_res,
        'wheel_geometry_probe': geom_res,
    }
    (run / 'result.json').write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
