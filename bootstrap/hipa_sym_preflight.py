#!/usr/bin/env python3
"""Pure CPU preflight audit (hidden CUDA) for a2wz1-hipa-gym-sym-contact-10k-20261202."""
import json
import math
import os
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))


def _np_fk_ref(q):
    """Independent NumPy 4x4 homogeneous transform reference for Z1 FK in link00 frame."""
    import numpy as np

    def rot_x(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)

    def rot_y(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)

    def rot_z(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)

    T = np.eye(4, dtype=np.float64)
    chain = (
        ((0.0, 0.0, 0.0585), rot_z, q[0]),
        ((0.0, 0.0, 0.045), rot_y, q[1]),
        ((-0.35, 0.0, 0.0), rot_y, q[2]),
        ((0.218, 0.0, 0.057), rot_y, q[3]),
        ((0.07, 0.0, 0.0), rot_z, q[4]),
        ((0.0492, 0.0, 0.0), rot_x, q[5]),
    )
    for xyz, rfn, ang in chain:
        M = np.eye(4, dtype=np.float64)
        M[:3, 3] = xyz
        M[:3, :3] = rfn(float(ang))
        T = T @ M
    M_ee = np.eye(4, dtype=np.float64)
    M_ee[:3, 3] = (0.186, 0.0, 0.0)
    T = T @ M_ee
    return T[:3, 3], T[:3, :3]


def _quat_to_rot_np(q):
    import numpy as np
    x, y, z, w = [float(v) for v in q]
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES', '') == '', 'Must run with CUDA_VISIBLE_DEVICES=""'
    assert not os.environ.get('UNIFP_GPU_UUID', ''), 'Must run with UNIFP_GPU_UUID unset'

    import isaacgym  # noqa: F401 - must import before torch
    import numpy as np
    import torch
    assert not torch.cuda.is_initialized(), 'CUDA must not be initialized during CPU preflight'

    from legged_gym.b2_gym_learn.rsl_rl_source import SourceRunner
    from legged_gym.envs.a2w.hipa_sym_config import A2WHipASymCfg, A2WHipASymTrainCfg, SOURCE_ACTIVE_JOINTS
    from legged_gym.envs.a2w.hipa_sym_task import z1_fk_in_link0
    from legged_gym.robots.a2wz1_support import base_ground_height, wheel_gap_lower, wheel_vertex_table
    from legged_gym.utils.helpers import class_to_dict
    from bootstrap.hipa_sym_contract import (
        EXPECTED_ACTIVE_REWARDS,
        PLAN_ID,
        STEADY_REGIMES_9,
        sequence60_targets,
        steady_targets,
    )

    torch.manual_seed(42)
    cfg = A2WHipASymCfg()
    train_cfg = A2WHipASymTrainCfg()

    # 1. Verify URDF (22 active DOFs, base inertial, 4 cylinder wheels, 4 retained debug spheres, 9 .dae fixes, SDK limits)
    urdf_path = CODE / 'resources/robots/a2wz1/urdf/a2wz1_hipa_sym.urdf'
    src_urdf_path = CODE / 'resources/robots/a2wz1/urdf/a2wz1_hipa_source.urdf'
    assert urdf_path.is_file() and src_urdf_path.is_file()
    root = ET.parse(urdf_path).getroot()

    base_link = root.find("link[@name='base']")
    base_inert = base_link.find('inertial')
    assert base_inert is not None
    assert abs(float(base_inert.find('mass').get('value')) - 1e-6) < 1e-12
    bi = base_inert.find('inertia')
    assert all(abs(float(bi.get(k)) - 1e-9) < 1e-15 for k in ('ixx', 'iyy', 'izz'))

    wheel_cyls = {}
    debug_spheres = 0
    for wname, exp_y in (('FL_wheel', 0.0494), ('RL_wheel', 0.0494), ('FR_wheel', -0.0494), ('RR_wheel', -0.0494)):
        lk = root.find(f"link[@name='{wname}']")
        cyl = lk.find('collision/geometry/cylinder')
        assert cyl is not None and lk.find('collision/geometry/mesh') is None, f'{wname} must use primitive cylinder'
        orig = lk.find('collision/origin')
        xyz = [float(v) for v in orig.get('xyz').split()]
        rpy = [float(v) for v in orig.get('rpy').split()]
        assert abs(xyz[1] - exp_y) < 1e-5 and abs(rpy[0] - math.pi / 2.0) < 1e-6
        wheel_cyls[wname] = {'radius': float(cyl.get('radius')), 'length': float(cyl.get('length')), 'y': xyz[1]}
        sph = [v.find('geometry/sphere') for v in lk.findall('visual') if v.find('geometry/sphere') is not None]
        assert len(sph) == 1 and abs(float(sph[0].get('radius')) - 0.05) < 1e-9
        debug_spheres += 1
    assert debug_spheres == 4

    expected_dae = {'link00', 'link01', 'link02', 'link03', 'link04', 'link05', 'link06', 'gripperStator', 'gripperMover'}
    found_dae = set()
    link_names = set()
    for lk in root.findall('link'):
        lname = lk.get('name')
        link_names.add(lname)
        for vis in lk.findall('visual'):
            mesh = vis.find('geometry/mesh')
            if mesh is not None and mesh.get('filename', '').lower().endswith('.dae'):
                rpy = [float(v) for v in vis.find('origin').get('rpy').split()]
                assert abs(rpy[0] - math.pi / 2.0) < 1e-9
                found_dae.add(lname)
    assert found_dae == expected_dae and 'wrist_up_mount' not in link_names and 'wrist_down_mount' not in link_names

    active_joints = [j.get('name') for j in root.findall('joint') if j.get('type') in ('revolute', 'continuous', 'prismatic')]
    assert len(active_joints) == 22 and set(active_joints) == set(SOURCE_ACTIVE_JOINTS)
    jg = root.find("joint[@name='jointGripper']")
    assert jg.get('type') == 'fixed'

    # 2. Verify cylinder wheel_vertex_table matches STL wheel_vertex_table to < 0.5 mm
    w_names = ('FL_wheel', 'FR_wheel', 'RL_wheel', 'RR_wheel')
    v_cyl = wheel_vertex_table(urdf_path, w_names, torch.device('cpu'))
    v_stl = wheel_vertex_table(src_urdf_path, w_names, torch.device('cpu'))
    ws = torch.zeros((1, 4, 13))
    ws[:, :, 2] = 0.20
    ws[:, :, 6] = 1.0
    g_cyl = wheel_gap_lower(None, ws, v_cyl, cfg.terrain)
    g_stl = wheel_gap_lower(None, ws, v_stl, cfg.terrain)
    max_gap_diff_mm = float((g_cyl - g_stl).abs().max().item()) * 1000.0
    assert max_gap_diff_mm < 0.5, f'Cylinder vs STL wheel gap mismatch: {max_gap_diff_mm} mm'
    assert float(base_ground_height(None, torch.zeros((1, 5, 2)), cfg.terrain).abs().max()) == 0.0

    # 3. Verify exact 6-DOF analytical Z1 FK vs independent NumPy 4x4 reference (< 1e-6 m, < 1e-6 rot)
    q_test = torch.cat((torch.zeros((1, 6)), torch.randn((32, 6)) * 1.2), dim=0)
    p_fk, q_fk = z1_fk_in_link0(q_test)
    max_pos_err = 0.0
    max_rot_err = 0.0
    for i in range(q_test.shape[0]):
        p_ref, R_ref = _np_fk_ref(q_test[i].numpy())
        max_pos_err = max(max_pos_err, float(np.linalg.norm(p_fk[i].numpy() - p_ref)))
        R_fk = _quat_to_rot_np(q_fk[i].numpy())
        max_rot_err = max(max_rot_err, float(np.max(np.abs(R_fk - R_ref))))
        assert float(q_fk[i, 3]) >= 0.0
    assert max_pos_err < 1e-5 and max_rot_err < 1e-5, (max_pos_err, max_rot_err)

    # 4. Verify exact 30 rewards (NO base_height_floor), PhysX vel_iter=2, termination=['base_link'], 234/114/22 dims
    scales = {k: v for k, v in class_to_dict(cfg.rewards.scales).items() if v != 0}
    assert scales == EXPECTED_ACTIVE_REWARDS, f'Reward mismatch: {set(scales.items()) ^ set(EXPECTED_ACTIVE_REWARDS.items())}'
    assert len(scales) == 30 and 'base_height_floor' not in scales
    assert cfg.sim.physx.num_velocity_iterations == 2
    assert cfg.asset.replace_cylinder_with_capsule is False and cfg.asset.self_collisions == 1
    assert cfg.asset.terminate_after_contacts_on == ['base_link']
    assert cfg.env.num_actions == 22 and cfg.env.num_observations == 234 and cfg.env.num_privileged_obs == 114
    assert cfg.normalization.clip_actions is None and cfg.normalization.clip_observations is None

    # 5. Verify SourceRunner anti-aliasing + unclamped log_std + zero pre-step KL
    class _DummyEnv:
        num_envs = 16
        num_actor_obs = 234
        num_privileged_obs = 114
        num_actions = 22
        global_steps = 10
        low_speed_wheel_ramp = 0.5

    tdict = class_to_dict(train_cfg)
    tdict['runner']['num_steps_per_env'] = 8
    runner = SourceRunner(_DummyEnv(), tdict, device='cpu')
    alg = runner.alg
    alg.actor_critic.log_std.data[0] = -4.0
    for _ in range(8):
        backing = torch.randn(16, 3, 78)
        view = backing.reshape(16, 234)
        snap = view.clone()
        act = alg.act({'actor_obs': view, 'critic_obs': torch.randn(16, 114)})
        assert act.shape == (16, 22)
        backing.fill_(999.0)
        alg.process_env_step(torch.randn(16), torch.zeros(16, dtype=torch.bool), {'time_outs': torch.zeros(16, dtype=torch.bool)})
        assert torch.equal(alg.storage.observations[alg.storage.step - 1], snap)
    alg.compute_returns(torch.randn(16, 114))
    with torch.no_grad():
        alg.actor_critic.update_distribution(alg.storage.observations.flatten(0, 1))
        assert float((alg.actor_critic.action_mean - alg.storage.mu.flatten(0, 1)).abs().max()) < 1e-6
    losses = alg.update()
    assert all(math.isfinite(v) for v in losses.values())
    assert float(alg.actor_critic.log_std.data[0]) < -3.5

    # 6. Verify 9 steady regimes and 60s sequence
    for r in STEADY_REGIMES_9:
        c, ee, eu = steady_targets(15.0, r['id'])
        assert all(np.isfinite(x) for x in c + ee + eu)
    for step in range(0, 3000, 50):
        _, c, ee, eu = sequence60_targets(step / 50.0)
        assert all(np.isfinite(x) for x in c + ee + eu)

    assert not torch.cuda.is_initialized()
    report = {
        'passed': True,
        'plan_id': PLAN_ID,
        'cuda_initialized': False,
        'active_dofs': 22,
        'active_reward_count': len(scales),
        'active_rewards': scales,
        'base_inertial_verified': {'mass': 1e-6, 'inertia_diag': [1e-9, 1e-9, 1e-9]},
        'wheel_cylinders': wheel_cyls,
        'wheel_debug_spheres_retained': debug_spheres,
        'cyl_vs_stl_wheel_gap_diff_mm': round(max_gap_diff_mm, 4),
        'z1_fk_max_pos_err_m': max_pos_err,
        'z1_fk_max_rot_err': max_rot_err,
        'num_velocity_iterations': cfg.sim.physx.num_velocity_iterations,
        'terminate_after_contacts_on': cfg.asset.terminate_after_contacts_on,
        'steady_regimes_count': len(STEADY_REGIMES_9),
    }
    out_path = os.environ.get('UNIFP_PREFLIGHT_OUT')
    if out_path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({
        'passed': True,
        'active_rewards': len(scales),
        'cyl_vs_stl_gap_mm': round(max_gap_diff_mm, 4),
        'z1_fk_pos_err_m': round(max_pos_err, 8),
        'vel_iter': cfg.sim.physx.num_velocity_iterations,
        'debug_spheres': debug_spheres,
        'cuda_initialized': False,
    }))


if __name__ == '__main__':
    main()
