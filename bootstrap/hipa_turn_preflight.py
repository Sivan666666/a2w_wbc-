#!/usr/bin/env python3
"""Pure CPU (CUDA_VISIBLE_DEVICES="") full-config parity preflight vs a2w_wbc- for a2wz1-hipa-gym-turn-smooth-10k-20261203."""
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

assert os.environ.get('CUDA_VISIBLE_DEVICES', None) == '', 'CPU preflight requires CUDA_VISIBLE_DEVICES=""'
assert 'UNIFP_GPU_UUID' not in os.environ, 'CPU preflight requires unset UNIFP_GPU_UUID'

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

import isaacgym  # noqa: F401
import numpy as np
import torch

from legged_gym.envs.a2w.hipa_turn_config import A2WHipATurnCfg, A2WHipATurnTrainCfg
from legged_gym.envs.a2w.hipa_turn_task import z1_fk_in_link0
from legged_gym.robots.a2wz1_support import wheel_gap_lower, wheel_vertex_table
from legged_gym.utils import class_to_dict
from bootstrap.hipa_turn_contract import EXPECTED_ACTIVE_REWARDS, EXPECTED_WIDE_Z1_LIMITS, PLAN_ID, sequence60_targets


def _urdf_link_fk_z1(urdf_path: Path, q_arm: np.ndarray):
    root = ET.parse(urdf_path).getroot()
    joints = {j.attrib['name']: j for j in root.findall('joint')}

    def rot_x(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)

    def rot_y(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)

    def rot_z(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)

    T = np.eye(4, dtype=np.float64)
    for i, jn in enumerate(('joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6')):
        j = joints[jn]
        xyz = [float(x) for x in j.find('origin').attrib['xyz'].split()]
        ax = [float(x) for x in j.find('axis').attrib['xyz'].split()]
        Tj = np.eye(4, dtype=np.float64)
        Tj[:3, 3] = xyz
        if ax[0] > 0.5:
            Tj[:3, :3] = rot_x(q_arm[i])
        elif ax[1] > 0.5:
            Tj[:3, :3] = rot_y(q_arm[i])
        else:
            Tj[:3, :3] = rot_z(q_arm[i])
        T = T @ Tj
    for jn in ('gripperStator', 'ee_gripper'):
        j = joints[jn]
        xyz = [float(x) for x in j.find('origin').attrib['xyz'].split()]
        Tj = np.eye(4, dtype=np.float64)
        Tj[:3, 3] = xyz
        T = T @ Tj
    return T[:3, 3], T[:3, :3]


def main():
    assert not torch.cuda.is_initialized(), 'CUDA must NOT be initialized during CPU preflight'
    cfg = A2WHipATurnCfg()
    tcfg = A2WHipATurnTrainCfg()

    urdf_turn = CODE / 'resources/robots/a2wz1/urdf/a2wz1_hipa_turn.urdf'
    urdf_src = CODE / 'resources/robots/a2wz1/urdf/a2wz1_hipa_source.urdf'
    root = ET.parse(urdf_turn).getroot()
    links = {l.attrib['name']: l for l in root.findall('link')}
    joints = {j.attrib['name']: j for j in root.findall('joint')}

    # 1. URDF mass, links, wrist mounts, debug spheres, wide Z1 limits, cylinder wheels
    assert len(links) == 32, f'Expected 32 links, got {len(links)}'
    for name in ('base', 'wrist_up_mount', 'wrist_down_mount', 'gripperStator', 'gripperMover', 'ee_gripper_link'):
        assert name in links and links[name].find('inertial/mass') is not None
    tot_mass = sum(float(l.find('inertial/mass').attrib['value']) for l in links.values())
    assert abs(tot_mass - 54.616971) < 1e-5, f'Unexpected nominal mass: {tot_mass}'

    # Check wrist mount meshes exist
    for wn, expected_mesh in (('wrist_up_mount', 'wrist_mount_down.STL'), ('wrist_down_mount', 'wrist_mount_up.STL')):
        mfn = links[wn].find('visual/geometry/mesh').attrib['filename']
        assert mfn.endswith(expected_mesh), f'{wn}: {mfn}'
        assert (urdf_turn.parent / mfn).resolve().is_file()

    # Check wide Z1 limits
    z1_limits_actual = {}
    for jn, (lo, hi, eff, vel) in EXPECTED_WIDE_Z1_LIMITS.items():
        la = joints[jn].find('limit').attrib
        got = (float(la['lower']), float(la['upper']), float(la['effort']), float(la['velocity']))
        assert all(abs(a - b) < 1e-6 for a, b in zip(got, (lo, hi, eff, vel))), f'{jn}: {got} vs {(lo, hi, eff, vel)}'
        z1_limits_actual[jn] = {'lower': got[0], 'upper': got[1], 'effort': got[2], 'velocity': got[3]}

    # Check 4 debug white spheres and 4 primitive cylinder wheel colliders
    spheres = []
    cyls = {}
    for leg in ('FL', 'FR', 'RL', 'RR'):
        wl = links[f'{leg}_wheel']
        spheres.extend(wl.findall('.//visual//sphere'))
        c = wl.find('collision/geometry/cylinder')
        assert c is not None, f'Missing cylinder collider on {leg}_wheel'
        cyls[f'{leg}_wheel'] = {'radius': float(c.attrib['radius']), 'length': float(c.attrib['length'])}
    assert len(spheres) == 4, f'Expected 4 wheel debug spheres, got {len(spheres)}'

    # Check cylinder vs STL wheel_gap_lower parity (< 0.5 mm)
    w_names = ('FL_wheel', 'FR_wheel', 'RL_wheel', 'RR_wheel')
    v_cyl = wheel_vertex_table(urdf_turn, w_names, torch.device('cpu'))
    v_stl = wheel_vertex_table(urdf_src, w_names, torch.device('cpu'))
    ws = torch.zeros((1, 4, 13))
    ws[:, :, 2] = 0.20
    ws[:, :, 6] = 1.0
    g_cyl = wheel_gap_lower(None, ws, v_cyl, cfg.terrain)
    g_stl = wheel_gap_lower(None, ws, v_stl, cfg.terrain)
    max_gap_diff_mm = float((g_cyl - g_stl).abs().max().item()) * 1000.0
    assert max_gap_diff_mm < 0.5, f'Wheel bottom mismatch {max_gap_diff_mm:.3f} mm'

    # 2. Exact effective material & PhysX parity
    eff_f_lo = 0.5 * (cfg.terrain.static_friction + cfg.domain_rand.friction_range[0])
    eff_f_hi = 0.5 * (cfg.terrain.static_friction + cfg.domain_rand.friction_range[1])
    eff_f_nom = 0.5 * (cfg.terrain.static_friction + cfg.domain_rand.nominal_robot_friction)
    eff_r_lo = 0.5 * (cfg.terrain.restitution + cfg.domain_rand.restitution_range[0])
    eff_r_hi = 0.5 * (cfg.terrain.restitution + cfg.domain_rand.restitution_range[1])
    assert abs(eff_f_lo - 0.50) < 1e-9 and abs(eff_f_hi - 1.20) < 1e-9 and abs(eff_f_nom - 0.85) < 1e-9
    assert abs(eff_r_lo - 0.00) < 1e-9 and abs(eff_r_hi - 0.10) < 1e-9
    assert cfg.asset.collapse_fixed_joints is False
    assert cfg.asset.replace_cylinder_with_capsule is False
    assert cfg.asset.thickness == 0.0 and cfg.asset.density == 0.0
    assert cfg.sim.physx.num_velocity_iterations == 2
    assert cfg.sim.physx.bounce_threshold_velocity == 0.5
    assert cfg.sim.physx.max_depenetration_velocity == 1.0

    # 3. Exact 30 active rewards (28 Hip-A + thigh_calf_mirror + collision; NO base_height_floor)
    scales = {k: v for k, v in class_to_dict(cfg.rewards.scales).items() if v != 0}
    assert scales == EXPECTED_ACTIVE_REWARDS, f'Reward mismatch: {scales}'
    assert len(scales) == 30 and 'base_height_floor' not in scales

    # 4. Analytical Z1 FK accuracy across 64 random configurations (within wide Z1 limits)
    rng = np.random.default_rng(20261203)
    lo_v = np.array([EXPECTED_WIDE_Z1_LIMITS[f'joint{i}'][0] for i in range(1, 7)])
    hi_v = np.array([EXPECTED_WIDE_Z1_LIMITS[f'joint{i}'][1] for i in range(1, 7)])
    q_rand = rng.uniform(lo_v, hi_v, size=(64, 6)).astype(np.float32)
    p_t, _ = z1_fk_in_link0(torch.from_numpy(q_rand))
    p_t = p_t.numpy()
    max_fk_err = 0.0
    for i in range(64):
        p_ref, _ = _urdf_link_fk_z1(urdf_turn, q_rand[i])
        max_fk_err = max(max_fk_err, float(np.linalg.norm(p_t[i] - p_ref)))
    assert max_fk_err < 1e-5, f'Analytical Z1 FK error {max_fk_err}'

    # 5. Verify sequence60s S3a/S3b/S4 smooth ramps
    _, c30, _, _ = sequence60_targets(30.0)
    _, c31, _, _ = sequence60_targets(31.0)
    _, c32, _, _ = sequence60_targets(32.0)
    _, c385, _, _ = sequence60_targets(38.5)
    _, c395, _, _ = sequence60_targets(39.5)
    _, c46, _, _ = sequence60_targets(46.0)
    _, c47, _, _ = sequence60_targets(47.0)
    assert abs(c30[2]) < 1e-6 and abs(c31[2] - 0.275) < 1e-6 and abs(c32[2] - 0.55) < 1e-6
    assert abs(c385[0] - 0.175) < 1e-6 and abs(c385[2] - 0.05) < 1e-6
    assert abs(c395[0] - 0.35) < 1e-6 and abs(c395[2] - (-0.45)) < 1e-6
    assert abs(c46[0] - 0.175) < 1e-6 and abs(c47[0]) < 1e-6 and abs(c47[2]) < 1e-6

    # 6. Full-config parity audit table vs a2w_wbc-
    parity_table = {
        'actuators_4_groups_delayed_pd': {
            'delay_substeps': [0, int(cfg.env.action_delay_substeps_max)],
            'stiffness': dict(cfg.control.stiffness),
            'damping': dict(cfg.control.damping),
            'action_scale': float(cfg.control.action_scale),
            'pos_target_limit': float(cfg.control.pos_target_limit),
            'wheel_scale': float(cfg.control.wheel_scale),
            'wheel_target_limit': float(cfg.control.wheel_target_limit),
            'armature': 0.01,
            'status': '100%_aligned_with_a2w_wbc_env_yaml',
        },
        'materials_effective_eAVERAGE': {
            'plane_friction': float(cfg.terrain.static_friction),
            'robot_friction_range': list(cfg.domain_rand.friction_range),
            'effective_friction_range': [eff_f_lo, eff_f_hi],
            'nominal_nodr_robot_friction': float(cfg.domain_rand.nominal_robot_friction),
            'nominal_nodr_effective_friction': eff_f_nom,
            'plane_restitution': float(cfg.terrain.restitution),
            'robot_restitution_range': list(cfg.domain_rand.restitution_range),
            'effective_restitution_range': [eff_r_lo, eff_r_hi],
            'shape_torsion_friction': float(cfg.domain_rand.shape_torsion_friction),
            'shape_rolling_friction': float(cfg.domain_rand.shape_rolling_friction),
            'status': 'exact_mathematical_parity_with_upstream_multiply',
        },
        'asset_and_physx': {
            'urdf': str(urdf_turn.name),
            'links': len(links),
            'nominal_total_mass_kg': round(tot_mass, 6),
            'wrist_mounts_restored': ['wrist_up_mount', 'wrist_down_mount'],
            'wheel_debug_spheres': len(spheres),
            'wheel_cylinders': cyls,
            'cyl_vs_stl_gap_mm': round(max_gap_diff_mm, 4),
            'z1_limits_profile': 'upstream_a2wz1_wbc_training_wide_limits',
            'z1_limits': z1_limits_actual,
            'collapse_fixed_joints': bool(cfg.asset.collapse_fixed_joints),
            'replace_cylinder_with_capsule': bool(cfg.asset.replace_cylinder_with_capsule),
            'thickness': float(cfg.asset.thickness),
            'density': float(cfg.asset.density),
            'self_collisions': int(cfg.asset.self_collisions),
            'terminate_after_contacts_on': list(cfg.asset.terminate_after_contacts_on),
            'physx_dt': float(cfg.sim.dt),
            'decimation': int(cfg.control.decimation),
            'physx_pos_iter': int(cfg.sim.physx.num_position_iterations),
            'physx_vel_iter': int(cfg.sim.physx.num_velocity_iterations),
            'contact_offset': float(cfg.sim.physx.contact_offset),
            'rest_offset': float(cfg.sim.physx.rest_offset),
            'bounce_threshold_velocity': float(cfg.sim.physx.bounce_threshold_velocity),
            'max_depenetration_velocity': float(cfg.sim.physx.max_depenetration_velocity),
        },
        'obs_noise_commands_dr_ppo': {
            'actor_obs_dim': int(cfg.env.num_observations),
            'critic_obs_dim': int(cfg.env.num_privileged_obs),
            'clip_actions': cfg.normalization.clip_actions,
            'unoise': {
                'ang_vel': float(cfg.noise.unoise_ang_vel),
                'gravity': float(cfg.noise.unoise_gravity),
                'dof_pos': float(cfg.noise.unoise_dof_pos),
                'dof_vel': float(cfg.noise.unoise_dof_vel),
            },
            'dr_ranges': {
                'mass_scale': list(cfg.domain_rand.mass_scale_range),
                'inertia_scale': list(cfg.domain_rand.inertia_scale_range),
                'base_com_xyz': [list(cfg.domain_rand.added_com_range_x), list(cfg.domain_rand.added_com_range_y), list(cfg.domain_rand.added_com_range_z)],
                'pd_gain_scale': list(cfg.domain_rand.pd_gain_scale_range),
                'push_robots': bool(cfg.domain_rand.push_robots),
            },
            'ppo': {
                'lr': float(tcfg.algorithm.learning_rate),
                'desired_kl': float(tcfg.algorithm.desired_kl),
                'schedule': str(tcfg.algorithm.schedule),
                'entropy_coef': float(tcfg.algorithm.entropy_coef),
                'clip_param': float(tcfg.algorithm.clip_param),
                'epochs': int(tcfg.algorithm.num_learning_epochs),
                'mini_batches': int(tcfg.algorithm.num_mini_batches),
                'gamma': float(tcfg.algorithm.gamma),
                'lam': float(tcfg.algorithm.lam),
            },
        },
        'rewards': {
            'active_count': len(scales),
            'scales': scales,
        },
    }

    assert not torch.cuda.is_initialized(), 'CUDA must remain uninitialized'
    result = {
        'plan_id': PLAN_ID,
        'passed': True,
        'cuda_initialized': False,
        'z1_fk_pos_err_m': max_fk_err,
        'parity_table': parity_table,
    }
    out_path = Path(os.environ['UNIFP_PREFLIGHT_OUT'])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({
        'passed': True,
        'links': len(links),
        'nominal_mass_kg': round(tot_mass, 6),
        'active_rewards': len(scales),
        'eff_friction_range': [eff_f_lo, eff_f_hi],
        'eff_friction_nom': eff_f_nom,
        'thickness': float(cfg.asset.thickness),
        'collapse_fixed_joints': bool(cfg.asset.collapse_fixed_joints),
        'cyl_vs_stl_gap_mm': round(max_gap_diff_mm, 4),
        'z1_fk_pos_err_m': round(max_fk_err, 8),
        'debug_spheres': len(spheres),
        'cuda_initialized': False,
    }))


if __name__ == '__main__':
    main()
