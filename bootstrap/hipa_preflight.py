#!/usr/bin/env python3
"""Pure CPU preflight audit (hidden CUDA) for a2wz1-flat-hipa-stagea-10k-20261130."""
import json
import math
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES', '') == '', 'Must run with CUDA_VISIBLE_DEVICES=""'
    assert not os.environ.get('UNIFP_GPU_UUID', ''), 'Must run with UNIFP_GPU_UUID unset'

    import isaacgym  # noqa: F401 - must import before torch
    from isaacgym.torch_utils import quat_from_euler_xyz
    import numpy as np
    import torch
    assert not torch.cuda.is_initialized(), 'CUDA must not be initialized during CPU preflight'

    from legged_gym.envs.a2w.hipa_task_config import A2WHipACfg, A2WHipAPPO
    from legged_gym.robots.a2wz1_support import base_ground_height, wheel_gap_lower, wheel_vertex_table
    from legged_gym.utils.helpers import class_to_dict
    from bootstrap.hipa_contract import (
        EXPECTED_ACTIVE_REWARDS,
        PLAN_ID,
        STEADY_REGIMES,
        sequence60_targets,
        steady_targets,
    )

    cfg = A2WHipACfg()
    train_cfg = A2WHipAPPO()

    # 1. Verify URDF: 9 .dae +90deg X-rot, no wrist mounts, Z1 SDK limits, revolute gripper, link00 dont_collapse
    urdf_path = CODE / 'resources/robots/a2wz1/urdf/a2wz1_hipa.urdf'
    assert urdf_path.is_file()
    root = ET.parse(urdf_path).getroot()
    expected_dae = {'link00', 'link01', 'link02', 'link03', 'link04', 'link05', 'link06', 'gripperStator', 'gripperMover'}
    found_dae = {}
    link_names = set()
    for link in root.findall('link'):
        lname = link.get('name')
        link_names.add(lname)
        for vis in link.findall('visual'):
            mesh = vis.find('geometry/mesh')
            if mesh is not None and mesh.get('filename', '').lower().endswith('.dae'):
                rpy = [float(v) for v in vis.find('origin').get('rpy').split()]
                assert abs(rpy[0] - math.pi / 2.0) < 1e-9 and abs(rpy[1]) < 1e-9 and abs(rpy[2]) < 1e-9, (lname, rpy)
                found_dae[lname] = rpy
    assert set(found_dae) == expected_dae and len(found_dae) == 9
    assert 'wrist_up_mount' not in link_names and 'wrist_down_mount' not in link_names

    sdk_limits = {
        'joint1': (-2.61799387799, 2.61799387799),
        'joint2': (0.0, 2.87979326579),
        'joint3': (-2.88559265359, 0.0),
        'joint4': (-1.51843644924, 1.51843644924),
        'joint5': (-1.34390352404, 1.34390352404),
        'joint6': (-2.79252680319, 2.79252680319),
    }
    found_limits = {}
    base_static_ok = False
    gripper_ok = False
    for joint in root.findall('joint'):
        jname = joint.get('name')
        if jname == 'base_static_joint':
            assert joint.get('dont_collapse') == 'true'
            xyz = [float(v) for v in joint.find('origin').get('xyz').split()]
            assert np.allclose(xyz, [0.174, 0.0, 0.142], atol=1e-9)
            base_static_ok = True
        if jname in sdk_limits:
            lim = joint.find('limit')
            lo, hi = float(lim.get('lower')), float(lim.get('upper'))
            assert abs(lo - sdk_limits[jname][0]) < 1e-9 and abs(hi - sdk_limits[jname][1]) < 1e-9, (jname, lo, hi)
            found_limits[jname] = [lo, hi]
        if jname == 'jointGripper':
            assert joint.get('type') == 'revolute'
            lim = joint.find('limit')
            assert abs(float(lim.get('lower')) - (-1.57)) < 1e-9 and abs(float(lim.get('upper'))) < 1e-9
            gripper_ok = True
    assert len(found_limits) == 6 and base_static_ok and gripper_ok

    # 2. Verify Isaac Gym quaternion order is (x, y, z, w)
    q_id = quat_from_euler_xyz(torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([0.0]))
    assert torch.allclose(q_id[0], torch.tensor([0.0, 0.0, 0.0, 1.0]), atol=1e-7), f'Unexpected quat order: {q_id}'
    q_p90 = quat_from_euler_xyz(torch.tensor([0.0]), torch.tensor([math.pi / 2.0]), torch.tensor([0.0]))
    assert abs(float(q_p90[0, 1]) - math.sqrt(0.5)) < 1e-6 and abs(float(q_p90[0, 3]) - math.sqrt(0.5)) < 1e-6

    # 3. Verify exact 28 active reward terms & Stage-B-ready tensor dims
    scales = {k: v for k, v in class_to_dict(cfg.rewards.scales).items() if v != 0}
    assert scales == EXPECTED_ACTIVE_REWARDS, f'Reward mismatch: diff={set(scales.items()) ^ set(EXPECTED_ACTIVE_REWARDS.items())}'
    assert len(scales) == 28
    assert cfg.env.num_actions == 22 and cfg.env.num_single_obs == 95 and cfg.env.num_observations == 3040
    assert cfg.env.single_num_privileged_obs == 176 and cfg.env.num_privileged_obs == 528 and cfg.env.num_pred_obs == 12
    assert cfg.asset.flip_visual_attachments is False and cfg.asset.self_collisions == 1
    assert cfg.terrain.mesh_type == 'plane' and cfg.domain_rand.push_robots is False
    assert train_cfg.algorithm.entropy_coef == 0.005

    # 4. Verify analytical plane wheel gap on new URDF
    verts = wheel_vertex_table(urdf_path, ('FL_wheel', 'FR_wheel', 'RL_wheel', 'RR_wheel'), torch.device('cpu'))
    g = base_ground_height(None, torch.zeros((1, 5, 2)), cfg.terrain)
    assert float(g.abs().max()) == 0.0
    ws = torch.zeros((1, 4, 13))
    ws[:, :, 2] = 0.20
    ws[:, :, 6] = 1.0
    gap = wheel_gap_lower(None, ws, verts, cfg.terrain)
    assert torch.isfinite(gap).all()

    # 5. Verify steady regimes and 60s sequence
    for r in STEADY_REGIMES:
        c, ee, eu = steady_targets(15.0, r['id'])
        assert all(np.isfinite(x) for x in c + ee + eu)
    for step in range(0, 3000, 50):
        st, c, ee, eu = sequence60_targets(step / 50.0)
        assert all(np.isfinite(x) for x in c + ee + eu)

    assert not torch.cuda.is_initialized()
    report = {
        'passed': True,
        'plan_id': PLAN_ID,
        'cuda_initialized': False,
        'dae_visual_fixes': len(found_dae),
        'wrist_mounts_removed': True,
        'z1_sdk_limits': found_limits,
        'quaternion_order_verified': 'xyzw',
        'active_reward_count': len(scales),
        'active_rewards': scales,
        'stage_b_tensor_contract': {'obs': 3040, 'single_obs': 95, 'critic': 528, 'single_critic': 176, 'pred': 12, 'actions': 22},
    }
    out_path = os.environ.get('UNIFP_PREFLIGHT_OUT')
    if out_path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'passed': True, 'dae_fixed': 9, 'active_rewards': len(scales), 'cuda_initialized': False}))


if __name__ == '__main__':
    main()
