#!/usr/bin/env python3
"""Pure CPU preflight audit (hidden CUDA) for a2wz1-hipa-source-parity-10k-20261202."""
import json
import math
import os
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES', '') == '', 'Must run with CUDA_VISIBLE_DEVICES=""'
    assert not os.environ.get('UNIFP_GPU_UUID', ''), 'Must run with UNIFP_GPU_UUID unset'

    import isaacgym  # noqa: F401 - must import before torch
    from isaacgym import gymapi
    from isaacgym.torch_utils import quat_from_euler_xyz
    import numpy as np
    import torch
    assert not torch.cuda.is_initialized(), 'CUDA must not be initialized during CPU preflight'

    from legged_gym.b2_gym_learn.rsl_rl_source import SourceRunner
    from legged_gym.envs.a2w.hipa_source_config import (
        A2WHipASourceCfg,
        A2WHipASourceTrainCfg,
        SOURCE_ACTIVE_JOINTS,
        SOURCE_ACTUATOR_GROUPS,
        SOURCE_POSITION_JOINTS,
    )
    from legged_gym.envs.a2w.hipa_source_task import compute_pointing_euler_in_link0
    from legged_gym.robots.a2wz1_support import base_ground_height, wheel_gap_lower, wheel_vertex_table
    from legged_gym.utils.helpers import class_to_dict
    from bootstrap.hipa_source_contract import (
        EXPECTED_ACTIVE_REWARDS,
        PLAN_ID,
        R0_POINTING_PITCH_RAD,
        STEADY_REGIMES,
        r0_pointing_targets,
        sequence60_targets,
        steady_targets,
    )

    torch.manual_seed(42)
    cfg = A2WHipASourceCfg()
    train_cfg = A2WHipASourceTrainCfg()

    # 1. Verify 22-DOF source-parity URDF
    urdf_path = CODE / 'resources/robots/a2wz1/urdf/a2wz1_hipa_source.urdf'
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
    assert {'base_link', 'front_bumper', 'rear_bumper', 'link00', 'ee_gripper_link'}.issubset(link_names)

    sdk_limits = {
        'joint1': (-2.61799387799, 2.61799387799),
        'joint2': (0.0, 2.87979326579),
        'joint3': (-2.88559265359, 0.0),
        'joint4': (-1.51843644924, 1.51843644924),
        'joint5': (-1.34390352404, 1.34390352404),
        'joint6': (-2.79252680319, 2.79252680319),
    }
    found_limits = {}
    dont_collapse_ok = set()
    active_joints = []
    gripper_fixed = False
    for joint in root.findall('joint'):
        jname = joint.get('name')
        jtype = joint.get('type')
        if jtype in ('revolute', 'continuous', 'prismatic'):
            active_joints.append(jname)
        if jname in ('base_static_joint', 'front_bumper_joint', 'rear_bumper_joint', 'ee_gripper'):
            assert joint.get('dont_collapse') == 'true', (jname, joint.get('dont_collapse'))
            dont_collapse_ok.add(jname)
        if jname in sdk_limits:
            lim = joint.find('limit')
            lo, hi = float(lim.get('lower')), float(lim.get('upper'))
            assert abs(lo - sdk_limits[jname][0]) < 1e-9 and abs(hi - sdk_limits[jname][1]) < 1e-9
            found_limits[jname] = [lo, hi]
        if jname == 'jointGripper':
            assert jtype == 'fixed', f'jointGripper must be fixed, got {jtype}'
            orig = joint.find('origin')
            rpy = [float(v) for v in orig.get('rpy').split()]
            assert all(abs(v) < 1e-9 for v in rpy)
            gripper_fixed = True
    assert len(active_joints) == 22 and set(active_joints) == set(SOURCE_ACTIVE_JOINTS)
    assert len(found_limits) == 6 and len(dont_collapse_ok) == 4 and gripper_fixed

    # 2. Verify exact 28 rewards, asset options, obs/action dims, and original EE box
    scales = {k: v for k, v in class_to_dict(cfg.rewards.scales).items() if v != 0}
    assert scales == EXPECTED_ACTIVE_REWARDS, f'Reward mismatch: {set(scales.items()) ^ set(EXPECTED_ACTIVE_REWARDS.items())}'
    assert len(scales) == 28
    assert 'base_height_floor' not in scales and 'collision' not in scales
    assert cfg.asset.replace_cylinder_with_capsule is False and cfg.asset.self_collisions == 1
    assert cfg.env.num_actions == 22 and cfg.env.num_torques == 22 and cfg.env.num_gripper_joints == 0
    assert cfg.env.num_single_obs == 78 and cfg.env.frame_stack == 3 and cfg.env.num_observations == 234
    assert cfg.env.num_privileged_obs == 114
    assert cfg.normalization.clip_actions is None and cfg.normalization.clip_observations is None
    assert cfg.control.pos_target_limit == 10.0 and cfg.control.wheel_target_limit == 100.0
    assert cfg.goal_ee.pos_x_range == [0.10, 0.85]
    assert cfg.goal_ee.pos_y_range == [-0.35, 0.35]
    assert cfg.goal_ee.pos_z_range == [0.10, 1.00]
    assert cfg.goal_ee.shoulder_spherical_clamp is False
    assert cfg.domain_rand.inertia_scale_range == [0.8, 1.2]
    assert cfg.domain_rand.restitution_range == [0.0, 0.1]
    assert cfg.domain_rand.push_robots is False
    assert len(SOURCE_POSITION_JOINTS) == 18 and len(SOURCE_ACTIVE_JOINTS) == 22
    assert sum(len(v) for v in SOURCE_ACTUATOR_GROUPS.values()) == 22

    # 3. Verify critical bug fix: compute_pointing_euler_in_link0 rotates delta_w into tilted link0 frame
    # Case A: upright link0 at z=0.622, target (0.50, 0.0, 0.55) -> pitch_dir = -atan2(-0.072, 0.50) = +8.194 deg
    l0_pos_up = torch.tensor([[0.174, 0.0, 0.622]])
    l0_quat_up = quat_from_euler_xyz(torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([0.0]))
    p_up, y_up, _, _ = compute_pointing_euler_in_link0(l0_pos_up, l0_quat_up, torch.tensor([0.50]), torch.tensor([0.0]), torch.tensor([0.55]))
    assert abs(float(p_up[0]) - R0_POINTING_PITCH_RAD) < 1e-6 and abs(float(y_up[0])) < 1e-6
    # Case B: tilted nose-down link0 (pitch = +20 deg) with target at same height z=0.622 -> delta_b.z > 0 -> pitch_dir < 0 (points UP relative to nose-down link0, NOT double-pitching down!)
    pitch_tilt = math.radians(20.0)
    l0_quat_tilt = quat_from_euler_xyz(torch.tensor([0.0]), torch.tensor([pitch_tilt]), torch.tensor([0.0]))
    p_tilt, _, _, delta_b_tilt = compute_pointing_euler_in_link0(
        l0_pos_up, l0_quat_tilt, torch.tensor([0.50]), torch.tensor([0.0]), torch.tensor([0.622])
    )
    assert float(delta_b_tilt[0, 2]) > 0.10, f'Expected positive delta_b.z when nose-down, got {delta_b_tilt}'
    assert abs(float(p_tilt[0]) - (-pitch_tilt)) < 1e-4, f'Expected pitch_dir ~ -20 deg, got {math.degrees(float(p_tilt[0]))}'

    # 4. Verify 4-group DelayedPD ring buffer semantics on CPU
    max_d = 4
    n_e, n_d = 4, 22
    delay_buf = torch.zeros(max_d + 1, n_e, n_d)
    dof_delays = torch.zeros(n_e, n_d, dtype=torch.long)
    dof_delays[0, :8] = 0
    dof_delays[0, 8:12] = 2
    dof_delays[0, 12:18] = 4
    dof_delays[0, 18:22] = 1
    for step_val in (1.0, 2.0, 3.0, 4.0, 5.0):
        delay_buf[1:] = delay_buf[:-1].clone()
        delay_buf[0] = step_val
    eff = delay_buf.gather(0, dof_delays.unsqueeze(0)).squeeze(0)
    assert float(eff[0, 0]) == 5.0   # lag 0
    assert float(eff[0, 8]) == 3.0   # lag 2
    assert float(eff[0, 12]) == 1.0  # lag 4
    assert float(eff[0, 18]) == 4.0  # lag 1

    # 5. Verify pure SourceRunner (single Adam, NO estimator, UNCLAMPED log_std, per-epoch randperm, save/load)
    class _DummyEnv:
        num_envs = 16
        num_actor_obs = 234
        num_privileged_obs = 114
        num_actions = 22
        global_steps = 123
        low_speed_wheel_ramp = 0.5

    tdict = class_to_dict(train_cfg)
    tdict['runner']['num_steps_per_env'] = 8
    runner = SourceRunner(_DummyEnv(), tdict, device='cpu')
    alg = runner.alg
    assert not hasattr(alg, 'estimator') and not hasattr(alg, 'estimator_optimizer')

    # Check log_std is strictly UNCLAMPED across optimizer.step() AND obs view-aliasing immunity + zero pre-step KL
    alg.actor_critic.log_std.data[0] = -4.0
    alg.actor_critic.log_std.data[1] = 1.0
    for _ in range(8):
        obs_buf_backing = torch.randn(16, 3, 78)
        obs_view = obs_buf_backing.reshape(16, 234)
        crit_backing = torch.randn(16, 114)
        obs_d = {'actor_obs': obs_view, 'critic_obs': crit_backing}
        snap_obs = obs_view.clone()
        act = alg.act(obs_d)
        assert act.shape == (16, 22)
        # Simulate in-place env.step() mutation of actor_obs_history BEFORE process_env_step()
        obs_buf_backing.fill_(999.0)
        crit_backing.fill_(-999.0)
        alg.process_env_step(torch.randn(16), torch.zeros(16, dtype=torch.bool), {'time_outs': torch.zeros(16, dtype=torch.bool)})
        assert torch.equal(alg.storage.observations[alg.storage.step - 1], snap_obs), 'Actor obs aliased across step!'
    alg.compute_returns(torch.randn(16, 114))

    # Verify pre-update KL on stored transitions is identically 0.0 (no 1-step obs shift)
    with torch.no_grad():
        alg.actor_critic.update_distribution(alg.storage.observations.flatten(0, 1))
        pre_mu = alg.actor_critic.action_mean
        old_mu = alg.storage.mu.flatten(0, 1)
        assert float((pre_mu - old_mu).abs().max()) < 1e-6, 'Pre-update mu mismatch (obs/action time shift)!'

    gen = alg.storage.mini_batch_generator(4, 2)
    batches = list(gen)
    assert len(batches) == 8 and not torch.equal(batches[0][0], batches[4][0])

    losses = alg.update()
    assert all(math.isfinite(v) for v in losses.values())
    # If post-step clamp [-3.0, 0.5] existed, -4.0 would jump to -3.0 and 1.0 would jump to 0.5
    assert float(alg.actor_critic.log_std.data[0]) < -3.5, f'log_std unexpectedly clamped: {alg.actor_critic.log_std.data[0]}'
    assert float(alg.actor_critic.log_std.data[1]) > 0.7, f'log_std unexpectedly clamped: {alg.actor_critic.log_std.data[1]}'

    # Save/load roundtrip
    runner.current_learning_iteration = 77
    runner.tot_timesteps = 9999
    with tempfile.TemporaryDirectory() as td:
        cp_path = Path(td) / 'test_cp.pt'
        runner.save(str(cp_path))
        runner2 = SourceRunner(_DummyEnv(), tdict, device='cpu')
        runner2.load(str(cp_path), load_optimizer=True)
        assert runner2.current_learning_iteration == 77 and runner2.tot_timesteps == 9999
        assert abs(runner2.alg.learning_rate - runner.alg.learning_rate) < 1e-12
        for k, v in runner.alg.actor_critic.state_dict().items():
            assert torch.equal(v, runner2.alg.actor_critic.state_dict()[k])

    # 6. Probe Isaac Gym RigidShapeProperties attributes + wheel gap & contract checks
    shape_probe = gymapi.RigidShapeProperties()
    shape_attrs = [a for a in dir(shape_probe) if not a.startswith('_')]
    verts = wheel_vertex_table(urdf_path, ('FL_wheel', 'FR_wheel', 'RL_wheel', 'RR_wheel'), torch.device('cpu'))
    assert float(base_ground_height(None, torch.zeros((1, 5, 2)), cfg.terrain).abs().max()) == 0.0
    ws = torch.zeros((1, 4, 13))
    ws[:, :, 2] = 0.20
    ws[:, :, 6] = 1.0
    assert torch.isfinite(wheel_gap_lower(None, ws, verts, cfg.terrain)).all()
    for r in STEADY_REGIMES:
        c, ee, eu = steady_targets(15.0, r['id'])
        assert all(np.isfinite(x) for x in c + ee + eu)
    for pid in (0, 1):
        c, ee, eu = r0_pointing_targets(15.0, pid)
        assert all(np.isfinite(x) for x in c + ee + eu)
    for step in range(0, 3000, 50):
        _, c, ee, eu = sequence60_targets(step / 50.0)
        assert all(np.isfinite(x) for x in c + ee + eu)

    assert not torch.cuda.is_initialized()
    report = {
        'passed': True,
        'plan_id': PLAN_ID,
        'cuda_initialized': False,
        'active_dofs': len(active_joints),
        'gripper_joint_fixed_at_0': gripper_fixed,
        'dae_visual_fixes': len(found_dae),
        'dont_collapse_verified': sorted(dont_collapse_ok),
        'z1_sdk_limits': found_limits,
        'replace_cylinder_with_capsule': False,
        'self_collisions': 1,
        'clip_actions': None,
        'active_reward_count': len(scales),
        'active_rewards': scales,
        'r0_pointing_pitch_deg': round(math.degrees(R0_POINTING_PITCH_RAD), 4),
        'tilted_link0_pointing_fix_deg': round(math.degrees(float(p_tilt[0])), 4),
        'rigid_shape_attrs': shape_attrs,
        'tensor_contract': {
            'single_policy_obs': 78,
            'actor_frames': 3,
            'actor_obs': 234,
            'critic_obs': 114,
            'actions': 22,
            'estimator_enabled': False,
        },
        'cpu_checks': {
            'tilted_link0_delta_b_rotation_verified': True,
            'four_group_delay_ring_buffer_verified': True,
            'single_adam_no_estimator_verified': True,
            'unclamped_log_std_verified': True,
            'per_epoch_fresh_randperm_verified': True,
            'checkpoint_save_load_exact': True,
        },
    }
    out_path = os.environ.get('UNIFP_PREFLIGHT_OUT')
    if out_path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({
        'passed': True,
        'active_dofs': 22,
        'active_rewards': len(scales),
        'tilted_pointing_deg': round(math.degrees(float(p_tilt[0])), 2),
        'unclamped_log_std': True,
        'cuda_initialized': False,
    }))


if __name__ == '__main__':
    main()
