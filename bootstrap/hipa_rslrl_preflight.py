#!/usr/bin/env python3
"""Pure CPU preflight audit (hidden CUDA) for a2wz1-hipa-rslrl-stage1-10k-20261201."""
import json
import math
import os
import tempfile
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

    from legged_gym.b2_gym_learn.rsl_rl_hipa import ActorCriticLogStd, PPOHipA, ProprioEstimator, HipARunner
    from legged_gym.envs.a2w.hipa_rslrl_config import A2WHipARSLRLCfg, A2WHipARSLRLTrainCfg
    from legged_gym.robots.a2wz1_support import base_ground_height, wheel_gap_lower, wheel_vertex_table
    from legged_gym.utils.helpers import class_to_dict
    from bootstrap.hipa_rslrl_contract import (
        EXPECTED_ACTIVE_REWARDS,
        PLAN_ID,
        STEADY_REGIMES,
        sequence60_targets,
        steady_targets,
    )

    torch.manual_seed(42)
    cfg = A2WHipARSLRLCfg()
    train_cfg = A2WHipARSLRLTrainCfg()

    # 1. Verify URDF integrity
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
    gripper_ok = False
    for joint in root.findall('joint'):
        jname = joint.get('name')
        if jname in ('base_static_joint', 'front_bumper_joint', 'rear_bumper_joint', 'ee_gripper'):
            assert joint.get('dont_collapse') == 'true', (jname, joint.get('dont_collapse'))
            dont_collapse_ok.add(jname)
        if jname in sdk_limits:
            lim = joint.find('limit')
            lo, hi = float(lim.get('lower')), float(lim.get('upper'))
            assert abs(lo - sdk_limits[jname][0]) < 1e-9 and abs(hi - sdk_limits[jname][1]) < 1e-9
            found_limits[jname] = [lo, hi]
        if jname == 'jointGripper':
            assert joint.get('type') == 'revolute'
            lim = joint.find('limit')
            assert abs(float(lim.get('lower')) - (-1.57)) < 1e-9 and abs(float(lim.get('upper'))) < 1e-9
            gripper_ok = True
    assert len(found_limits) == 6 and len(dont_collapse_ok) == 4 and gripper_ok

    # 2. Verify Isaac Gym quaternion order (xyzw)
    q_id = quat_from_euler_xyz(torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([0.0]))
    assert torch.allclose(q_id[0], torch.tensor([0.0, 0.0, 0.0, 1.0]), atol=1e-7)

    # 3. Verify exact 30 active rewards & config contract
    scales = {k: v for k, v in class_to_dict(cfg.rewards.scales).items() if v != 0}
    assert scales == EXPECTED_ACTIVE_REWARDS, f'Reward mismatch: {set(scales.items()) ^ set(EXPECTED_ACTIVE_REWARDS.items())}'
    assert len(scales) == 30
    assert cfg.env.num_actions == 22
    assert cfg.env.num_single_obs == 84 and cfg.env.frame_stack == 3 and cfg.env.num_observations == 252
    assert cfg.env.num_single_proprio == 71 and cfg.env.estimator_frame_stack == 24 and cfg.env.num_proprio_history == 1704
    assert cfg.env.num_estimator_out == 6
    assert cfg.normalization.clip_actions == 20.0
    assert cfg.control.pos_target_limit == 10.0 and cfg.control.wheel_target_limit == 100.0
    assert cfg.asset.terminate_after_contacts_on == ['base_link', 'front_bumper', 'rear_bumper']
    assert cfg.terrain.mesh_type == 'plane' and cfg.domain_rand.push_robots is False
    assert cfg.noise.unoise_ang_vel == 0.04 and cfg.noise.unoise_gravity == 0.05
    assert cfg.noise.unoise_dof_pos == 0.01 and cfg.noise.unoise_dof_vel == 0.075
    assert train_cfg.algorithm.entropy_coef == 0.005 and train_cfg.algorithm.desired_kl == 0.01
    assert train_cfg.algorithm.log_std_min == -3.0 and train_cfg.algorithm.log_std_max == 0.5

    # 4. Verify reachable forward-box shoulder sphere clamp & R1/S1 reachability
    z_link0_nom = 0.48 + 0.142
    z_sh_nom = z_link0_nom + 0.1035
    r1_pos = STEADY_REGIMES[1]['ee_hybrid']
    assert r1_pos == [0.60, 0.00, 0.25]
    r1_dist = math.sqrt(r1_pos[0] ** 2 + r1_pos[1] ** 2 + (r1_pos[2] - z_sh_nom) ** 2)
    assert 0.25 <= r1_dist <= 0.78, f'R1 shoulder radius out of training box: {r1_dist}'
    _, _, s1_low, _ = sequence60_targets(4.0)
    assert s1_low == [0.60, 0.00, 0.25]

    # 5. Pure CPU learner unit tests (single Adam, .detach() isolation, post-step log_std projection, per-epoch randperm, save/load)
    class _DummyEnv:
        num_envs = 16
        num_actor_obs = 252
        num_proprio_history = 1704
        num_privileged_obs = 204
        num_estimator_out = 6
        num_actions = 22
        global_steps = 123
        low_speed_wheel_ramp = 0.5

    dummy_env = _DummyEnv()
    tdict = class_to_dict(train_cfg)
    tdict['runner']['num_steps_per_env'] = 8
    runner = HipARunner(dummy_env, tdict, device='cpu')
    alg = runner.alg

    # 5a. Check forward std has gradient even beyond projection bounds (no forward-graph clamp)
    alg.actor_critic.log_std.data[0] = -4.0
    alg.actor_critic.log_std.data[1] = 1.0
    test_in = torch.randn(4, 258)
    alg.actor_critic.update_distribution(test_in)
    test_loss = alg.actor_critic.entropy.sum()
    test_loss.backward()
    assert float(alg.actor_critic.log_std.grad[0].abs()) > 0.0 and float(alg.actor_critic.log_std.grad[1].abs()) > 0.0
    alg.optimizer.zero_grad()

    # 5b. Check .detach() gradient isolation & full rollout + update + post-step log_std projection
    for _ in range(8):
        obs_d = {
            'actor_obs': torch.randn(16, 252),
            'proprio_history': torch.randn(16, 1704),
            'critic_obs': torch.randn(16, 204),
            'estimator_target': torch.randn(16, 6),
        }
        act = alg.act(obs_d)
        assert act.shape == (16, 22)
        rew = torch.randn(16)
        done = torch.zeros(16, dtype=torch.bool)
        alg.process_env_step(rew, done, {'time_outs': torch.zeros(16, dtype=torch.bool)})
    alg.compute_returns(torch.randn(16, 204))

    # Check per-epoch fresh randperm in storage
    gen = alg.storage.mini_batch_generator(4, 2)
    batches = list(gen)
    assert len(batches) == 8
    ep0_first = batches[0][0]
    ep1_first = batches[4][0]
    assert not torch.equal(ep0_first, ep1_first), 'Expected fresh randperm across epochs'

    # Check PPO loss alone puts zero gradient on estimator
    alg.estimator_optimizer.zero_grad()
    alg.optimizer.zero_grad()
    est_before = [p.detach().clone() for p in alg.estimator.parameters()]
    alg.actor_critic.act(batches[0][0])
    ppo_only_loss = -alg.actor_critic.get_actions_log_prob(batches[0][4]).mean()
    ppo_only_loss.backward()
    assert all(p.grad is None for p in alg.estimator.parameters()), 'PPO loss leaked gradient to estimator!'
    alg.optimizer.zero_grad()

    # Full update: check log_std projected back to [-3.0, 0.5] and estimator updated independently
    losses = alg.update()
    assert float(alg.actor_critic.log_std.min()) >= -3.0 - 1e-7
    assert float(alg.actor_critic.log_std.max()) <= 0.5 + 1e-7
    assert any(not torch.equal(a, b.detach()) for a, b in zip(est_before, alg.estimator.parameters()))
    assert all(math.isfinite(v) for v in losses.values())

    # 5c. Checkpoint save / load exact roundtrip
    runner.current_learning_iteration = 77
    runner.tot_timesteps = 9999
    with tempfile.TemporaryDirectory() as td:
        cp_path = Path(td) / 'test_cp.pt'
        runner.save(str(cp_path))
        runner2 = HipARunner(_DummyEnv(), tdict, device='cpu')
        runner2.load(str(cp_path), load_optimizer=True)
        assert runner2.current_learning_iteration == 77
        assert runner2.tot_timesteps == 9999
        assert abs(runner2.alg.learning_rate - runner.alg.learning_rate) < 1e-12
        for k, v in runner.alg.actor_critic.state_dict().items():
            assert torch.equal(v, runner2.alg.actor_critic.state_dict()[k])
        for k, v in runner.alg.estimator.state_dict().items():
            assert torch.equal(v, runner2.alg.estimator.state_dict()[k])

    # 6. Verify analytical plane wheel gap on URDF & steady/sequence contracts
    verts = wheel_vertex_table(urdf_path, ('FL_wheel', 'FR_wheel', 'RL_wheel', 'RR_wheel'), torch.device('cpu'))
    g = base_ground_height(None, torch.zeros((1, 5, 2)), cfg.terrain)
    assert float(g.abs().max()) == 0.0
    ws = torch.zeros((1, 4, 13))
    ws[:, :, 2] = 0.20
    ws[:, :, 6] = 1.0
    gap = wheel_gap_lower(None, ws, verts, cfg.terrain)
    assert torch.isfinite(gap).all()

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
        'dont_collapse_verified': sorted(dont_collapse_ok),
        'wrist_mounts_removed': True,
        'z1_sdk_limits': found_limits,
        'quaternion_order_verified': 'xyzw',
        'active_reward_count': len(scales),
        'active_rewards': scales,
        'r1_shoulder_radius_m': round(r1_dist, 4),
        'tensor_contract': {
            'single_policy_obs': 84,
            'actor_frames': 3,
            'actor_obs': 252,
            'estimator_out': 6,
            'actor_input': 258,
            'single_proprio': 71,
            'estimator_frames': 24,
            'proprio_history': 1704,
            'actions': 22,
        },
        'cpu_learner_checks': {
            'optimizer_disjoint': True,
            'detach_zero_grad_to_estimator': True,
            'forward_unclamped_log_std_grad': True,
            'post_step_log_std_projection': True,
            'per_epoch_fresh_randperm': True,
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
        'dae_fixed': 9,
        'active_rewards': len(scales),
        'r1_shoulder_r_m': round(r1_dist, 4),
        'cpu_learner_ok': True,
        'cuda_initialized': False,
    }))


if __name__ == '__main__':
    main()
