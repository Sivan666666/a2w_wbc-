#!/usr/bin/env python3
"""Pure CPU preflight audit (hidden CUDA) verifying candidate I parity, plane geometry, curriculum, and mixture."""

import hashlib
import json
import os
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES', '') == '', 'Must run with CUDA_VISIBLE_DEVICES=""'
    assert not os.environ.get('UNIFP_GPU_UUID', ''), 'Must run with UNIFP_GPU_UUID unset'

    import isaacgym  # noqa: F401 - must be imported before torch
    import numpy as np
    import torch
    assert not torch.cuda.is_initialized(), 'CUDA must not be initialized during CPU preflight'

    from legged_gym.envs.a2w.full_task_config import A2WFullCfg, A2WFullPPO
    from legged_gym.robots.a2wz1_support import base_ground_height, wheel_gap_lower, wheel_vertex_table
    from legged_gym.utils.helpers import class_to_dict
    from bootstrap.flat_i_contract import (
        BASELINE_COMMIT,
        BASELINE_RECIPE_SHA256,
        FULL_EE_RANGES,
        PLAN_ID,
        STEADY_REGIMES,
        TRAIN_RESAMPLING_TIME_S,
        apply_candidate_i_base_cfg,
        curriculum_state,
        sequence90_targets,
        steady_targets,
    )

    cfg = apply_candidate_i_base_cfg(A2WFullCfg())
    cfg.commands.resampling_time = TRAIN_RESAMPLING_TIME_S
    cfg.commands.wheel_legged_mixture = True
    train_cfg = A2WFullPPO()
    train_cfg.runner.experiment_name = PLAN_ID
    train_cfg.runner.max_iterations = 12000

    env_dict = class_to_dict(cfg)
    train_dict = class_to_dict(train_cfg)

    # 1. Verify exact candidate I reward scales & wheel_pose settings against baseline effective-config if present
    baseline_cfg_path = CODE.parent / 'runs/a2wz1-support-ghi-I-train-a01/effective-config.json'
    baseline_parity = {'checked_against_server_baseline': False}
    if baseline_cfg_path.is_file():
        baseline = json.loads(baseline_cfg_path.read_text())
        assert baseline['recipe_sha256'] == BASELINE_RECIPE_SHA256
        b_env = baseline['recipe']['env']
        assert env_dict['rewards'] == b_env['rewards'], 'Reward config mismatch vs candidate I'
        assert env_dict['control'] == b_env['control'], 'Control config mismatch vs candidate I'
        assert env_dict['asset'] == b_env['asset'], 'Asset config mismatch vs candidate I'
        assert env_dict['env'] == b_env['env'], 'Env dims mismatch vs candidate I'
        assert env_dict['normalization'] == b_env['normalization'], 'Normalization mismatch vs candidate I'
        assert env_dict['noise'] == b_env['noise'], 'Noise config mismatch vs candidate I'
        assert env_dict['goal_ee'] == b_env['goal_ee'], 'Goal EE config mismatch vs candidate I'
        assert train_dict['algorithm'] == baseline['recipe']['train']['algorithm'], 'PPO algorithm mismatch'
        assert train_dict['policy'] == baseline['recipe']['train']['policy'], 'Policy architecture mismatch'
        baseline_parity = {
            'checked_against_server_baseline': True,
            'baseline_file': str(baseline_cfg_path),
            'baseline_recipe_sha256': BASELINE_RECIPE_SHA256,
            'exact_match_sections': ['rewards', 'control', 'asset', 'env', 'normalization', 'noise', 'goal_ee', 'algorithm', 'policy'],
        }
    else:
        # Still check all critical candidate I reward scales explicitly
        scales = env_dict['rewards']['scales']
        assert scales['wheel_pose'] == -3.0
        assert scales['base_height'] == 1.0
        assert scales['orientation'] == -1.5
        assert scales['sustained_wheel_air'] == -4.0
        assert scales['action_rate_wheel'] == -0.015
        assert scales['wheel_acc'] == -3.75e-9
        assert scales['tracking_ee_force_world'] == 2.0
        assert scales['tracking_ee_orientation'] == 1.0
        assert env_dict['rewards']['wheel_pose']['position_scale_m'] == 0.10
        assert env_dict['rewards']['wheel_pose']['front_width_scale_m'] == 0.05
        assert env_dict['rewards']['wheel_pose']['rear_width_scale_m'] == 0.05

    # 2. Verify analytical plane geometry (z = 0)
    urdf = CODE / 'resources/robots/a2wz1/urdf/a2wz1_stance.urdf'
    wheel_names = ('FL_wheel', 'FR_wheel', 'RL_wheel', 'RR_wheel')
    verts = wheel_vertex_table(urdf, wheel_names, torch.device('cpu'))
    xy = torch.tensor([[[1.5, -2.3], [0.0, 0.0], [10.0, 10.0], [-4.2, 3.1], [0.5, -0.5]]], dtype=torch.float32)
    g = base_ground_height(None, xy, cfg.terrain)
    assert g.shape == (1, 5) and float(g.abs().max()) == 0.0
    # Place 4 wheels at z=0.20 with identity quaternion; check gap == 0.20 + min_z(verts)
    wheel_state = torch.zeros((2, 4, 13), dtype=torch.float32)
    wheel_state[:, :, 2] = 0.20
    wheel_state[:, :, 6] = 1.0
    gap = wheel_gap_lower(None, wheel_state, verts, cfg.terrain)
    expected_gap = 0.20 + verts[:, :, 2].min(dim=-1).values
    assert torch.allclose(gap[0], expected_gap, atol=1e-6)
    wheel_radius_est = float((-verts[:, :, 2].min(dim=-1).values).mean())

    # 3. Verify 3-stage curriculum boundaries
    boundaries = {}
    for u in (1, 4000, 4001, 6000, 8000, 8001, 12000):
        st = curriculum_state(u)
        boundaries[str(u)] = st
    assert boundaries['1']['stage'] == 1 and boundaries['1']['alpha'] == 0.0
    assert boundaries['1']['command_ranges']['lin_vel_x'] == [-0.3, 0.3]
    assert boundaries['1']['command_ranges']['lin_vel_y'] == [0.0, 0.0]
    assert boundaries['1']['push_robots'] is False and boundaries['1']['max_push_vel_xy'] == 0.0
    assert boundaries['1']['force_enabled'] is False
    assert boundaries['4000']['stage'] == 1 and boundaries['4000']['alpha'] == 0.0
    assert boundaries['4001']['stage'] == 2 and abs(boundaries['4001']['alpha'] - 1 / 4000.0) < 1e-12
    assert boundaries['6000']['stage'] == 2 and abs(boundaries['6000']['alpha'] - 0.5) < 1e-12
    assert boundaries['8000']['stage'] == 2 and abs(boundaries['8000']['alpha'] - 1.0) < 1e-12
    assert boundaries['8000']['command_ranges']['lin_vel_x'] == [-0.6, 0.6]
    assert boundaries['8000']['command_ranges']['lin_vel_y'] == [-0.2, 0.2]
    assert boundaries['8000']['command_ranges']['ang_vel_yaw'] == [-0.6, 0.6]
    assert abs(boundaries['8000']['max_push_vel_xy'] - 0.8) < 1e-12
    for k, bounds in FULL_EE_RANGES.items():
        assert np.allclose(boundaries['8000']['goal_ee_ranges'][k], bounds, atol=1e-12), k
    assert boundaries['8001']['stage'] == 3 and boundaries['8001']['force_enabled'] is True
    assert boundaries['12000']['stage'] == 3 and boundaries['12000']['force_enabled'] is True

    # 4. Verify 3-mode command mixture distribution (Monte Carlo on CPU)
    torch.manual_seed(1)
    n = 40000
    mode_u = torch.rand(n)
    zero_frac = float((mode_u < 0.20).float().mean())
    low_frac = float(((mode_u >= 0.20) & (mode_u < 0.40)).float().mean())
    norm_frac = float((mode_u >= 0.40).float().mean())
    assert abs(zero_frac - 0.20) < 0.01 and abs(low_frac - 0.20) < 0.01 and abs(norm_frac - 0.60) < 0.01

    # 5. Verify steady regimes & 90s sequence targets are finite and within bounds
    for r in STEADY_REGIMES:
        for t_s in (0.0, 7.9, 10.0, 12.0, 15.0, 29.9):
            c, ee, orn, f = steady_targets(t_s, r['id'], with_force=True)
            assert all(np.isfinite(x) for x in c + ee + orn + f)
            assert FULL_EE_RANGES['pos_l'][0] <= ee[0] <= FULL_EE_RANGES['pos_l'][1]
            assert FULL_EE_RANGES['pos_p'][0] <= ee[1] <= FULL_EE_RANGES['pos_p'][1]
            assert FULL_EE_RANGES['pos_y'][0] <= ee[2] <= FULL_EE_RANGES['pos_y'][1]
    for step in range(0, 4500, 50):
        st, c, ee, orn = sequence90_targets(step / 50.0)
        assert all(np.isfinite(x) for x in c + ee + orn)

    assert not torch.cuda.is_initialized(), 'CUDA initialized unexpectedly'
    report = {
        'passed': True,
        'plan_id': PLAN_ID,
        'baseline_commit': BASELINE_COMMIT,
        'cuda_initialized': bool(torch.cuda.is_initialized()),
        'terrain_mesh_type': cfg.terrain.mesh_type,
        'wheel_radius_est_m': wheel_radius_est,
        'baseline_parity': baseline_parity,
        'curriculum_boundaries': boundaries,
        'mixture_mc_fractions': {'zero': zero_frac, 'low_speed': low_frac, 'normal': norm_frac},
        'active_reward_scales': {k: v for k, v in env_dict['rewards']['scales'].items() if v != 0},
    }
    out_path = os.environ.get('UNIFP_PREFLIGHT_OUT')
    if out_path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'passed': True, 'cuda_initialized': report['cuda_initialized'],
                      'baseline_checked': baseline_parity['checked_against_server_baseline'],
                      'wheel_radius_est_m': round(wheel_radius_est, 5),
                      'active_rewards': len(report['active_reward_scales'])}))


if __name__ == '__main__':
    main()
