#!/usr/bin/env python3
"""Stage 0 Pure-CPU Preflight for a2wz1-stage4p1-wheel-chatter-polish-20261216.

Must run with CUDA hidden (unset UNIFP_GPU_UUID && CUDA_VISIBLE_DEVICES="").
Verifies:
1. 0 diff on bootstrap/eval_metrics.py and ALL historical Stage 1..4 files (including full_task.py,
   stage3b_*, stage4_smooth_turn*, rsl_rl_stage{2,3a,3b,4}).
2. ZERO new _reward_* method names (A2WStage4p1WheelPolishTask ONLY overrides existing _reward_action_rate_wheel).
3. Unit test for _reward_action_rate_wheel [18:22] wheel-slice isolation:
   - perturbing ONLY raw_actions[:, 18:22] -> strictly > 0 (matches analytical sum of squares)
   - perturbing ONLY raw_actions[:, 0:18] (legs + arm, including legacy [12:16]) -> strictly == 0.0!
4. All 4 Stage 4.1 reward overrides & all preserved Stage 4 Arm A / Stage 3B C7 invariants.
5. Dual-mode freeze unit tests (ppo_frozen_estimator & coadapt_frozen_actor) on CPU.
6. Warm-start Stage 4 Final checkpoint existence & SHA256 check, disk headroom check.
"""
# IMPORTANT: import isaacgym before torch!
import isaacgym  # noqa: F401
import ast
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
sys.path.insert(0, str(CODE))

from bootstrap.isaaclab_bringup_common import sha256_file, write_json
from legged_gym.b2_gym_learn.rsl_rl_stage4 import Stage4DualModeRunner
from legged_gym.envs.a2w.stage4p1_wheel_polish_config import (
    A2WStage4p1WheelPolishCfg,
    A2WStage4p1WheelPolishTrainCfg,
)
from legged_gym.envs.a2w.stage4p1_wheel_polish_task import A2WStage4p1WheelPolishTask
from legged_gym.utils import class_to_dict

PLAN_ID = 'a2wz1-stage4p1-wheel-chatter-polish-20261216'
BASE_COMMIT = 'c23ffb26227df71a6d6b6a234ea3d60458693ec4'
EXPECTED_EVAL_METRICS_SHA256 = '3dc6291e8d8a43edf76e9bf7ff6a67abdffb53a970b9adf5c6f2db6a07963fbc'
EXPECTED_STAGE4_CKPT = ROOT / 'runs/a2wz1-stage4-arma-coadapt1k-e01/models/model_final.pt'
EXPECTED_STAGE4_SHA256 = '4b7c10f3cfbcf23c145d866cb0ea3fc8d1b1b82a4f37ac0c60a1a7ea7b3fe4bc'
EXPECTED_STAGE4_BYTES = 16824089


def _git(*args):
    return subprocess.check_output(['git', *args], cwd=CODE, text=True).strip()


def _test_action_rate_wheel_slice():
    """Unit test: A2WStage4p1WheelPolishTask._reward_action_rate_wheel ONLY sees [18:22] wheels."""
    dummy = SimpleNamespace()
    N = 8
    dummy.raw_actions = torch.zeros((N, 22), dtype=torch.float32)
    dummy.last_actions = torch.zeros((N, 22), dtype=torch.float32)

    # Case 1: zero diff -> strictly 0.0
    r0 = A2WStage4p1WheelPolishTask._reward_action_rate_wheel(dummy)
    assert r0.shape == (N,) and float(r0.abs().max().item()) == 0.0

    # Case 2: perturb ONLY legs [0:12] and arm [12:18] (specifically including legacy [12:16]!)
    dummy.raw_actions[:, 0:18] = 3.5
    dummy.last_actions[:, 0:18] = -2.25
    r_nonwheel = A2WStage4p1WheelPolishTask._reward_action_rate_wheel(dummy)
    assert float(r_nonwheel.abs().max().item()) == 0.0, (
        'STOP CONDITION: _reward_action_rate_wheel leaked non-wheel actions [0:18]: %s' % r_nonwheel
    )

    # Case 3: perturb ONLY 4 wheels [18:22]
    dummy.raw_actions[:] = 0.0
    dummy.last_actions[:] = 0.0
    dummy.raw_actions[:, 18:22] = torch.tensor([1.0, -2.0, 0.5, -0.5])
    r_wheel = A2WStage4p1WheelPolishTask._reward_action_rate_wheel(dummy)
    expected = 1.0 + 4.0 + 0.25 + 0.25  # 5.5
    assert torch.allclose(r_wheel, torch.full((N,), expected)), 'Unexpected wheel reward: %s' % r_wheel
    return {
        'passed': True,
        'nonwheel_0_18_max_abs': float(r_nonwheel.abs().max().item()),
        'wheel_18_22_value': float(r_wheel[0].item()),
        'wheel_18_22_expected': expected,
    }


def _test_dual_freeze_cpu():
    """CPU-only unit tests for Stage4DualModeRunner in both Stage 1 & Stage 3 freeze modes."""
    train_dict = class_to_dict(A2WStage4p1WheelPolishTrainCfg())
    dummy_env = SimpleNamespace(
        num_envs=4,
        num_actor_obs=252,
        stage3_proprio_single_dim=86,
        stage3_proprio_frame_stack=24,
        stage3_num_proprio_history=24 * 86,
        num_estimator_output=6,
        num_privileged_obs=131,
        num_actions=22,
        global_steps=0,
        low_speed_wheel_ramp=1.0,
        force_curriculum_scale=1.0,
    )
    # 1. ppo_frozen_estimator mode
    r_ppo = Stage4DualModeRunner(dummy_env, train_dict, mode='ppo_frozen_estimator', device='cpu')
    assert all(not p.requires_grad for p in r_ppo.estimator.parameters())
    assert all(p.requires_grad for p in r_ppo.actor_critic.parameters())
    est_pre = r_ppo.estimator_hashes()
    assert len(est_pre) == 8

    # 2. coadapt_frozen_actor mode
    r_co = Stage4DualModeRunner(dummy_env, train_dict, mode='coadapt_frozen_actor', device='cpu')
    assert all(not p.requires_grad for p in r_co.actor_critic.parameters())
    assert all(p.requires_grad for p in r_co.estimator.parameters())
    ac_pre = r_co.actor_critic_hashes()
    assert len(ac_pre) == 17
    return {
        'passed': True,
        'ppo_mode_estimator_tensors_frozen': len(est_pre),
        'coadapt_mode_actor_critic_tensors_frozen': len(ac_pre),
    }


def main():
    assert not os.environ.get('UNIFP_GPU_UUID', '').strip(), 'Preflight must NOT set UNIFP_GPU_UUID'
    assert os.environ.get('CUDA_VISIBLE_DEVICES', None) == '', 'Preflight must set CUDA_VISIBLE_DEVICES=""'
    assert not torch.cuda.is_available(), 'CUDA must be hidden in CPU preflight!'

    head = _git('rev-parse', 'HEAD')
    branch = _git('branch', '--show-current')
    dirty = bool(_git('status', '--porcelain'))

    # 1. eval_metrics.py & historical Stage 1..4 0-diff verification
    em_sha = sha256_file(CODE / 'bootstrap/eval_metrics.py')
    assert em_sha == EXPECTED_EVAL_METRICS_SHA256, 'eval_metrics.py SHA256 mismatch!'

    protected_paths = [
        'bootstrap/eval_metrics.py',
        'legged_gym/envs/a2w/full_task.py',
        'legged_gym/envs/a2w/z1_dynamics.py',
        'legged_gym/envs/a2w/stage2_force_config.py',
        'legged_gym/envs/a2w/stage2_force_task.py',
        'legged_gym/envs/a2w/stage2_clean60n_config.py',
        'legged_gym/envs/a2w/stage2_clean60n_task.py',
        'legged_gym/envs/a2w/stage2_clean60n_h043_kd15_polish_config.py',
        'legged_gym/envs/a2w/stage3a_fphys_config.py',
        'legged_gym/envs/a2w/stage3a_fphys_task.py',
        'legged_gym/envs/a2w/stage3b_fphys_denoise_config.py',
        'legged_gym/envs/a2w/stage3b_fphys_denoise_task.py',
        'legged_gym/envs/a2w/stage4_smooth_turn_config.py',
        'legged_gym/b2_gym_learn/rsl_rl_stage2',
        'legged_gym/b2_gym_learn/rsl_rl_stage3a',
        'legged_gym/b2_gym_learn/rsl_rl_stage3b',
        'legged_gym/b2_gym_learn/rsl_rl_stage4',
    ]
    prot_diff = _git('diff', BASE_COMMIT, '--', *protected_paths)
    assert prot_diff == '', 'Protected historical files modified:\n' + prot_diff

    # 2. Zero new _reward_* method names
    task_src = (CODE / 'legged_gym/envs/a2w/stage4p1_wheel_polish_task.py').read_text()
    tree = ast.parse(task_src)
    s4p1_methods = [
        n.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)
        for n in node.body if isinstance(n, ast.FunctionDef)
    ]
    assert s4p1_methods == ['_reward_action_rate_wheel'], 'Unexpected methods in Stage 4.1 task: %s' % s4p1_methods

    # 3. Slice isolation unit test
    slice_test = _test_action_rate_wheel_slice()

    # 4. Config & preserved invariants audit
    cfg = A2WStage4p1WheelPolishCfg()
    tr = A2WStage4p1WheelPolishTrainCfg()
    sc = cfg.rewards.scales
    assert float(sc.wheel_acc) == -2.0e-5
    assert float(sc.action_rate_wheel) == -0.015
    assert float(sc.ang_vel_xy) == -2.5
    assert float(sc.base_height) == 0.80
    # Preserved invariants
    assert float(cfg.rewards.base_height_target) == 0.43
    assert float(cfg.control.damping['wheel']) == 1.5
    assert float(cfg.control.damping['hip']) == 3.0
    assert float(sc.dof_vel) == 0.0
    assert float(sc.action_rate) == -0.01
    assert float(sc.thigh_calf_mirror) == -0.8
    assert float(sc.feet_contact_number) == 1.0
    assert float(cfg.rewards.hip_comfort_limit_rad) == 0.08
    assert float(sc.hip_comfort) == -8.0
    assert float(sc.hip_mirror) == -1.0
    assert float(sc.hip_deviation) == -0.6
    assert float(sc.tilt_comfort) == -8.0
    assert float(sc.dof_acc) == -5.0e-6
    assert float(sc.leg_power) == -8.0e-5
    assert float(sc.tracking_ang_vel) == 3.5
    assert int(tr.runner.max_iterations) == 3000
    assert int(tr.runner.actor_freeze_updates) == 150
    assert int(tr.runner.save_interval) == 1000
    assert float(tr.runner.unfreeze_min_std) == 0.18
    assert float(tr.algorithm.entropy_coef_start) == 0.0010
    assert float(tr.algorithm.entropy_coef_end) == 0.0002
    assert int(tr.algorithm.entropy_anneal_end_update) == 2600
    assert float(tr.algorithm.max_log_std) == -0.80
    assert float(tr.algorithm.coadapt_lr_start) == 1.5e-4
    assert float(tr.algorithm.coadapt_lr_min) == 2.0e-5

    # 5. Dual-mode freeze unit tests
    freeze_test = _test_dual_freeze_cpu()

    # 6. Warm-start Stage 4 Final checkpoint & disk headroom
    assert EXPECTED_STAGE4_CKPT.is_file(), 'Missing Stage 4 warm-start ckpt: %s' % EXPECTED_STAGE4_CKPT
    ws_sha = sha256_file(EXPECTED_STAGE4_CKPT)
    ws_bytes = int(EXPECTED_STAGE4_CKPT.stat().st_size)
    assert ws_sha == EXPECTED_STAGE4_SHA256 and ws_bytes == EXPECTED_STAGE4_BYTES
    root_free_gib = shutil.disk_usage('/').free / (1024 ** 3)
    data_free_gib = shutil.disk_usage(ROOT).free / (1024 ** 3)
    assert root_free_gib >= 2.0, 'Root disk < 2 GiB: %.2f GiB' % root_free_gib
    assert data_free_gib >= 30.0, '/data disk < 30 GiB: %.2f GiB' % data_free_gib

    report = {
        'plan_id': PLAN_ID,
        'passed': True,
        'head': head,
        'branch': branch,
        'dirty': dirty,
        'eval_metrics_sha256': em_sha,
        'protected_historical_diff_lines': 0,
        'stage4p1_task_methods': s4p1_methods,
        'new_reward_method_names_added': 0,
        'action_rate_wheel_slice_unit_test': slice_test,
        'dual_freeze_unit_test': freeze_test,
        'warmstart_stage4_ckpt': {
            'path': str(EXPECTED_STAGE4_CKPT),
            'bytes': ws_bytes,
            'sha256': ws_sha,
        },
        'disk_free_root_gib': round(root_free_gib, 2),
        'disk_free_data_gib': round(data_free_gib, 2),
    }
    out_p = ROOT / 'reports/stage4p1_wheel_polish_preflight.json'
    write_json(out_p, report)
    print('STAGE4P1_PREFLIGHT_PASS report=%s head=%s dirty=%s' % (out_p, head, dirty), flush=True)


if __name__ == '__main__':
    main()
