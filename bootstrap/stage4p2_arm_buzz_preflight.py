#!/usr/bin/env python3
"""Stage 0 Pure-CPU Preflight for a2wz1-stage4p2-parked-arm-buzz-polish-20261217.

Must run with CUDA hidden (unset UNIFP_GPU_UUID && CUDA_VISIBLE_DEVICES="").
Verifies:
1. 0 diff on bootstrap/eval_metrics.py and ALL historical Stage 1..4.1 files (including full_task.py,
   stage3b_*, stage4_smooth_turn*, stage4p1_*, rsl_rl_stage{2,3a,3b,4}).
2. ZERO new _reward_* method names (A2WStage4p2ArmBuzzPolishTask ONLY overrides existing _reward_action_rate_arm).
3. BOTH slice isolation unit tests:
   - _reward_action_rate_arm: perturbing [0:12] + [18:22] -> 0.0; perturbing [12:18] -> exact analytical sum of squares!
   - _reward_action_rate_wheel (inherited): perturbing [0:18] -> 0.0; perturbing [18:22] -> exact analytical sum of squares!
4. All 4 Stage 4.2 reward overrides & all preserved Stage 4.1 / Stage 3B C7 invariants.
5. Dual-mode freeze unit tests (ppo_frozen_estimator & coadapt_frozen_actor) on CPU.
6. Warm-start Stage 4.1 Final checkpoint existence & SHA256 check, disk headroom check (root >= 256 MiB, /data >= 30 GiB).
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
from legged_gym.envs.a2w.stage4p2_arm_buzz_config import (
    A2WStage4p2ArmBuzzPolishCfg,
    A2WStage4p2ArmBuzzPolishTrainCfg,
)
from legged_gym.envs.a2w.stage4p2_arm_buzz_task import A2WStage4p2ArmBuzzPolishTask
from legged_gym.utils import class_to_dict

PLAN_ID = 'a2wz1-stage4p2-parked-arm-buzz-polish-20261217'
BASE_COMMIT = 'e55d2ae2d989696492eab3c992b699001cf4b2ae'
EXPECTED_EVAL_METRICS_SHA256 = '3dc6291e8d8a43edf76e9bf7ff6a67abdffb53a970b9adf5c6f2db6a07963fbc'
EXPECTED_STAGE4P1_CKPT = ROOT / 'runs/a2wz1-stage4p1-coadapt1k-a02/models/model_final.pt'
EXPECTED_STAGE4P1_SHA256 = '6dc317bd61bb6fff6393570fdd24c7ec259363896d20979da9db7a45b9e05a81'
EXPECTED_STAGE4P1_BYTES = 16824089


def _git(*args):
    return subprocess.check_output(['git', *args], cwd=CODE, text=True).strip()


def _test_action_rate_slices():
    """Unit tests for BOTH _reward_action_rate_arm [12:18] AND inherited _reward_action_rate_wheel [18:22]."""
    dummy = SimpleNamespace()
    N = 8
    dummy.raw_actions = torch.zeros((N, 22), dtype=torch.float32)
    dummy.last_actions = torch.zeros((N, 22), dtype=torch.float32)

    # --- ARM [12:18] ---
    r0_a = A2WStage4p2ArmBuzzPolishTask._reward_action_rate_arm(dummy)
    assert r0_a.shape == (N,) and float(r0_a.abs().max().item()) == 0.0

    # Perturb ONLY legs [0:12] and wheels [18:22] (specifically including legacy [18:22] inside old [16:]!)
    dummy.raw_actions[:, 0:12] = 4.0
    dummy.last_actions[:, 0:12] = -1.5
    dummy.raw_actions[:, 18:22] = 3.0
    dummy.last_actions[:, 18:22] = -2.0
    r_nonarm = A2WStage4p2ArmBuzzPolishTask._reward_action_rate_arm(dummy)
    assert float(r_nonarm.abs().max().item()) == 0.0, (
        'STOP CONDITION: _reward_action_rate_arm leaked non-arm actions: %s' % r_nonarm
    )

    # Perturb ONLY 6 arm joints [12:18]
    dummy.raw_actions[:] = 0.0
    dummy.last_actions[:] = 0.0
    dummy.raw_actions[:, 12:18] = torch.tensor([1.0, -2.0, 0.5, -0.5, 1.5, -1.0])
    r_arm = A2WStage4p2ArmBuzzPolishTask._reward_action_rate_arm(dummy)
    expected_arm = 1.0 + 4.0 + 0.25 + 0.25 + 2.25 + 1.0  # 8.75
    assert torch.allclose(r_arm, torch.full((N,), expected_arm)), 'Unexpected arm reward: %s' % r_arm

    # --- WHEEL [18:22] (inherited from Stage 4.1) ---
    dummy.raw_actions[:] = 0.0
    dummy.last_actions[:] = 0.0
    dummy.raw_actions[:, 0:18] = 3.5
    dummy.last_actions[:, 0:18] = -2.25
    r_nonwheel = A2WStage4p2ArmBuzzPolishTask._reward_action_rate_wheel(dummy)
    assert float(r_nonwheel.abs().max().item()) == 0.0, (
        'STOP CONDITION: _reward_action_rate_wheel leaked non-wheel actions: %s' % r_nonwheel
    )

    dummy.raw_actions[:] = 0.0
    dummy.last_actions[:] = 0.0
    dummy.raw_actions[:, 18:22] = torch.tensor([1.0, -2.0, 0.5, -0.5])
    r_wheel = A2WStage4p2ArmBuzzPolishTask._reward_action_rate_wheel(dummy)
    expected_wheel = 5.5
    assert torch.allclose(r_wheel, torch.full((N,), expected_wheel)), 'Unexpected wheel reward: %s' % r_wheel

    return {
        'passed': True,
        'arm_nonarm_0_12_and_18_22_max_abs': float(r_nonarm.abs().max().item()),
        'arm_12_18_value': float(r_arm[0].item()),
        'arm_12_18_expected': expected_arm,
        'wheel_nonwheel_0_18_max_abs': float(r_nonwheel.abs().max().item()),
        'wheel_18_22_value': float(r_wheel[0].item()),
        'wheel_18_22_expected': expected_wheel,
    }


def _test_dual_freeze_cpu():
    train_dict = class_to_dict(A2WStage4p2ArmBuzzPolishTrainCfg())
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
    r_ppo = Stage4DualModeRunner(dummy_env, train_dict, mode='ppo_frozen_estimator', device='cpu')
    assert all(not p.requires_grad for p in r_ppo.estimator.parameters())
    assert all(p.requires_grad for p in r_ppo.actor_critic.parameters())
    est_pre = r_ppo.estimator_hashes()
    assert len(est_pre) == 8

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

    # 1. eval_metrics.py & historical Stage 1..4.1 0-diff verification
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
        'legged_gym/envs/a2w/stage4p1_wheel_polish_config.py',
        'legged_gym/envs/a2w/stage4p1_wheel_polish_task.py',
        'legged_gym/b2_gym_learn/rsl_rl_stage2',
        'legged_gym/b2_gym_learn/rsl_rl_stage3a',
        'legged_gym/b2_gym_learn/rsl_rl_stage3b',
        'legged_gym/b2_gym_learn/rsl_rl_stage4',
    ]
    prot_diff = _git('diff', BASE_COMMIT, '--', *protected_paths)
    assert prot_diff == '', 'Protected historical files modified:\n' + prot_diff

    # 2. Zero new _reward_* method names
    task_src = (CODE / 'legged_gym/envs/a2w/stage4p2_arm_buzz_task.py').read_text()
    tree = ast.parse(task_src)
    s4p2_methods = [
        n.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)
        for n in node.body if isinstance(n, ast.FunctionDef)
    ]
    assert s4p2_methods == ['_reward_action_rate_arm'], 'Unexpected methods in Stage 4.2 task: %s' % s4p2_methods

    # 3. Slice isolation unit tests (BOTH arm [12:18] and wheel [18:22])
    slice_test = _test_action_rate_slices()

    # 4. Config & preserved invariants audit
    cfg = A2WStage4p2ArmBuzzPolishCfg()
    tr = A2WStage4p2ArmBuzzPolishTrainCfg()
    sc = cfg.rewards.scales
    # Stage 4.2 4 overrides
    assert float(sc.low_speed_wheel_target) == -0.10
    assert float(sc.low_speed_wheel_actual) == -0.10
    assert float(sc.dof_acc_arm) == -3.0e-6
    assert float(sc.action_rate_arm) == -0.005
    # Preserved Stage 4.1 invariants
    assert float(sc.wheel_acc) == -2.0e-5
    assert float(sc.action_rate_wheel) == -0.015
    assert float(sc.ang_vel_xy) == -2.5
    assert float(sc.base_height) == 0.80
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
    assert int(tr.runner.max_iterations) == 2500
    assert int(tr.runner.actor_freeze_updates) == 150
    assert int(tr.runner.save_interval) == 1000
    assert float(tr.runner.unfreeze_min_std) == 0.18
    assert float(tr.algorithm.entropy_coef_start) == 0.0008
    assert float(tr.algorithm.entropy_coef_end) == 0.0002
    assert int(tr.algorithm.entropy_anneal_end_update) == 2100
    assert float(tr.algorithm.max_log_std) == -0.80
    assert float(tr.algorithm.coadapt_lr_start) == 1.5e-4
    assert float(tr.algorithm.coadapt_lr_min) == 2.0e-5

    # 5. Dual-mode freeze unit tests
    freeze_test = _test_dual_freeze_cpu()

    # 6. Warm-start Stage 4.1 Final checkpoint & disk headroom (authorized min_root_free_mib=256)
    assert EXPECTED_STAGE4P1_CKPT.is_file(), 'Missing Stage 4.1 warm-start ckpt: %s' % EXPECTED_STAGE4P1_CKPT
    ws_sha = sha256_file(EXPECTED_STAGE4P1_CKPT)
    ws_bytes = int(EXPECTED_STAGE4P1_CKPT.stat().st_size)
    assert ws_sha == EXPECTED_STAGE4P1_SHA256 and ws_bytes == EXPECTED_STAGE4P1_BYTES
    root_free_mib = shutil.disk_usage('/').free / (1024 ** 2)
    data_free_gib = shutil.disk_usage(ROOT).free / (1024 ** 3)
    assert root_free_mib >= 256.0, 'Root disk < 256 MiB: %.1f MiB' % root_free_mib
    assert data_free_gib >= 30.0, '/data disk < 30 GiB: %.2f GiB' % data_free_gib

    report = {
        'plan_id': PLAN_ID,
        'passed': True,
        'head': head,
        'branch': branch,
        'dirty': dirty,
        'eval_metrics_sha256': em_sha,
        'protected_historical_diff_lines': 0,
        'stage4p2_task_methods': s4p2_methods,
        'new_reward_method_names_added': 0,
        'action_rate_slice_unit_tests': slice_test,
        'dual_freeze_unit_test': freeze_test,
        'warmstart_stage4p1_ckpt': {
            'path': str(EXPECTED_STAGE4P1_CKPT),
            'bytes': ws_bytes,
            'sha256': ws_sha,
        },
        'disk_free_root_mib': round(root_free_mib, 1),
        'disk_free_data_gib': round(data_free_gib, 2),
    }
    out_p = ROOT / 'reports/stage4p2_arm_buzz_preflight.json'
    write_json(out_p, report)
    print('STAGE4P2_PREFLIGHT_PASS report=%s head=%s dirty=%s root_mib=%.1f data_gib=%.2f' % (
        out_p, head, dirty, root_free_mib, data_free_gib
    ), flush=True)


if __name__ == '__main__':
    main()
