#!/usr/bin/env python3
"""Pure-CPU preflight for a2wz1-stage2-clean60n-h043-8k-20261210.

Verifies:
1. Warm-start Stage 2.1 model_5000.pt SHA256 exact match & eval_metrics.py hash;
2. Strict single-variable diff vs A2WStage2Clean60nCfg:
   - rewards.scales diff: ONLY base_height (0.35 -> 0.50);
   - rewards attr diff: ONLY base_height_target (0.48 -> 0.43) and base_height_sigma (0.02 -> 0.04);
   - Smooth bounded r_base_height at 0.48 / 0.43 / 0.35 m == 0.1433 / 0.5000 / 0.0677;
   - init_state.default_joint_angles & init_state.pos strictly unchanged;
   - ZERO forbidden reward walls (base_height_floor == 0.0, no ee_pos_subcm/front_thigh_fold/rear_wheel_x/roll split);
3. Full Clean 60N parity: anisotropic [60, 30, 40] N / ||F||_2 <= 60 N sampling & combined net bound,
   PPO linear entropy annealing (0.0020 -> 0.0004 over u=200..6000) + max_log_std = -0.70,
   workspace (0.72 / 0.76 m), orthogonal yaw norm identity + offset_target parity, and 3 video trajectories.
"""
# IMPORTANT: import isaacgym before torch (CPU-only: CUDA_VISIBLE_DEVICES='' must be set by caller)
import isaacgym
import legged_gym.envs  # noqa: F401
from isaacgym.torch_utils import quat_from_euler_xyz

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
ROOT = CODE.parent

from bootstrap.eval_metrics import offset_target
from bootstrap.isaaclab_bringup_common import sha256_file, write_json
from bootstrap.stage2_force_eval import (
    force60n_60_targets,
    workspace_condpose60_targets_clean60n,
)
from legged_gym.b2_gym_learn.rsl_rl_stage2.actor_critic import ActorCriticStage2LogStd, ProprioEstimatorStage2
from legged_gym.b2_gym_learn.rsl_rl_stage2.ppo import PPOStage2
from legged_gym.envs.a2w.stage2_clean60n_config import A2WStage2Clean60nCfg, A2WStage2Clean60nTrainCfg
from legged_gym.envs.a2w.stage2_clean60n_h043_config import (
    A2WStage2Clean60nH043Cfg,
    A2WStage2Clean60nH043TrainCfg,
)
from legged_gym.envs.a2w.stage2_clean60n_task import (
    bound_combined_forces_anisotropic,
    clean60n_curriculum_limits,
    compute_annealed_entropy_coef,
    sample_clean60n_aniso_3d_force,
)
from legged_gym.envs.a2w.stage2p1_force_task import compute_orthogonal_yaw_ee_and_admittance
from legged_gym.utils import class_to_dict

PLAN_ID = 'a2wz1-stage2-clean60n-h043-8k-20261210'
EXPECTED_WARMSTART_PATH = ROOT / 'runs/a2wz1-stage2p1-train-a01/models/model_5000.pt'
EXPECTED_WARMSTART_SHA256 = 'e25fdf8cfb2c231b9db525fdb88eaf72cbca5346bcb9875cf34da400e05bae1e'
EXPECTED_WARMSTART_BYTES = 18879140
EXPECTED_EVAL_METRICS_SHA256 = '3dc6291e8d8a43edf76e9bf7ff6a67abdffb53a970b9adf5c6f2db6a07963fbc'


def _diff_dicts(a, b, prefix=''):
    diffs = {}
    for k in sorted(set(a) | set(b)):
        path = f'{prefix}.{k}' if prefix else k
        va, vb = a.get(k, '<MISSING>'), b.get(k, '<MISSING>')
        if isinstance(va, dict) and isinstance(vb, dict):
            diffs.update(_diff_dicts(va, vb, path))
        elif va != vb:
            diffs[path] = [va, vb]
    return diffs


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES', '') == '', 'Preflight must hide CUDA (CUDA_VISIBLE_DEVICES="")'
    assert not torch.cuda.is_available(), 'CUDA must not be initialized during CPU preflight!'

    cfg = A2WStage2Clean60nH043Cfg()
    tcfg = A2WStage2Clean60nH043TrainCfg()
    base_cfg = A2WStage2Clean60nCfg()
    base_tcfg = A2WStage2Clean60nTrainCfg()

    # 1. Warm-start hash & eval_metrics hash
    ws_path = EXPECTED_WARMSTART_PATH.resolve(strict=True)
    ws_sha = sha256_file(ws_path)
    ws_bytes = int(ws_path.stat().st_size)
    assert ws_sha == EXPECTED_WARMSTART_SHA256 and ws_bytes == EXPECTED_WARMSTART_BYTES, (
        'Warm-start SHA256/bytes mismatch: sha=%s bytes=%d' % (ws_sha, ws_bytes)
    )
    eval_metrics_sha = sha256_file(CODE / 'bootstrap/eval_metrics.py')
    assert eval_metrics_sha == EXPECTED_EVAL_METRICS_SHA256, (
        'eval_metrics.py SHA256 mismatch: ' + eval_metrics_sha
    )

    # 2. Strict single-variable config diff vs A2WStage2Clean60nCfg & TrainCfg
    cfg_diffs = _diff_dicts(class_to_dict(base_cfg), class_to_dict(cfg))
    expected_cfg_diffs = {
        'rewards.base_height_target': [0.48, 0.43],
        'rewards.base_height_sigma': [0.02, 0.04],
        'rewards.scales.base_height': [0.35, 0.50],
    }
    assert cfg_diffs == expected_cfg_diffs, (
        'Expected ONLY the 3 smooth base_height parameters to differ from Clean 60N! Got: %s' % cfg_diffs
    )
    tcfg_diffs = _diff_dicts(class_to_dict(base_tcfg), class_to_dict(tcfg))
    assert tcfg_diffs == {'runner.experiment_name': ['a2wz1_stage2_clean60n', 'a2wz1_stage2_clean60n_h043']}, (
        'Unexpected TrainCfg diff vs Clean 60N: %s' % tcfg_diffs
    )

    # Verify default_joint_angles & init_state.pos strictly unchanged
    assert dict(cfg.init_state.default_joint_angles) == dict(base_cfg.init_state.default_joint_angles)
    assert list(cfg.init_state.pos) == [0.0, 0.0, 0.55]

    # Verify smooth bounded base_height reward curve at 0.48 / 0.43 / 0.35 m
    def _r_bh(h):
        return float(cfg.rewards.scales.base_height) * math.exp(
            -abs(h - float(cfg.rewards.base_height_target)) / float(cfg.rewards.base_height_sigma)
        )

    r_048 = _r_bh(0.48)
    r_043 = _r_bh(0.43)
    r_035 = _r_bh(0.35)
    assert abs(r_048 - 0.1432523984) < 1e-6, r_048
    assert abs(r_043 - 0.5000000000) < 1e-9, r_043
    assert abs(r_035 - 0.0676676416) < 1e-6, r_035

    # Verify zero forbidden walls
    assert float(cfg.rewards.scales.base_height_floor) == 0.0
    assert float(cfg.rewards.scales.thigh_calf_mirror) == -0.8
    assert float(cfg.rewards.scales.collision) == -0.5
    assert float(cfg.rewards.scales.hip_mirror) == -0.2
    assert float(cfg.rewards.scales.arm_deviation) == -0.1
    assert float(cfg.rewards.scales.orientation) == -0.5
    assert float(cfg.rewards.cond_ori_extra_scale) == 2.5
    for forbidden in ('ee_pos_subcm', 'front_thigh_fold', 'rear_wheel_x'):
        assert not hasattr(cfg.rewards.scales, forbidden), 'Forbidden wall term present: ' + forbidden
    assert not hasattr(cfg.rewards, 'roll_orientation_scale'), 'Forbidden roll split present!'

    # 3. Anisotropic [60, 30, 40] N curriculum + 100K sampling + 50K combined net bound
    c200 = clean60n_curriculum_limits(200)
    c2200 = clean60n_curriculum_limits(2200)
    assert c200[0] == (30.0, 30.0, 30.0) and abs(c200[1] - 40.0) < 1e-6
    assert c2200[0] == (60.0, 30.0, 40.0) and abs(c2200[1] - 60.0) < 1e-6

    torch.manual_seed(20261210)
    lim_xyz = tuple(float(v) for v in cfg.commands.force_per_axis_max_xyz_n)
    f100k = sample_clean60n_aniso_3d_force(
        100000, axis_lim_xyz=lim_xyz, norm_lim=60.0, device=torch.device('cpu'),
        end_norm=60.0, band_probs=tuple(cfg.commands.force_band_probs),
        band_ranges=tuple(tuple(r) for r in cfg.commands.force_band_ranges_n),
        single_axis_prob=float(cfg.commands.force_single_axis_prob),
    )
    max_xyz = [float(f100k[:, c].abs().max().item()) for c in range(3)]
    max_norm = float(torch.norm(f100k, dim=1).max().item())
    assert max_xyz[0] <= 60.0 + 1e-4 and max_xyz[1] <= 30.0 + 1e-4 and max_xyz[2] <= 40.0 + 1e-4 and max_norm <= 60.0 + 1e-4
    assert max_xyz[0] > 55.0 and max_xyz[1] > 28.0 and max_xyz[2] > 38.0
    fe_c, fc_c = bound_combined_forces_anisotropic(f100k[:50000], f100k[50000:], lim_xyz, 60.0)
    fnet = fe_c + fc_c
    net_max_xyz = [float(fnet[:, c].abs().max().item()) for c in range(3)]
    net_max_norm = float(torch.norm(fnet, dim=1).max().item())
    assert net_max_xyz[0] <= 60.0 + 1e-4 and net_max_xyz[1] <= 30.0 + 1e-4 and net_max_xyz[2] <= 40.0 + 1e-4 and net_max_norm <= 60.0 + 1e-4

    # 4. Entropy linear annealing + max_log_std = -0.70
    e200 = compute_annealed_entropy_coef(200)
    e3100 = compute_annealed_entropy_coef(3100)
    e6000 = compute_annealed_entropy_coef(6000)
    assert abs(e200 - 0.0020) < 1e-9 and abs(e3100 - 0.0012) < 1e-9 and abs(e6000 - 0.0004) < 1e-9

    ac = ActorCriticStage2LogStd(258, 131, 22, (64, 32), (64, 32), init_log_std=0.0)
    est = ProprioEstimatorStage2(1704, 6, (64, 32))
    ppo = PPOStage2(
        ac, est, num_learning_epochs=1, num_mini_batches=2,
        entropy_coef=tcfg.algorithm.entropy_coef, max_log_std=tcfg.algorithm.max_log_std, device='cpu',
    )
    ppo.init_storage(8, 4, 258, 1704, 131, 6, 22)
    with torch.no_grad():
        ac.log_std.data.fill_(0.2)
    ppo.apply_unfreeze_std_floor(0.15)
    assert float(ac.log_std.max().item()) <= -0.70 + 1e-6

    # 5. Workspace & offset_target parity + 1:1 Clean 60N video trajectories
    n_test = 64
    yaw = torch.linspace(-math.pi, math.pi, n_test)
    yq = quat_from_euler_xyz(torch.zeros(n_test), torch.zeros(n_test), yaw)
    l0 = torch.randn((n_test, 3)) * 0.5
    l0[:, 2] = 0.52
    eg = torch.tensor([[0.45, 0.05, 0.55]]).expand(n_test, 3).clone()
    ep = l0 + torch.randn((n_test, 3)) * 0.15
    ep[:, 2] = 0.55 + torch.randn(n_test) * 0.10
    few = torch.randn((n_test, 3)) * 6.0
    fcl = torch.randn((n_test, 3)) * 6.0
    ee_raw_w, ee_pos_h, ee_tgt_h, ee_tgt_w, _ = compute_orthogonal_yaw_ee_and_admittance(
        link0_pos_w=l0, yaw_q=yq, ee_pos_w=ep, ee_goal_hybrid=eg,
        f_ext_w=few, f_cmd_local=fcl, admittance_kp=200.0,
        ws_x_range=cfg.commands.ws_x_range, ws_y_range=cfg.commands.ws_y_range, ws_z_range=cfg.commands.ws_z_range,
        ws_shoulder_z_offset=cfg.commands.ws_shoulder_z_offset, ws_shoulder_max_radius=cfg.commands.ws_shoulder_max_radius,
    )
    norm_id_err = float((torch.norm(ee_pos_h - ee_tgt_h, dim=1) - torch.norm(ep - ee_tgt_w, dim=1)).abs().max().item())
    offset_err = float(np.linalg.norm(ee_tgt_w.numpy() - offset_target(ee_raw_w.numpy(), few.numpy(), fcl.numpy(), yq.numpy(), 200.0), axis=-1).max())
    assert norm_id_err < 1e-5 and offset_err < 1e-5

    _, _, _, ws_10, _, _, _ = workspace_condpose60_targets_clean60n(10.0)
    _, _, _, _, ws_fe_50, ws_fc_50, _ = workspace_condpose60_targets_clean60n(50.0)
    _, _, _, f60_27, _, f60_fc_27, _ = force60n_60_targets(27.0)
    assert abs(ws_10[0] - 0.68) < 1e-6 and abs(ws_fe_50[0] - 60.0) < 1e-5 and abs(ws_fc_50[0] + 60.0) < 1e-5
    assert abs(f60_27[0] - 0.38) < 1e-6 and abs(f60_fc_27[0] - 60.0) < 1e-5

    out = {
        'plan_id': PLAN_ID,
        'timestamp_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'passed': True,
        'warmstart': {'path': str(ws_path), 'bytes': ws_bytes, 'sha256': ws_sha},
        'eval_metrics_py_sha256': eval_metrics_sha,
        'single_variable_diff_vs_clean60n': {
            'cfg_diffs': cfg_diffs,
            'train_cfg_diffs': tcfg_diffs,
            'default_joint_angles_unchanged': True,
            'init_state_pos_unchanged': list(cfg.init_state.pos),
            'r_base_height_curve': {
                'h_0p48_m': round(r_048, 6),
                'h_0p43_m': round(r_043, 6),
                'h_0p35_m': round(r_035, 6),
            },
            'forbidden_walls_present': [],
        },
        'anisotropic_60n_100k': {
            'max_xyz_N': [round(v, 4) for v in max_xyz],
            'max_norm_N': round(max_norm, 4),
            'combined_50k_net_max_xyz_N': [round(v, 4) for v in net_max_xyz],
            'combined_50k_net_max_norm_N': round(net_max_norm, 4),
        },
        'ppo_entropy_anneal': {
            'u200_3100_6000': [e200, e3100, e6000],
            'max_log_std': float(tcfg.algorithm.max_log_std),
            'log_std_after_unfreeze_max': round(float(ac.log_std.max().item()), 6),
        },
        'comfortable_workspace': {
            'train_pos_x_range': list(cfg.goal_ee.pos_x_range),
            'ws_x_range': list(cfg.commands.ws_x_range),
            'ws_shoulder_max_radius': float(cfg.commands.ws_shoulder_max_radius),
            'norm_identity_max_err_m': norm_id_err,
            'offset_target_max_err_m': offset_err,
        },
    }
    report_path = ROOT / 'reports/stage2_clean60n_h043_preflight.json'
    write_json(report_path, out)
    print('STAGE2_CLEAN60N_H043_PREFLIGHT_OK', json.dumps({
        'cfg_diffs': cfg_diffs,
        'r_base_height_048_043_035': [round(r_048, 4), round(r_043, 4), round(r_035, 4)],
        'max_xyz': [round(v, 2) for v in max_xyz],
        'report': str(report_path),
    }), flush=True)


if __name__ == '__main__':
    main()
