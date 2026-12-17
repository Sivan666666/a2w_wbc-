#!/usr/bin/env python3
"""Pure-CPU preflight for a2wz1-stage2p2-condpose-force100n-10k-20261206.

Verifies:
1. Warm-start Stage 2.1 model_5000.pt SHA256 exact match;
2. Task-conditioned orientation weight: (z=0.85, F=0)->-3.0, (z=0.85, F_eq=60N)->~-0.5, (z=0.25, F=0)->-0.5;
3. 40->100N curriculum curve (u=0/200->40N, u=1700->70N, u=3200/10000->100N) & 100k 3-band + single-axis distribution;
4. Orthogonal base_yaw norm identity (<1e-5 m), offset_target parity (<1e-5 m), 50-deg arm/thigh deviation, tilt_comfort fence.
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
from legged_gym.envs.a2w.stage2p1_force_task import compute_orthogonal_yaw_ee_and_admittance
from legged_gym.envs.a2w.stage2p2_force_config import A2WStage2p2ForceCfg, A2WStage2p2ForceTrainCfg
from legged_gym.envs.a2w.stage2p2_force_task import (
    A2WStage2p2ForceTask,
    compute_conditioned_orientation_weight,
    sample_stage2p2_3d_force,
    stage2p2_curriculum_limits,
)

PLAN_ID = 'a2wz1-stage2p2-condpose-force100n-10k-20261206'
EXPECTED_WARMSTART_PATH = ROOT / 'runs/a2wz1-stage2p1-train-a01/models/model_5000.pt'
EXPECTED_WARMSTART_SHA256 = 'e25fdf8cfb2c231b9db525fdb88eaf72cbca5346bcb9875cf34da400e05bae1e'
EXPECTED_WARMSTART_BYTES = 18879140


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES', '') == '', 'Preflight must hide CUDA (CUDA_VISIBLE_DEVICES="")'
    assert not torch.cuda.is_available(), 'CUDA must not be initialized during CPU preflight!'

    cfg = A2WStage2p2ForceCfg()
    tcfg = A2WStage2p2ForceTrainCfg()

    # 1. Warm-start hash check
    ws_path = EXPECTED_WARMSTART_PATH.resolve(strict=True)
    ws_sha = sha256_file(ws_path)
    ws_bytes = int(ws_path.stat().st_size)
    assert ws_sha == EXPECTED_WARMSTART_SHA256 and ws_bytes == EXPECTED_WARMSTART_BYTES, (
        'Warm-start SHA256/bytes mismatch: sha=%s bytes=%d' % (ws_sha, ws_bytes)
    )

    # Guardrail checks
    assert float(cfg.rewards.base_height_target) == 0.48
    assert float(cfg.rewards.base_height_sigma) == 0.02
    assert float(cfg.rewards.scales.orientation) == -0.5
    assert float(cfg.rewards.scales.tilt_comfort) == -8.0
    assert float(cfg.rewards.tilt_comfort_limit_rad) == 0.61
    assert float(cfg.commands.admittance_kp) == 200.0
    assert float(cfg.commands.force_per_axis_max_n) == 100.0
    assert float(cfg.commands.force_norm_max_n) == 100.0
    assert float(cfg.commands.force_ramp_s) == 0.40
    assert list(cfg.commands.force_duration_range_s) == [2.0, 5.0]
    assert int(tcfg.runner.actor_freeze_updates) == 200
    assert int(tcfg.runner.max_iterations) == 10000

    # 2. Task-conditioned orientation weight checks
    z_cases = torch.tensor([0.85, 0.85, 0.25, 0.525, 0.85], dtype=torch.float32)
    f_ext_cases = torch.tensor(
        [
            [0.0, 0.0, 0.0],       # High-Z unloaded -> -3.0
            [60.0, 0.0, 0.0],      # High-Z heavy equilibrium (F_ext + F_cmd = 0) -> ~-0.5
            [0.0, 0.0, 0.0],       # Low-Z unloaded -> -0.5
            [0.0, 0.0, 0.0],       # Mid-Z (0.525) unloaded -> -1.75
            [0.0, 0.0, 0.0],       # High-Z active F_cmd=40N -> ~-0.502
        ],
        dtype=torch.float32,
    )
    f_cmd_cases = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [-60.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [40.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    w_eff, mult = compute_conditioned_orientation_weight(
        z_cases, f_ext_cases, f_cmd_cases,
        base_w=0.5, extra_w=cfg.rewards.cond_ori_extra_scale,
        z_lo=cfg.rewards.cond_ori_z_low, z_hi=cfg.rewards.cond_ori_z_high,
        f_sigma=cfg.rewards.cond_ori_force_sigma_n,
    )
    w_list = [float(x) for x in w_eff.tolist()]
    assert abs(w_list[0] - (-3.0)) < 1e-6, 'High-Z unloaded expected -3.0, got %.6f' % w_list[0]
    assert abs(w_list[1] - (-0.5)) < 1e-5, 'High-Z eq 60N expected ~-0.5, got %.6f' % w_list[1]
    assert abs(w_list[2] - (-0.5)) < 1e-6, 'Low-Z unloaded expected -0.5, got %.6f' % w_list[2]
    assert abs(w_list[3] - (-1.75)) < 1e-6, 'Mid-Z unloaded expected -1.75, got %.6f' % w_list[3]
    assert abs(w_list[4] - (-0.5)) < 3e-3, 'High-Z active 40N expected ~-0.5, got %.6f' % w_list[4]

    # 3. Curriculum curve checks
    curr_pts = {}
    for u_i, exp_norm in ((0, 40.0), (200, 40.0), (1700, 70.0), (3200, 100.0), (10000, 100.0)):
        ax_l, nm_l, sc = stage2p2_curriculum_limits(u_i)
        assert abs(nm_l - exp_norm) < 1e-6, 'u=%d expected norm=%.1f got %.4f' % (u_i, exp_norm, nm_l)
        curr_pts[str(u_i)] = {'axis_lim_n': round(ax_l, 3), 'norm_lim_n': round(nm_l, 3), 'scale': round(sc, 4)}

    # 4. 100k 3-band stratified + single-axis sampling check at full 100 N
    torch.manual_seed(20261206)
    f100k = sample_stage2p2_3d_force(
        100000,
        axis_lim=100.0,
        norm_lim=100.0,
        device=torch.device('cpu'),
        end_norm=100.0,
        band_probs=tuple(cfg.commands.force_band_probs),
        band_ranges=tuple(tuple(r) for r in cfg.commands.force_band_ranges_n),
        single_axis_prob=float(cfg.commands.force_single_axis_prob),
    )
    norms = torch.norm(f100k, dim=1)
    max_axis_obs = float(f100k.abs().max().item())
    max_norm_obs = float(norms.max().item())
    small_frac = float(((norms >= 3.0 - 1e-4) & (norms <= 15.0 + 1e-4)).float().mean().item())
    mid_frac = float(((norms > 15.0 + 1e-4) & (norms <= 45.0 + 1e-4)).float().mean().item())
    high_frac = float(((norms > 45.0 + 1e-4) & (norms <= 100.0 + 1e-4)).float().mean().item())
    nz_axes = (f100k.abs() > 1e-6).sum(dim=1)
    single_axis_frac = float((nz_axes == 1).float().mean().item())
    assert max_axis_obs <= 100.0 + 1e-4 and max_norm_obs <= 100.0 + 1e-4
    assert 0.24 <= small_frac <= 0.26, 'small_frac=%f' % small_frac
    assert 0.34 <= mid_frac <= 0.36, 'mid_frac=%f' % mid_frac
    assert 0.39 <= high_frac <= 0.41, 'high_frac=%f' % high_frac
    assert 0.29 <= single_axis_frac <= 0.31, 'single_axis_frac=%f' % single_axis_frac

    # 5. Orthogonal base_yaw norm identity & offset_target parity at 25-deg pitch + random yaw
    n_test = 64
    yaw = torch.linspace(-math.pi, math.pi, n_test)
    zeros = torch.zeros(n_test)
    yaw_q = quat_from_euler_xyz(zeros, zeros, yaw)
    link0_pos = torch.randn((n_test, 3)) * 0.5
    link0_pos[:, 2] = 0.52
    ee_goal_h = torch.zeros((n_test, 3))
    ee_goal_h[:, 0] = 0.50
    ee_goal_h[:, 1] = 0.05
    ee_goal_h[:, 2] = 0.55
    ee_pos_w = link0_pos + torch.randn((n_test, 3)) * 0.15
    ee_pos_w[:, 2] = 0.55 + torch.randn(n_test) * 0.10
    # Unclamped 25 N force for exact parity with eval_metrics.offset_target()
    f_ext_w = torch.randn((n_test, 3)) * 8.0
    f_cmd_l = torch.randn((n_test, 3)) * 8.0
    ee_raw_w, ee_pos_h, ee_tgt_h, ee_tgt_w, _ = compute_orthogonal_yaw_ee_and_admittance(
        link0_pos_w=link0_pos,
        yaw_q=yaw_q,
        ee_pos_w=ee_pos_w,
        ee_goal_hybrid=ee_goal_h,
        f_ext_w=f_ext_w,
        f_cmd_local=f_cmd_l,
        admittance_kp=200.0,
        ws_x_range=cfg.commands.ws_x_range,
        ws_y_range=cfg.commands.ws_y_range,
        ws_z_range=cfg.commands.ws_z_range,
        ws_shoulder_z_offset=cfg.commands.ws_shoulder_z_offset,
        ws_shoulder_max_radius=cfg.commands.ws_shoulder_max_radius,
    )
    norm_id_err = float((torch.norm(ee_pos_h - ee_tgt_h, dim=1) - torch.norm(ee_pos_w - ee_tgt_w, dim=1)).abs().max().item())
    assert norm_id_err < 1e-5, 'norm_id_err=%e' % norm_id_err

    ref_off_w = offset_target(
        ee_raw_w.numpy(), f_ext_w.numpy(), f_cmd_l.numpy(), yaw_q.numpy(), 200.0
    )
    offset_err = float(np.linalg.norm(ee_tgt_w.numpy() - ref_off_w, axis=-1).max())
    assert offset_err < 1e-5, 'offset_err=%e' % offset_err

    # 6. 50-deg arm/thigh deviation & tilt_comfort fence on mock task instance
    class _Mock:
        pass
    m = _Mock()
    m.cfg = cfg
    m.ari = torch.arange(6)
    m.li = torch.arange(12)
    m.dof_pos = torch.full((4, 12), 0.35)
    m.default_dof_pos = torch.zeros((4, 12))
    angles_deg = [0.0, 25.0, 35.0, 40.0, 50.0]
    m.projected_gravity = torch.tensor([[math.sin(math.radians(a)), 0.0, -math.cos(math.radians(a))] for a in angles_deg])
    arm_val = float(A2WStage2p2ForceTask._reward_arm_deviation(m)[0].item())
    tc_val = float(A2WStage2p2ForceTask._reward_thigh_calf_deviation(m)[0].item())
    tilt_pen = [float(x) for x in A2WStage2p2ForceTask._reward_tilt_comfort(m).tolist()]
    assert arm_val > 0.0 and tc_val > 0.0
    assert tilt_pen[0] == 0.0 and tilt_pen[1] == 0.0 and tilt_pen[2] < 1e-6
    assert tilt_pen[3] > 0.0 and tilt_pen[4] > tilt_pen[3]

    out = {
        'plan_id': PLAN_ID,
        'timestamp_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'passed': True,
        'warmstart': {'path': str(ws_path), 'bytes': ws_bytes, 'sha256': ws_sha},
        'conditioned_orientation': {
            'highZ_0p85_unloaded': round(w_list[0], 6),
            'highZ_0p85_eq60N': round(w_list[1], 6),
            'lowZ_0p25_unloaded': round(w_list[2], 6),
            'midZ_0p525_unloaded': round(w_list[3], 6),
            'highZ_0p85_act40N': round(w_list[4], 6),
        },
        'curriculum_checkpoints': curr_pts,
        'sampling_100k': {
            'small_3_15_frac': round(small_frac, 4),
            'mid_15_45_frac': round(mid_frac, 4),
            'high_45_100_frac': round(high_frac, 4),
            'single_axis_frac': round(single_axis_frac, 4),
            'max_axis_N': round(max_axis_obs, 4),
            'max_norm_N': round(max_norm_obs, 4),
        },
        'geometry_and_fences': {
            'norm_identity_max_err_m': norm_id_err,
            'offset_target_max_err_m': offset_err,
            'arm_dev_50deg': round(arm_val, 4),
            'thigh_calf_dev_50deg': round(tc_val, 4),
            'tilt_comfort_0_25_35_40_50deg': [round(x, 6) for x in tilt_pen],
        },
    }
    report_path = ROOT / 'reports/stage2p2_preflight.json'
    write_json(report_path, out)
    print('STAGE2P2_PREFLIGHT_OK', json.dumps({
        'w_high_0N': out['conditioned_orientation']['highZ_0p85_unloaded'],
        'w_high_eq60N': out['conditioned_orientation']['highZ_0p85_eq60N'],
        'w_low_0N': out['conditioned_orientation']['lowZ_0p25_unloaded'],
        'small_mid_high': [round(small_frac, 4), round(mid_frac, 4), round(high_frac, 4)],
        'single_axis': round(single_axis_frac, 4),
        'norm_err': norm_id_err,
        'report': str(report_path),
    }), flush=True)


if __name__ == '__main__':
    main()
