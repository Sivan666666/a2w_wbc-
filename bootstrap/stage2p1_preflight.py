#!/usr/bin/env python3
"""Pure-CPU preflight for a2wz1-stage2p1-force-polish-5k-20261205 (zero CUDA/Isaac Gym sim init)."""
import json
import math
import os
import sys
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
assert 'UNIFP_GPU_UUID' not in os.environ, 'CPU preflight requires unset UNIFP_GPU_UUID'

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
ROOT = CODE.parent

import isaacgym  # noqa: F401
from isaacgym.torch_utils import quat_from_euler_xyz
import numpy as np
import torch

from bootstrap.eval_metrics import offset_target
from bootstrap.isaaclab_bringup_common import sha256_file, write_json
from legged_gym.b2_gym_learn.rsl_rl_stage2 import ActorCriticStage2LogStd, ProprioEstimatorStage2
from legged_gym.envs.a2w.stage2p1_force_config import A2WStage2p1ForceCfg, A2WStage2p1ForceTrainCfg
from legged_gym.envs.a2w.stage2p1_force_task import (
    A2WStage2p1ForceTask,
    compute_orthogonal_yaw_ee_and_admittance,
    sample_stratified_3d_force,
)
from legged_gym.utils import class_to_dict

PLAN_ID = 'a2wz1-stage2p1-force-polish-5k-20261205'
EXPECTED_STAGE2_SHA256 = '2b7bdbb064fe966f93f5664ac962f24de07abbdda21e53b1c044a6ca2737e75d'
EXPECTED_STAGE2_BYTES = 18879374
STAGE2_CKPT = ROOT / 'runs/a2wz1-stage2-force-train-a03/models/model_10000.pt'


def check_guardrails_and_checkpoint():
    cfg = A2WStage2p1ForceCfg()
    tcfg = A2WStage2p1ForceTrainCfg()
    assert float(cfg.rewards.base_height_target) == 0.48
    assert float(cfg.rewards.base_height_sigma) == 0.02
    assert float(cfg.rewards.scales.orientation) == -0.5
    assert float(cfg.rewards.tilt_comfort_limit_rad) == 0.61
    assert float(cfg.rewards.scales.tilt_comfort) == -8.0
    assert float(cfg.commands.admittance_kp) == 200.0
    assert int(tcfg.runner.actor_freeze_updates) == 200
    assert float(tcfg.runner.unfreeze_min_std) == 0.15
    assert int(tcfg.runner.max_iterations) == 5000

    active_rewards = {k: v for k, v in class_to_dict(cfg.rewards.scales).items() if v != 0}
    assert len(active_rewards) == 31, 'Expected 30 TurnParity + tilt_comfort = 31, got %d' % len(active_rewards)

    ckpt_p = STAGE2_CKPT.resolve(strict=True)
    sha = sha256_file(ckpt_p)
    nbytes = int(ckpt_p.stat().st_size)
    assert sha == EXPECTED_STAGE2_SHA256 and nbytes == EXPECTED_STAGE2_BYTES, (sha, nbytes)

    loaded = torch.load(str(ckpt_p), map_location='cpu')
    assert loaded.get('format') == 'rsl_rl_stage2_v1' and int(loaded.get('iter', -1)) == 10000
    ac = ActorCriticStage2LogStd(258, 131, 22)
    est = ProprioEstimatorStage2(1704, 6)
    ac.load_state_dict(loaded['model_state_dict'], strict=True)
    est.load_state_dict(loaded['estimator_state_dict'], strict=True)
    min_std = float(torch.exp(ac.log_std).min().item())
    return {
        'checkpoint_path': str(ckpt_p),
        'checkpoint_sha256': sha,
        'checkpoint_bytes': nbytes,
        'isomorphic_strict_load_ok': True,
        'stage2_min_std': round(min_std, 6),
        'active_reward_count': len(active_rewards),
    }


def check_orthogonal_geometry():
    torch.manual_seed(0)
    cfg = A2WStage2p1ForceCfg()
    n = 256
    # Arbitrary 3D poses with forward pitch = +25 deg (+ random yaw in [-pi, pi])
    yaw = (torch.rand(n) * 2.0 - 1.0) * math.pi
    yaw_q = quat_from_euler_xyz(torch.zeros(n), torch.zeros(n), yaw)
    link0_pos = torch.randn((n, 3)) * 0.5
    link0_pos[:, 2] = 0.52

    # Unclamped interior points so workspace clamp does not bind
    ee_goal_h = torch.zeros((n, 3))
    ee_goal_h[:, 0] = 0.48
    ee_goal_h[:, 1] = 0.05 * torch.randn(n)
    ee_goal_h[:, 2] = 0.50 + 0.08 * torch.randn(n)
    ee_pos_w = link0_pos + torch.randn((n, 3)) * 0.2
    ee_pos_w[:, 2] = 0.45 + 0.15 * torch.randn(n)

    f_ext_w = (torch.rand((n, 3)) * 2.0 - 1.0) * 10.0
    f_cmd_l = (torch.rand((n, 3)) * 2.0 - 1.0) * 10.0

    ee_raw_w, ee_pos_h, ee_tgt_h, ee_tgt_w, adm_d = compute_orthogonal_yaw_ee_and_admittance(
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
    err_h = torch.norm(ee_pos_h - ee_tgt_h, dim=1)
    err_w = torch.norm(ee_pos_w - ee_tgt_w, dim=1)
    norm_identity_max_err = float((err_h - err_w).abs().max().item())
    assert norm_identity_max_err < 1e-5, 'Orthogonal norm identity failed: %g' % norm_identity_max_err

    # Unclamped equivalence with eval_metrics.offset_target()
    expected_w = offset_target(
        ee_raw_w.numpy(), f_ext_w.numpy(), f_cmd_l.numpy(), yaw_q.numpy(), 200.0
    )
    unclamped_max_err = float(np.max(np.abs(expected_w - ee_tgt_w.numpy())))
    assert unclamped_max_err < 1e-5, 'Unclamped offset_target mismatch: %g' % unclamped_max_err

    return {
        'norm_identity_max_err_m': norm_identity_max_err,
        'unclamped_offset_target_max_err_m': unclamped_max_err,
        'passed': True,
    }


def check_rewards_no_45deg_gate_and_tilt_fence():
    class _Dummy:
        pass

    cfg = A2WStage2p1ForceCfg()
    d = _Dummy()
    d.cfg = cfg
    d.ari = torch.arange(12, 18)
    d.li = torch.arange(0, 12)
    d.default_dof_pos = torch.zeros((1, 23))
    d.dof_pos = torch.full((4, 23), 0.35)
    # 50 deg tilt -> -projected_gravity_z = cos(50 deg) = 0.6428 < 0.7 (would be 0 under old reward-hack gate!)
    tilt_50 = math.radians(50.0)
    d.projected_gravity = torch.tensor([[math.sin(tilt_50), 0.0, -math.cos(tilt_50)]] * 4, dtype=torch.float32)

    arm_val = float(A2WStage2p1ForceTask._reward_arm_deviation(d).mean().item())
    tc_val = float(A2WStage2p1ForceTask._reward_thigh_calf_deviation(d).mean().item())
    assert arm_val > 1.0 and tc_val > 1.0, (arm_val, tc_val)

    # Check tilt_comfort at 0, 20, 34.9, 35.0 (<=0.61 rad) vs 40, 45, 55 deg
    angles_deg = [0.0, 20.0, 34.9, 40.0, 45.0, 55.0]
    d.projected_gravity = torch.tensor(
        [[math.sin(math.radians(a)), 0.0, -math.cos(math.radians(a))] for a in angles_deg],
        dtype=torch.float32,
    )
    raw_tc = A2WStage2p1ForceTask._reward_tilt_comfort(d)
    scaled_tc = (float(cfg.rewards.scales.tilt_comfort) * raw_tc).tolist()
    assert scaled_tc[0] == 0.0 and scaled_tc[1] == 0.0 and scaled_tc[2] == 0.0, scaled_tc
    assert scaled_tc[3] < 0.0 and scaled_tc[4] < scaled_tc[3] and scaled_tc[5] < scaled_tc[4], scaled_tc

    return {
        'arm_deviation_at_50deg': round(arm_val, 4),
        'thigh_calf_deviation_at_50deg': round(tc_val, 4),
        'tilt_comfort_scaled_by_deg': {str(a): round(v, 5) for a, v in zip(angles_deg, scaled_tc)},
        'passed': True,
    }


def check_stratified_force_sampling():
    torch.manual_seed(42)
    cfg = A2WStage2p1ForceCfg()
    n = 100000
    f = sample_stratified_3d_force(
        n=n,
        max_axis=float(cfg.commands.force_per_axis_max_n),
        max_norm=float(cfg.commands.force_norm_max_n),
        device='cpu',
        scale=1.0,
        small_band_prob=float(cfg.commands.force_small_band_prob),
        small_range=tuple(cfg.commands.force_small_band_range_n),
        high_range=tuple(cfg.commands.force_high_band_range_n),
        single_axis_prob=float(cfg.commands.force_single_axis_prob),
    )
    norms = torch.norm(f, dim=1)
    max_axis_obs = float(f.abs().max().item())
    max_norm_obs = float(norms.max().item())
    small_frac = float(((norms >= 2.99) & (norms <= 15.01)).float().mean().item())
    nz_axes = (f.abs() > 1e-5).sum(dim=1)
    single_axis_frac = float((nz_axes == 1).float().mean().item())
    # Pure single-axis inside [3, 15] N
    small_single_frac = float(((nz_axes == 1) & (norms <= 15.01)).float().mean().item())

    assert max_axis_obs <= 30.001, max_axis_obs
    assert max_norm_obs <= 40.001, max_norm_obs
    assert 0.33 <= small_frac <= 0.37, small_frac
    assert 0.28 <= single_axis_frac <= 0.32, single_axis_frac
    return {
        'samples': n,
        'max_axis_N': round(max_axis_obs, 4),
        'max_norm_N': round(max_norm_obs, 4),
        'small_3_to_15N_frac': round(small_frac, 4),
        'pure_single_axis_frac': round(single_axis_frac, 4),
        'small_single_axis_frac': round(small_single_frac, 4),
        'passed': True,
    }


def main():
    assert not torch.cuda.is_available(), 'CPU preflight must not expose CUDA'
    report = {
        'plan_id': PLAN_ID,
        'guardrails_and_checkpoint': check_guardrails_and_checkpoint(),
        'orthogonal_geometry': check_orthogonal_geometry(),
        'rewards_no_gate_and_tilt_fence': check_rewards_no_45deg_gate_and_tilt_fence(),
        'stratified_force_sampling': check_stratified_force_sampling(),
        'passed': True,
    }
    out = ROOT / 'reports/stage2p1_preflight.json'
    write_json(out, report)
    print(
        'STAGE2P1_PREFLIGHT_OK',
        json.dumps({
            'norm_id_err': report['orthogonal_geometry']['norm_identity_max_err_m'],
            'offset_err': report['orthogonal_geometry']['unclamped_offset_target_max_err_m'],
            'arm_50deg': report['rewards_no_gate_and_tilt_fence']['arm_deviation_at_50deg'],
            'small_frac': report['stratified_force_sampling']['small_3_to_15N_frac'],
            'single_axis_frac': report['stratified_force_sampling']['pure_single_axis_frac'],
            'report': str(out),
        }),
        flush=True,
    )


if __name__ == '__main__':
    main()
