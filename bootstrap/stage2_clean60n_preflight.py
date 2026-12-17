#!/usr/bin/env python3
"""Pure-CPU preflight for a2wz1-stage2-clean60n-8k-20261210.

Verifies:
1. Warm-start Stage 2.1 model_5000.pt SHA256 exact match & eval_metrics.py hash;
2. Strict reward purity vs main / Stage 2.2: ZERO Stage 2.3/2.4/2.5 reward walls (no ee_pos_subcm,
   no front_thigh_fold, no rear_wheel_x, no base_height_floor, no roll split, no collision=-1.5/-5.0 mirror);
   ONLY thigh_calf_mirror (-0.2 -> -0.8) differs across all reward scales;
3. Anisotropic [60, 30, 40] N / ||F||_2 <= 60 N curriculum (u=200..2200), 100K sampling & 50K combined net bound;
4. Linear PPO entropy_coef annealing (0.0020 -> 0.0004 over u=200..6000), max_log_std = -0.70 cap & backward compatibility;
5. Comfortable EE workspace (pos_x [0.10, 0.72], ws_x [0.10, 0.76], r_sh <= 0.76 m), orthogonal base_yaw norm
   identity + offset_target parity, and Stage 2-Clean 60N video trajectory variants.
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
from legged_gym.envs.a2w.stage2_clean60n_task import (
    bound_combined_forces_anisotropic,
    clean60n_curriculum_limits,
    compute_annealed_entropy_coef,
    sample_clean60n_aniso_3d_force,
)
from legged_gym.envs.a2w.stage2p1_force_task import compute_orthogonal_yaw_ee_and_admittance
from legged_gym.envs.a2w.stage2p2_force_config import A2WStage2p2ForceCfg
from legged_gym.utils import class_to_dict

PLAN_ID = 'a2wz1-stage2-clean60n-8k-20261210'
EXPECTED_WARMSTART_PATH = ROOT / 'runs/a2wz1-stage2p1-train-a01/models/model_5000.pt'
EXPECTED_WARMSTART_SHA256 = 'e25fdf8cfb2c231b9db525fdb88eaf72cbca5346bcb9875cf34da400e05bae1e'
EXPECTED_WARMSTART_BYTES = 18879140


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES', '') == '', 'Preflight must hide CUDA (CUDA_VISIBLE_DEVICES="")'
    assert not torch.cuda.is_available(), 'CUDA must not be initialized during CPU preflight!'

    cfg = A2WStage2Clean60nCfg()
    tcfg = A2WStage2Clean60nTrainCfg()
    s2p2_cfg = A2WStage2p2ForceCfg()

    # 1. Warm-start hash & eval_metrics hash
    ws_path = EXPECTED_WARMSTART_PATH.resolve(strict=True)
    ws_sha = sha256_file(ws_path)
    ws_bytes = int(ws_path.stat().st_size)
    assert ws_sha == EXPECTED_WARMSTART_SHA256 and ws_bytes == EXPECTED_WARMSTART_BYTES, (
        'Warm-start SHA256/bytes mismatch: sha=%s bytes=%d' % (ws_sha, ws_bytes)
    )
    eval_metrics_sha = sha256_file(CODE / 'bootstrap/eval_metrics.py')

    # 2. Strict minimalist reward purity check vs main / Stage 2.2
    s_clean = class_to_dict(cfg.rewards.scales)
    s_s2p2 = class_to_dict(s2p2_cfg.rewards.scales)
    changed_scales = {k: (s_s2p2.get(k), s_clean.get(k)) for k in set(s_clean) | set(s_s2p2) if s_clean.get(k) != s_s2p2.get(k)}
    assert changed_scales == {'thigh_calf_mirror': (-0.2, -0.8)}, (
        'Expected ONLY thigh_calf_mirror (-0.2 -> -0.8) to differ from Stage 2.2! Got: %s' % changed_scales
    )
    assert float(cfg.rewards.scales.base_height_floor) == 0.0
    assert float(cfg.rewards.scales.base_height) == 0.35
    assert float(cfg.rewards.scales.collision) == -0.5
    assert float(cfg.rewards.scales.hip_mirror) == -0.2
    assert float(cfg.rewards.scales.arm_deviation) == -0.1
    assert float(cfg.rewards.scales.orientation) == -0.5
    assert float(cfg.rewards.cond_ori_extra_scale) == 2.5
    assert float(cfg.rewards.cond_ori_z_low) == 0.40
    assert float(cfg.rewards.cond_ori_z_high) == 0.65
    assert float(cfg.rewards.cond_ori_force_sigma_n) == 15.0
    for forbidden in ('ee_pos_subcm', 'front_thigh_fold', 'rear_wheel_x'):
        assert not hasattr(cfg.rewards.scales, forbidden), 'Forbidden wall term present: ' + forbidden
    assert not hasattr(cfg.rewards, 'roll_orientation_scale'), 'Forbidden roll split present!'

    # Config checks for changes 1, 2, 4
    assert list(cfg.goal_ee.pos_x_range) == [0.10, 0.72]
    assert list(cfg.goal_ee.pos_y_range) == [-0.35, 0.35]
    assert list(cfg.goal_ee.pos_z_range) == [0.10, 1.00]
    assert list(cfg.commands.ws_x_range) == [0.10, 0.76]
    assert float(cfg.commands.ws_shoulder_max_radius) == 0.76
    assert float(cfg.commands.admittance_kp) == 200.0
    assert list(cfg.commands.force_per_axis_max_xyz_n) == [60.0, 30.0, 40.0]
    assert float(cfg.commands.force_norm_max_n) == 60.0
    assert list(cfg.commands.force_band_probs) == [0.35, 0.35, 0.30]
    assert [list(r) for r in cfg.commands.force_band_ranges_n] == [[3.0, 15.0], [15.0, 35.0], [35.0, 60.0]]
    assert int(cfg.commands.force_warmup_end_update) == 200
    assert int(cfg.commands.force_ramp_end_update) == 2200
    assert int(tcfg.runner.max_iterations) == 8000
    assert int(tcfg.runner.actor_freeze_updates) == 200
    assert float(tcfg.algorithm.max_log_std) == -0.70

    # 3. Curriculum + 100K anisotropic [60,30,40]N sampling + 50K combined net bound
    c200 = clean60n_curriculum_limits(200)
    c1200 = clean60n_curriculum_limits(1200)
    c2200 = clean60n_curriculum_limits(2200)
    assert c200[0] == (30.0, 30.0, 30.0) and abs(c200[1] - 40.0) < 1e-6
    assert c1200[0] == (45.0, 30.0, 35.0) and abs(c1200[1] - 50.0) < 1e-6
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
    # Verify X actually reaches > 55 N, Y reaches ~30 N, Z reaches ~40 N
    assert max_xyz[0] > 55.0 and max_xyz[1] > 28.0 and max_xyz[2] > 38.0, max_xyz
    fe_c, fc_c = bound_combined_forces_anisotropic(f100k[:50000], f100k[50000:], lim_xyz, 60.0)
    fnet = fe_c + fc_c
    net_max_xyz = [float(fnet[:, c].abs().max().item()) for c in range(3)]
    net_max_norm = float(torch.norm(fnet, dim=1).max().item())
    assert net_max_xyz[0] <= 60.0 + 1e-4 and net_max_xyz[1] <= 30.0 + 1e-4 and net_max_xyz[2] <= 40.0 + 1e-4 and net_max_norm <= 60.0 + 1e-4

    # 4. Entropy linear annealing + PPOStage2 max_log_std=-0.70 & backward compatibility
    e0 = compute_annealed_entropy_coef(0)
    e200 = compute_annealed_entropy_coef(200)
    e3100 = compute_annealed_entropy_coef(3100)
    e6000 = compute_annealed_entropy_coef(6000)
    e8000 = compute_annealed_entropy_coef(8000)
    assert abs(e0 - 0.0020) < 1e-9 and abs(e200 - 0.0020) < 1e-9
    assert abs(e3100 - 0.0012) < 1e-9
    assert abs(e6000 - 0.0004) < 1e-9 and abs(e8000 - 0.0004) < 1e-9

    ac = ActorCriticStage2LogStd(258, 131, 22, (64, 32), (64, 32), init_log_std=0.0)
    est = ProprioEstimatorStage2(1704, 6, (64, 32))
    ppo = PPOStage2(ac, est, num_learning_epochs=1, num_mini_batches=2,
                    entropy_coef=tcfg.algorithm.entropy_coef, max_log_std=tcfg.algorithm.max_log_std, device='cpu')
    ppo.init_storage(8, 4, 258, 1704, 131, 6, 22)
    with torch.no_grad():
        ac.log_std.data.fill_(0.2)
    ppo.apply_unfreeze_std_floor(0.15)
    assert float(ac.log_std.max().item()) <= -0.70 + 1e-6
    ppo.set_entropy_coef(0.0004)
    assert abs(ppo.entropy_coef - 0.0004) < 1e-9
    # Backward compatibility: max_log_std=None leaves positive log_std untouched
    ac_compat = ActorCriticStage2LogStd(258, 131, 22, (64, 32), (64, 32), init_log_std=0.0)
    ppo_compat = PPOStage2(ac_compat, est, num_learning_epochs=1, num_mini_batches=2, device='cpu')
    with torch.no_grad():
        ac_compat.log_std.data.fill_(0.2)
    ppo_compat.apply_unfreeze_std_floor(0.15)
    assert abs(float(ac_compat.log_std.max().item()) - 0.2) < 1e-6

    # 5. Comfortable workspace, orthogonal yaw norm identity & Stage 2-Clean 60N video trajectories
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

    # Check Stage 2-Clean 60N video trajectories
    _, _, _, ws_10, _, _, _ = workspace_condpose60_targets_clean60n(10.0)
    _, _, _, _, ws_fe_41, ws_fc_41, _ = workspace_condpose60_targets_clean60n(41.0)
    _, _, _, _, ws_fe_50, ws_fc_50, _ = workspace_condpose60_targets_clean60n(50.0)
    assert abs(ws_10[0] - 0.68) < 1e-6
    assert abs(ws_fe_41[0] - 45.0) < 1e-5 and abs(ws_fc_41[0] + 45.0) < 1e-5
    assert abs(ws_fe_50[0] - 60.0) < 1e-5 and abs(ws_fc_50[0] + 60.0) < 1e-5

    _, _, _, f60_23, _, f60_fc_23, _ = force60n_60_targets(23.0)
    _, _, _, f60_27, _, f60_fc_27, _ = force60n_60_targets(27.0)
    _, _, _, _, f60_fe_31, _, _ = force60n_60_targets(31.0)
    _, _, _, _, f60_fe_42, f60_fc_42, _ = force60n_60_targets(42.0)
    assert abs(f60_23[0] - 0.38) < 1e-6 and abs(f60_fc_23[0] - 30.0) < 1e-5
    assert abs(f60_27[0] - 0.38) < 1e-6 and abs(f60_fc_27[0] - 60.0) < 1e-5
    assert abs(f60_fe_31[2] + 40.0) < 1e-5
    assert abs(f60_fe_42[0] - 60.0) < 1e-5 and abs(f60_fc_42[0] + 60.0) < 1e-5

    out = {
        'plan_id': PLAN_ID,
        'timestamp_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'passed': True,
        'warmstart': {'path': str(ws_path), 'bytes': ws_bytes, 'sha256': ws_sha},
        'eval_metrics_py_sha256': eval_metrics_sha,
        'reward_purity_vs_stage2p2': {
            'changed_scales_only': {k: list(v) for k, v in changed_scales.items()},
            'base_height_floor': float(cfg.rewards.scales.base_height_floor),
            'cond_ori': [float(cfg.rewards.cond_ori_z_low), float(cfg.rewards.cond_ori_z_high), float(cfg.rewards.cond_ori_extra_scale)],
            'forbidden_walls_present': [],
        },
        'anisotropic_60n_100k': {
            'max_xyz_N': [round(v, 4) for v in max_xyz],
            'max_norm_N': round(max_norm, 4),
            'combined_50k_net_max_xyz_N': [round(v, 4) for v in net_max_xyz],
            'combined_50k_net_max_norm_N': round(net_max_norm, 4),
        },
        'ppo_entropy_anneal': {
            'u0_200_3100_6000_8000': [e0, e200, e3100, e6000, e8000],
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
    report_path = ROOT / 'reports/stage2_clean60n_preflight.json'
    write_json(report_path, out)
    print('STAGE2_CLEAN60N_PREFLIGHT_OK', json.dumps({
        'changed_scales': changed_scales,
        'max_xyz': [round(v, 2) for v in max_xyz],
        'ent_schedule': [e200, e3100, e6000],
        'max_log_std_eff': round(float(ac.log_std.max().item()), 4),
        'report': str(report_path),
    }), flush=True)


if __name__ == '__main__':
    main()
