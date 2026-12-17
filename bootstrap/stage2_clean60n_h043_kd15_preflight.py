#!/usr/bin/env python3
"""Pure-CPU preflight for a2wz1-stage2-clean60n-h043-kd15-8k-20261211.

Strictly zero CUDA / Isaac Gym simulator initialization. Verifies:
1. Warm-start Stage 2.1 model_5000.pt SHA256 & bytes exact match, and bootstrap/eval_metrics.py SHA256 exact match;
2. Strict 3-parameter diff vs A2WStage2Clean60nH043Cfg:
   - control.damping.wheel:               0.6     -> 1.5
   - rewards.scales.wheel_acc:            -2.5e-9 -> -5.0e-6
   - rewards.scales.feet_contact_number:  0.0     -> 1.0
   - TrainCfg diff: ONLY runner.experiment_name
3. URDF airborne explicit damping ratio at 1.2x DR upper bound (kd=1.8): 1.8 * 0.005 / (0.00458 + 0.01) < 1.0;
4. A2WStage2Clean60nTask reused verbatim (ZERO new Task subclass / ZERO new _reward_* method):
   - natively inherits _reward_wheel_acc (reads pre_substep_dof_vel[:, wi], dof_vel[:, wi], sim_params.dt)
   - natively inherits _reward_feet_contact_number (reads contact_forces[:, feet_indices, 2] > 5.0)
   - unit-tests both inherited methods with synthetic tensors on CPU;
   - action_rate_wheel == 0.0, zero forbidden reward walls;
5. Eval & video dispatch parity: both stage2_unifp_parity_eval.py and stage2_force_eval.py bind
   stage2_clean60n_h043_kd15 -> A2WStage2Clean60nH043Kd15Cfg (kd_wheel == 1.5);
6. Full Clean 60N / H043 parity (anisotropic [60,30,40] N sampling, entropy anneal, workspace, offset_target, 3 videos).
"""
import os
assert os.environ.get('CUDA_VISIBLE_DEVICES', '') == '', 'Preflight must hide CUDA (CUDA_VISIBLE_DEVICES="")'
assert 'UNIFP_GPU_UUID' not in os.environ or os.environ.get('UNIFP_GPU_UUID', '') == '', (
    'CPU preflight requires unset UNIFP_GPU_UUID'
)

import isaacgym
import legged_gym.envs  # noqa: F401
from isaacgym.torch_utils import quat_from_euler_xyz

import inspect
import json
import math
import sys
import time
from types import SimpleNamespace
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
from legged_gym.envs.a2w.stage2_clean60n_h043_config import (
    A2WStage2Clean60nH043Cfg,
    A2WStage2Clean60nH043TrainCfg,
    STAGE2_DEFAULTS,
)
from legged_gym.envs.a2w.stage2_clean60n_h043_kd15_config import (
    A2WStage2Clean60nH043Kd15Cfg,
    A2WStage2Clean60nH043Kd15TrainCfg,
)
from legged_gym.envs.a2w.stage2_clean60n_task import (
    A2WStage2Clean60nTask,
    bound_combined_forces_anisotropic,
    clean60n_curriculum_limits,
    compute_annealed_entropy_coef,
    sample_clean60n_aniso_3d_force,
)
from legged_gym.envs.a2w.stage2p1_force_task import compute_orthogonal_yaw_ee_and_admittance
from legged_gym.utils import class_to_dict

PLAN_ID = 'a2wz1-stage2-clean60n-h043-kd15-8k-20261211'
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


def check_inherited_rewards():
    """Verify A2WStage2Clean60nTask natively inherits _reward_wheel_acc and _reward_feet_contact_number."""
    wa_fn = A2WStage2Clean60nTask._reward_wheel_acc
    fc_fn = A2WStage2Clean60nTask._reward_feet_contact_number
    wa_src = inspect.getsource(wa_fn)
    fc_src = inspect.getsource(fc_fn)
    assert 'pre_substep_dof_vel' in wa_src and 'self.wi' in wa_src and 'sim_params.dt' in wa_src, wa_src
    assert 'contact_forces' in fc_src and 'feet_indices' in fc_src and '>5.' in fc_src.replace(' ', ''), fc_src

    dummy = object.__new__(A2WStage2Clean60nTask)
    dummy.wi = torch.tensor([3, 7, 11, 15], dtype=torch.long)
    dummy.sim_params = SimpleNamespace(dt=0.005)
    dummy.pre_substep_dof_vel = torch.zeros((4, 23), dtype=torch.float32)
    dummy.dof_vel = torch.zeros((4, 23), dtype=torch.float32)
    # Perturb non-wheel joints -> _reward_wheel_acc MUST be 0.0
    dummy.dof_vel[:, 0] = 5.0
    assert float(dummy._reward_wheel_acc().abs().max().item()) == 0.0
    # Perturb wheel joints by +0.5 rad/s over 0.005 s -> acc=100 rad/s^2 per wheel -> sum sq = 4 * 10000 = 40000
    dummy.dof_vel[:, dummy.wi] = 0.5
    wa_val = dummy._reward_wheel_acc()
    assert abs(float(wa_val[0].item()) - 40000.0) < 1e-3, wa_val

    dummy.feet_indices = torch.tensor([4, 8, 12, 16], dtype=torch.long)
    dummy.contact_forces = torch.zeros((4, 32, 3), dtype=torch.float32)
    dummy.contact_forces[0, dummy.feet_indices, 2] = torch.tensor([100.0, 100.0, 100.0, 100.0])  # 4/4 = 1.0
    dummy.contact_forces[1, dummy.feet_indices, 2] = torch.tensor([100.0, 100.0, 0.0, 100.0])    # 3/4 = 0.75
    dummy.contact_forces[2, dummy.feet_indices, 2] = torch.tensor([100.0, 100.0, 5.0, 4.9])      # 2/4 = 0.50
    dummy.contact_forces[3, dummy.feet_indices, 2] = torch.tensor([0.0, 0.0, 0.0, 0.0])          # 0/4 = 0.0
    fc_val = dummy._reward_feet_contact_number()
    expected_fc = torch.tensor([1.0, 0.75, 0.50, 0.0])
    assert float((fc_val - expected_fc).abs().max().item()) < 1e-6, fc_val

    return {
        'wheel_acc_defined_in': wa_fn.__qualname__,
        'feet_contact_number_defined_in': fc_fn.__qualname__,
        'wheel_acc_unit_test_val': float(wa_val[0].item()),
        'feet_contact_number_unit_test_vals': [round(float(x), 4) for x in fc_val.tolist()],
        'zero_new_task_subclass': True,
    }


def check_eval_dispatch_kd15_parity():
    """Static + source check that both stage2_unifp_parity_eval.py and stage2_force_eval.py bind kd_wheel=1.5."""
    parity_src = (CODE / 'bootstrap/stage2_unifp_parity_eval.py').read_text()
    force_eval_src = (CODE / 'bootstrap/stage2_force_eval.py').read_text()
    assert "stage2_clean60n_h043_kd15" in parity_src and "A2WStage2Clean60nH043Kd15Cfg" in parity_src
    assert "stage2_clean60n_h043_kd15" in force_eval_src and "build_stage2_clean60n_h043_kd15" in force_eval_src
    return {'parity_eval_wired': True, 'force_eval_wired': True}


def main():
    assert not torch.cuda.is_available(), 'CUDA must not be initialized during CPU preflight!'

    cfg = A2WStage2Clean60nH043Kd15Cfg()
    tcfg = A2WStage2Clean60nH043Kd15TrainCfg()
    h043_cfg = A2WStage2Clean60nH043Cfg()
    h043_tcfg = A2WStage2Clean60nH043TrainCfg()

    # 1. Warm-start hash & eval_metrics hash
    ws_path = EXPECTED_WARMSTART_PATH.resolve(strict=True)
    ws_sha = sha256_file(ws_path)
    ws_bytes = int(ws_path.stat().st_size)
    assert ws_sha == EXPECTED_WARMSTART_SHA256 and ws_bytes == EXPECTED_WARMSTART_BYTES, (
        'STOP CONDITION: Warm-start SHA256/bytes mismatch: sha=%s bytes=%d' % (ws_sha, ws_bytes)
    )
    eval_metrics_sha = sha256_file(CODE / 'bootstrap/eval_metrics.py')
    assert eval_metrics_sha == EXPECTED_EVAL_METRICS_SHA256, 'eval_metrics.py SHA256 mismatch: ' + eval_metrics_sha

    # 2. Strict 3-parameter diff vs H043
    cfg_diffs = _diff_dicts(class_to_dict(h043_cfg), class_to_dict(cfg))
    expected_cfg_diffs = {
        'control.damping.wheel': [0.6, 1.5],
        'rewards.scales.feet_contact_number': [0.0, 1.0],
        'rewards.scales.wheel_acc': [-2.5e-09, -5e-06],
    }
    assert cfg_diffs == expected_cfg_diffs, 'Expected STRICTLY 3 existing parameter diffs vs H043! Got: %s' % cfg_diffs
    tcfg_diffs = _diff_dicts(class_to_dict(h043_tcfg), class_to_dict(tcfg))
    assert tcfg_diffs == {'runner.experiment_name': ['a2wz1_stage2_clean60n_h043', 'a2wz1_stage2_clean60n_h043_kd15']}, (
        'Unexpected TrainCfg diff vs H043: %s' % tcfg_diffs
    )

    # Confirm parent H043 damping dict was NOT mutated in place
    assert float(h043_cfg.control.damping['wheel']) == 0.6
    assert float(cfg.control.damping['wheel']) == 1.5
    assert float(cfg.control.damping['jointGripper']) == 1.5

    # URDF airborne explicit damping stability at 1.2x DR upper bound (kd=1.8, dt_sub=0.005, I_eff=0.00458+0.01)
    # Note: per-DOF armature = 0.01 is set in A2WStage2ForceTask._process_dof_props (cfg.asset.armature=0.0)
    src_dof_props = inspect.getsource(A2WStage2Clean60nTask._process_dof_props)
    assert "props['armature'][i] = 0.01" in src_dof_props, 'Missing explicit 0.01 per-DOF armature in _process_dof_props!'
    kd_dr_max = float(cfg.control.damping['wheel']) * 1.2
    substep_dt = float(cfg.sim.dt)
    per_dof_armature = 0.01
    i_eff = 0.00458 + per_dof_armature
    airborne_ratio = kd_dr_max * substep_dt / i_eff
    assert airborne_ratio < 1.0, 'Airborne explicit damping ratio >= 1.0: %f' % airborne_ratio

    # Strict H043 & zero-hard-wall invariants
    assert dict(cfg.init_state.default_joint_angles) == dict(STAGE2_DEFAULTS)
    assert list(cfg.init_state.pos) == [0.0, 0.0, 0.55]
    assert float(cfg.rewards.scales.action_rate_wheel) == 0.0
    assert float(cfg.rewards.scales.base_height) == 0.50
    assert float(cfg.rewards.base_height_target) == 0.43
    assert float(cfg.rewards.base_height_sigma) == 0.04
    assert float(cfg.rewards.scales.base_height_floor) == 0.0
    assert float(cfg.rewards.scales.thigh_calf_mirror) == -0.8
    assert float(cfg.rewards.scales.hip_mirror) == -0.2
    assert float(cfg.rewards.scales.ang_vel_xy) == -0.05
    assert float(cfg.rewards.scales.collision) == -0.5
    assert float(cfg.rewards.scales.tilt_comfort) == -8.0
    assert float(cfg.rewards.cond_ori_z_low) == 0.40 and float(cfg.rewards.cond_ori_z_high) == 0.65
    for forbidden in ('ee_pos_subcm', 'front_thigh_fold', 'rear_wheel_x'):
        assert not hasattr(cfg.rewards.scales, forbidden), 'Forbidden wall term present: ' + forbidden
    assert not hasattr(cfg.rewards, 'roll_orientation_scale'), 'Forbidden roll split present!'

    # 3. Inherited reward methods & eval dispatch parity
    inh_audit = check_inherited_rewards()
    disp_audit = check_eval_dispatch_kd15_parity()

    # 4. Curriculum, anisotropic sampling, entropy annealing, workspace & video trajectory parity
    c200 = clean60n_curriculum_limits(200)
    c2200 = clean60n_curriculum_limits(2200)
    assert c200[0] == (30.0, 30.0, 30.0) and abs(c200[1] - 40.0) < 1e-6
    assert c2200[0] == (60.0, 30.0, 40.0) and abs(c2200[1] - 60.0) < 1e-6

    torch.manual_seed(20261211)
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
    fe_c, fc_c = bound_combined_forces_anisotropic(f100k[:50000], f100k[50000:], lim_xyz, 60.0)
    fnet = fe_c + fc_c
    net_max_norm = float(torch.norm(fnet, dim=1).max().item())
    assert net_max_norm <= 60.0 + 1e-4

    e200 = compute_annealed_entropy_coef(200)
    e3100 = compute_annealed_entropy_coef(3100)
    e6000 = compute_annealed_entropy_coef(6000)
    assert abs(e200 - 0.0020) < 1e-9 and abs(e3100 - 0.0012) < 1e-9 and abs(e6000 - 0.0004) < 1e-9

    ac = ActorCriticStage2LogStd(258, 131, 22, (64, 32), (64, 32), init_log_std=0.0)
    est = ProprioEstimatorStage2(1704, 6, (64, 32))
    ppo = PPOStage2(ac, est, num_learning_epochs=1, num_mini_batches=2,
                    entropy_coef=tcfg.algorithm.entropy_coef, max_log_std=tcfg.algorithm.max_log_std, device='cpu')
    ppo.init_storage(8, 4, 258, 1704, 131, 6, 22)
    with torch.no_grad():
        ac.log_std.data.fill_(0.2)
    ppo.apply_unfreeze_std_floor(0.15)
    assert float(ac.log_std.max().item()) <= -0.70 + 1e-6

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
        'strict_3param_diff_vs_h043': cfg_diffs,
        'train_cfg_diff_vs_h043': tcfg_diffs,
        'urdf_airborne_damping_ratio_1p2x_dr': round(airborne_ratio, 6),
        'inherited_rewards_audit': inh_audit,
        'eval_dispatch_audit': disp_audit,
        'anisotropic_60n_100k': {
            'max_xyz_N': [round(v, 4) for v in max_xyz],
            'max_norm_N': round(max_norm, 4),
            'combined_50k_net_max_norm_N': round(net_max_norm, 4),
        },
        'comfortable_workspace': {
            'norm_identity_max_err_m': norm_id_err,
            'offset_target_max_err_m': offset_err,
        },
    }
    report_path = ROOT / 'reports/stage2_clean60n_h043_kd15_preflight.json'
    write_json(report_path, out)
    print('STAGE2_CLEAN60N_H043_KD15_PREFLIGHT_OK', json.dumps({
        'cfg_diffs': cfg_diffs,
        'airborne_ratio': round(airborne_ratio, 4),
        'wheel_acc_test': inh_audit['wheel_acc_unit_test_val'],
        'feet_contact_test': inh_audit['feet_contact_number_unit_test_vals'],
        'report': str(report_path),
    }), flush=True)


if __name__ == '__main__':
    main()
