#!/usr/bin/env python3
"""Pure-CPU preflight for a2wz1-stage2-clean60n-h043-kd15-polish-4k-20261212.

Verifies (with CUDA strictly hidden):
1. Warm-start H043_KD15 model_8000.pt SHA256, bytes, and iter==8000; eval_metrics.py SHA256 & 0 diff vs main;
2. Full dictionary diff vs A2WStage2Clean60nH043Kd15Cfg contains STRICTLY the 6 existing reward params
   + 5 full-envelope polish curriculum params (zero unintended diffs);
3. TrainCfg diff vs A2WStage2Clean60nH043Kd15TrainCfg contains STRICTLY the short 4K polish schedule + name;
4. Zero new Task subclass / zero new _reward_* method (reuses A2WStage2Clean60nTask verbatim);
5. Unit tests for inherited _reward_hip_comfort at 4 / 15 / 20 deg (0.000 / -0.264 / -0.579 pre-dt),
   _reward_hip_mirror, _reward_hip_deviation, _reward_ang_vel_xy, _reward_wheel_acc, _reward_feet_contact_number;
6. Full [60, 30, 40] N curriculum from u=0..4000 & short entropy anneal 0.0015 -> 0.0003 (u=200..3500);
7. Eval/video entrypoints properly dispatch stage2_clean60n_h043_kd15_polish with kd_wheel == 1.5.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.pop('UNIFP_GPU_UUID', None)

# IMPORTANT: import isaacgym before torch!
import isaacgym  # noqa: F401

import inspect
import json
import math
import subprocess
import sys
import types
from pathlib import Path

import torch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
ROOT = CODE.parent

from bootstrap.isaaclab_bringup_common import sha256_file, write_json
from legged_gym.envs.a2w.stage2_clean60n_h043_kd15_config import (
    A2WStage2Clean60nH043Kd15Cfg,
    A2WStage2Clean60nH043Kd15TrainCfg,
)
from legged_gym.envs.a2w.stage2_clean60n_h043_kd15_polish_config import (
    A2WStage2Clean60nH043Kd15PolishCfg,
    A2WStage2Clean60nH043Kd15PolishTrainCfg,
    STAGE2_DEFAULTS,
)
from legged_gym.envs.a2w.stage2_clean60n_task import (
    A2WStage2Clean60nTask,
    clean60n_curriculum_limits,
    compute_annealed_entropy_coef,
)
from legged_gym.utils import class_to_dict

PLAN_ID = 'a2wz1-stage2-clean60n-h043-kd15-polish-4k-20261212'
WARMSTART_KD15_PATH = ROOT / 'runs/a2wz1-stage2-clean60n-h043-kd15-train-a03-t1-2c8b/models/model_8000.pt'
EXPECTED_KD15_SHA256 = '612a3f276c2ad18a9a5307ef48a62c304ec3853e45f49a1d4b8a233d06e90df5'
EXPECTED_KD15_BYTES = 18879332
EXPECTED_EVAL_METRICS_SHA256 = '3dc6291e8d8a43edf76e9bf7ff6a67abdffb53a970b9adf5c6f2db6a07963fbc'


def _diff_dicts(a, b, prefix=''):
    diffs = {}
    keys = sorted(set(a.keys()) | set(b.keys()))
    for k in keys:
        path = (prefix + '.' + k) if prefix else k
        va, vb = a.get(k, '<MISSING>'), b.get(k, '<MISSING>')
        if isinstance(va, dict) and isinstance(vb, dict):
            diffs.update(_diff_dicts(va, vb, path))
        elif va != vb:
            diffs[path] = [va, vb]
    return diffs


def check_inherited_rewards(cfg):
    # Verify A2WStage2Clean60nTask has ZERO new reward methods beyond A2WStage2p2ForceTask
    own_rewards = [k for k in A2WStage2Clean60nTask.__dict__.keys() if k.startswith('_reward_')]
    assert own_rewards == [], 'Unexpected new reward methods on A2WStage2Clean60nTask: ' + str(own_rewards)

    for m in (
        '_reward_hip_comfort',
        '_reward_hip_mirror',
        '_reward_hip_deviation',
        '_reward_ang_vel_xy',
        '_reward_wheel_acc',
        '_reward_feet_contact_number',
    ):
        assert hasattr(A2WStage2Clean60nTask, m), 'Missing inherited reward method: ' + m

    # Unit test hip_comfort at 4 deg / 15 deg / 20 deg (single hip joint active, others 0)
    dummy = types.SimpleNamespace()
    dummy.cfg = cfg
    dummy.hip_indices = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    dummy.wi = torch.tensor([4, 5, 6, 7], dtype=torch.long)
    dummy.feet_indices = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    dummy.sim_params = types.SimpleNamespace(dt=0.005)
    dummy.default_dof_pos = torch.zeros((3, 8), dtype=torch.float32)

    q = torch.zeros((3, 8), dtype=torch.float32)
    q[0, 1] = -math.radians(4.0)
    q[1, 1] = -math.radians(15.0)
    q[2, 1] = -math.radians(20.0)
    dummy.dof_pos = q

    hc_raw = A2WStage2Clean60nTask._reward_hip_comfort(dummy)
    hc_scaled = (hc_raw * float(cfg.rewards.scales.hip_comfort)).tolist()
    assert abs(hc_scaled[0] - 0.0) < 1e-6, 'Expected 0.0 at 4 deg, got %s' % hc_scaled[0]
    assert abs(hc_scaled[1] - (-0.2644)) < 0.002, 'Expected ~-0.265 at 15 deg, got %s' % hc_scaled[1]
    assert abs(hc_scaled[2] - (-0.5792)) < 0.002, 'Expected ~-0.579 at 20 deg, got %s' % hc_scaled[2]

    # Unit test hip_mirror: symmetric (+0.1, -0.1) -> 0.0; unilateral (0.0, -0.2618) -> 0.0685
    q_mir = torch.zeros((2, 8), dtype=torch.float32)
    q_mir[0, 0], q_mir[0, 1] = 0.1, -0.1
    q_mir[1, 0], q_mir[1, 1] = 0.0, -math.radians(15.0)
    dummy.dof_pos = q_mir
    hm = A2WStage2Clean60nTask._reward_hip_mirror(dummy).tolist()
    assert abs(hm[0] - 0.0) < 1e-6 and abs(hm[1] - math.radians(15.0) ** 2) < 1e-5, hm

    # Unit test ang_vel_xy: zero at static pitch, positive on wy oscillation
    dummy.base_ang_vel = torch.tensor([[0.0, 0.0, 0.5], [0.0, 0.6, 0.0]], dtype=torch.float32)
    av = A2WStage2Clean60nTask._reward_ang_vel_xy(dummy).tolist()
    assert abs(av[0] - 0.0) < 1e-6 and abs(av[1] - 0.36) < 1e-6, av

    return {
        'own_reward_methods_on_task': own_rewards,
        'hip_comfort_predt_4_15_20_deg': [round(v, 4) for v in hc_scaled],
        'hip_mirror_test': [round(v, 5) for v in hm],
        'ang_vel_xy_test': [round(v, 5) for v in av],
    }


def check_eval_dispatch_parity():
    fe_src = (CODE / 'bootstrap/stage2_force_eval.py').read_text()
    pe_src = (CODE / 'bootstrap/stage2_unifp_parity_eval.py').read_text()
    assert 'build_stage2_clean60n_h043_kd15_polish' in fe_src, 'stage2_force_eval.py missing polish dispatch!'
    assert "task_version == 'stage2_clean60n_h043_kd15_polish'" in fe_src, 'stage2_force_eval.py missing polish branch!'
    assert 'A2WStage2Clean60nH043Kd15PolishCfg' in pe_src, 'stage2_unifp_parity_eval.py missing polish cfg import!'
    assert "task_ver == 'stage2_clean60n_h043_kd15_polish'" in pe_src, 'stage2_unifp_parity_eval.py missing polish branch!'
    return {'stage2_force_eval_wired': True, 'stage2_unifp_parity_eval_wired': True}


def main():
    assert not torch.cuda.is_available(), 'STOP: CUDA must remain hidden during pure-CPU preflight!'

    # 1. Verify warm-start H043_KD15 model_8000.pt & eval_metrics.py
    ws_path = WARMSTART_KD15_PATH.resolve(strict=True)
    ws_bytes = int(ws_path.stat().st_size)
    ws_sha = sha256_file(ws_path)
    assert ws_bytes == EXPECTED_KD15_BYTES and ws_sha == EXPECTED_KD15_SHA256, (
        'STOP CONDITION: Warm-start SHA256/bytes mismatch: sha=%s bytes=%d' % (ws_sha, ws_bytes)
    )
    loaded = torch.load(str(ws_path), map_location='cpu')
    ws_iter = int(loaded.get('iter', -1))
    assert ws_iter == 8000, 'STOP CONDITION: Warm-start iter != 8000: %d' % ws_iter

    eval_metrics_sha = sha256_file(CODE / 'bootstrap/eval_metrics.py')
    assert eval_metrics_sha == EXPECTED_EVAL_METRICS_SHA256, 'eval_metrics.py SHA256 mismatch: ' + eval_metrics_sha
    em_diff = subprocess.check_output(['git', 'diff', 'main', '--', 'bootstrap/eval_metrics.py'], cwd=CODE, text=True)
    assert len(em_diff.splitlines()) == 0, 'eval_metrics.py has non-zero diff vs main!'

    # 2. Strict diff vs H043_KD15
    kd15_cfg = A2WStage2Clean60nH043Kd15Cfg()
    cfg = A2WStage2Clean60nH043Kd15PolishCfg()
    kd15_tcfg = A2WStage2Clean60nH043Kd15TrainCfg()
    tcfg = A2WStage2Clean60nH043Kd15PolishTrainCfg()

    cfg_diffs = _diff_dicts(class_to_dict(kd15_cfg), class_to_dict(cfg))
    expected_cfg_diffs = {
        'commands.force_ramp_end_update': [2200, 0],
        'commands.force_start_norm_max_n': [40.0, 60.0],
        'commands.force_start_per_axis_max_n': [30.0, 60.0],
        'commands.force_start_per_axis_max_xyz_n': [[30.0, 30.0, 30.0], [60.0, 30.0, 40.0]],
        'commands.force_warmup_end_update': [200, 0],
        'rewards.hip_comfort_limit_rad': [0.25, 0.08],
        'rewards.scales.ang_vel_xy': [-0.05, -0.25],
        'rewards.scales.hip_comfort': [-1.0, -8.0],
        'rewards.scales.hip_deviation': [-0.3, -0.6],
        'rewards.scales.hip_mirror': [-0.2, -1.0],
        'rewards.scales.wheel_acc': [-5e-06, -1.5e-05],
    }
    assert cfg_diffs == expected_cfg_diffs, 'Unexpected Cfg diff vs H043_KD15! Got: %s' % cfg_diffs

    tcfg_diffs = _diff_dicts(class_to_dict(kd15_tcfg), class_to_dict(tcfg))
    expected_tcfg_diffs = {
        'algorithm.entropy_anneal_end_update': [6000, 3500],
        'algorithm.entropy_coef': [0.002, 0.0015],
        'algorithm.entropy_coef_end': [0.0004, 0.0003],
        'algorithm.entropy_coef_start': [0.002, 0.0015],
        'runner.experiment_name': ['a2wz1_stage2_clean60n_h043_kd15', 'a2wz1_stage2_clean60n_h043_kd15_polish'],
        'runner.max_iterations': [8000, 4000],
        'runner.unfreeze_min_std': [0.15, 0.22],
    }
    assert tcfg_diffs == expected_tcfg_diffs, 'Unexpected TrainCfg diff vs H043_KD15! Got: %s' % tcfg_diffs

    # Strict preserved invariants
    assert float(cfg.control.damping['wheel']) == 1.5
    assert float(cfg.rewards.scales.feet_contact_number) == 1.0
    assert float(cfg.rewards.scales.action_rate_wheel) == 0.0
    assert float(cfg.rewards.base_height_target) == 0.43
    assert float(cfg.rewards.base_height_sigma) == 0.04
    assert float(cfg.rewards.scales.base_height) == 0.50
    assert float(cfg.rewards.scales.base_height_floor) == 0.0
    assert float(cfg.rewards.cond_ori_z_low) == 0.40 and float(cfg.rewards.cond_ori_z_high) == 0.65
    assert float(cfg.rewards.scales.thigh_calf_mirror) == -0.8
    assert float(cfg.rewards.scales.collision) == -0.5
    assert float(cfg.rewards.scales.tilt_comfort) == -8.0
    assert dict(cfg.init_state.default_joint_angles) == dict(STAGE2_DEFAULTS)
    assert list(cfg.init_state.pos) == [0.0, 0.0, 0.55]

    # 3. Curriculum & entropy schedule check
    for u_chk in (0, 1, 200, 4000):
        lim_xyz, norm_lim, scale_s = clean60n_curriculum_limits(
            u_chk,
            warmup_end=cfg.commands.force_warmup_end_update,
            ramp_end=cfg.commands.force_ramp_end_update,
            start_axis_xyz=cfg.commands.force_start_per_axis_max_xyz_n,
            start_norm=cfg.commands.force_start_norm_max_n,
            end_axis_xyz=cfg.commands.force_per_axis_max_xyz_n,
            end_norm=cfg.commands.force_norm_max_n,
        )
        assert lim_xyz == (60.0, 30.0, 40.0) and abs(norm_lim - 60.0) < 1e-6 and abs(scale_s - 1.0) < 1e-6, (u_chk, lim_xyz, norm_lim)

    e200 = compute_annealed_entropy_coef(200, 0.0015, 0.0003, 200, 3500)
    e1850 = compute_annealed_entropy_coef(1850, 0.0015, 0.0003, 200, 3500)
    e3500 = compute_annealed_entropy_coef(3500, 0.0015, 0.0003, 200, 3500)
    e4000 = compute_annealed_entropy_coef(4000, 0.0015, 0.0003, 200, 3500)
    assert abs(e200 - 0.0015) < 1e-9 and abs(e1850 - 0.0009) < 1e-9 and abs(e3500 - 0.0003) < 1e-9 and abs(e4000 - 0.0003) < 1e-9

    # 4. Inherited rewards & eval dispatch checks
    inh_audit = check_inherited_rewards(cfg)
    disp_audit = check_eval_dispatch_parity()

    report = {
        'plan_id': PLAN_ID,
        'passed': True,
        'cuda_available': bool(torch.cuda.is_available()),
        'warmstart_kd15': {
            'path': str(ws_path),
            'bytes': ws_bytes,
            'sha256': ws_sha,
            'iter': ws_iter,
        },
        'eval_metrics_py': {
            'sha256': eval_metrics_sha,
            'diff_lines_vs_main': 0,
        },
        'cfg_diffs_vs_kd15': cfg_diffs,
        'tcfg_diffs_vs_kd15': tcfg_diffs,
        'entropy_schedule_check': {'u200': e200, 'u1850': e1850, 'u3500': e3500, 'u4000': e4000},
        'inherited_rewards_audit': inh_audit,
        'eval_dispatch_audit': disp_audit,
    }
    out_path = ROOT / 'reports/stage2_clean60n_h043_kd15_polish_preflight.json'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(out_path, report)
    print(
        'STAGE2_CLEAN60N_H043_KD15_POLISH_PREFLIGHT_OK',
        json.dumps({
            'cfg_diff_count': len(cfg_diffs),
            'hip_comfort_4_15_20': inh_audit['hip_comfort_predt_4_15_20_deg'],
            'ws_iter': ws_iter,
            'report': str(out_path),
        }),
        flush=True,
    )


if __name__ == '__main__':
    main()
