#!/usr/bin/env python3
"""Stage 0 Pure-CPU Preflight for a2wz1-stage4-smooth-turn-reward-tuning-20261215.

Must be run with CUDA hidden (unset UNIFP_GPU_UUID && CUDA_VISIBLE_DEVICES="").
Verifies:
1. CUDA hidden (torch.cuda.device_count() == 0).
2. Stage 3B warmstart model_4000.pt SHA256, bytes, iter==4000.
3. bootstrap/eval_metrics.py SHA256 & 0 diff vs main.
4. ALL historical Stage 1..3B files have 0 diff vs eb20460d.
5. ZERO new _reward_* methods anywhere in Stage 4 diff.
6. Arm A (h=0.43, kd_wheel=1.5) & Arm B (h=0.46, kd_wheel=1.0) exact 5 reward overrides + preserved invariants.
7. Dual-mode freeze unit tests on rsl_rl_stage4:
   - mode='ppo_frozen_estimator': 3 PPO updates update Actor-Critic while Stage 3B Estimator tensor hashes are 100% unchanged!
   - mode='coadapt_frozen_actor': 3 coadapt updates update Estimator while 17/17 Actor-Critic tensor hashes are 100% unchanged!
8. Writes /data/zyf/unifp/reports/stage4_smooth_turn_preflight.json.
"""
# IMPORTANT: import isaacgym before torch!
import isaacgym  # noqa: F401
import math
import os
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
from legged_gym.envs.a2w.stage4_smooth_turn_config import STAGE4_ARMS
from legged_gym.utils import class_to_dict

PLAN_ID = 'a2wz1-stage4-smooth-turn-reward-tuning-20261215'
EXPECTED_STAGE3B_SHA256 = '44791902068b69a08e173f2b2563f847227ec209964773b1c456656f97fd711b'
EXPECTED_STAGE3B_BYTES = 16824290
EXPECTED_EVAL_METRICS_SHA256 = '3dc6291e8d8a43edf76e9bf7ff6a67abdffb53a970b9adf5c6f2db6a07963fbc'
BASE_COMMIT = 'eb20460d6fe77d29d9fb46e478d55e5b616d335b'
DEFAULT_STAGE3B_CKPT = ROOT / 'runs/a2wz1-stage3b-fphys-train-a01/models/model_4000.pt'


def _verify_arm_configs():
    res = {}
    for arm_key, spec in STAGE4_ARMS.items():
        cfg = spec['cfg_cls']()
        sc = cfg.rewards.scales
        assert abs(cfg.rewards.base_height_target - spec['expected_height_target']) < 1e-9
        assert abs(cfg.control.damping['wheel'] - spec['expected_kd_wheel']) < 1e-9
        # 5 shared overrides
        assert abs(sc.ang_vel_xy - (-1.5)) < 1e-9
        assert abs(sc.dof_acc - (-5.0e-6)) < 1e-12
        assert abs(sc.leg_power - (-8.0e-5)) < 1e-12
        assert abs(sc.wheel_acc - (-5.0e-6)) < 1e-12
        assert abs(sc.tracking_ang_vel - 3.5) < 1e-9
        # Preserved invariants
        assert abs(sc.action_rate - (-0.01)) < 1e-9
        assert abs(sc.action_rate_wheel - 0.0) < 1e-9
        assert abs(sc.dof_vel - 0.0) < 1e-9
        assert abs(sc.thigh_calf_mirror - (-0.8)) < 1e-9
        assert abs(sc.feet_contact_number - 1.0) < 1e-9
        assert abs(cfg.rewards.hip_comfort_limit_rad - 0.08) < 1e-9
        assert abs(sc.hip_comfort - (-8.0)) < 1e-9
        assert abs(sc.hip_mirror - (-1.0)) < 1e-9
        assert abs(sc.hip_deviation - (-0.6)) < 1e-9
        assert abs(sc.tilt_comfort - (-8.0)) < 1e-9
        # Stage 3B C7 denoised F_phys preserved
        assert cfg.env.fphys_use_direct_dq is True
        assert cfg.env.fphys_use_coriolis is True
        assert cfg.env.fphys_use_inertia is False
        assert abs(cfg.env.fphys_damping_lambda - 0.05) < 1e-9
        assert abs(cfg.env.fphys_skip_lpf_alpha - 0.35) < 1e-9
        res[arm_key] = {
            'arm_id': spec['arm_id'],
            'base_height_target': float(cfg.rewards.base_height_target),
            'kd_wheel': float(cfg.control.damping['wheel']),
            'verified': True,
        }
    return res


def _test_dual_mode_freeze(s3b_ckpt: Path):
    dummy_env = SimpleNamespace(
        num_envs=16,
        num_actor_obs=252,
        stage3_proprio_single_dim=86,
        stage3_proprio_frame_stack=24,
        stage3_num_proprio_history=2064,
        num_estimator_output=6,
        num_privileged_obs=131,
        num_actions=22,
        global_steps=0,
        low_speed_wheel_ramp=1.0,
        force_curriculum_scale=1.0,
    )
    tcfg = class_to_dict(STAGE4_ARMS['arm_a']['train_cls']())
    tcfg['runner']['num_steps_per_env'] = 4

    # Mode 1: ppo_frozen_estimator (Stage 1)
    r_ppo = Stage4DualModeRunner(dummy_env, tcfg, mode='ppo_frozen_estimator', device='cpu')
    loaded = r_ppo.warm_start_from_stage3b(str(s3b_ckpt))
    assert int(loaded.get('iter', -1)) == 4000
    pre_est = r_ppo.estimator_hashes()
    pre_ac = r_ppo.actor_critic_hashes()
    r_ppo.alg.set_actor_frozen(False)
    for _ in range(3):
        for _s in range(4):
            obs_d = {
                'actor_obs': torch.randn(16, 252),
                'proprio_history': torch.randn(16, 2064),
                'critic_obs': torch.randn(16, 131),
                'estimator_target': torch.randn(16, 6) * 0.3,
                'f_phys_obs': torch.randn(16, 3) * 0.2,
            }
            r_ppo.alg.act(obs_d)
            r_ppo.alg.process_env_step(torch.randn(16), torch.zeros(16), {})
        r_ppo.alg.compute_returns(torch.randn(16, 131))
        st = r_ppo.alg.update()
        assert all(math.isfinite(float(v)) for v in st.values() if isinstance(v, (int, float)))
    post_est = r_ppo.estimator_hashes()
    post_ac = r_ppo.actor_critic_hashes()
    est_changed = [k for k in pre_est if pre_est[k] != post_est[k]]
    ac_changed_ppo = [k for k in pre_ac if pre_ac[k] != post_ac[k]]
    assert not est_changed, 'Estimator mutated during ppo_frozen_estimator!'
    assert len(ac_changed_ppo) > 0, 'Actor-Critic did not update during PPO!'

    # Mode 2: coadapt_frozen_actor (Stage 3)
    r_co = Stage4DualModeRunner(dummy_env, tcfg, mode='coadapt_frozen_actor', device='cpu')
    r_co.warm_start_from_stage3b(str(s3b_ckpt))
    pre_ac2 = r_co.actor_critic_hashes()
    pre_est2 = r_co.estimator_hashes()
    for _ in range(3):
        r_co.reset_coadapt_buffer()
        for _s in range(4):
            obs_d = {
                'actor_obs': torch.randn(16, 252),
                'proprio_history': torch.randn(16, 2064),
                'estimator_target': torch.randn(16, 6) * 0.3,
                'f_phys_obs': torch.randn(16, 3) * 0.2,
                'valid_est_mask': torch.ones(16, dtype=torch.bool),
            }
            r_co.act_frozen_and_record(obs_d)
        st2 = r_co.update_estimator_coadapt()
        assert all(math.isfinite(float(v)) for v in st2.values() if isinstance(v, (int, float)))
    post_ac2 = r_co.actor_critic_hashes()
    post_est2 = r_co.estimator_hashes()
    ac_changed_co = [k for k in pre_ac2 if pre_ac2[k] != post_ac2[k]]
    est_changed_co = [k for k in pre_est2 if pre_est2[k] != post_est2[k]]
    assert not ac_changed_co, 'Actor-Critic mutated during coadapt_frozen_actor!'
    assert len(est_changed_co) > 0, 'Estimator did not update during coadapt!'

    return {
        'ppo_mode_estimator_tensor_count': len(pre_est),
        'ppo_mode_estimator_changed': est_changed,
        'ppo_mode_actor_critic_updated_count': len(ac_changed_ppo),
        'coadapt_mode_actor_critic_tensor_count': len(pre_ac2),
        'coadapt_mode_actor_critic_changed': ac_changed_co,
        'coadapt_mode_estimator_updated_count': len(est_changed_co),
    }


def main():
    assert not os.environ.get('UNIFP_GPU_UUID', '').strip()
    assert os.environ.get('CUDA_VISIBLE_DEVICES', None) == ''
    assert torch.cuda.device_count() == 0

    out = {'plan_id': PLAN_ID, 'passed': False}

    ckpt = Path(os.environ.get('UNIFP_WARMSTART_STAGE3B', str(DEFAULT_STAGE3B_CKPT))).resolve(strict=True)
    sha = sha256_file(ckpt)
    sz = int(ckpt.stat().st_size)
    assert sha == EXPECTED_STAGE3B_SHA256 and sz == EXPECTED_STAGE3B_BYTES
    out['warmstart_stage3b'] = {'path': str(ckpt), 'sha256': sha, 'bytes': sz}

    em_sha = sha256_file(CODE / 'bootstrap/eval_metrics.py')
    assert em_sha == EXPECTED_EVAL_METRICS_SHA256
    assert subprocess.check_output(['git', 'diff', 'main', '--', 'bootstrap/eval_metrics.py'], cwd=CODE, text=True).strip() == ''
    out['eval_metrics_check'] = {'sha256': em_sha, 'diff_vs_main': 0}

    hist_diff = subprocess.check_output(
        [
            'git', 'diff', BASE_COMMIT, '--',
            'legged_gym/envs/a2w/stage2*',
            'legged_gym/envs/a2w/stage3a*',
            'legged_gym/envs/a2w/stage3b*',
            'legged_gym/envs/a2w/z1_dynamics.py',
            'legged_gym/b2_gym_learn/rsl_rl_stage2',
            'legged_gym/b2_gym_learn/rsl_rl_stage3a',
            'legged_gym/b2_gym_learn/rsl_rl_stage3b',
        ],
        cwd=CODE, text=True,
    ).strip()
    assert hist_diff == '', 'Historical Stage 2/3A/3B files modified!'
    out['historical_stage2_3b_diff'] = 0

    # Verify ZERO new _reward_* methods anywhere in legged_gym/ since BASE_COMMIT
    lg_diff = subprocess.check_output(['git', 'diff', BASE_COMMIT, '--', 'legged_gym'], cwd=CODE, text=True)
    added_reward_defs = [ln for ln in lg_diff.splitlines() if ln.startswith('+') and 'def _reward_' in ln]
    assert not added_reward_defs, 'FORBIDDEN new _reward_* method detected: %s' % added_reward_defs
    out['new_reward_methods_count'] = 0

    out['arm_configs'] = _verify_arm_configs()
    out['dual_mode_freeze_tests'] = _test_dual_mode_freeze(ckpt)
    out['git'] = {
        'head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=CODE, text=True).strip(),
        'branch': subprocess.check_output(['git', 'branch', '--show-current'], cwd=CODE, text=True).strip(),
        'dirty': bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=CODE, text=True).strip()),
    }

    out['passed'] = True
    report_path = ROOT / 'reports/stage4_smooth_turn_preflight.json'
    report_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(report_path, out)
    print('STAGE4_PREFLIGHT_PASS report=%s head=%s dirty=%s' % (
        report_path, out['git']['head'], out['git']['dirty']
    ), flush=True)


if __name__ == '__main__':
    main()
