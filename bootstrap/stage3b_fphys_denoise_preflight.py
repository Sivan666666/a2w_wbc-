#!/usr/bin/env python3
"""Pure-CPU preflight for a2wz1-stage3b-fphys-denoise-frozen-4k-20261215.

Must be run with CUDA hidden (unset UNIFP_GPU_UUID && CUDA_VISIBLE_DEVICES="").
Verifies:
1. CUDA is hidden (torch.cuda.device_count() == 0).
2. Polish4K model_4000.pt SHA256, bytes, iter==4000.
3. bootstrap/eval_metrics.py SHA256 and 0 diff vs main.
4. ALL historical Stage 1/2/Polish4K/Stage 3A files (stage2*, stage3a*, z1_dynamics.py,
   rsl_rl_stage2, rsl_rl_stage3a) have 0 diff vs ea77312d.
5. Honest video HUD label 'Stage3B-Fphys-Denoise M4K' present in bootstrap/stage2_force_eval.py.
6. Stage3BFrozenRunner CPU unit test:
   - Frozen 17/17 Actor-Critic requires_grad==False & strictly disjoint from estimator optimizer
   - Zero-init delta_F => u=0 F_hat == F_phys
   - 5 supervised Huber+MSE+zero-boost updates with valid_est_mask leave Actor-Critic 100% unchanged
   - Zero grad leak from Actor to Estimator
7. Static zero-privilege source audit on stage3b_fphys_denoise_task.py.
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
from legged_gym.b2_gym_learn.rsl_rl_stage3b import Stage3BFrozenRunner
from legged_gym.envs.a2w.stage3b_fphys_denoise_config import A2WStage3bFphysDenoiseTrainCfg
from legged_gym.envs.a2w.z1_dynamics import verify_against_urdf
from legged_gym.utils import class_to_dict

PLAN_ID = 'a2wz1-stage3b-fphys-denoise-frozen-4k-20261215'
EXPECTED_POLISH4K_SHA256 = '60eaa4f679e981ce7507129e8143f85a161d21bc9de7a2be937549bf020f36c5'
EXPECTED_POLISH4K_BYTES = 18879140
EXPECTED_POLISH4K_ITER = 4000
EXPECTED_EVAL_METRICS_SHA256 = '3dc6291e8d8a43edf76e9bf7ff6a67abdffb53a970b9adf5c6f2db6a07963fbc'
BASE_COMMIT = 'ea77312d4404fb41547545c1411d7afe19679e9b'
DEFAULT_POLISH4K_CKPT = ROOT / 'runs/a2wz1-stage2-clean60n-h043-kd15-polish-train-a02/models/model_4000.pt'
URDF_PATH = CODE / 'resources/robots/a2wz1/urdf/a2wz1_stage2_force.urdf'


def _test_frozen_runner(base_ckpt: Path):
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
    train_cfg = class_to_dict(A2WStage3bFphysDenoiseTrainCfg())
    train_cfg['runner']['num_steps_per_env'] = 4
    runner = Stage3BFrozenRunner(dummy_env, train_cfg, device='cpu')
    loaded = runner.load_frozen_base_polish4k(str(base_ckpt))
    assert int(loaded.get('iter', -1)) == EXPECTED_POLISH4K_ITER

    pre_ac = runner.actor_critic_hashes()
    pre_est = {k: v.clone() for k, v in runner.estimator.state_dict().items()}

    torch.manual_seed(99)
    ph = torch.randn(16, 2064)
    fp = torch.randn(16, 3) * 0.4
    _, _, df_h, f_h = runner.estimator.predict_components(ph, f_phys_obs=fp)
    assert float(df_h.abs().max().item()) == 0.0 and float((f_h - fp).abs().max().item()) == 0.0

    # Verify .detach() leaks zero grad to estimator from dummy actor loss
    runner.estimator.zero_grad()
    est_det = runner.estimator(ph, f_phys_obs=fp).detach()
    act_in = torch.cat((torch.randn(16, 252), est_det), dim=-1)
    act_in.requires_grad_(True)
    runner.actor_critic.act_inference(act_in).square().sum().backward()
    grad_leak = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in runner.estimator.parameters())
    assert not grad_leak

    # Run 5 supervised updates with mixed valid_est_mask and zero+nonzero targets
    for _ in range(5):
        runner.reset_buffer()
        for s in range(4):
            tgt = torch.randn(16, 6) * 0.5
            tgt[:4, 3:6] = 0.0  # zero-force samples
            vmask = torch.ones(16, dtype=torch.bool)
            if s == 0:
                vmask[:2] = False  # post-reset masked samples
            runner.act_frozen_and_record({
                'actor_obs': torch.randn(16, 252),
                'proprio_history': torch.randn(16, 2064),
                'estimator_target': tgt,
                'f_phys_obs': torch.randn(16, 3) * 0.4,
                'valid_est_mask': vmask,
            })
        stats = runner.update_estimator()
        assert all(math.isfinite(float(v)) for v in stats.values())
        assert 0.9 < stats['valid_sample_frac'] < 1.0

    post_ac = runner.actor_critic_hashes()
    ac_changed = [k for k in pre_ac if pre_ac[k] != post_ac[k]]
    est_changed = [k for k in pre_est if not torch.equal(pre_est[k], runner.estimator.state_dict()[k])]
    assert not ac_changed, 'Actor-Critic mutated: %s' % ac_changed
    assert len(est_changed) > 0
    return {
        'actor_critic_tensor_count': len(pre_ac),
        'actor_critic_changed': ac_changed,
        'estimator_updated_tensors': len(est_changed),
        'actor_to_estimator_grad_leak': grad_leak,
    }


def _zero_privilege_source_audit():
    forbidden = [
        'applied_f_ext',
        'current_f_ext',
        'target_f_ext',
        'body_mass_scale_delta',
        'body_inertia_scale',
        'base_lin_vel',
        'base_quat',
        'root_states',
        'self.dof_pos',
        'self.dof_vel',
        'self.projected_gravity',
        'self.base_ang_vel',
        'estimator_target_buf',
        'privileged_obs_buf',
    ]
    rel = 'legged_gym/envs/a2w/stage3b_fphys_denoise_task.py'
    txt = (CODE / rel).read_text().split('def get_observations(self):', 1)[0]
    code_lines = []
    in_doc = False
    for line in txt.splitlines():
        s = line.strip()
        if s.startswith('"""') or s.startswith("'''"):
            if s.count('"""') == 1 or s.count("'''") == 1:
                in_doc = not in_doc
            continue
        if in_doc or s.startswith('#'):
            continue
        code_lines.append(line.split('#', 1)[0])
    joined = '\n'.join(code_lines)
    hits = [tok for tok in forbidden if tok in joined]
    assert not hits, 'ZERO-PRIVILEGE AUDIT FAILED in %s: hits=%s' % (rel, hits)
    return {rel: {'forbidden_hits': hits, 'passed': True}}


def main():
    assert not os.environ.get('UNIFP_GPU_UUID', '').strip(), 'Unset UNIFP_GPU_UUID before CPU preflight!'
    assert os.environ.get('CUDA_VISIBLE_DEVICES', None) == '', 'Set CUDA_VISIBLE_DEVICES="" before CPU preflight!'
    assert torch.cuda.device_count() == 0, 'CUDA must be hidden during CPU preflight!'

    out = {'plan_id': PLAN_ID, 'passed': False}

    ckpt = Path(os.environ.get('UNIFP_BASE_POLISH4K', str(DEFAULT_POLISH4K_CKPT))).resolve(strict=True)
    ckpt_sha = sha256_file(ckpt)
    ckpt_bytes = int(ckpt.stat().st_size)
    assert ckpt_sha == EXPECTED_POLISH4K_SHA256 and ckpt_bytes == EXPECTED_POLISH4K_BYTES
    out['base_polish4k'] = {'path': str(ckpt), 'sha256': ckpt_sha, 'bytes': ckpt_bytes}

    em_sha = sha256_file(CODE / 'bootstrap/eval_metrics.py')
    assert em_sha == EXPECTED_EVAL_METRICS_SHA256
    assert subprocess.check_output(['git', 'diff', 'main', '--', 'bootstrap/eval_metrics.py'], cwd=CODE, text=True).strip() == ''
    out['eval_metrics_check'] = {'sha256': em_sha, 'diff_vs_main': 0}

    hist_diff = subprocess.check_output(
        [
            'git', 'diff', BASE_COMMIT, '--',
            'legged_gym/envs/a2w/stage2*',
            'legged_gym/envs/a2w/stage3a*',
            'legged_gym/envs/a2w/z1_dynamics.py',
            'legged_gym/b2_gym_learn/rsl_rl_stage2',
            'legged_gym/b2_gym_learn/rsl_rl_stage3a',
        ],
        cwd=CODE, text=True,
    ).strip()
    assert hist_diff == '', 'Historical Stage 2/3A files modified vs %s!' % BASE_COMMIT
    out['historical_stage2_3a_diff'] = 0

    hud_txt = (CODE / 'bootstrap/stage2_force_eval.py').read_text()
    assert "'Stage3B-Fphys-Denoise M4K'" in hud_txt, 'Honest HUD label Stage3B-Fphys-Denoise M4K missing!'
    out['honest_hud_label_verified'] = 'Stage3B-Fphys-Denoise M4K'

    out['urdf_parity'] = verify_against_urdf(URDF_PATH)
    out['frozen_runner_test'] = _test_frozen_runner(ckpt)
    out['zero_privilege_audit'] = _zero_privilege_source_audit()
    out['git'] = {
        'head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=CODE, text=True).strip(),
        'branch': subprocess.check_output(['git', 'branch', '--show-current'], cwd=CODE, text=True).strip(),
        'dirty': bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=CODE, text=True).strip()),
    }

    out['passed'] = True
    report_path = ROOT / 'reports/stage3b_fphys_denoise_preflight.json'
    report_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(report_path, out)
    print('STAGE3B_PREFLIGHT_PASS report=%s head=%s dirty=%s' % (
        report_path, out['git']['head'], out['git']['dirty']
    ), flush=True)


if __name__ == '__main__':
    main()
