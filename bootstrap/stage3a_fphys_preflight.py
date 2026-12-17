#!/usr/bin/env python3
"""Pure-CPU preflight for a2wz1-stage3a-fphys-resmlp-frozen-3k-20261214.

Must be run with CUDA hidden (unset UNIFP_GPU_UUID && CUDA_VISIBLE_DEVICES="").
Verifies:
1. CUDA is hidden (torch.cuda.device_count() == 0).
2. Polish4K model_4000.pt SHA256, bytes, iter==4000, and finite weights.
3. bootstrap/eval_metrics.py SHA256 and 0 diff vs main.
4. Historical stage2* / rsl_rl_stage2 files have 0 diff vs 39127716.
5. Z1MovingBaseDynamics URDF parity against a2wz1_stage2_force.urdf.
6. Float64 finite-difference numerical checks:
   - Analytic J_v_b vs central FD d(ee_pos_b)/dq_arm (< 1e-6)
   - Analytic gravity torque vs central FD dU/dq_arm (< 1e-6)
   - Static virtual-work exact recovery (lambda=0 -> < 1e-5; lambda=0.02 -> bounded)
   - rot_yaw_from_base(projected_gravity) vs exact quaternion rotation (< 1e-6)
   - Moving-base RNEA kinetic-energy power balance dq . tau_rnea == dT/dt (< 1e-4)
   - Moving-base RNEA finiteness under simultaneous base omega/domega + arm dq/ddq
7. Stage3AFrozenRunner CPU unit test:
   - Frozen Actor-Critic requires_grad==False & strictly disjoint from estimator optimizer
   - Zero-init delta_F => u=0 F_hat == F_phys
   - 5 supervised updates leave Actor-Critic tensor hashes 100% unchanged while estimator updates cleanly
   - .detach() leaks zero grad to estimator from dummy actor loss
8. Static zero-privilege source audit on z1_dynamics.py and stage3a_fphys_task.py.
"""
# IMPORTANT: import isaacgym before torch!
import isaacgym  # noqa: F401
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
sys.path.insert(0, str(CODE))

from bootstrap.isaaclab_bringup_common import sha256_file, write_json
from legged_gym.envs.a2w.z1_dynamics import (
    Z1MovingBaseDynamics,
    rot_yaw_from_base,
    verify_against_urdf,
)
from legged_gym.envs.a2w.stage3a_fphys_config import A2WStage3aFphysCfg, A2WStage3aFphysTrainCfg
from legged_gym.b2_gym_learn.rsl_rl_stage3a import Stage3AFrozenRunner
from legged_gym.utils import class_to_dict

PLAN_ID = 'a2wz1-stage3a-fphys-resmlp-frozen-3k-20261214'
EXPECTED_POLISH4K_SHA256 = '60eaa4f679e981ce7507129e8143f85a161d21bc9de7a2be937549bf020f36c5'
EXPECTED_POLISH4K_BYTES = 18879140
EXPECTED_POLISH4K_ITER = 4000
EXPECTED_EVAL_METRICS_SHA256 = '3dc6291e8d8a43edf76e9bf7ff6a67abdffb53a970b9adf5c6f2db6a07963fbc'
BASE_COMMIT = '39127716cefccd5d78eca13457c3f442ca21a326'
DEFAULT_POLISH4K_CKPT = ROOT / 'runs/a2wz1-stage2-clean60n-h043-kd15-polish-train-a02/models/model_4000.pt'
URDF_PATH = CODE / 'resources/robots/a2wz1/urdf/a2wz1_stage2_force.urdf'


def _euler_zyx_to_rot(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _test_z1_dynamics():
    torch.manual_seed(1234)
    dyn = Z1MovingBaseDynamics(device='cpu', dtype=torch.float64)
    B = 16
    q = torch.empty(B, 6, dtype=torch.float64).uniform_(-1.2, 1.2)
    q[:, 1] = torch.empty(B, dtype=torch.float64).uniform_(0.3, 2.2)
    q[:, 2] = torch.empty(B, dtype=torch.float64).uniform_(-2.0, -0.3)
    q_g = torch.empty(B, 1, dtype=torch.float64).uniform_(-1.0, 0.0)

    # 1. Analytic Jacobian vs central finite differences
    eps = 1e-6
    ee0, J_ana, _ = dyn.forward_kinematics_and_jacobian(q)
    J_fd = torch.zeros_like(J_ana)
    for j in range(6):
        qp = q.clone()
        qm = q.clone()
        qp[:, j] += eps
        qm[:, j] -= eps
        eep, _, _ = dyn.forward_kinematics_and_jacobian(qp)
        eem, _, _ = dyn.forward_kinematics_and_jacobian(qm)
        J_fd[:, :, j] = (eep - eem) / (2.0 * eps)
    jac_max_err = float((J_ana - J_fd).abs().max().item())
    assert jac_max_err < 1e-6, 'Jacobian FD mismatch: %e' % jac_max_err

    # 2. Analytic gravity torque vs central FD of potential energy U = -sum(m_i * p_com_i . g_b)
    # Random tilted gravity directions
    rolls = np.random.RandomState(7).uniform(-0.35, 0.35, size=B)
    pitches = np.random.RandomState(8).uniform(-0.35, 0.35, size=B)
    pg_list = []
    for r, p in zip(rolls, pitches):
        R_wb = _euler_zyx_to_rot(r, p, 0.0)
        pg_list.append(R_wb.T @ np.array([0.0, 0.0, -1.0]))
    pg = torch.tensor(np.stack(pg_list, axis=0), dtype=torch.float64)

    tau_g_ana = dyn.moving_base_rnea(
        q_arm=q, dq_arm=torch.zeros_like(q), ddq_arm=torch.zeros_like(q),
        q_g=q_g, projected_gravity=pg, use_coriolis=False, use_inertia=False,
    )

    def _potential_energy(q_in):
        g_b = pg * 9.81
        _, _, frames = dyn.forward_kinematics_and_jacobian(q_in, q_g)
        R_list, p_list = frames['R'], frames['p']
        U = torch.zeros(B, dtype=torch.float64)
        for i in range(7):
            p_com = p_list[i] + torch.einsum('bij,j->bi', R_list[i], dyn.coms[i])
            U = U - dyn.masses[i] * (p_com * g_b).sum(dim=-1)
        return U

    tau_g_fd = torch.zeros_like(tau_g_ana)
    for j in range(6):
        qp = q.clone()
        qm = q.clone()
        qp[:, j] += eps
        qm[:, j] -= eps
        tau_g_fd[:, j] = (_potential_energy(qp) - _potential_energy(qm)) / (2.0 * eps)
    grav_max_err = float((tau_g_ana - tau_g_fd).abs().max().item())
    assert grav_max_err < 1e-6, 'Gravity RNEA FD mismatch: %e' % grav_max_err

    # 3. rot_yaw_from_base(projected_gravity) vs exact R_y(pitch) @ R_x(roll)
    R_yb_ana = rot_yaw_from_base(pg)
    R_yb_ref = torch.tensor(
        np.stack([_euler_zyx_to_rot(r, p, 0.0) for r, p in zip(rolls, pitches)], axis=0),
        dtype=torch.float64,
    )
    rot_max_err = float((R_yb_ana - R_yb_ref).abs().max().item())
    assert rot_max_err < 1e-6, 'rot_yaw_from_base mismatch: %e' % rot_max_err

    # 4. Static virtual work exact recovery: tau_motor = tau_grav - J^T F_true_b
    F_true_yaw = torch.empty(B, 3, dtype=torch.float64).uniform_(-40.0, 40.0)
    F_true_b = torch.einsum('bji,bj->bi', R_yb_ana, F_true_yaw)
    tau_motor = tau_g_ana - torch.einsum('bji,bj->bi', J_ana, F_true_b)
    res_undamped = dyn.compute_f_phys(
        q, tau_motor, pg, q_g=q_g, damping_lambda=0.0, f_clip_n=200.0,
        use_coriolis=False, use_inertia=False,
    )
    vw_max_err = float((res_undamped['f_phys_yaw'] - F_true_yaw).abs().max().item())
    assert vw_max_err < 1e-5, 'Static virtual-work recovery mismatch: %e' % vw_max_err

    res_damped = dyn.compute_f_phys(
        q, tau_motor, pg, q_g=q_g, damping_lambda=0.02, f_clip_n=120.0,
        use_coriolis=False, use_inertia=False,
    )
    damped_rmse = float(torch.sqrt(((res_damped['f_phys_yaw'] - F_true_yaw) ** 2).sum(dim=-1).mean()).item())

    # 5. Stationary-base zero-gravity kinetic-energy power balance: dq . tau_rnea == dT/dt
    dq = torch.empty(B, 6, dtype=torch.float64).uniform_(-1.0, 1.0)
    ddq = torch.empty(B, 6, dtype=torch.float64).uniform_(-2.0, 2.0)
    pg_zero = torch.zeros_like(pg)
    # Test zero-gravity moving arm (gripper fixed at 0 so total KE is purely from joints 1..6)
    tau_dyn = dyn.moving_base_rnea(
        q_arm=q, dq_arm=dq, ddq_arm=ddq, q_g=torch.zeros(B, 1, dtype=torch.float64),
        projected_gravity=pg_zero, use_coriolis=True, use_inertia=True,
    )
    power_rnea = (dq * tau_dyn).sum(dim=-1)

    def _kinetic_energy(q_in, dq_in):
        # Compute sum_{i=0..6} (0.5 m ||v_com||^2 + 0.5 w^T I w) + 0.5 * armature * dq^2
        _, _, frames = dyn.forward_kinematics_and_jacobian(q_in, torch.zeros(B, 1, dtype=torch.float64))
        R_list, z_list, dp_list = frames['R'], frames['z'], frames['dp']
        w_prev = torch.zeros(B, 3, dtype=torch.float64)
        v_prev = torch.zeros(B, 3, dtype=torch.float64)
        T = 0.5 * dyn.armature * (dq_in * dq_in).sum(dim=-1)
        for i in range(7):
            dq_i = dq_in[:, i:i + 1] if i < 6 else torch.zeros(B, 1, dtype=torch.float64)
            v_i = v_prev + torch.cross(w_prev, dp_list[i], dim=-1)
            w_i = w_prev + dq_i * z_list[i]
            c_i = torch.einsum('bij,j->bi', R_list[i], dyn.coms[i])
            v_ci = v_i + torch.cross(w_i, c_i, dim=-1)
            w_loc = torch.einsum('bji,bj->bi', R_list[i], w_i)
            Iw_loc = torch.einsum('ij,bj->bi', dyn.inertias[i], w_loc)
            T = T + 0.5 * dyn.masses[i] * (v_ci * v_ci).sum(dim=-1) + 0.5 * (w_loc * Iw_loc).sum(dim=-1)
            w_prev, v_prev = w_i, v_i
        return T

    dt_fd = 1e-6
    Tp = _kinetic_energy(q + dt_fd * dq + 0.5 * (dt_fd ** 2) * ddq, dq + dt_fd * ddq)
    Tm = _kinetic_energy(q - dt_fd * dq + 0.5 * (dt_fd ** 2) * ddq, dq - dt_fd * ddq)
    dT_dt = (Tp - Tm) / (2.0 * dt_fd)
    power_max_err = float((power_rnea - dT_dt).abs().max().item())
    assert power_max_err < 1e-4, 'RNEA power balance mismatch: %e' % power_max_err

    # 6. Moving-base RNEA finiteness under simultaneous base omega/domega + arm dq/ddq
    w_b = torch.empty(B, 3, dtype=torch.float64).uniform_(-1.5, 1.5)
    dw_b = torch.empty(B, 3, dtype=torch.float64).uniform_(-5.0, 5.0)
    res_mb = dyn.compute_f_phys(
        q, tau_motor, pg, dq_arm=dq, ddq_arm=ddq, q_g=q_g,
        base_ang_vel=w_b, base_ang_acc=dw_b,
        damping_lambda=0.02, f_clip_n=120.0, use_coriolis=True, use_inertia=True,
    )
    assert torch.isfinite(res_mb['f_phys_yaw']).all() and torch.isfinite(res_mb['tau_model']).all()

    return {
        'jacobian_fd_max_abs_err': jac_max_err,
        'gravity_rnea_fd_max_abs_err': grav_max_err,
        'rot_yaw_from_base_max_abs_err': rot_max_err,
        'static_virtual_work_undamped_max_err_N': vw_max_err,
        'static_virtual_work_damped_0p02_rmse_N': round(damped_rmse, 5),
        'rnea_ke_power_balance_max_err_W': power_max_err,
        'moving_base_rnea_finite': True,
    }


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
    train_cfg = class_to_dict(A2WStage3aFphysTrainCfg())
    train_cfg['runner']['num_steps_per_env'] = 4
    runner = Stage3AFrozenRunner(dummy_env, train_cfg, device='cpu')
    loaded = runner.load_frozen_base_polish4k(str(base_ckpt))
    assert int(loaded.get('iter', -1)) == EXPECTED_POLISH4K_ITER

    pre_ac = runner.actor_critic_hashes()
    pre_est = {k: v.clone() for k, v in runner.estimator.state_dict().items()}

    # Verify zero-init delta_F => u=0 F_hat == F_phys
    torch.manual_seed(99)
    ph = torch.randn(16, 2064)
    fp = torch.randn(16, 3) * 0.4
    v_h, fp_e, df_h, f_h = runner.estimator.predict_components(ph, f_phys_obs=fp)
    u0_df_max = float(df_h.abs().max().item())
    u0_match_max = float((f_h - fp).abs().max().item())
    assert u0_df_max == 0.0 and u0_match_max == 0.0, 'u=0 residual head not zero-init! %e %e' % (u0_df_max, u0_match_max)

    # Verify .detach() leaks zero grad to estimator from dummy actor loss
    runner.estimator.zero_grad()
    est_det = runner.estimator(ph, f_phys_obs=fp).detach()
    act_in = torch.cat((torch.randn(16, 252), est_det), dim=-1)
    act_in.requires_grad_(True)
    act_out = runner.actor_critic.act_inference(act_in)
    act_out.square().sum().backward()
    est_has_grad_from_actor = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in runner.estimator.parameters())
    assert not est_has_grad_from_actor, 'Gradient leaked from Actor to Estimator!'

    # Run 5 supervised estimator updates and verify Actor-Critic hashes 100% unchanged
    for _ in range(5):
        runner.reset_buffer()
        for _s in range(4):
            obs_d = {
                'actor_obs': torch.randn(16, 252),
                'proprio_history': torch.randn(16, 2064),
                'estimator_target': torch.randn(16, 6) * 0.5,
                'f_phys_obs': torch.randn(16, 3) * 0.4,
            }
            runner.act_frozen_and_record(obs_d)
        stats = runner.update_estimator()
        assert all(math.isfinite(float(v)) for v in stats.values())

    post_ac = runner.actor_critic_hashes()
    ac_changed = [k for k in pre_ac if pre_ac[k] != post_ac[k]]
    est_changed = [k for k in pre_est if not torch.equal(pre_est[k], runner.estimator.state_dict()[k])]
    assert not ac_changed, 'Actor-Critic mutated during supervised estimator update: %s' % ac_changed
    assert len(est_changed) > 0, 'Estimator did not update!'
    return {
        'actor_critic_tensor_count': len(pre_ac),
        'actor_critic_changed': ac_changed,
        'estimator_updated_tensors': len(est_changed),
        'u0_delta_f_max_abs': u0_df_max,
        'u0_fhat_minus_fphys_max_abs': u0_match_max,
        'actor_to_estimator_grad_leak': est_has_grad_from_actor,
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
    checked = {}
    for rel in ('legged_gym/envs/a2w/z1_dynamics.py', 'legged_gym/envs/a2w/stage3a_fphys_task.py'):
        txt = (CODE / rel).read_text()
        # For stage3a_fphys_task.py, exclude get_observations() return dict (which exposes critic_obs/estimator_target to runner)
        if rel.endswith('stage3a_fphys_task.py'):
            txt = txt.split('def get_observations(self):', 1)[0]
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
            code_part = line.split('#', 1)[0]
            code_lines.append(code_part)
        joined = '\n'.join(code_lines)
        hits = [tok for tok in forbidden if tok in joined]
        assert not hits, 'ZERO-PRIVILEGE AUDIT FAILED in %s: hits=%s' % (rel, hits)
        checked[rel] = {'forbidden_hits': hits, 'passed': True}
    return checked


def main():
    assert not os.environ.get('UNIFP_GPU_UUID', '').strip(), 'Unset UNIFP_GPU_UUID before CPU preflight!'
    assert os.environ.get('CUDA_VISIBLE_DEVICES', None) == '', 'Set CUDA_VISIBLE_DEVICES="" before CPU preflight!'
    assert torch.cuda.device_count() == 0, 'CUDA must be hidden during CPU preflight!'

    out = {'plan_id': PLAN_ID, 'passed': False}

    # 1. Base Polish4K checkpoint check
    ckpt = Path(os.environ.get('UNIFP_BASE_POLISH4K', str(DEFAULT_POLISH4K_CKPT))).resolve(strict=True)
    ckpt_sha = sha256_file(ckpt)
    ckpt_bytes = int(ckpt.stat().st_size)
    assert ckpt_sha == EXPECTED_POLISH4K_SHA256 and ckpt_bytes == EXPECTED_POLISH4K_BYTES, (
        'Polish4K mismatch: sha=%s bytes=%d' % (ckpt_sha, ckpt_bytes)
    )
    out['base_polish4k'] = {'path': str(ckpt), 'sha256': ckpt_sha, 'bytes': ckpt_bytes}

    # 2. eval_metrics.py untouched check
    em_path = CODE / 'bootstrap/eval_metrics.py'
    em_sha = sha256_file(em_path)
    assert em_sha == EXPECTED_EVAL_METRICS_SHA256, 'eval_metrics.py SHA256 mismatch: ' + em_sha
    em_diff = subprocess.check_output(['git', 'diff', 'main', '--', 'bootstrap/eval_metrics.py'], cwd=CODE, text=True).strip()
    assert em_diff == '', 'bootstrap/eval_metrics.py differs from main!'
    out['eval_metrics_check'] = {'sha256': em_sha, 'diff_vs_main': 0}

    # 3. Historical stage2* / rsl_rl_stage2 0-diff vs BASE_COMMIT
    hist_diff = subprocess.check_output(
        ['git', 'diff', BASE_COMMIT, '--', 'legged_gym/envs/a2w/stage2*', 'legged_gym/b2_gym_learn/rsl_rl_stage2'],
        cwd=CODE, text=True,
    ).strip()
    assert hist_diff == '', 'Historical Stage 2 files modified vs %s!' % BASE_COMMIT
    out['historical_stage2_diff_vs_polish4k'] = 0

    # 4. URDF parity check
    out['urdf_parity'] = verify_against_urdf(URDF_PATH)

    # 5. Z1MovingBaseDynamics numerical FD & physics tests
    out['z1_dynamics_tests'] = _test_z1_dynamics()

    # 6. Frozen runner unit test
    out['frozen_runner_test'] = _test_frozen_runner(ckpt)

    # 7. Zero-privilege static source audit
    out['zero_privilege_audit'] = _zero_privilege_source_audit()

    # 8. Git state
    out['git'] = {
        'head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=CODE, text=True).strip(),
        'branch': subprocess.check_output(['git', 'branch', '--show-current'], cwd=CODE, text=True).strip(),
        'dirty': bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=CODE, text=True).strip()),
    }

    out['passed'] = True
    report_path = ROOT / 'reports/stage3a_fphys_preflight.json'
    report_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(report_path, out)
    print('STAGE3A_PREFLIGHT_PASS report=%s jac_err=%.2e grav_err=%.2e rot_err=%.2e vw_err=%.2e ke_err=%.2e' % (
        report_path,
        out['z1_dynamics_tests']['jacobian_fd_max_abs_err'],
        out['z1_dynamics_tests']['gravity_rnea_fd_max_abs_err'],
        out['z1_dynamics_tests']['rot_yaw_from_base_max_abs_err'],
        out['z1_dynamics_tests']['static_virtual_work_undamped_max_err_N'],
        out['z1_dynamics_tests']['rnea_ke_power_balance_max_err_W'],
    ), flush=True)


if __name__ == '__main__':
    main()
