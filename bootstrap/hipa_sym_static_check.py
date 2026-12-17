#!/usr/bin/env python3
"""Short GPU physics check before 10K training:
1. Static parked wheel micro-slip under 0.5 Nm wheel torque across (STL mesh vs primitive cylinder) x vel_iter={0, 1, 2}.
2. Live GPU PhysX verification of analytical Z1 FK (reset-frame Critic ee_rel_link0_pose) and reward/resample timing.
"""
import json
import math
import os
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))


def _run_static_case(urdf_rel: str, vel_iter: int, label: str):
    import isaacgym
    import legged_gym.envs  # noqa: F401
    from isaacgym import gymapi, gymutil
    import numpy as np
    import torch
    from legged_gym.envs.a2w.hipa_sym_config import A2WHipASymCfg
    from legged_gym.envs.a2w.hipa_sym_task import A2WHipASymTask, z1_fk_in_link0
    from legged_gym.utils import class_to_dict

    torch.set_num_threads(2)
    torch.manual_seed(1)
    np.random.seed(1)

    cfg = A2WHipASymCfg()
    cfg.env.num_envs = 8
    cfg.env.episode_length_s = 20.0
    cfg.env.teleop_mode = True
    cfg.asset.file = '{LEGGED_GYM_ROOT_DIR}/' + urdf_rel
    cfg.sim.physx.num_velocity_iterations = int(vel_iter)
    cfg.noise.add_noise = False
    cfg.domain_rand.randomize_pd_gains = False
    cfg.domain_rand.randomize_action_delay = False
    cfg.domain_rand.randomize_all_body_mass = False
    cfg.domain_rand.randomize_all_body_inertia = False
    cfg.domain_rand.randomize_base_com = False
    cfg.domain_rand.randomize_friction = False
    cfg.domain_rand.randomize_restitution = False
    cfg.init_state.origin_perturb_range = 0.0
    cfg.init_state.rand_yaw_range = 0.0

    sim = gymapi.SimParams()
    gymutil.parse_sim_config(class_to_dict(cfg.sim), sim)
    sim.use_gpu_pipeline = True
    sim.physx.use_gpu = True
    sim.physx.num_threads = 2

    env = A2WHipASymTask(cfg, sim, gymapi.SIM_PHYSX, 'cuda:0', True)
    try:
        # 1. Verify reset-frame Critic ee_rel_link0_pose matches analytical FK at t=0
        obs0 = env.reset_all_and_fill_obs()
        critic_ee0 = obs0['critic_obs'][:, -7:]
        p_fk0, q_fk0 = z1_fk_in_link0(env.dof_pos[:, env.ari])
        reset_fk_err = float((critic_ee0 - torch.cat((p_fk0, q_fk0), dim=1)).abs().max().item())

        # 2. Settle robot standing upright on all 4 wheels for 1.5s (75 control steps) with zero action
        zero_act = torch.zeros((env.num_envs, 22), device=env.device)
        for _ in range(75):
            env.step(zero_act)

        # Verify analytical FK vs live PhysX rigid_state after physics steps
        l0_pos, l0_quat = env._get_link0_pose()
        from isaacgym.torch_utils import quat_conjugate, quat_mul, quat_rotate_inverse
        ee_l0_physx = quat_rotate_inverse(l0_quat, env.ee_pos - l0_pos)
        ee_q_physx = quat_mul(quat_conjugate(l0_quat), env.ee_orn)
        ee_q_physx = ee_q_physx * torch.where(ee_q_physx[:, 3:4] < 0.0, -1.0, 1.0)
        p_fk1, q_fk1 = z1_fk_in_link0(env.dof_pos[:, env.ari])
        physx_fk_pos_err_mm = float((ee_l0_physx - p_fk1).norm(dim=-1).max().item()) * 1000.0
        q1 = ee_q_physx.double()
        q1 = q1 / q1.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        q2 = q_fk1.double()
        q2 = q2 / q2.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        # Align hemisphere for exact small-angle quaternion error without acos(1 - eps) float32 cancellation
        sign = torch.where((q1 * q2).sum(dim=-1, keepdim=True) < 0.0, -1.0, 1.0)
        q2 = q2 * sign
        physx_fk_orn_err_deg = float((2.0 * torch.atan2((q1 - q2).norm(dim=-1), (q1 + q2).norm(dim=-1))).max().item()) * (180.0 / math.pi)

        # 3. Apply constant ~0.5 Nm parked torque on wheels (Kd=0.6 -> v_target = 0.5/0.6 = 0.8333 rad/s -> action = 0.8333/5 = 0.1667)
        probe_act = torch.zeros((env.num_envs, 22), device=env.device)
        probe_act[:, 18:22] = (0.5 / 0.6) / 5.0

        dq_hist, tau_hist, fz_hist, q_hist = [], [], [], []
        root_xy0 = env.root_states[:, :2].clone()
        for step in range(150):  # 3.0 s
            env.step(probe_act)
            if step >= 50:  # score last 2.0 s steady micro-slip
                dq_hist.append(env.dof_vel[:, env.wi].cpu().numpy().copy())
                tau_hist.append(env.torques[:, env.wi].cpu().numpy().copy())
                fz_hist.append(env.contact_forces[:, env.wheel_body_fr_fl_rr_rl_indices, 2].cpu().numpy().copy())
                q_hist.append(env.dof_pos[:, env.wi].cpu().numpy().copy())

        dq_arr = np.stack(dq_hist)
        tau_arr = np.stack(tau_hist)
        fz_arr = np.stack(fz_hist)
        q_arr = np.stack(q_hist)
        net_rot_deg = float(np.degrees(np.abs(q_arr[-1] - q_arr[0]).mean()))
        xy_drift_mm = float((env.root_states[:, :2] - root_xy0).norm(dim=-1).mean().item()) * 1000.0

        return {
            'label': label,
            'urdf': urdf_rel,
            'num_velocity_iterations': int(vel_iter),
            'wheel_dq_abs_mean_rad_s': float(np.abs(dq_arr).mean()),
            'wheel_dq_rms_rad_s': float(np.sqrt(np.mean(dq_arr ** 2))),
            'wheel_net_rot_2s_deg': net_rot_deg,
            'wheel_torque_mean_Nm': float(tau_arr.mean()),
            'wheel_fz_mean_N': float(fz_arr.mean()),
            'root_xy_drift_3s_mm': xy_drift_mm,
            'reset_critic_fk_err': reset_fk_err,
            'live_physx_fk_pos_err_mm': physx_fk_pos_err_mm,
            'live_physx_fk_orn_err_deg': physx_fk_orn_err_deg,
        }
    finally:
        env.gym.destroy_sim(env.sim)


def main():
    run = Path(os.environ['UNIFP_RUN'])
    t0 = time.monotonic()
    cases = [
        ('resources/robots/a2wz1/urdf/a2wz1_hipa_source.urdf', 0, 'source_stl_vel0'),
        ('resources/robots/a2wz1/urdf/a2wz1_hipa_sym.urdf', 0, 'sym_cyl_vel0'),
        ('resources/robots/a2wz1/urdf/a2wz1_hipa_sym.urdf', 1, 'sym_cyl_vel1'),
        ('resources/robots/a2wz1/urdf/a2wz1_hipa_sym.urdf', 2, 'sym_cyl_vel2'),
    ]
    results = []
    for urdf_rel, vi, label in cases:
        res = _run_static_case(urdf_rel, vi, label)
        results.append(res)
        print(json.dumps(res), flush=True)

    # Assert analytical FK matches live PhysX to < 0.2 mm and < 0.05 deg
    sym2 = results[-1]
    assert sym2['reset_critic_fk_err'] < 1e-6, sym2['reset_critic_fk_err']
    assert sym2['live_physx_fk_pos_err_mm'] < 0.2, sym2['live_physx_fk_pos_err_mm']
    assert sym2['live_physx_fk_orn_err_deg'] < 0.05, sym2['live_physx_fk_orn_err_deg']

    payload = {
        'passed': True,
        'wall_seconds': time.monotonic() - t0,
        'selected_config': {'urdf': 'a2wz1_hipa_sym.urdf', 'num_velocity_iterations': 2},
        'cases': results,
    }
    (run / 'result.json').write_text(json.dumps(payload, indent=2) + '\n')


if __name__ == '__main__':
    main()
