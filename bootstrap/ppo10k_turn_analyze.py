#!/usr/bin/env python3
"""Pure CPU unified turn telemetry & 3-way comparison analyzer for a2wz1-ppo10k-gym-replay-diag-20261203.

Reads existing Hip-A M10000-Gym raw runs (read-only, zero re-runs), new PPO10K-Gym runs, and A2 probe results,
produces report/metrics.json, diagnostic PNGs, and lightweight delivery INDEX.json.
"""
import argparse
import glob
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from bootstrap.ppo10k_lab_adapter import (
    BASE_COMMIT,
    DELIVERY_ID,
    PLAN_ID,
    PPO10K_EXPECTED_SHA256,
    sha256_file,
)

WHEEL_RADIUS_M = 0.094861
LEGS = ('FR', 'FL', 'RR', 'RL')

# Upstream Isaac Lab reference values from a2w_wbc-reference/docs/evaluation/hip_a_20261125/abcd_10k.txt
# (PLAY-DR 7 regimes, seed 20261123, last 5s)
UPSTREAM_PPO10K_LAB_REF = {
    'source': 'inputs/hip-ee10k-20261126/a2w_wbc-reference/docs/evaluation/hip_a_20261125/abcd_10k.txt',
    'overall_7_regimes': {
        'ee_hybrid_cm': 1.545,
        'ee_orn_deg': 1.539,
        'fails': 0,
    },
    'regimes': {
        'U0_stand_0p60_0p50':        {'ee_cm': 1.576, 'orn_deg': 1.835, 'vx':  0.00000, 'wz': -0.00390, 'wheel_tgt_abs': 1.9977, 'wheel_dq_abs': 0.00044, 'rot_5s_deg': 0.1252, 'xy_5s_mm': 0.3387, 'fails': 0},
        'U1_low_ee_0p35_0p20_p60':   {'ee_cm': 1.220, 'orn_deg': 1.147, 'vx': -0.00005, 'wz': -0.00474, 'wheel_tgt_abs': 1.9540, 'wheel_dq_abs': 0.00031, 'rot_5s_deg': 0.0894, 'xy_5s_mm': 0.1201, 'fails': 0},
        'U2_pitch_ee_0p65_0p50_m45': {'ee_cm': 2.420, 'orn_deg': 1.254, 'vx':  0.00007, 'wz': -0.00227, 'wheel_tgt_abs': 2.0927, 'wheel_dq_abs': 0.00018, 'rot_5s_deg': 0.0501, 'xy_5s_mm': 0.0485, 'fails': 0},
        'U3_creep_0p05':             {'ee_cm': 1.220, 'orn_deg': 1.929, 'vx': -0.00020, 'wz': -0.00489, 'wheel_tgt_abs': 3.2318, 'wheel_dq_abs': 0.00016, 'rot_5s_deg': 0.0462, 'xy_5s_mm': 0.0757, 'fails': 0},
        'U4_forward_0p50':           {'ee_cm': 1.732, 'orn_deg': 1.500, 'vx':  0.44510, 'wz':  0.04161, 'wheel_tgt_abs': 7.4254, 'wheel_dq_abs': 10.4048, 'rot_5s_deg': 2968.83, 'xy_5s_mm': 2295.04, 'fails': 0},
        'U5_backward_m0p50':         {'ee_cm': 1.477, 'orn_deg': 1.012, 'vx': -0.49948, 'wz':  0.00747, 'wheel_tgt_abs': 8.2050, 'wheel_dq_abs': 11.6109, 'rot_5s_deg': 3312.99, 'xy_5s_mm': 2563.40, 'fails': 0},
        'U6_turn_0p50':              {'ee_cm': 1.168, 'orn_deg': 2.096, 'vx':  0.00299, 'wz':  0.48501, 'wheel_tgt_abs': 7.7207, 'wheel_dq_abs': 5.9624, 'rot_5s_deg': 1701.26, 'xy_5s_mm': 658.02, 'fails': 0},
    },
}


def quat_rot_inv_xyzw(q, v):
    x, y, z, w = q[..., 0:1], q[..., 1:2], q[..., 2:3], q[..., 3:4]
    qv = np.concatenate([x, y, z], -1)
    a = v * (2.0 * w ** 2 - 1.0)
    b = np.cross(-qv, v) * w * 2.0
    c = qv * (qv * v).sum(-1, keepdims=True) * 2.0
    return a + b + c


def fft_dom_hz(sig, dt=0.02):
    x = np.asarray(sig, dtype=np.float64)
    x = x - x.mean()
    if len(x) < 16 or float(np.std(x)) < 1e-6:
        return 0.0
    freqs = np.fft.rfftfreq(len(x), d=dt)
    mag = np.abs(np.fft.rfft(x))
    mask = freqs >= 1.0
    if not mask.any():
        return 0.0
    return float(freqs[mask][int(np.argmax(mag[mask]))])


def load_run_raw(run_dir: Path):
    init = np.load(run_dir / 'initialization.npz', allow_pickle=True)
    files = sorted(glob.glob(str(run_dir / 'raw-*.npz')))
    assert files, f'No raw-*.npz in {run_dir}'
    keys = [
        'root', 'q', 'dq', 'torques', 'wheel_position', 'wheel_contact',
        'wheel_target_rad_s', 'base_lin_vel', 'base_ang_vel', 'roll_pitch',
        'base_relative_height', 'ee', 'ee_quat', 'ee_hybrid', 'target',
        'target_hybrid', 'target_quat', 'input_command', 'non_wheel_contact_count',
        'done', 'timeout', 'base_contact', 'bad_orientation', 'step', 'time',
    ]
    D = {k: [] for k in keys}
    for f in files:
        d = np.load(f)
        for k in keys:
            D[k].append(d[k])
    D = {k: np.concatenate(v, axis=0) for k, v in D.items()}
    return init, D, files


def analyze_slice(init, D, env_indices, step_lo, step_hi, cmd_override=None):
    """Unified turning & tracking telemetry over [step_lo, step_hi) for env_indices."""
    names = [str(n) for n in init['dof_names']]
    wb = [str(n) for n in init['wheel_body_names']]
    wb_idx = [wb.index(f'{l}_wheel') for l in LEGS]  # FR, FL, RR, RL
    wi_idx = [names.index(f'{l}_wheel_joint') for l in LEGS]
    hip_idx = [names.index(f'{l}_hip_joint') for l in LEGS]
    thigh_idx = [names.index(f'{l}_thigh_joint') for l in LEGS]
    calf_idx = [names.index(f'{l}_calf_joint') for l in LEGS]
    j4_idx = names.index('joint4')
    j4_lo = float(init['hard_lower'][j4_idx])

    envs = list(env_indices)
    steps = D['step']
    win = (steps >= step_lo) & (steps < step_hi)

    # Full-episode non-timeout fails for these envs
    full_fail = D['done'][:, envs] & (~D['timeout'][:, envs])
    fails_total = int(full_fail.sum())
    fails_win = int((D['done'][win][:, envs] & (~D['timeout'][win][:, envs])).sum())

    q = D['q'][win][:, envs]
    dq = D['dq'][win][:, envs]
    tau = D['torques'][win][:, envs]
    root = D['root'][win][:, envs]
    wp = D['wheel_position'][win][:, envs][:, :, wb_idx]
    wc = D['wheel_contact'][win][:, envs][:, :, wb_idx]
    wt = D['wheel_target_rad_s'][win][:, envs]  # already FR, FL, RR, RL
    lv = D['base_lin_vel'][win][:, envs]
    av = D['base_ang_vel'][win][:, envs]
    rp = D['roll_pitch'][win][:, envs]
    h = D['base_relative_height'][win][:, envs]
    cmd = D['input_command'][win][:, envs]
    if cmd_override is not None:
        cmd_ref = np.broadcast_to(np.asarray(cmd_override, dtype=np.float64), cmd.shape)
    else:
        cmd_ref = cmd

    # EE errors
    ee_h_err_cm = np.linalg.norm(D['ee_hybrid'][win][:, envs] - D['target_hybrid'][win][:, envs], axis=-1) * 100.0
    ee_w_err_cm = np.linalg.norm(D['ee'][win][:, envs] - D['target'][win][:, envs], axis=-1) * 100.0
    dots = np.clip(np.abs((D['ee_quat'][win][:, envs] * D['target_quat'][win][:, envs]).sum(axis=-1)), 0.0, 1.0)
    ee_orn_deg = np.degrees(2.0 * np.arccos(dots))

    nw_rate = float((D['non_wheel_contact_count'][win][:, envs] > 0.5).mean())

    # Wheel positions in base frame
    rel = wp - root[:, :, None, :3]
    relb = quat_rot_inv_xyzw(np.repeat(root[:, :, None, 3:7], 4, axis=2), rel)
    wheel_pos_base = {
        LEGS[i]: [round(float(relb[..., i, c].mean()), 4) for c in range(3)]
        for i in range(4)
    }

    # Loads (Fz)
    fz = wc[..., 2]
    fz_mean = [round(float(fz[..., i].mean()), 2) for i in range(4)]
    fz_lt_1n = [round(float((fz[..., i] < 1.0).mean()), 4) for i in range(4)]
    fz_max = float(fz.max())
    front_load_n = float(fz[..., 0].mean() + fz[..., 1].mean())
    rear_load_n = float(fz[..., 2].mean() + fz[..., 3].mean())
    tot_load = front_load_n + rear_load_n + 1e-9
    fz_fft_hz = [round(float(np.mean([fft_dom_hz(fz[:, e, i]) for e in range(len(envs))])), 2) for i in range(4)]

    # Wheel velocities, targets, torques, sign flips, parked rotation & XY path
    wdq = np.stack([dq[..., i] for i in wi_idx], axis=-1)
    wq = np.stack([q[..., i] for i in wi_idx], axis=-1)
    wtau = np.stack([tau[..., i] for i in wi_idx], axis=-1)
    sign_flips = ((np.diff(np.sign(wdq), axis=0) != 0).sum(axis=0).mean(axis=0))
    # Also strict zero-crossing (dq[:-1] * dq[1:] < 0)
    zero_cross = (((wdq[:-1] * wdq[1:]) < 0.0).sum(axis=0).mean(axis=0))

    d_ang = (np.diff(wq, axis=0) + np.pi) % (2.0 * np.pi) - np.pi
    cum_wheel_rot_deg = float(np.degrees(np.abs(d_ang).sum(axis=0).mean()))
    d_xy = np.linalg.norm(np.diff(root[:, :, :2], axis=0), axis=-1)
    xy_path_mm = float(d_xy.sum(axis=0).mean() * 1000.0)

    # Kinematic no-slip wheel speeds & lateral scrub at wheel centers
    vx_w = lv[:, :, None, 0] - av[:, :, None, 2] * relb[..., 1]
    vy_w = lv[:, :, None, 1] + av[:, :, None, 2] * relb[..., 0]
    kin_dq = vx_w / WHEEL_RADIUS_M
    lat_scrub_abs = [round(float(np.abs(vy_w[..., i]).mean()), 4) for i in range(4)]
    kin_dq_mean = [round(float(kin_dq[..., i].mean()), 3) for i in range(4)]

    # ICR in base frame: x_icr = -vy / wz, y_icr = +vx / wz (defined when |wz| > 0.05)
    wz_mean = float(av[..., 2].mean())
    vx_mean = float(lv[..., 0].mean())
    vy_mean = float(lv[..., 1].mean())
    if abs(wz_mean) > 0.05:
        icr_base = [round(-vy_mean / wz_mean, 4), round(vx_mean / wz_mean, 4)]
    else:
        icr_base = None

    # Leg symmetry (hip, thigh, calf)
    q_hip = np.stack([q[..., i] for i in hip_idx], axis=-1)
    q_thigh = np.stack([q[..., i] for i in thigh_idx], axis=-1)
    q_calf = np.stack([q[..., i] for i in calf_idx], axis=-1)
    hip_mirror_front_deg = float(np.degrees(np.abs(q_hip[..., 0] + q_hip[..., 1]).mean()))
    hip_mirror_rear_deg = float(np.degrees(np.abs(q_hip[..., 2] + q_hip[..., 3]).mean()))
    thigh_fr_fl_diff = float((q_thigh[..., 0] - q_thigh[..., 1]).mean())
    thigh_rr_rl_diff = float((q_thigh[..., 2] - q_thigh[..., 3]).mean())
    calf_fr_fl_diff = float((q_calf[..., 0] - q_calf[..., 1]).mean())
    calf_rr_rl_diff = float((q_calf[..., 2] - q_calf[..., 3]).mean())
    j4_sat_rate = float((q[..., j4_idx] <= j4_lo + 0.02).mean())

    return {
        'frames': int(q.shape[0]),
        'num_envs': len(envs),
        'fails_full_ep': fails_total,
        'fails_window': fails_win,
        'ee_hybrid_cm': round(float(ee_h_err_cm.mean()), 3),
        'ee_world_cm': round(float(ee_w_err_cm.mean()), 3),
        'ee_orn_deg': round(float(ee_orn_deg.mean()), 3),
        'non_wheel_contact_rate': round(nw_rate, 5),
        'height_m': round(float(h.mean()), 4),
        'roll_deg': round(float(np.degrees(rp[..., 0].mean())), 2),
        'pitch_deg': round(float(np.degrees(rp[..., 1].mean())), 2),
        'vx_mean': round(vx_mean, 4),
        'vy_mean': round(vy_mean, 4),
        'wz_mean': round(wz_mean, 4),
        'vx_rmse': round(float(np.sqrt(np.mean((lv[..., 0] - cmd_ref[..., 0]) ** 2))), 4),
        'vy_rmse': round(float(np.sqrt(np.mean((lv[..., 1] - cmd_ref[..., 1]) ** 2))), 4),
        'wz_rmse': round(float(np.sqrt(np.mean((av[..., 2] - cmd_ref[..., 2]) ** 2))), 4),
        'front_load_N': round(front_load_n, 2),
        'rear_load_N': round(rear_load_n, 2),
        'front_load_pct': round(100.0 * front_load_n / tot_load, 2),
        'rear_load_pct': round(100.0 * rear_load_n / tot_load, 2),
        'fz_mean_FR_FL_RR_RL': fz_mean,
        'fz_lt_1N_frac_FR_FL_RR_RL': fz_lt_1n,
        'fz_max_N': round(fz_max, 2),
        'fz_fft_hz_FR_FL_RR_RL': fz_fft_hz,
        'lat_scrub_m_s_FR_FL_RR_RL': lat_scrub_abs,
        'icr_base_xy_m': icr_base,
        'wheel_pos_base_m': wheel_pos_base,
        'wheel_target_mean_FR_FL_RR_RL': [round(float(wt[..., i].mean()), 3) for i in range(4)],
        'wheel_target_abs_mean': round(float(np.abs(wt).mean()), 4),
        'wheel_dq_mean_FR_FL_RR_RL': [round(float(wdq[..., i].mean()), 3) for i in range(4)],
        'wheel_dq_std_FR_FL_RR_RL': [round(float(wdq[..., i].std()), 3) for i in range(4)],
        'wheel_dq_abs_mean': round(float(np.abs(wdq).mean()), 4),
        'wheel_kin_req_dq_FR_FL_RR_RL': kin_dq_mean,
        'wheel_sign_flips_FR_FL_RR_RL': [round(float(v), 2) for v in sign_flips],
        'wheel_zero_cross_FR_FL_RR_RL': [round(float(v), 2) for v in zero_cross],
        'wheel_tau_mean_FR_FL_RR_RL': [round(float(wtau[..., i].mean()), 3) for i in range(4)],
        'wheel_tau_abs_mean_FR_FL_RR_RL': [round(float(np.abs(wtau[..., i]).mean()), 3) for i in range(4)],
        'wheel_tau_max_FR_FL_RR_RL': [round(float(np.abs(wtau[..., i]).max()), 2) for i in range(4)],
        'cum_wheel_rot_deg': round(cum_wheel_rot_deg, 3),
        'xy_path_mm': round(xy_path_mm, 3),
        'hip_q_mean_FR_FL_RR_RL': [round(float(q_hip[..., i].mean()), 4) for i in range(4)],
        'hip_mirror_front_rear_deg': [round(hip_mirror_front_deg, 2), round(hip_mirror_rear_deg, 2)],
        'thigh_q_mean_FR_FL_RR_RL': [round(float(q_thigh[..., i].mean()), 4) for i in range(4)],
        'calf_q_mean_FR_FL_RR_RL': [round(float(q_calf[..., i].mean()), 4) for i in range(4)],
        'thigh_diff_FR_minus_FL_rad': round(thigh_fr_fl_diff, 4),
        'thigh_diff_RR_minus_RL_rad': round(thigh_rr_rl_diff, 4),
        'calf_diff_FR_minus_FL_rad': round(calf_fr_fl_diff, 4),
        'calf_diff_RR_minus_RL_rad': round(calf_rr_rl_diff, 4),
        'joint4_lower_sat_frac': round(j4_sat_rate, 4),
    }


def analyze_steady_run(run_dir: Path, regime_names):
    init, D, files = load_run_raw(run_dir)
    out = {'run_dir': str(run_dir), 'raw_npz_count': len(files), 'regimes': {}}
    for ri, rname in enumerate(regime_names):
        envs = list(range(ri * 4, (ri + 1) * 4))
        out['regimes'][rname] = analyze_slice(init, D, envs, 1250, 1500)
    # Aggregates over U0..U6 (first 7)
    u7 = [out['regimes'][r] for r in regime_names[:7]]
    out['u0_u6_summary'] = {
        'ee_hybrid_cm': round(float(np.mean([x['ee_hybrid_cm'] for x in u7])), 3),
        'ee_world_cm': round(float(np.mean([x['ee_world_cm'] for x in u7])), 3),
        'ee_orn_deg': round(float(np.mean([x['ee_orn_deg'] for x in u7])), 3),
        'pitch_deg': round(float(np.mean([x['pitch_deg'] for x in u7])), 2),
        'non_wheel_contact_rate': round(float(np.mean([x['non_wheel_contact_rate'] for x in u7])), 5),
        'total_fails': int(sum(x['fails_full_ep'] for x in u7)),
    }
    out['all_regimes_total_fails'] = int(sum(v['fails_full_ep'] for v in out['regimes'].values()))
    return out


def analyze_sequence60_run(run_dir: Path):
    init, D, files = load_run_raw(run_dir)
    # 50 Hz steps: S3a hold 32.0-37.5s = steps 1600..1875; S3b hold 39.5-45.0s = steps 1975..2250; S4 settle 50-60s = steps 2500..3000
    stages = {
        'full_60s_env0': (0, 3000, [0]),
        'full_60s_all4': (0, 3000, [0, 1, 2, 3]),
        'S3a_turn_inplace_32_37p5s_all4': (1600, 1875, [0, 1, 2, 3]),
        'S3b_arc_right_39p5_45s_all4': (1975, 2250, [0, 1, 2, 3]),
        'S4_park_50_60s_all4': (2500, 3000, [0, 1, 2, 3]),
    }
    res = {'run_dir': str(run_dir), 'raw_npz_count': len(files), 'stages': {}}
    for sname, (lo, hi, envs) in stages.items():
        res['stages'][sname] = analyze_slice(init, D, envs, lo, hi)
    return res


def analyze_hull_run(run_dir: Path):
    init, D, files = load_run_raw(run_dir)
    return {
        'run_dir': str(run_dir),
        'raw_npz_count': len(files),
        'U0_stand': analyze_slice(init, D, [0, 1, 2, 3], 1250, 1500),
        'U6_turn': analyze_slice(init, D, [4, 5, 6, 7], 1250, 1500),
        'H_S3a_turn_inplace_6_11p5s': analyze_slice(init, D, [8, 9, 10, 11], 300, 575),
        'H_S3b_arc_right_13p5_19s': analyze_slice(init, D, [8, 9, 10, 11], 675, 950),
    }


def plot_turn_comparison(metrics, out_png: Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    p_nodr = metrics['ppo10k_gym_nodr']['regimes']['U6_turn_0p50']
    p_dr = metrics['ppo10k_gym_playdr']['regimes']['U6_turn_0p50']
    h_nodr = metrics['hipa_m10000_gym_nodr']['regimes']['U6_turn_0p50']
    h_dr = metrics['hipa_m10000_gym_playdr']['regimes']['U6_turn_0p50']
    has_hull = metrics.get('ppo10k_gym_hull') is not None
    p_hull = metrics['ppo10k_gym_hull']['U6_turn'] if has_hull else None

    labels = ['PPO10K\nNo-DR', 'PPO10K\nPLAY-DR', 'Hip-A M10K\nNo-DR', 'Hip-A M10K\nPLAY-DR']
    rows = [p_nodr, p_dr, h_nodr, h_dr]
    if has_hull:
        labels.insert(2, 'PPO10K\nLink4 Hull')
        rows.insert(2, p_hull)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=140)
    x = np.arange(len(labels))
    w = 0.19

    # Panel 1: U6 wz tracking (with Lab PPO10K ref line = 0.485, target = 0.50)
    ax = axes[0, 0]
    wzs = [r['wz_mean'] for r in rows]
    colors = ['#2a9d8f', '#21867a', '#457b9d', '#e76f51', '#d64933'][:len(rows)]
    bars = ax.bar(x, wzs, color=colors, width=0.55)
    ax.axhline(0.50, color='#222', ls='--', lw=1.2, label='Target wz=0.50')
    ax.axhline(0.485, color='#1d3557', ls=':', lw=1.5, label='PPO10K-Lab ref=0.485')
    for b, v in zip(bars, wzs):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f'{v:.3f}', ha='center', va='bottom', fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('Mean wz (rad/s)')
    ax.set_title('U6_turn Yaw Rate Tracking (last 5s)')
    ax.set_ylim(0, 0.62)
    ax.legend(fontsize=8, loc='lower right')
    ax.grid(axis='y', alpha=0.3)

    # Panel 2: 4-wheel Fz < 1N fraction
    ax = axes[0, 1]
    leg_colors = ['#264653', '#2a9d8f', '#e9c46a', '#e76f51']
    for i, leg in enumerate(LEGS):
        vals = [100.0 * r['fz_lt_1N_frac_FR_FL_RR_RL'][i] for r in rows]
        ax.bar(x + (i - 1.5) * w, vals, width=w, label=leg, color=leg_colors[i])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('Fz < 1N Rate (%)')
    ax.set_title('U6_turn Wheel Unloading / Hopping Rate (FR/FL/RR/RL)')
    ax.legend(fontsize=8, ncol=4)
    ax.grid(axis='y', alpha=0.3)

    # Panel 3: 4-wheel sign flips / 5s
    ax = axes[1, 0]
    for i, leg in enumerate(LEGS):
        vals = [r['wheel_sign_flips_FR_FL_RR_RL'][i] for r in rows]
        ax.bar(x + (i - 1.5) * w, vals, width=w, label=leg, color=leg_colors[i])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('Sign Flips / 5s')
    ax.set_title('U6_turn Wheel Velocity Sign Reversals (FR/FL/RR/RL)')
    ax.legend(fontsize=8, ncol=4)
    ax.grid(axis='y', alpha=0.3)

    # Panel 4: U0 Standing Left/Right Thigh Asymmetry & U6 Front/Rear Load Split
    ax = axes[1, 1]
    u0_rows = [
        metrics['ppo10k_gym_nodr']['regimes']['U0_stand_0p60_0p50'],
        metrics['ppo10k_gym_playdr']['regimes']['U0_stand_0p60_0p50'],
        metrics['hipa_m10000_gym_nodr']['regimes']['U0_stand_0p60_0p50'],
        metrics['hipa_m10000_gym_playdr']['regimes']['U0_stand_0p60_0p50'],
    ]
    if has_hull:
        u0_rows.insert(2, metrics['ppo10k_gym_hull']['U0_stand'])
    t_front = [abs(r['thigh_diff_FR_minus_FL_rad']) for r in u0_rows]
    t_rear = [abs(r['thigh_diff_RR_minus_RL_rad']) for r in u0_rows]
    ax.bar(x - 0.18, t_front, width=0.34, label='U0 |FR - FL| thigh (rad)', color='#457b9d')
    ax.bar(x + 0.18, t_rear, width=0.34, label='U0 |RR - RL| thigh (rad)', color='#f4a261')
    for xi, (vf, vr) in enumerate(zip(t_front, t_rear)):
        ax.text(xi - 0.18, vf + 0.008, f'{vf:.2f}', ha='center', va='bottom', fontsize=8)
        ax.text(xi + 0.18, vr + 0.008, f'{vr:.2f}', ha='center', va='bottom', fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('Thigh Angle Diff (rad)')
    ax.set_title('U0 Standing Left-Right Thigh Asymmetry')
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=0.3)

    fig.suptitle('A1 Cross-Simulator Diagnostic: PPO10K-Gym vs Hip-A M10000-Gym', fontsize=13, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def plot_probe_summary(probe_res, out_png: Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fc = probe_res['friction_combine_probe']
    pairs = fc['pairs']
    wg = probe_res['wheel_geometry_probe']['geometries']

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=140)

    # Panel 1: Friction combine rule empirical vs predictions
    ax = axes[0]
    p_labels = [f'({r["mu_ground"]:.1f},{r["mu_shape"]:.1f})' for r in pairs]
    x = np.arange(len(pairs))
    ax.plot(x, [r['predictions']['average'] for r in pairs], 'o--', label='AVERAGE (g+s)/2', color='#2a9d8f', lw=1.8)
    ax.plot(x, [r['predictions']['multiply'] for r in pairs], 's--', label='MULTIPLY g*s', color='#e76f51', lw=1.5)
    ax.plot(x, [r['predictions']['min'] for r in pairs], '^:', label='MIN', color='#999', lw=1.2)
    ax.plot(x, [r['predictions']['max'] for r in pairs], 'v:', label='MAX', color='#bbb', lw=1.2)
    ax.scatter(x, [r['mu_kinetic_measured'] for r in pairs], s=85, marker='D', color='#1d3557', zorder=5, label='Measured Kinetic')
    ax.scatter(x, [r['mu_static_measured'] for r in pairs], s=85, marker='x', color='#d62828', zorder=6, lw=2.2, label='Measured Static')
    ax.set_xticks(x)
    ax.set_xticklabels(p_labels, fontsize=9)
    ax.set_xlabel('(mu_ground, mu_shape)')
    ax.set_ylabel('Effective Friction Coefficient')
    ax.set_title(f'A2.1 Friction Combine Rule -> {fc["consistent_rule"].upper()}')
    ax.legend(fontsize=7.5, loc='upper left')
    ax.grid(alpha=0.3)

    # Panel 2: Wheel geometry diff_v6 & diff_v15 wz_mean
    ax = axes[1]
    g_names = [k for k in ('cyl50', 'cyl20', 'mesh_link4') if k in wg and 'differential_turn' in wg[k]]
    xg = np.arange(len(g_names))
    v6 = [wg[k]['differential_turn']['diff_v6_tau3p6']['wz_mean_rad_s'] for k in g_names]
    v15 = [wg[k]['differential_turn']['diff_v15_tau9p0']['wz_mean_rad_s'] for k in g_names]
    ax.bar(xg - 0.18, v6, width=0.34, label='diff_v6 (~3.6 Nm)', color='#457b9d')
    ax.bar(xg + 0.18, v15, width=0.34, label='diff_v15 (~9.0 Nm)', color='#e76f51')
    for xi, (a, b) in enumerate(zip(v6, v15)):
        ax.text(xi - 0.18, a + 0.015, f'{a:.3f}', ha='center', va='bottom', fontsize=8.5)
        ax.text(xi + 0.18, b + 0.015, f'{b:.3f}', ha='center', va='bottom', fontsize=8.5)
    ax.set_xticks(xg)
    ax.set_xticklabels(g_names, fontsize=9.5)
    ax.set_ylabel('Open-Loop Diff Turn Mean wz (rad/s)')
    ax.set_title('A2.3 Wheel Collision Geometry Probe (f_eff=0.85, t=0)')
    ax.legend(fontsize=8.5)
    ax.grid(axis='y', alpha=0.3)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def eval_entry(run_dir: Path):
    files = sorted(glob.glob(str(run_dir / 'raw-*.npz')))
    entry = {
        'run_dir': str(run_dir),
        'launch_json_sha256': sha256_file(run_dir / 'launch.json') if (run_dir / 'launch.json').is_file() else None,
        'effective_config_sha256': sha256_file(run_dir / 'effective-config.json') if (run_dir / 'effective-config.json').is_file() else None,
        'summary_json_sha256': sha256_file(run_dir / 'summary.json') if (run_dir / 'summary.json').is_file() else None,
        'result_json_sha256': sha256_file(run_dir / 'result.json') if (run_dir / 'result.json').is_file() else None,
        'raw_npz_count': len(files),
        'raw_npz_first_sha256': sha256_file(Path(files[0])) if files else None,
        'raw_npz_last_sha256': sha256_file(Path(files[-1])) if files else None,
    }
    return entry


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--preflight-json', required=True)
    p.add_argument('--probe-run', required=True)
    p.add_argument('--ppo10k-nodr-run', required=True)
    p.add_argument('--ppo10k-playdr-run', required=True)
    p.add_argument('--ppo10k-seq-run', required=True)
    p.add_argument('--ppo10k-hull-run', default='')
    p.add_argument('--hipa-nodr-run', default='/data/zyf/unifp/runs/a2wz1-hipa-turn-steady-m10000-s1-a01')
    p.add_argument('--hipa-playdr-run', default='/data/zyf/unifp/runs/a2wz1-hipa-turn-steady-playdr-m10000-s20261123-a01')
    p.add_argument('--hipa-seq-run', default='/data/zyf/unifp/runs/a2wz1-hipa-turn-sequence60-m10000-s1-a01')
    p.add_argument('--exec-tag', required=True)
    p.add_argument('--failed-runs', nargs='*', default=[])
    args = p.parse_args()

    from bootstrap.hipa_turn_contract import STEADY_REGIMES_9, UPSTREAM_7_REGIMES
    names_9 = [r['name'] for r in STEADY_REGIMES_9]
    names_7 = [r['name'] for r in UPSTREAM_7_REGIMES]

    preflight = json.loads(Path(args.preflight_json).read_text(encoding='utf-8'))
    probe_run = Path(args.probe_run)
    probe_res = json.loads((probe_run / 'result.json').read_text(encoding='utf-8'))

    ppo_nodr_run = Path(args.ppo10k_nodr_run)
    ppo_dr_run = Path(args.ppo10k_playdr_run)
    ppo_seq_run = Path(args.ppo10k_seq_run)
    ppo_hull_run = Path(args.ppo10k_hull_run) if args.ppo10k_hull_run else None

    metrics = {
        'plan_id': PLAN_ID,
        'upstream_ppo10k_lab_ref': UPSTREAM_PPO10K_LAB_REF,
        'preflight_summary': preflight,
        'probe_summary': probe_res,
        'ppo10k_gym_nodr': analyze_steady_run(ppo_nodr_run, names_9),
        'ppo10k_gym_playdr': analyze_steady_run(ppo_dr_run, names_7),
        'ppo10k_gym_sequence60': analyze_sequence60_run(ppo_seq_run),
        'ppo10k_gym_hull': analyze_hull_run(ppo_hull_run) if (ppo_hull_run and ppo_hull_run.is_dir()) else None,
        'hipa_m10000_gym_nodr': analyze_steady_run(Path(args.hipa_nodr_run), names_9),
        'hipa_m10000_gym_playdr': analyze_steady_run(Path(args.hipa_playdr_run), names_7),
        'hipa_m10000_gym_sequence60': analyze_sequence60_run(Path(args.hipa_seq_run)),
    }

    deliv = ROOT / 'deliveries' / DELIVERY_ID
    (deliv / 'report').mkdir(parents=True, exist_ok=True)
    (deliv / 'video').mkdir(parents=True, exist_ok=True)

    metrics_path = deliv / 'report/metrics.json'
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    turn_png = deliv / 'report/turn_telemetry_comparison.png'
    probe_png = deliv / 'report/friction_probe_summary.png'
    plot_turn_comparison(metrics, turn_png)
    plot_probe_summary(probe_res, probe_png)

    # Copy fixed wrist closeup & 60s video to lightweight delivery
    closeup_src = probe_run / 'arm_wrist_mount_closeup_fixed.png'
    closeup_dst = deliv / 'report/arm_wrist_mount_closeup_fixed.png'
    shutil.copy2(closeup_src, closeup_dst)

    video_src = ppo_seq_run / 'sequence60s.mp4'
    video_dst = deliv / 'video/sequence60s.mp4'
    shutil.copy2(video_src, video_dst)

    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=CODE, text=True).strip()
    branch = subprocess.check_output(['git', 'branch', '--show-current'], cwd=CODE, text=True).strip()

    failed_records = []
    for fr in args.failed_runs:
        fp = Path(fr)
        st = json.loads((fp / 'status.json').read_text()) if (fp / 'status.json').is_file() else None
        failed_records.append({'run_dir': str(fp), 'status': st})

    evals = {
        'ppo10k-steady-nodr-s1': eval_entry(ppo_nodr_run),
        'ppo10k-steady-playdr-s20261123': eval_entry(ppo_dr_run),
        'ppo10k-sequence60-s1': eval_entry(ppo_seq_run),
    }
    if ppo_hull_run and ppo_hull_run.is_dir():
        evals['ppo10k-hull-u6-s3-s1'] = eval_entry(ppo_hull_run)

    index = {
        'delivery_id': DELIVERY_ID,
        'plan_id': PLAN_ID,
        'stage': 'Zero-training cross-simulator PPO10K Lab->Gym replay + fixed contact/material probes + unified turn telemetry',
        'workflow_mode': 'single_main_repo_git_branch_tag_and_lightweight_delivery',
        'server_delivery_path': str(deliv),
        'local_delivery_path': f'/Users/yu/Data/unifp/deliveries/{DELIVERY_ID}',
        'git': {
            'base_repo_anchor': BASE_COMMIT,
            'branch': branch,
            'execution_commit': head,
            'execution_tag': args.exec_tag,
            'delivery_head': head,
            'delivery_tag': f'delivery/{DELIVERY_ID}',
        },
        'reference_policy': {
            'server_path': '/data/zyf/unifp/inputs/ppo10k/model_10000.pt',
            'sha256': PPO10K_EXPECTED_SHA256,
            'actor_parity_npz_server_path': '/data/zyf/unifp/inputs/ppo10k/actor_parity.npz',
            'actor_parity_npz_sha256': preflight['actor_parity_npz_sha256'],
        },
        'preflight': {
            'server_path': str(Path(args.preflight_json)),
            'sha256': sha256_file(Path(args.preflight_json)),
            'passed': bool(preflight['passed']),
        },
        'diag_probe_in_place': {
            'run_dir': str(probe_run),
            'launch_json_sha256': sha256_file(probe_run / 'launch.json'),
            'result_json_sha256': sha256_file(probe_run / 'result.json'),
            'status_json_sha256': sha256_file(probe_run / 'status.json'),
        },
        'evaluations_in_place': evals,
        'reanalyzed_existing_hipa_runs_readonly': {
            'hipa_nodr': args.hipa_nodr_run,
            'hipa_playdr': args.hipa_playdr_run,
            'hipa_seq60': args.hipa_seq_run,
        },
        'failed_attempts': failed_records,
        'charts': {
            'turn_telemetry_comparison': {
                'file': 'report/turn_telemetry_comparison.png',
                'bytes': turn_png.stat().st_size,
                'sha256': sha256_file(turn_png),
            },
            'friction_probe_summary': {
                'file': 'report/friction_probe_summary.png',
                'bytes': probe_png.stat().st_size,
                'sha256': sha256_file(probe_png),
            },
            'arm_wrist_mount_closeup_fixed': {
                'file': 'report/arm_wrist_mount_closeup_fixed.png',
                'server_source_path': str(closeup_src),
                'bytes': closeup_dst.stat().st_size,
                'sha256': sha256_file(closeup_dst),
            },
        },
        'video': {
            'file': 'video/sequence60s.mp4',
            'server_source_path': str(video_src),
            'bytes': video_dst.stat().st_size,
            'sha256': sha256_file(video_dst),
            'frames': 1500,
            'duration_seconds': 60.0,
        },
        'scope_complete': True,
        'independent_review': 'awaiting user transfer',
    }
    (deliv / 'INDEX.json').write_text(json.dumps(index, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({
        'delivery_dir': str(deliv),
        'ppo10k_u6_nodr': metrics['ppo10k_gym_nodr']['regimes']['U6_turn_0p50'],
        'ppo10k_u6_playdr': metrics['ppo10k_gym_playdr']['regimes']['U6_turn_0p50'],
        'hipa_u6_nodr': metrics['hipa_m10000_gym_nodr']['regimes']['U6_turn_0p50'],
        'hipa_u6_playdr': metrics['hipa_m10000_gym_playdr']['regimes']['U6_turn_0p50'],
        'ppo10k_u0_nodr': metrics['ppo10k_gym_nodr']['regimes']['U0_stand_0p60_0p50'],
        'ppo10k_u0_playdr': metrics['ppo10k_gym_playdr']['regimes']['U0_stand_0p60_0p50'],
        'ppo10k_hull_u6': metrics['ppo10k_gym_hull']['U6_turn'] if metrics['ppo10k_gym_hull'] else None,
        'friction_rule': probe_res['friction_combine_probe']['consistent_rule'],
        'per_shape_verified': probe_res['per_shape_friction_probe']['physics_yaw_asymmetry_verified'],
    }, indent=2))


if __name__ == '__main__':
    main()
