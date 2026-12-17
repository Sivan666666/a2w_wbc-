#!/usr/bin/env python3
"""Full diagnostics (U0..U6 upstream mean, L0/L2 traceability, PLAY DR, per-wheel Fz balance, 5s wheel rotation deg) & lightweight delivery."""
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
ROOT = CODE.parent
RUNS = ROOT / 'runs'

from bootstrap.full_task_analysis import matrix as quat_to_mat
from bootstrap.hipa_sym_contract import (
    BASE_REPO_ANCHOR,
    DELIVERY_ID,
    KEY_CHECKPOINTS,
    LEGACY_2_REGIMES,
    PLAN_ID,
    REFERENCE_COMMIT,
    REFERENCE_REPO,
    RUN_PREFIX,
    STEADY_REGIMES_9,
    UPSTREAM_7_REGIMES,
)
from bootstrap.wheel_pose_metrics import WHEEL_NAMES
from bootstrap.wheel_pose_metrics import geometry as wheel_geometry
from bootstrap.wheel_pose_metrics import summarize as wheel_summarize


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8388608), b''):
            h.update(chunk)
    return h.hexdigest()


def load_raw_chunks(run_dir: Path):
    chunks = sorted(run_dir.glob('raw-*.npz'))
    assert chunks, f'No raw-*.npz in {run_dir}'
    keys = list(np.load(chunks[0]).files)
    data = {k: [] for k in keys}
    for p in chunks:
        with np.load(p) as z:
            for k in keys:
                data[k].append(z[k])
    return {k: np.concatenate(v, axis=0) for k, v in data.items()}


def vec_stats(err: np.ndarray, scale: float = 1.0):
    mag = np.linalg.norm(err, axis=-1) * scale
    return {
        'mean': float(mag.mean()),
        'rmse': float(np.sqrt(np.mean(mag ** 2))),
        'p95': float(np.quantile(mag, 0.95)),
    }


def compute_slice_metrics(raw: dict, init: dict, t_start: int, t_end: int, env_indices=None, full_window_resets=True):
    if env_indices is None:
        env_indices = np.arange(raw['root'].shape[1])
    else:
        env_indices = np.asarray(env_indices, dtype=int)

    def sl(k):
        return raw[k][t_start:t_end, env_indices]

    wheel_names = [str(x) for x in init['wheel_body_names'].tolist()]
    dof_names = [str(x) for x in init['dof_names'].tolist()]
    wheel_target_order = [str(x) for x in init['wheel_target_order'].tolist()]
    hard_lower = init['hard_lower']
    hard_upper = init['hard_upper']

    wb_order = [wheel_names.index(n) for n in WHEEL_NAMES]
    wdof_order = [dof_names.index(n + '_joint') for n in WHEEL_NAMES]
    wtgt_order = [wheel_target_order.index(n) for n in WHEEL_NAMES]

    root = sl('root')
    wstate = sl('wheel_state')[..., wb_order, :]
    wfz = sl('wheel_contact')[..., wb_order, 2]
    wgap = sl('wheel_gap_lower')[..., wb_order]
    q = sl('q')
    dq = sl('dq')
    q_w = q[..., wdof_order]
    dq_w = dq[..., wdof_order]
    wtgt = sl('wheel_target_rad_s')[..., wtgt_order]
    base_h = sl('base_relative_height')
    rp = sl('roll_pitch')
    done = sl('done').astype(bool)
    timeout = sl('timeout').astype(bool)
    nw_any = sl('non_wheel_contact_any').astype(bool)
    nw_cnt = sl('non_wheel_contact_count')
    lin_vel = sl('base_lin_vel')
    ang_vel = sl('base_ang_vel')
    cmd = sl('input_command')
    ee_w = sl('ee')
    tgt_w = sl('target')
    ee_h = sl('ee_hybrid')
    tgt_h = sl('target_hybrid')
    ee_q = sl('ee_quat')
    tgt_q = sl('target_quat')

    if full_window_resets:
        f_done = raw['done'][:, env_indices].astype(bool)
        f_to = raw['timeout'][:, env_indices].astype(bool)
        f_bc = raw['base_contact'][:, env_indices].astype(bool)
        f_bo = raw['bad_orientation'][:, env_indices].astype(bool)
        f_nw = raw['non_wheel_contact_any'][:, env_indices].astype(bool)
    else:
        f_done, f_to = done, timeout
        f_bc = sl('base_contact').astype(bool)
        f_bo = sl('bad_orientation').astype(bool)
        f_nw = nw_any
    non_to_fails = int((f_done & (~f_to)).sum())

    # 1. Per-wheel diagnostics in canonical FL, FR, RL, RR order (including Fz mean, Fz balance, and no-reset 5s cumulative rotation deg)
    dt = 0.02
    valid_step = (~done[:-1]) if done.shape[0] > 1 else np.zeros((0, done.shape[1]), dtype=bool)
    per_wheel = {}
    fz_means = []
    for wi, wname in enumerate(WHEEL_NAMES):
        w_dq = dq_w[..., wi]
        w_tg = wtgt[..., wi]
        w_fz = wfz[..., wi]
        fz_m = float(w_fz.mean())
        fz_means.append(fz_m)
        cum_angle_dq_deg = float(np.degrees(np.sum(np.abs(w_dq), axis=0) * dt).mean())
        if q_w.shape[0] > 1:
            dq_diff = np.abs(np.diff(q_w[..., wi], axis=0)) * valid_step
            cum_angle_qdiff_deg = float(np.degrees(dq_diff.sum(axis=0)).mean())
            diff_rate_rad_s = float(dq_diff.sum() / max(int(valid_step.sum()), 1) / dt)
        else:
            cum_angle_qdiff_deg = 0.0
            diff_rate_rad_s = 0.0
        per_wheel[wname] = {
            'mean_speed_rad_s': float(w_dq.mean()),
            'rms_speed_rad_s': float(np.sqrt(np.mean(w_dq ** 2))),
            'diff_abs_rate_rad_s': diff_rate_rad_s,
            'abs_dq_p95_rad_s': float(np.quantile(np.abs(w_dq), 0.95)),
            'target_rms_rad_s': float(np.sqrt(np.mean(w_tg ** 2))),
            'cum_abs_angle_dq_deg': cum_angle_dq_deg,
            'cum_abs_angle_qdiff_deg': cum_angle_qdiff_deg,
            'fz_mean_N': fz_m,
            'fz_gt_5N_rate': float((w_fz > 5.0).mean()),
            'gap_median_m': float(np.median(wgap[..., wi])),
        }
    fz_balance_min_over_max = float(min(fz_means) / max(max(fz_means), 1e-6))
    four_wheel_fz5 = float((wfz > 5.0).all(axis=-1).mean())
    four_wheel_low_gap = float((wgap <= 0.025).all(axis=-1).mean())
    xy_drift_m = float(np.mean(np.linalg.norm(root[-1, :, :2] - root[0, :, :2], axis=-1)))

    # 2. Geometry, 4-corner joint means, symmetry, and J4 saturation
    R_base = quat_to_mat(root[..., 3:7])
    local_wheels = np.einsum('...ji,...kj->...ki', R_base, wstate[..., :3] - root[..., None, :3])
    dx_left = local_wheels[..., 0, 0] - local_wheels[..., 2, 0]
    dx_right = local_wheels[..., 1, 0] - local_wheels[..., 3, 0]
    order_normal_35cm = (dx_left > 0.35) & (dx_right > 0.35)
    order_normal_gt0 = (dx_left > 0.0) & (dx_right > 0.0)
    wgeom = wheel_geometry(sl('wheel_state'), root, wheel_names)
    wpose = wheel_summarize(wgeom, np.ones(root.shape[:2], dtype=bool))

    roll_deg = np.degrees(rp[..., 0])
    pitch_deg = np.degrees(rp[..., 1])

    def j_idx(n):
        return dof_names.index(n)

    hip_idx = [j_idx(n) for n in ('FR_hip_joint', 'FL_hip_joint', 'RR_hip_joint', 'RL_hip_joint')]
    q_hip = q[..., hip_idx]
    hip_abs_mean = float(np.abs(q_hip).mean())
    hip_gt_025 = float((np.abs(q_hip) > 0.25).mean())

    hip_front_sum = q[..., j_idx('FR_hip_joint')] + q[..., j_idx('FL_hip_joint')]
    hip_rear_sum = q[..., j_idx('RR_hip_joint')] + q[..., j_idx('RL_hip_joint')]
    hip_sym_diff = np.stack((hip_front_sum, hip_rear_sum), axis=-1)
    thigh_sym_diff = np.stack((q[..., j_idx('FL_thigh_joint')] - q[..., j_idx('FR_thigh_joint')],
                               q[..., j_idx('RL_thigh_joint')] - q[..., j_idx('RR_thigh_joint')]), axis=-1)
    calf_sym_diff = np.stack((q[..., j_idx('FL_calf_joint')] - q[..., j_idx('FR_calf_joint')],
                              q[..., j_idx('RL_calf_joint')] - q[..., j_idx('RR_calf_joint')]), axis=-1)

    four_corner_means = {
        part: {leg: float(q[..., j_idx(f'{leg}_{part}_joint')].mean()) for leg in ('FR', 'FL', 'RR', 'RL')}
        for part in ('hip', 'thigh', 'calf')
    }
    arm_means = {f'joint{k}': float(q[..., j_idx(f'joint{k}')].mean()) for k in range(1, 7)}

    j4_i = j_idx('joint4')
    q_j4 = q[..., j4_i]
    j4_lo = float(hard_lower[j4_i])
    j4_hi = float(hard_upper[j4_i])
    j4_lower_sat = float((q_j4 <= j4_lo + 0.01).mean())
    j4_upper_sat = float((q_j4 >= j4_hi - 0.01).mean())
    j4_any_sat = float(((q_j4 <= j4_lo + 0.01) | (q_j4 >= j4_hi - 0.01)).mean())

    # 3. Task tracking
    ee_h_stats_cm = vec_stats(ee_h - tgt_h, scale=100.0)
    ee_w_stats_cm = vec_stats(ee_w - tgt_w, scale=100.0)
    orn_deg = np.degrees(2.0 * np.arccos(np.clip(np.abs(np.sum(ee_q * tgt_q, axis=-1)), 0.0, 1.0)))
    orn_stats_deg = {
        'mean': float(orn_deg.mean()),
        'rmse': float(np.sqrt(np.mean(orn_deg ** 2))),
        'p95': float(np.quantile(orn_deg, 0.95)),
    }
    vel_err_x = lin_vel[..., 0] - cmd[..., 0]
    vel_err_y = lin_vel[..., 1] - cmd[..., 1]
    vel_err_yaw = ang_vel[..., 2] - cmd[..., 2]

    return {
        'scored_rows': int(root.shape[0] * root.shape[1]),
        'resets_full_window': int(f_done.sum()),
        'non_timeout_failures_full_window': non_to_fails,
        'base_contact_failures': int((f_done & f_bc).sum()),
        'bad_orientation_failures': int((f_done & f_bo).sum()),
        'base_height_m': {
            'mean': float(base_h.mean()),
            'p05': float(np.quantile(base_h, 0.05)),
            'p50': float(np.quantile(base_h, 0.50)),
            'p95': float(np.quantile(base_h, 0.95)),
        },
        'base_height_mean_m': float(base_h.mean()),
        'non_wheel_contact_rate_scored': float(nw_any.mean()),
        'non_wheel_contact_rate_full_window': float(f_nw.mean()),
        'non_wheel_contact_count_mean': float(nw_cnt.mean()),
        'wheel_order': list(WHEEL_NAMES),
        'per_wheel': per_wheel,
        'wheel_fz_balance_min_over_max': fz_balance_min_over_max,
        'wheel_actual_rms_rad_s': float(np.sqrt(np.mean(dq_w ** 2))),
        'wheel_diff_abs_rate_mean_rad_s': float(np.mean([per_wheel[w]['diff_abs_rate_rad_s'] for w in WHEEL_NAMES])),
        'wheel_cum_abs_angle_qdiff_mean_deg': float(np.mean([per_wheel[w]['cum_abs_angle_qdiff_deg'] for w in WHEEL_NAMES])),
        'wheel_target_rms_rad_s': float(np.sqrt(np.mean(wtgt ** 2))),
        'four_wheel_fz5_rate': four_wheel_fz5,
        'four_wheel_low_gap_25mm_rate': four_wheel_low_gap,
        'window_xy_drift_mean_m': xy_drift_m,
        'roll_mean_deg': float(roll_deg.mean()),
        'roll_rms_deg': float(np.sqrt(np.mean(roll_deg ** 2))),
        'pitch_mean_deg': float(pitch_deg.mean()),
        'pitch_rms_deg': float(np.sqrt(np.mean(pitch_deg ** 2))),
        'hip_abs_mean_rad': hip_abs_mean,
        'hip_gt_0p25_frac': hip_gt_025,
        'front_rear_hip_mirror_mean_deg': [float(np.degrees(hip_front_sum.mean())), float(np.degrees(hip_rear_sum.mean()))],
        'leg_symmetry_rms_rad': {
            'hip': float(np.sqrt(np.mean(hip_sym_diff ** 2))),
            'thigh': float(np.sqrt(np.mean(thigh_sym_diff ** 2))),
            'calf': float(np.sqrt(np.mean(calf_sym_diff ** 2))),
        },
        'four_corner_joint_means_rad': four_corner_means,
        'arm_joint_means_rad': arm_means,
        'joint4_stats': {
            'mean_rad': float(q_j4.mean()),
            'p05_rad': float(np.quantile(q_j4, 0.05)),
            'p95_rad': float(np.quantile(q_j4, 0.95)),
            'lower_sat_rate': j4_lower_sat,
            'upper_sat_rate': j4_upper_sat,
            'any_sat_rate': j4_any_sat,
        },
        'front_rear_wheel_order_gt0p35_rate': float(order_normal_35cm.mean()),
        'front_rear_wheel_order_gt0_rate': float(order_normal_gt0.mean()),
        'front_rear_wheel_dx_mean_m': float(0.5 * (dx_left.mean() + dx_right.mean())),
        'width_band_joint_frac': wpose['width_band_joint_fraction'],
        'mirror_xy_rms_m': wpose['mirror_xy_error_RMS_m'],
        'ee_hybrid_pos_cm': ee_h_stats_cm,
        'ee_world_pos_cm': ee_w_stats_cm,
        'ee_orn_deg': orn_stats_deg,
        'base_vel_bias': {
            'vx_m_s': float(vel_err_x.mean()),
            'vy_m_s': float(vel_err_y.mean()),
            'yaw_rad_s': float(vel_err_yaw.mean()),
        },
        'base_vel_rmse': {
            'xy_vec_m_s': float(np.sqrt(np.mean(vel_err_x ** 2 + vel_err_y ** 2))),
            'vx_m_s': float(np.sqrt(np.mean(vel_err_x ** 2))),
            'vy_m_s': float(np.sqrt(np.mean(vel_err_y ** 2))),
            'yaw_rad_s': float(np.sqrt(np.mean(vel_err_yaw ** 2))),
        },
    }


def aggregate_regimes(per_reg: dict, regime_names):
    ms = [per_reg[n] for n in regime_names]
    return {
        'regimes': list(regime_names),
        'ee_hybrid_pos_mean_cm': float(np.mean([m['ee_hybrid_pos_cm']['mean'] for m in ms])),
        'ee_hybrid_pos_p95_cm': float(np.mean([m['ee_hybrid_pos_cm']['p95'] for m in ms])),
        'ee_world_pos_mean_cm': float(np.mean([m['ee_world_pos_cm']['mean'] for m in ms])),
        'ee_orn_mean_deg': float(np.mean([m['ee_orn_deg']['mean'] for m in ms])),
        'ee_orn_p95_deg': float(np.mean([m['ee_orn_deg']['p95'] for m in ms])),
        'base_height_mean_m': float(np.mean([m['base_height_mean_m'] for m in ms])),
        'pitch_mean_deg': float(np.mean([m['pitch_mean_deg'] for m in ms])),
        'roll_mean_deg': float(np.mean([m['roll_mean_deg'] for m in ms])),
        'non_wheel_contact_rate_scored': float(np.mean([m['non_wheel_contact_rate_scored'] for m in ms])),
        'four_wheel_fz5_rate': float(np.mean([m['four_wheel_fz5_rate'] for m in ms])),
        'wheel_fz_balance_min_over_max': float(np.mean([m['wheel_fz_balance_min_over_max'] for m in ms])),
        'joint4_lower_sat_rate': float(np.mean([m['joint4_stats']['lower_sat_rate'] for m in ms])),
        'leg_symmetry_rms_rad': {
            p: float(np.mean([m['leg_symmetry_rms_rad'][p] for m in ms]))
            for p in ('hip', 'thigh', 'calf')
        },
        'non_timeout_failures_sum': int(sum(m['non_timeout_failures_full_window'] for m in ms)),
    }


def analyze_training(train_segments, plot_out: Path):
    by_update = {}
    total_wall = 0.0
    for seg in train_segments:
        seg = Path(seg)
        jl = seg / 'training.jsonl'
        if jl.is_file():
            for line in jl.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    by_update[int(r['update'])] = r
        rj = seg / 'result.json'
        if rj.is_file():
            res = json.loads(rj.read_text())
            if res.get('wall_seconds') and (seg / 'training.jsonl').is_file():
                total_wall += float(res['wall_seconds'])
    rows = [by_update[u] for u in sorted(by_update)]
    us = np.array([r['update'] for r in rows])
    rews = np.array([r['mean_reward'] for r in rows])
    hs = np.array([r['mean_height_m'] for r in rows])
    pitches = np.array([r['pitch_mean_deg'] for r in rows])
    rolls = np.array([r['roll_mean_deg'] for r in rows])
    nws = np.array([r['non_wheel_contact_rate'] for r in rows])
    tsyms = np.array([r['thigh_sym_rms_rad'] for r in rows])
    csyms = np.array([r['calf_sym_rms_rad'] for r in rows])
    lrs = np.array([r['learning_rate'] for r in rows])
    kls = np.array([r['mean_kl'] for r in rows])
    std_l = np.array([r['std_leg_mean'] for r in rows])
    std_a = np.array([r['std_arm_mean'] for r in rows])
    std_w = np.array([r['std_wheel_mean'] for r in rows])

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.5), dpi=130)
    axes[0, 0].plot(us, rews, lw=1.0, color='#1f77b4')
    axes[0, 0].set_title('Mean Step Reward (30 Terms: 28 Hip-A + Sym + Coll)')
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(us, hs, lw=1.0, color='#2ca02c', label='height (m)')
    axes[0, 1].axhline(0.48, color='k', ls='--', lw=0.8, label='target 0.48m')
    ax_p = axes[0, 1].twinx()
    ax_p.plot(us, pitches, lw=0.9, color='#ff7f0e', alpha=0.85, label='pitch (deg)')
    ax_p.plot(us, rolls, lw=0.9, color='#9467bd', alpha=0.85, label='roll (deg)')
    ax_p.axhline(0.0, color='gray', ls=':', lw=0.7)
    axes[0, 1].set_title('Standing Height, Pitch & Roll')
    axes[0, 1].legend(loc='upper left', fontsize=8)
    ax_p.legend(loc='lower right', fontsize=8)
    axes[0, 1].grid(True, alpha=0.3)

    axes[0, 2].plot(us, nws * 100.0, lw=1.0, color='#d62728', label='non-wheel touch (%)')
    ax_ts = axes[0, 2].twinx()
    ax_ts.plot(us, tsyms, lw=1.0, color='#17becf', label='thigh sym RMS (rad)')
    ax_ts.plot(us, csyms, lw=0.9, ls='--', color='#8c564b', label='calf sym RMS (rad)')
    axes[0, 2].set_title('Non-Wheel Contact (%) & Leg Symmetry RMS')
    axes[0, 2].legend(loc='upper left', fontsize=8)
    ax_ts.legend(loc='upper right', fontsize=8)
    axes[0, 2].grid(True, alpha=0.3)

    axes[1, 0].semilogy(us, lrs, lw=1.0, color='#9467bd')
    axes[1, 0].set_title('Adaptive Learning Rate (log)')
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(us, kls, lw=0.8, color='#ff7f0e', alpha=0.75, label='kl_mean')
    axes[1, 1].axhline(0.01, color='k', ls='--', lw=0.8, label='desired_kl=0.01')
    axes[1, 1].set_title('KL Divergence')
    axes[1, 1].set_ylim(0, max(0.04, float(np.quantile(kls, 0.99)) * 1.2))
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(True, alpha=0.3)

    axes[1, 2].plot(us, std_l, lw=1.1, label='leg std [0:12]')
    axes[1, 2].plot(us, std_a, lw=1.1, label='arm std [12:18]')
    axes[1, 2].plot(us, std_w, lw=1.1, label='wheel std [18:22]')
    axes[1, 2].set_title('Unclamped Action exp(log_std)')
    axes[1, 2].legend(loc='upper right', fontsize=8)
    axes[1, 2].grid(True, alpha=0.3)

    for ax in axes[1]:
        ax.set_xlabel('Update')
    fig.suptitle(f'{PLAN_ID} — Gym Fixes + Leg Symmetry + Non-Wheel Collision (10K)', fontsize=13)
    fig.tight_layout()
    plot_out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_out)
    plt.close(fig)

    milestones = {}
    for u in (1, 500, 1000, 2000, 5000, 8000, 10000):
        if u in by_update:
            r = by_update[u]
            milestones[str(u)] = {
                'mean_reward': r['mean_reward'],
                'mean_height_m': r['mean_height_m'],
                'pitch_mean_deg': r['pitch_mean_deg'],
                'roll_mean_deg': r['roll_mean_deg'],
                'hip_sym_rms_rad': r['hip_sym_rms_rad'],
                'thigh_sym_rms_rad': r['thigh_sym_rms_rad'],
                'calf_sym_rms_rad': r['calf_sym_rms_rad'],
                'joint4_lower_sat_rate': r['joint4_lower_sat_rate'],
                'non_wheel_contact_rate': r['non_wheel_contact_rate'],
                'failed': r['failed'],
                'learning_rate': r['learning_rate'],
                'mean_kl': r['mean_kl'],
                'std_leg_mean': r['std_leg_mean'],
                'std_arm_mean': r['std_arm_mean'],
                'std_wheel_mean': r['std_wheel_mean'],
                'log_std_min': r['log_std_min'],
                'log_std_max': r['log_std_max'],
            }
    return {
        'run_dir': str(train_segments[-1]),
        'segments': [str(s) for s in train_segments],
        'total_updates': len(rows),
        'max_update': rows[-1]['update'],
        'total_samples': rows[-1]['samples'],
        'total_non_timeout_failures': int(sum(r['failed'] for r in rows)),
        'total_ended_episodes': int(sum(r['ended'] for r in rows)),
        'last100_mean_reward': float(np.mean(rews[-100:])),
        'last100_mean_height_m': float(np.mean(hs[-100:])),
        'last100_pitch_mean_deg': float(np.mean(pitches[-100:])),
        'last100_roll_mean_deg': float(np.mean(rolls[-100:])),
        'last100_thigh_sym_rms_rad': float(np.mean(tsyms[-100:])),
        'last100_calf_sym_rms_rad': float(np.mean(csyms[-100:])),
        'last100_non_wheel_contact_rate': float(np.mean(nws[-100:])),
        'last100_learning_rate_mean': float(np.mean(lrs[-100:])),
        'last100_kl_mean': float(np.mean(kls[-100:])),
        'last100_std_leg_arm_wheel': [float(np.mean(std_l[-100:])), float(np.mean(std_a[-100:])), float(np.mean(std_w[-100:]))],
        'last100_failed_sum': int(sum(r['failed'] for r in rows[-100:])),
        'wall_seconds': total_wall,
        'milestones': milestones,
    }


def main():
    pipeline = json.loads((RUNS / f'{RUN_PREFIX}-pipeline.json').read_text())
    assert pipeline['completed'] and len(pipeline['evaluations']) == 8 and pipeline.get('collage_run')

    delivery_dir = ROOT / 'deliveries' / DELIVERY_ID
    report_dir = delivery_dir / 'report'
    video_dir = delivery_dir / 'video'
    report_dir.mkdir(parents=True, exist_ok=True)
    video_dir.mkdir(parents=True, exist_ok=True)

    train_dir = Path(pipeline['training_run'])
    train_segments = [Path(s) for s in pipeline.get('training_segments', [str(train_dir)]) if (Path(s) / 'training.jsonl').is_file()]
    health_plot = report_dir / 'training_health_curves.png'
    train_summary = analyze_training(train_segments, health_plot)

    eval_metrics = {}
    steady_per_regime = {}
    steady_u7_means = {}
    steady_legacy_2 = {}
    playdr_per_regime = {}
    playdr_u7_mean = None
    seq_breakdown = {}

    u7_names = [r['name'] for r in UPSTREAM_7_REGIMES]
    l2_names = [r['name'] for r in LEGACY_2_REGIMES]

    for label, rpath in pipeline['evaluations'].items():
        rdir = Path(rpath)
        eff = json.loads((rdir / 'effective-config.json').read_text())
        raw = load_raw_chunks(rdir)
        with np.load(rdir / 'initialization.npz') as z:
            init = {k: z[k] for k in z.files}
        mode = eff['mode']
        T = raw['root'].shape[0]
        warmup = eff['warmup']
        eval_metrics[label] = compute_slice_metrics(raw, init, warmup, T, full_window_resets=True)
        eval_metrics[label]['run_dir'] = str(rdir)
        eval_metrics[label]['mode'] = mode
        eval_metrics[label]['seed'] = eff['seed']
        eval_metrics[label]['model_iteration'] = eff['model_iteration']

        if mode == 'steady':
            per_reg = {}
            for reg in STEADY_REGIMES_9:
                rid = reg['id']
                eids = list(range(rid * 4, rid * 4 + 4))
                per_reg[reg['name']] = compute_slice_metrics(raw, init, warmup, T, env_indices=eids, full_window_resets=True)
            steady_per_regime[label] = per_reg
            steady_u7_means[label] = aggregate_regimes(per_reg, u7_names)
            steady_legacy_2[label] = {n: per_reg[n] for n in l2_names}
        elif mode == 'steady_play_dr':
            per_reg = {}
            for reg in UPSTREAM_7_REGIMES:
                rid = reg['id']
                eids = list(range(rid * 4, rid * 4 + 4))
                per_reg[reg['name']] = compute_slice_metrics(raw, init, warmup, T, env_indices=eids, full_window_resets=True)
            playdr_per_regime = per_reg
            playdr_u7_mean = aggregate_regimes(per_reg, u7_names)
        elif mode == 'sequence':
            seq_breakdown = {
                'overall_0_60s': eval_metrics[label],
                'env0_0_60s': compute_slice_metrics(raw, init, 0, T, env_indices=[0], full_window_resets=True),
                'video_summary': json.loads((rdir / 'summary.json').read_text()),
            }

    rlabels = ['random-m10000-s1', 'random-m10000-s2', 'random-m10000-s3']
    random_agg = {
        'base_height_mean_m': float(np.mean([eval_metrics[k]['base_height_mean_m'] for k in rlabels])),
        'base_height_p05_m': float(np.mean([eval_metrics[k]['base_height_m']['p05'] for k in rlabels])),
        'base_height_p50_m': float(np.mean([eval_metrics[k]['base_height_m']['p50'] for k in rlabels])),
        'base_height_p95_m': float(np.mean([eval_metrics[k]['base_height_m']['p95'] for k in rlabels])),
        'pitch_mean_deg': float(np.mean([eval_metrics[k]['pitch_mean_deg'] for k in rlabels])),
        'pitch_rms_deg': float(np.mean([eval_metrics[k]['pitch_rms_deg'] for k in rlabels])),
        'roll_mean_deg': float(np.mean([eval_metrics[k]['roll_mean_deg'] for k in rlabels])),
        'roll_rms_deg': float(np.mean([eval_metrics[k]['roll_rms_deg'] for k in rlabels])),
        'non_wheel_contact_rate_scored': float(np.mean([eval_metrics[k]['non_wheel_contact_rate_scored'] for k in rlabels])),
        'joint4_lower_sat_rate': float(np.mean([eval_metrics[k]['joint4_stats']['lower_sat_rate'] for k in rlabels])),
        'ee_hybrid_pos_mean_cm': float(np.mean([eval_metrics[k]['ee_hybrid_pos_cm']['mean'] for k in rlabels])),
        'ee_hybrid_pos_rmse_cm': float(np.mean([eval_metrics[k]['ee_hybrid_pos_cm']['rmse'] for k in rlabels])),
        'ee_hybrid_pos_p95_cm': float(np.mean([eval_metrics[k]['ee_hybrid_pos_cm']['p95'] for k in rlabels])),
        'ee_world_pos_mean_cm': float(np.mean([eval_metrics[k]['ee_world_pos_cm']['mean'] for k in rlabels])),
        'ee_world_pos_p95_cm': float(np.mean([eval_metrics[k]['ee_world_pos_cm']['p95'] for k in rlabels])),
        'ee_orn_mean_deg': float(np.mean([eval_metrics[k]['ee_orn_deg']['mean'] for k in rlabels])),
        'ee_orn_rmse_deg': float(np.mean([eval_metrics[k]['ee_orn_deg']['rmse'] for k in rlabels])),
        'ee_orn_p95_deg': float(np.mean([eval_metrics[k]['ee_orn_deg']['p95'] for k in rlabels])),
        'base_xy_rmse_m_s': float(np.mean([eval_metrics[k]['base_vel_rmse']['xy_vec_m_s'] for k in rlabels])),
        'base_yaw_rmse_rad_s': float(np.mean([eval_metrics[k]['base_vel_rmse']['yaw_rad_s'] for k in rlabels])),
        'four_wheel_fz5_rate': float(np.mean([eval_metrics[k]['four_wheel_fz5_rate'] for k in rlabels])),
        'wheel_fz_balance_min_over_max': float(np.mean([eval_metrics[k]['wheel_fz_balance_min_over_max'] for k in rlabels])),
        'four_wheel_low_gap_25mm_rate': float(np.mean([eval_metrics[k]['four_wheel_low_gap_25mm_rate'] for k in rlabels])),
        'front_rear_wheel_order_gt0p35_rate': float(np.mean([eval_metrics[k]['front_rear_wheel_order_gt0p35_rate'] for k in rlabels])),
        'front_rear_wheel_order_gt0_rate': float(np.mean([eval_metrics[k]['front_rear_wheel_order_gt0_rate'] for k in rlabels])),
        'width_band_joint_frac': float(np.mean([eval_metrics[k]['width_band_joint_frac'] for k in rlabels])),
        'hip_gt_0p25_frac': float(np.mean([eval_metrics[k]['hip_gt_0p25_frac'] for k in rlabels])),
        'leg_symmetry_rms_rad': {
            part: float(np.mean([eval_metrics[k]['leg_symmetry_rms_rad'][part] for k in rlabels]))
            for part in ('hip', 'thigh', 'calf')
        },
        'four_corner_joint_means_rad': {
            part: {
                leg: float(np.mean([eval_metrics[k]['four_corner_joint_means_rad'][part][leg] for k in rlabels]))
                for leg in ('FR', 'FL', 'RR', 'RL')
            }
            for part in ('hip', 'thigh', 'calf')
        },
        'wheel_actual_rms_rad_s': float(np.mean([eval_metrics[k]['wheel_actual_rms_rad_s'] for k in rlabels])),
        'wheel_target_rms_rad_s': float(np.mean([eval_metrics[k]['wheel_target_rms_rad_s'] for k in rlabels])),
        'non_timeout_failures_sum': int(sum(eval_metrics[k]['non_timeout_failures_full_window'] for k in rlabels)),
    }

    collage_dir = Path(pipeline['collage_run'])
    collage_res = json.loads((collage_dir / 'result.json').read_text())
    collage_src = collage_dir / 'stage_posture_collage.png'
    collage_dst = report_dir / 'stage_posture_collage.png'
    shutil.copy2(collage_src, collage_dst)

    seq_dir = Path(pipeline['evaluations']['sequence60-m10000-s1'])
    src_vid = seq_dir / 'sequence60s.mp4'
    dst_vid = video_dir / 'sequence60s.mp4'
    shutil.copy2(src_vid, dst_vid)
    vid_sha = sha256_file(dst_vid)

    cleanup_receipt_path = RUNS / 'a2wz1-hipa-gym-sym-precleanup-receipt.json'
    cleanup_receipt = json.loads(cleanup_receipt_path.read_text()) if cleanup_receipt_path.is_file() else None
    static_dir = Path(pipeline['static_check_run']) if pipeline.get('static_check_run') else None
    static_res = json.loads((static_dir / 'result.json').read_text()) if (static_dir and (static_dir / 'result.json').is_file()) else None

    full_metrics = {
        'plan_id': PLAN_ID,
        'precleanup_receipt': cleanup_receipt,
        'static_wheel_check': static_res,
        'training': train_summary,
        'group_a_steady_upstream7_u0_u6_equal_mean': steady_u7_means,
        'group_a_steady_legacy2_standalone': steady_legacy_2,
        'group_a_steady_per_regime_all9': steady_per_regime,
        'group_a_m10000_play_dr_upstream7_equal_mean': playdr_u7_mean,
        'group_a_m10000_play_dr_per_regime': playdr_per_regime,
        'group_b_random_3seed_mean': random_agg,
        'evaluations': eval_metrics,
        'group_c_sequence': seq_breakdown,
        'collage_panel_metrics': collage_res.get('panel_metrics', {}),
    }
    (report_dir / 'metrics.json').write_text(json.dumps(full_metrics, indent=2) + '\n')

    key_cps = {}
    for u in KEY_CHECKPOINTS:
        cp_p = next((seg / 'models' / f'model_{u}.pt' for seg in reversed(train_segments) if (seg / 'models' / f'model_{u}.pt').is_file()), None)
        if cp_p is not None:
            key_cps[f'model_{u}.pt'] = {'server_path': str(cp_p), 'bytes': cp_p.stat().st_size, 'sha256': sha256_file(cp_p)}

    eval_refs = {}
    for label, rpath in pipeline['evaluations'].items():
        rdir = Path(rpath)
        raws = sorted(rdir.glob('raw-*.npz'))
        eval_refs[label] = {
            'run_dir': str(rdir),
            'launch_json_sha256': sha256_file(rdir / 'launch.json'),
            'effective_config_sha256': sha256_file(rdir / 'effective-config.json'),
            'summary_json_sha256': sha256_file(rdir / 'summary.json'),
            'raw_npz_count': len(raws),
            'raw_npz_first_sha256': sha256_file(raws[0]),
            'raw_npz_last_sha256': sha256_file(raws[-1]),
        }

    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=CODE, text=True).strip()
    branch = subprocess.check_output(['git', 'branch', '--show-current'], cwd=CODE, text=True).strip()
    train_eff = json.loads((train_dir / 'effective-config.json').read_text())
    train_launch = json.loads((train_dir / 'launch.json').read_text())
    preflight_json = RUNS / f'{RUN_PREFIX}-cpu-preflight/result.json'

    index = {
        'delivery_id': DELIVERY_ID,
        'plan_id': PLAN_ID,
        'stage': 'Isaac Gym 1.0rc3 engineering/contact fixes + thigh_calf_mirror (-0.2) + non-wheel collision (-0.5) (10K)',
        'workflow_mode': 'single_main_repo_git_branch_tag_and_lightweight_delivery',
        'server_delivery_path': str(delivery_dir),
        'local_delivery_path': f'/Users/yu/Data/unifp/deliveries/{DELIVERY_ID}',
        'reference_external': {'repo': REFERENCE_REPO, 'commit': REFERENCE_COMMIT},
        'precleanup_receipt': {
            'server_path': str(cleanup_receipt_path),
            'sha256': sha256_file(cleanup_receipt_path),
        } if cleanup_receipt_path.is_file() else None,
        'git': {
            'base_repo_anchor': BASE_REPO_ANCHOR,
            'branch': branch,
            'execution_commit': train_launch['head'],
            'execution_tag': f'exec/{RUN_PREFIX}-20261202',
            'delivery_head': head,
            'delivery_tag': f'delivery/{DELIVERY_ID}',
        },
        'preflight': {
            'server_path': str(preflight_json),
            'sha256': sha256_file(preflight_json),
        },
        'static_wheel_check_in_place': {
            'run_dir': str(static_dir),
            'result_json_sha256': sha256_file(static_dir / 'result.json'),
            'launch_json_sha256': sha256_file(static_dir / 'launch.json'),
        } if static_dir else None,
        'charts': {
            'training_health_curves': {
                'file': 'report/training_health_curves.png',
                'bytes': health_plot.stat().st_size,
                'sha256': sha256_file(health_plot),
            },
            'stage_posture_collage': {
                'file': 'report/stage_posture_collage.png',
                'server_source_path': str(collage_src),
                'bytes': collage_dst.stat().st_size,
                'sha256': sha256_file(collage_dst),
            },
        },
        'training': {
            'run_dir': str(train_dir),
            'segments': [str(s) for s in train_segments],
            'recipe_sha256': train_eff['recipe_sha256'],
            'effective_config_sha256': sha256_file(train_dir / 'effective-config.json'),
            'launch_json_sha256': sha256_file(train_dir / 'launch.json'),
            'result_json_sha256': sha256_file(train_dir / 'result.json'),
            'gpu_uuid': train_launch['gpu_uuid'],
            'command': train_launch['command'],
            'key_checkpoints_in_place': key_cps,
            'attempts_and_yields': pipeline['attempts'],
            'admission_deferrals': pipeline['admission_deferrals'],
        },
        'evaluations_in_place': eval_refs,
        'collage_in_place': {
            'run_dir': str(collage_dir),
            'launch_json_sha256': sha256_file(collage_dir / 'launch.json'),
            'result_json_sha256': sha256_file(collage_dir / 'result.json'),
            'png_sha256': sha256_file(collage_src),
        },
        'video': {
            'file': 'video/sequence60s.mp4',
            'server_source_path': str(src_vid),
            'bytes': dst_vid.stat().st_size,
            'sha256': vid_sha,
            'frames': seq_breakdown['video_summary']['video_frames'],
            'duration_seconds': seq_breakdown['video_summary']['video_duration_seconds'],
        },
        'scope_complete': True,
        'independent_review': 'awaiting user transfer',
    }
    (delivery_dir / 'INDEX.json').write_text(json.dumps(index, indent=2) + '\n')

    u7 = steady_u7_means['steady-m10000-s1']
    u0 = steady_per_regime['steady-m10000-s1']['U0_stand_0p60_0p50']
    print(json.dumps({
        'status': 'ok',
        'delivery_dir': str(delivery_dir),
        'steady_m10k_u7_ee_cm': round(u7['ee_hybrid_pos_mean_cm'], 3),
        'steady_m10k_u7_orn_deg': round(u7['ee_orn_mean_deg'], 3),
        'steady_m10k_playdr_u7_ee_cm': round(playdr_u7_mean['ee_hybrid_pos_mean_cm'], 3),
        'steady_m10k_playdr_u7_orn_deg': round(playdr_u7_mean['ee_orn_mean_deg'], 3),
        'u0_pitch_deg': round(u0['pitch_mean_deg'], 2),
        'u0_roll_deg': round(u0['roll_mean_deg'], 2),
        'u0_thigh_sym_rad': round(u0['leg_symmetry_rms_rad']['thigh'], 3),
        'u0_calf_sym_rad': round(u0['leg_symmetry_rms_rad']['calf'], 3),
        'u0_wheel_rms': round(u0['wheel_actual_rms_rad_s'], 4),
        'u0_wheel_5s_rot_deg': round(u0['wheel_cum_abs_angle_qdiff_mean_deg'], 3),
        'u0_fz_balance': round(u0['wheel_fz_balance_min_over_max'], 3),
        'random_3seed_nw': round(random_agg['non_wheel_contact_rate_scored'], 4),
        'random_3seed_thigh_sym': round(random_agg['leg_symmetry_rms_rad']['thigh'], 3),
        'random_3seed_fails': random_agg['non_timeout_failures_sum'],
        'video_sha256': vid_sha,
    }, indent=2))


if __name__ == '__main__':
    main()
