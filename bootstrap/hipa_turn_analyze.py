#!/usr/bin/env python3
"""Full diagnostics (U0..U6, L0/L2, PLAY DR, turning smoothness FFT/sign-flips/Fz<1N, 3-seed random, 60s S3a/S3b) & lightweight delivery."""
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

from bootstrap.hipa_sym_analyze import compute_slice_metrics, load_raw_chunks, sha256_file
from bootstrap.hipa_turn_contract import (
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


def _fft_dominant_hz(sig_1d: np.ndarray, dt: float = 0.02) -> float:
    x = np.asarray(sig_1d, dtype=np.float64)
    x = x - x.mean()
    if len(x) < 16 or float(np.std(x)) < 1e-6:
        return 0.0
    freqs = np.fft.rfftfreq(len(x), d=dt)
    mag = np.abs(np.fft.rfft(x))
    mask = freqs >= 1.0
    if not mask.any():
        return 0.0
    return float(freqs[mask][int(np.argmax(mag[mask]))])


def compute_turning_smoothness(raw: dict, init: dict, t_start: int, t_end: int, env_indices=None) -> dict:
    """Compute all 6 mandatory turning smoothness metrics over [t_start, t_end)."""
    if env_indices is None:
        env_indices = np.arange(raw['root'].shape[1])
    else:
        env_indices = np.asarray(env_indices, dtype=int)

    dt = 0.02
    wheel_names = [str(x) for x in init['wheel_body_names'].tolist()]
    dof_names = [str(x) for x in init['dof_names'].tolist()]
    wb_order = [wheel_names.index(n) for n in WHEEL_NAMES]
    wdof_order = [dof_names.index(n + '_joint') for n in WHEEL_NAMES]

    wfz = raw['wheel_contact'][t_start:t_end, env_indices][..., wb_order, 2]  # (T, E, 4)
    dq_w = raw['dq'][t_start:t_end, env_indices][..., wdof_order]             # (T, E, 4)
    wz = raw['base_ang_vel'][t_start:t_end, env_indices, 2]                   # (T, E)
    vy = raw['base_lin_vel'][t_start:t_end, env_indices, 1]                   # (T, E)
    q = raw['q'][t_start:t_end, env_indices]                                  # (T, E, 22)
    T = max(wfz.shape[0], 1)
    dur_s = T * dt
    scale_to_5s = 5.0 / max(dur_s, 1e-6)

    per_wheel = {}
    for wi, wn in enumerate(WHEEL_NAMES):
        fz_i = wfz[..., wi]
        dq_i = dq_w[..., wi]
        ddq_i = np.abs(np.diff(dq_i, axis=0)) if T > 1 else np.zeros((1, dq_i.shape[1]))
        flips_per_env = ((dq_i[:-1] * dq_i[1:]) < 0.0).sum(axis=0) if T > 1 else np.zeros((dq_i.shape[1],))
        fft_hz_per_env = [_fft_dominant_hz(fz_i[:, ei], dt=dt) for ei in range(fz_i.shape[1])]
        per_wheel[wn] = {
            'fz_lt_1N_rate': float((fz_i < 1.0).mean()),
            'fz_max_N': float(fz_i.max()),
            'fz_fft_dominant_hz_mean': float(np.mean(fft_hz_per_env)),
            'fz_fft_dominant_hz_per_env': [round(float(x), 3) for x in fft_hz_per_env],
            'dq_mean_rad_s': float(dq_i.mean()),
            'dq_std_rad_s': float(dq_i.std()),
            'abs_ddq_p95_rad_s': float(np.quantile(ddq_i, 0.95)),
            'sign_flips_raw_mean': float(flips_per_env.mean()),
            'sign_flips_per_5s': float(flips_per_env.mean() * scale_to_5s),
        }

    # Leg joint std across time (hip/thigh/calf)
    leg_std = {}
    for part in ('hip', 'thigh', 'calf'):
        cols = [dof_names.index(f'{leg}_{part}_joint') for leg in ('FL', 'FR', 'RL', 'RR')]
        leg_std[part] = float(q[..., cols].std(axis=0).mean())

    return {
        'window_steps': int(T),
        'window_seconds': float(dur_s),
        'wz_mean_rad_s': float(wz.mean()),
        'wz_std_t_rad_s': float(wz.std(axis=0).mean()),
        'wz_min_rad_s': float(wz.min()),
        'wz_max_rad_s': float(wz.max()),
        'vy_crab_drift_mean_m_s': float(vy.mean()),
        'vy_crab_drift_abs_mean_m_s': float(np.abs(vy).mean()),
        'vy_crab_drift_rms_m_s': float(np.sqrt(np.mean(vy ** 2))),
        'wheel_fz_lt_1N_rate_mean': float((wfz < 1.0).mean()),
        'wheel_fz_max_N': float(wfz.max()),
        'wheel_fz_fft_dominant_hz_mean': float(np.mean([per_wheel[w]['fz_fft_dominant_hz_mean'] for w in WHEEL_NAMES])),
        'wheel_sign_flips_per_5s_mean': float(np.mean([per_wheel[w]['sign_flips_per_5s'] for w in WHEEL_NAMES])),
        'leg_q_std_t_rad': leg_std,
        'per_wheel': per_wheel,
    }


def load_training_records(segments):
    by_u = {}
    for seg in segments:
        p = Path(seg) / 'training.jsonl'
        if not p.is_file():
            continue
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            by_u[int(r['update'])] = r
    return [by_u[k] for k in sorted(by_u)]


def plot_training_curves(recs, out_png: Path):
    u = np.array([r['update'] for r in recs])
    rew = np.array([r['mean_reward'] for r in recs])
    h = np.array([r['mean_height_m'] for r in recs])
    pitch = np.array([r['pitch_mean_deg'] for r in recs])
    roll = np.array([r['roll_mean_deg'] for r in recs])
    nw = np.array([r['non_wheel_contact_rate'] * 100.0 for r in recs])
    tsym = np.array([r['thigh_sym_rms_rad'] for r in recs])
    csym = np.array([r['calf_sym_rms_rad'] for r in recs])
    lr = np.array([r['learning_rate'] for r in recs])
    kl = np.array([r['mean_kl'] for r in recs])
    s_leg = np.array([r['std_leg_mean'] for r in recs])
    s_arm = np.array([r['std_arm_mean'] for r in recs])
    s_whl = np.array([r['std_wheel_mean'] for r in recs])

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2), dpi=160)
    fig.suptitle(f'{PLAN_ID} — Full Physics/Asset Parity + Wrist Mounts + Turn Smoothness (10K)', fontsize=13)

    ax = axes[0, 0]
    ax.plot(u, rew, lw=1.2, color='#1f77b4')
    ax.set_title('Mean Step Reward (30 Terms)')
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.plot(u, h, lw=1.2, color='#2ca02c', label='height (m)')
    ax.axhline(0.48, color='k', ls='--', lw=0.8, label='target 0.48m')
    ax.set_ylim(0.405, 0.495)
    ax2 = ax.twinx()
    ax2.plot(u, pitch, lw=1.0, color='#ff7f0e', alpha=0.85, label='pitch (deg)')
    ax2.plot(u, roll, lw=1.0, color='#9467bd', alpha=0.85, label='roll (deg)')
    ax2.axhline(0.0, color='#9467bd', ls=':', lw=0.7)
    ax.set_title('Standing Height, Pitch & Roll')
    ax.legend(loc='upper left', fontsize=8)
    ax2.legend(loc='lower right', fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[0, 2]
    ax.plot(u, nw, lw=1.2, color='#d62728', label='non-wheel touch (%)')
    ax2 = ax.twinx()
    ax2.plot(u, tsym, lw=1.0, color='#17becf', label='thigh sym RMS (rad)')
    ax2.plot(u, csym, lw=1.0, color='#8c564b', ls='--', label='calf sym RMS (rad)')
    ax.set_title('Non-Wheel Contact (%) & Leg Symmetry RMS')
    ax.legend(loc='upper left', fontsize=8)
    ax2.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    ax.semilogy(u, lr, lw=1.1, color='#9467bd')
    ax.set_title('Adaptive Learning Rate (log)')
    ax.set_xlabel('Update')
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ax.plot(u, kl, lw=1.0, color='#ff7f0e', alpha=0.8, label='kl_mean')
    ax.axhline(0.01, color='k', ls='--', lw=0.8, label='desired_kl=0.01')
    ax.set_ylim(0.0, 0.04)
    ax.set_title('KL Divergence')
    ax.set_xlabel('Update')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 2]
    ax.plot(u, s_leg, lw=1.2, label='leg std [0:12]')
    ax.plot(u, s_arm, lw=1.2, label='arm std [12:18]')
    ax.plot(u, s_whl, lw=1.2, label='wheel std [18:22]')
    ax.set_title('Unclamped Action exp(log_std)')
    ax.set_xlabel('Update')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png)
    plt.close(fig)


def summarize_group_mean(per_reg: dict, names: list) -> dict:
    regs = [per_reg[n] for n in names]
    return {
        'regimes': list(names),
        'ee_hybrid_pos_mean_cm': float(np.mean([r['ee_hybrid_pos_cm']['mean'] for r in regs])),
        'ee_hybrid_pos_p95_cm': float(np.mean([r['ee_hybrid_pos_cm']['p95'] for r in regs])),
        'ee_world_pos_mean_cm': float(np.mean([r['ee_world_pos_cm']['mean'] for r in regs])),
        'ee_orn_mean_deg': float(np.mean([r['ee_orn_deg']['mean'] for r in regs])),
        'ee_orn_p95_deg': float(np.mean([r['ee_orn_deg']['p95'] for r in regs])),
        'base_height_mean_m': float(np.mean([r['base_height_mean_m'] for r in regs])),
        'pitch_mean_deg': float(np.mean([r['pitch_mean_deg'] for r in regs])),
        'roll_mean_deg': float(np.mean([r['roll_mean_deg'] for r in regs])),
        'non_wheel_contact_rate_scored': float(np.mean([r['non_wheel_contact_rate_scored'] for r in regs])),
        'four_wheel_fz5_rate': float(np.mean([r['four_wheel_fz5_rate'] for r in regs])),
        'wheel_fz_balance_min_over_max': float(np.mean([r['wheel_fz_balance_min_over_max'] for r in regs])),
        'joint4_lower_sat_rate': float(np.mean([r['joint4_stats']['lower_sat_rate'] for r in regs])),
        'leg_symmetry_rms_rad': {
            part: float(np.mean([r['leg_symmetry_rms_rad'][part] for r in regs]))
            for part in ('hip', 'thigh', 'calf')
        },
        'non_timeout_failures_sum': int(sum(r['non_timeout_failures_full_window'] for r in regs)),
    }


def main():
    state = json.loads((RUNS / f'{RUN_PREFIX}-pipeline.json').read_text())
    assert state.get('completed'), 'Pipeline not marked completed'

    delivery = ROOT / 'deliveries' / DELIVERY_ID
    report_dir = delivery / 'report'
    video_dir = delivery / 'video'
    report_dir.mkdir(parents=True, exist_ok=True)
    video_dir.mkdir(parents=True, exist_ok=True)

    probe_dir = Path(state['contact_probe_run'])
    probe_res = json.loads((probe_dir / 'result.json').read_text())
    closeup_src = Path(probe_res['closeup_png'])
    closeup_dst = report_dir / 'arm_wrist_mount_closeup.png'
    shutil.copy2(closeup_src, closeup_dst)

    train_segments = state['training_segments']
    recs = load_training_records(train_segments)
    assert len(recs) == 10000 and recs[-1]['update'] == 10000
    curves_png = report_dir / 'training_health_curves.png'
    plot_training_curves(recs, curves_png)

    last100 = recs[-100:]
    milestones = {}
    for m_u in (1, 500, 1000, 2000, 5000, 8000, 10000):
        r = recs[m_u - 1]
        milestones[str(m_u)] = {
            k: r[k] for k in (
                'mean_reward', 'mean_height_m', 'pitch_mean_deg', 'roll_mean_deg',
                'hip_sym_rms_rad', 'thigh_sym_rms_rad', 'calf_sym_rms_rad',
                'joint4_lower_sat_rate', 'non_wheel_contact_rate', 'failed',
                'learning_rate', 'mean_kl', 'std_leg_mean', 'std_arm_mean', 'std_wheel_mean',
                'log_std_min', 'log_std_max',
            )
        }
    train_summary = {
        'run_dir': state['training_run'],
        'segments': train_segments,
        'total_updates': len(recs),
        'max_update': int(recs[-1]['update']),
        'total_samples': int(recs[-1]['samples']),
        'total_non_timeout_failures': int(sum(r['failed'] for r in recs)),
        'total_ended_episodes': int(sum(r['ended'] for r in recs)),
        'last100_mean_reward': float(np.mean([r['mean_reward'] for r in last100])),
        'last100_mean_height_m': float(np.mean([r['mean_height_m'] for r in last100])),
        'last100_pitch_mean_deg': float(np.mean([r['pitch_mean_deg'] for r in last100])),
        'last100_roll_mean_deg': float(np.mean([r['roll_mean_deg'] for r in last100])),
        'last100_thigh_sym_rms_rad': float(np.mean([r['thigh_sym_rms_rad'] for r in last100])),
        'last100_calf_sym_rms_rad': float(np.mean([r['calf_sym_rms_rad'] for r in last100])),
        'last100_joint4_lower_sat_rate': float(np.mean([r['joint4_lower_sat_rate'] for r in last100])),
        'last100_non_wheel_contact_rate': float(np.mean([r['non_wheel_contact_rate'] for r in last100])),
        'last100_learning_rate_mean': float(np.mean([r['learning_rate'] for r in last100])),
        'last100_kl_mean': float(np.mean([r['mean_kl'] for r in last100])),
        'last100_std_leg_arm_wheel': [
            float(np.mean([r['std_leg_mean'] for r in last100])),
            float(np.mean([r['std_arm_mean'] for r in last100])),
            float(np.mean([r['std_wheel_mean'] for r in last100])),
        ],
        'last100_failed_sum': int(sum(r['failed'] for r in last100)),
        'wall_seconds': float(sum(r['wall_seconds'] for r in recs)),
        'milestones': milestones,
    }

    eval_metrics = {}
    steady_per_regime = {}
    steady_u7_means = {}
    steady_legacy_standalone = {}
    play_dr_per_regime = {}
    play_dr_u7_mean = {}
    turning_smoothness = {}
    seq_metrics = {}
    u7_names = [r['name'] for r in UPSTREAM_7_REGIMES]
    l2_names = [r['name'] for r in LEGACY_2_REGIMES]

    for label, rdir_s in state['evaluations'].items():
        rdir = Path(rdir_s)
        init = dict(np.load(rdir / 'initialization.npz', allow_pickle=True))
        raw = load_raw_chunks(rdir)
        summ = json.loads((rdir / 'summary.json').read_text())
        if label.startswith('steady-playdr-'):
            per_reg = {}
            for reg in UPSTREAM_7_REGIMES:
                rid = reg['id']
                eids = list(range(rid * 4, rid * 4 + 4))
                per_reg[reg['name']] = compute_slice_metrics(raw, init, 1250, 1500, env_indices=eids, full_window_resets=True)
            play_dr_per_regime = per_reg
            play_dr_u7_mean = summarize_group_mean(per_reg, u7_names)
            turning_smoothness['U6_turn_playdr_m10000'] = compute_turning_smoothness(raw, init, 1250, 1500, env_indices=list(range(24, 28)))
            eval_metrics[label] = {'upstream7_equal_mean': play_dr_u7_mean, 'per_regime': per_reg}
        elif label.startswith('steady-'):
            per_reg = {}
            for reg in STEADY_REGIMES_9:
                rid = reg['id']
                eids = list(range(rid * 4, rid * 4 + 4))
                per_reg[reg['name']] = compute_slice_metrics(raw, init, 1250, 1500, env_indices=eids, full_window_resets=True)
            steady_per_regime[label] = per_reg
            steady_u7_means[label] = summarize_group_mean(per_reg, u7_names)
            steady_legacy_standalone[label] = {n: per_reg[n] for n in l2_names}
            turning_smoothness[f'U6_turn_nodr_{label}'] = compute_turning_smoothness(raw, init, 1250, 1500, env_indices=list(range(24, 28)))
            eval_metrics[label] = {
                'upstream7_equal_mean': steady_u7_means[label],
                'legacy2_standalone': steady_legacy_standalone[label],
                'overall_all36_envs': compute_slice_metrics(raw, init, 1250, 1500, full_window_resets=True),
            }
        elif label.startswith('random-'):
            eval_metrics[label] = compute_slice_metrics(raw, init, 250, 3000, full_window_resets=True)
        elif label.startswith('sequence60-'):
            seq_metrics['overall_0_60s'] = compute_slice_metrics(raw, init, 0, 3000, full_window_resets=True)
            seq_metrics['env0_0_60s'] = compute_slice_metrics(raw, init, 0, 3000, env_indices=[0], full_window_resets=True)
            seq_metrics['video_summary'] = summ
            # Mandatory S3a / S3b turning smoothness diagnostics (both full stage and post-2s-ramp steady hold, env0 & all 32 envs)
            turning_smoothness['sequence60_S3a_30_37p5s_all32'] = compute_turning_smoothness(raw, init, 1500, 1875)
            turning_smoothness['sequence60_S3a_32_37p5s_hold_all32'] = compute_turning_smoothness(raw, init, 1600, 1875)
            turning_smoothness['sequence60_S3a_30_37p5s_env0'] = compute_turning_smoothness(raw, init, 1500, 1875, env_indices=[0])
            turning_smoothness['sequence60_S3a_32_37p5s_hold_env0'] = compute_turning_smoothness(raw, init, 1600, 1875, env_indices=[0])
            turning_smoothness['sequence60_S3b_37p5_45s_all32'] = compute_turning_smoothness(raw, init, 1875, 2250)
            turning_smoothness['sequence60_S3b_39p5_45s_hold_all32'] = compute_turning_smoothness(raw, init, 1975, 2250)
            turning_smoothness['sequence60_S3b_37p5_45s_env0'] = compute_turning_smoothness(raw, init, 1875, 2250, env_indices=[0])
            turning_smoothness['sequence60_S3b_39p5_45s_hold_env0'] = compute_turning_smoothness(raw, init, 1975, 2250, env_indices=[0])
            eval_metrics[label] = seq_metrics
            src_vid = rdir / 'sequence60s.mp4'
            dst_vid = video_dir / 'sequence60s.mp4'
            shutil.copy2(src_vid, dst_vid)

    rand_list = [eval_metrics[f'random-m10000-s{s}'] for s in (1, 2, 3)]
    random_3seed = {
        'base_height_mean_m': float(np.mean([r['base_height_mean_m'] for r in rand_list])),
        'base_height_p05_m': float(np.mean([r['base_height_m']['p05'] for r in rand_list])),
        'base_height_p50_m': float(np.mean([r['base_height_m']['p50'] for r in rand_list])),
        'base_height_p95_m': float(np.mean([r['base_height_m']['p95'] for r in rand_list])),
        'pitch_mean_deg': float(np.mean([r['pitch_mean_deg'] for r in rand_list])),
        'pitch_rms_deg': float(np.mean([r['pitch_rms_deg'] for r in rand_list])),
        'roll_mean_deg': float(np.mean([r['roll_mean_deg'] for r in rand_list])),
        'roll_rms_deg': float(np.mean([r['roll_rms_deg'] for r in rand_list])),
        'non_wheel_contact_rate_scored': float(np.mean([r['non_wheel_contact_rate_scored'] for r in rand_list])),
        'joint4_lower_sat_rate': float(np.mean([r['joint4_stats']['lower_sat_rate'] for r in rand_list])),
        'ee_hybrid_pos_mean_cm': float(np.mean([r['ee_hybrid_pos_cm']['mean'] for r in rand_list])),
        'ee_hybrid_pos_rmse_cm': float(np.mean([r['ee_hybrid_pos_cm']['rmse'] for r in rand_list])),
        'ee_hybrid_pos_p95_cm': float(np.mean([r['ee_hybrid_pos_cm']['p95'] for r in rand_list])),
        'ee_world_pos_mean_cm': float(np.mean([r['ee_world_pos_cm']['mean'] for r in rand_list])),
        'ee_world_pos_p95_cm': float(np.mean([r['ee_world_pos_cm']['p95'] for r in rand_list])),
        'ee_orn_mean_deg': float(np.mean([r['ee_orn_deg']['mean'] for r in rand_list])),
        'ee_orn_rmse_deg': float(np.mean([r['ee_orn_deg']['rmse'] for r in rand_list])),
        'ee_orn_p95_deg': float(np.mean([r['ee_orn_deg']['p95'] for r in rand_list])),
        'base_xy_rmse_m_s': float(np.mean([r['base_vel_rmse']['xy_vec_m_s'] for r in rand_list])),
        'base_yaw_rmse_rad_s': float(np.mean([r['base_vel_rmse']['yaw_rad_s'] for r in rand_list])),
        'four_wheel_fz5_rate': float(np.mean([r['four_wheel_fz5_rate'] for r in rand_list])),
        'wheel_fz_balance_min_over_max': float(np.mean([r['wheel_fz_balance_min_over_max'] for r in rand_list])),
        'four_wheel_low_gap_25mm_rate': float(np.mean([r['four_wheel_low_gap_25mm_rate'] for r in rand_list])),
        'front_rear_wheel_order_gt0p35_rate': float(np.mean([r['front_rear_wheel_order_gt0p35_rate'] for r in rand_list])),
        'front_rear_wheel_order_gt0_rate': float(np.mean([r['front_rear_wheel_order_gt0_rate'] for r in rand_list])),
        'width_band_joint_frac': float(np.mean([r['width_band_joint_frac'] for r in rand_list])),
        'hip_gt_0p25_frac': float(np.mean([r['hip_gt_0p25_frac'] for r in rand_list])),
        'leg_symmetry_rms_rad': {
            part: float(np.mean([r['leg_symmetry_rms_rad'][part] for r in rand_list]))
            for part in ('hip', 'thigh', 'calf')
        },
        'four_corner_joint_means_rad': {
            part: {
                leg: float(np.mean([r['four_corner_joint_means_rad'][part][leg] for r in rand_list]))
                for leg in ('FR', 'FL', 'RR', 'RL')
            }
            for part in ('hip', 'thigh', 'calf')
        },
        'wheel_actual_rms_rad_s': float(np.mean([r['wheel_actual_rms_rad_s'] for r in rand_list])),
        'wheel_target_rms_rad_s': float(np.mean([r['wheel_target_rms_rad_s'] for r in rand_list])),
        'non_timeout_failures_sum': int(sum(r['non_timeout_failures_full_window'] for r in rand_list)),
    }

    collage_dir = Path(state['collage_run'])
    collage_res = json.loads((collage_dir / 'result.json').read_text())
    collage_dst = report_dir / 'stage_posture_collage.png'
    shutil.copy2(collage_dir / 'stage_posture_collage.png', collage_dst)

    metrics = {
        'plan_id': PLAN_ID,
        'contact_probe': probe_res,
        'training': train_summary,
        'group_a_steady_upstream7_u0_u6_equal_mean': steady_u7_means,
        'group_a_steady_legacy2_standalone': steady_legacy_standalone,
        'group_a_steady_per_regime_all9': steady_per_regime,
        'group_a_m10000_play_dr_upstream7_equal_mean': play_dr_u7_mean,
        'group_a_m10000_play_dr_per_regime': play_dr_per_regime,
        'turning_smoothness': turning_smoothness,
        'group_b_random_3seed_mean': random_3seed,
        'evaluations': eval_metrics,
        'group_c_sequence': seq_metrics,
        'collage_panel_metrics': collage_res['panel_metrics'],
    }
    (report_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')

    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=CODE, text=True).strip()
    branch = subprocess.check_output(['git', 'branch', '--show-current'], cwd=CODE, text=True).strip()
    train_dir = Path(state['training_run'])
    tlaunch = json.loads((train_dir / 'launch.json').read_text())
    preflight_path = RUNS / f'{RUN_PREFIX}-cpu-preflight/result.json'

    key_cps = {}
    for u_k in KEY_CHECKPOINTS:
        found = None
        for seg in reversed(train_segments):
            cand = Path(seg) / 'models' / f'model_{u_k}.pt'
            if cand.is_file():
                found = cand
                break
        assert found is not None, f'Missing key checkpoint model_{u_k}.pt'
        key_cps[f'model_{u_k}.pt'] = {
            'server_path': str(found),
            'bytes': found.stat().st_size,
            'sha256': sha256_file(found),
        }

    eval_index = {}
    for label, rdir_s in state['evaluations'].items():
        rdir = Path(rdir_s)
        chunks = sorted(rdir.glob('raw-*.npz'))
        eval_index[label] = {
            'run_dir': str(rdir),
            'launch_json_sha256': sha256_file(rdir / 'launch.json'),
            'effective_config_sha256': sha256_file(rdir / 'effective-config.json'),
            'summary_json_sha256': sha256_file(rdir / 'summary.json'),
            'raw_npz_count': len(chunks),
            'raw_npz_first_sha256': sha256_file(chunks[0]),
            'raw_npz_last_sha256': sha256_file(chunks[-1]),
        }

    vid_dst = video_dir / 'sequence60s.mp4'
    index = {
        'delivery_id': DELIVERY_ID,
        'plan_id': PLAN_ID,
        'stage': 'Isaac Gym 1.0rc3 full physics/asset alignment (restored wrist mounts + wide Z1 limits + eff friction [0.50,1.20] + thickness=0 + collapse_fixed=False) + thigh_calf_mirror (-0.2) + collision (-0.5) (10K)',
        'workflow_mode': 'single_main_repo_git_branch_tag_and_lightweight_delivery',
        'server_delivery_path': str(delivery),
        'local_delivery_path': f'/Users/yu/Data/unifp/deliveries/{DELIVERY_ID}',
        'reference_external': {'repo': REFERENCE_REPO, 'commit': REFERENCE_COMMIT},
        'git': {
            'base_repo_anchor': BASE_REPO_ANCHOR,
            'branch': branch,
            'execution_commit': tlaunch['head'],
            'execution_tag': f'exec/{RUN_PREFIX}-20261203',
            'delivery_head': head,
            'delivery_tag': f'delivery/{DELIVERY_ID}',
        },
        'preflight': {
            'server_path': str(preflight_path),
            'sha256': sha256_file(preflight_path) if preflight_path.is_file() else None,
        },
        'contact_probe_in_place': {
            'run_dir': str(probe_dir),
            'result_json_sha256': sha256_file(probe_dir / 'result.json'),
            'launch_json_sha256': sha256_file(probe_dir / 'launch.json'),
        },
        'charts': {
            'training_health_curves': {
                'file': 'report/training_health_curves.png',
                'bytes': curves_png.stat().st_size,
                'sha256': sha256_file(curves_png),
            },
            'stage_posture_collage': {
                'file': 'report/stage_posture_collage.png',
                'server_source_path': str(collage_dir / 'stage_posture_collage.png'),
                'bytes': collage_dst.stat().st_size,
                'sha256': sha256_file(collage_dst),
            },
            'arm_wrist_mount_closeup': {
                'file': 'report/arm_wrist_mount_closeup.png',
                'server_source_path': str(closeup_src),
                'bytes': closeup_dst.stat().st_size,
                'sha256': sha256_file(closeup_dst),
            },
        },
        'training': {
            'run_dir': str(train_dir),
            'segments': train_segments,
            'recipe_sha256': sha256_file(train_dir / 'recipe.json'),
            'effective_config_sha256': sha256_file(train_dir / 'effective-config.json'),
            'launch_json_sha256': sha256_file(train_dir / 'launch.json'),
            'result_json_sha256': sha256_file(train_dir / 'result.json'),
            'gpu_uuid': tlaunch['gpu_uuid'],
            'command': tlaunch['command'],
            'key_checkpoints_in_place': key_cps,
            'attempts_and_yields': state['attempts'],
            'admission_deferrals': state['admission_deferrals'],
        },
        'evaluations_in_place': eval_index,
        'collage_in_place': {
            'run_dir': str(collage_dir),
            'launch_json_sha256': sha256_file(collage_dir / 'launch.json'),
            'result_json_sha256': sha256_file(collage_dir / 'result.json'),
            'png_sha256': sha256_file(collage_dir / 'stage_posture_collage.png'),
        },
        'video': {
            'file': 'video/sequence60s.mp4',
            'server_source_path': str(Path(state['evaluations']['sequence60-m10000-s1']) / 'sequence60s.mp4'),
            'bytes': vid_dst.stat().st_size,
            'sha256': sha256_file(vid_dst),
            'frames': 1500,
            'duration_seconds': 60.0,
        },
        'scope_complete': True,
        'independent_review': 'awaiting user transfer',
    }
    (delivery / 'INDEX.json').write_text(json.dumps(index, indent=2) + '\n')

    u0 = steady_per_regime['steady-m10000-s1']['U0_stand_0p60_0p50']
    u6_t = turning_smoothness['U6_turn_nodr_steady-m10000-s1']
    u6_dr = turning_smoothness['U6_turn_playdr_m10000']
    print(json.dumps({
        'status': 'ok',
        'delivery_dir': str(delivery),
        'steady_m10k_u7_ee_cm': round(steady_u7_means['steady-m10000-s1']['ee_hybrid_pos_mean_cm'], 3),
        'steady_m10k_u7_orn_deg': round(steady_u7_means['steady-m10000-s1']['ee_orn_mean_deg'], 3),
        'steady_m10k_playdr_u7_ee_cm': round(play_dr_u7_mean['ee_hybrid_pos_mean_cm'], 3),
        'steady_m10k_playdr_u7_orn_deg': round(play_dr_u7_mean['ee_orn_mean_deg'], 3),
        'u0_pitch_deg': round(u0['pitch_mean_deg'], 2),
        'u0_roll_deg': round(u0['roll_mean_deg'], 2),
        'u0_thigh_sym_rad': round(u0['leg_symmetry_rms_rad']['thigh'], 3),
        'u0_calf_sym_rad': round(u0['leg_symmetry_rms_rad']['calf'], 3),
        'u0_wheel_5s_rot_deg': round(u0['wheel_cum_abs_angle_qdiff_mean_deg'], 3),
        'u6_nodr_wz_mean': round(u6_t['wz_mean_rad_s'], 3),
        'u6_nodr_fz_lt1N': round(u6_t['wheel_fz_lt_1N_rate_mean'], 4),
        'u6_nodr_flips5s': round(u6_t['wheel_sign_flips_per_5s_mean'], 2),
        'u6_playdr_wz_mean': round(u6_dr['wz_mean_rad_s'], 3),
        'u6_playdr_fz_lt1N': round(u6_dr['wheel_fz_lt_1N_rate_mean'], 4),
        'u6_playdr_flips5s': round(u6_dr['wheel_sign_flips_per_5s_mean'], 2),
        'random_3seed_nw': round(random_3seed['non_wheel_contact_rate_scored'], 4),
        'random_3seed_fails': random_3seed['non_timeout_failures_sum'],
        'video_sha256': index['video']['sha256'],
    }, indent=2))


if __name__ == '__main__':
    main()
