#!/usr/bin/env python3
"""Pure-CPU independent replay, Suite B 33-in / 9-out [60,30,40]N envelope grouping,
6-model hip-alignment & 50 Hz turning-smoothness comparison (S1_turn / S2.2_main / Clean_60N /
H043 / H043_KD15 / H043_KD15_Polish), plotting, and lightweight delivery packager for
a2wz1-stage2-clean60n-h043-kd15-polish-4k-20261212."""
import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
ROOT = CODE.parent

from bootstrap.eval_metrics import load_chunks, summarize, validate_raw, vector_stats
from bootstrap.isaaclab_bringup_common import sha256_file, write_json

PLAN_ID = 'a2wz1-stage2-clean60n-h043-kd15-polish-4k-20261212'
DELIVERY_ID = 'a2wz1-stage2-clean60n-h043-kd15-polish-4k-20261212'
BASE_ANCHOR = '3f30690427ed08716ca3339e58224df1e78462bf'
WARMSTART_PATH = '/data/zyf/unifp/runs/a2wz1-stage2-clean60n-h043-kd15-train-a03-t1-2c8b/models/model_8000.pt'
WARMSTART_SHA256 = '612a3f276c2ad18a9a5307ef48a62c304ec3853e45f49a1d4b8a233d06e90df5'
WARMSTART_BYTES = 18879332
KP_NOMINAL = 200.0
WHEEL_ACTION_SCALE = 5.0

OUT_OF_ENVELOPE_SUITE_B_60N = {
    'B29_pass_X_80N',
    'B30_pass_X_100N',
    'B31_pass_Y_60N',
    'B32_pass_Z_m60N',
    'B33_pass_Z_m80N',
    'B35_act_X_100N',
    'B36_act_Z_m60N',
    'B38_eq_park_80N_x',
    'B39_eq_park_100N_x',
}

HISTORICAL_BASELINE_TRACES = {
    'S1_turn': {
        'simdemo60': ROOT / 'runs/a2wz1-gym-turnparity-author-demo-simdemo60-a01/trace.npz',
        'record48': ROOT / 'runs/a2wz1-gym-turnparity-author-demo-record48-a04/trace.npz',
    },
    'S2.2_main': {
        'simdemo60': ROOT / 'runs/a2wz1-stage2p2-simdemo60-a01/trace.npz',
        'record48': ROOT / 'runs/a2wz1-stage2p2-record48-a01/trace.npz',
        'workspace_and_condpose60': ROOT / 'runs/a2wz1-stage2p2-workspace60-a01/trace.npz',
        'force_compliance60n_60': ROOT / 'runs/a2wz1-stage2p2-force100n60-a01/trace.npz',
    },
    'Clean_60N': {
        'simdemo60': ROOT / 'runs/a2wz1-stage2-clean60n-video-simdemo60-a01/trace.npz',
        'record48': ROOT / 'runs/a2wz1-stage2-clean60n-record48-a01/trace.npz',
        'workspace_and_condpose60': ROOT / 'runs/a2wz1-stage2-clean60n-video-ws60-a01/trace.npz',
        'force_compliance60n_60': ROOT / 'runs/a2wz1-stage2-clean60n-video-f60n60-a01/trace.npz',
    },
    'H043': {
        'simdemo60': ROOT / 'runs/a2wz1-stage2-clean60n-h043-video-simdemo60-a01/trace.npz',
        'record48': ROOT / 'runs/a2wz1-stage2-clean60n-h043-record48-a01/trace.npz',
        'workspace_and_condpose60': ROOT / 'runs/a2wz1-stage2-clean60n-h043-video-ws60-a01/trace.npz',
        'force_compliance60n_60': ROOT / 'runs/a2wz1-stage2-clean60n-h043-video-f60n60-a01/trace.npz',
    },
    'H043_KD15': {
        'simdemo60': ROOT / 'runs/a2wz1-stage2-clean60n-h043-kd15-video-simdemo60-a01/trace.npz',
        'record48': ROOT / 'runs/a2wz1-stage2-clean60n-h043-kd15-record48-a01/trace.npz',
        'workspace_and_condpose60': ROOT / 'runs/a2wz1-stage2-clean60n-h043-kd15-video-ws60-a01/trace.npz',
        'force_compliance60n_60': ROOT / 'runs/a2wz1-stage2-clean60n-h043-kd15-video-f60n60-a01/trace.npz',
    },
}

TURNING_SEGMENTS = {
    'simdemo60': [
        ('P1_park_5_10s', 5.0, 10.0),
        ('P5_turn_25p5_30s', 25.5, 30.0),
        ('P8_neg_47_49s', 47.0, 49.0),
        ('P8_pos_51_53s', 51.0, 53.0),
        ('full_0_60s', 0.0, 60.0),
    ],
    'record48': [
        ('P0_fwd_0_8s', 0.0, 8.0),
        ('P3_turnPos_24_32s', 24.0, 32.0),
        ('P4_turnNeg_32_40s', 32.0, 40.0),
        ('P5_fwdSideTurn_40_48s', 40.0, 48.0),
        ('full_0_48s', 0.0, 48.0),
    ],
    'workspace_and_condpose60': [
        ('P0_highz_0_7s', 0.0, 7.0),
        ('P3_lowz_23_30s', 23.0, 30.0),
        ('P6_eq60N_44_53s', 44.0, 53.0),
        ('full_0_60s', 0.0, 60.0),
    ],
    'force_compliance60n_60': [
        ('P2_pass_30_60N_13_21s', 13.0, 21.0),
        ('P5_eq_40_60N_37_45s', 37.0, 45.0),
        ('P6_roll_30N_grip_45_53s', 45.0, 53.0),
        ('full_0_60s', 0.0, 60.0),
    ],
}


def _read_json(p: Path):
    return json.loads(p.read_text())


def _mean_sd(vals):
    clean = [float(v) for v in vals if v is not None]
    if not clean:
        return None, None
    arr = np.asarray(clean, dtype=np.float64)
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return float(arr.mean()), sd


def _collect_run_artifacts(run_dir: Path, include_models=False):
    arts = {}
    for p in sorted(run_dir.iterdir()):
        if p.is_file():
            arts[p.name] = {'path': str(p), 'bytes': int(p.stat().st_size), 'sha256': sha256_file(p)}
    if include_models and (run_dir / 'models').is_dir():
        for p in sorted((run_dir / 'models').iterdir()):
            if p.is_file():
                arts['models/' + p.name] = {'path': str(p), 'bytes': int(p.stat().st_size), 'sha256': sha256_file(p)}
    return arts


def _yaw_from_wxyz_np(q_wxyz):
    w, x, y, z = q_wxyz[..., 0], q_wxyz[..., 1], q_wxyz[..., 2], q_wxyz[..., 3]
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _compute_hip_alignment_metrics(d):
    """Compute full-trajectory hip alignment & lateral wheel-track metrics on env 0."""
    hp_deg = np.degrees(d['hip_q'][:, 0, :].astype(np.float64))  # [FR, FL, RR, RL]
    fr, fl, rr, rl = hp_deg[:, 0], hp_deg[:, 1], hp_deg[:, 2], hp_deg[:, 3]
    fr_fl_sum = fr + fl
    rr_rl_sum = rr + rl

    fl_y_min, fl_y_mean, fr_y_max, fr_y_mean = None, None, None, None
    wp_key = 'wheel_pos_w' if 'wheel_pos_w' in d.files else ('wheel_position' if 'wheel_position' in d.files else None)
    if wp_key is not None and 'root_pos' in d.files and 'root_quat' in d.files:
        root_p = d['root_pos'][:, 0, :].astype(np.float64)
        root_q = d['root_quat'][:, 0, :].astype(np.float64)
        wp = d[wp_key][:, 0, :, :].astype(np.float64)
        yaw = _yaw_from_wxyz_np(root_q)
        cy = np.cos(yaw)[:, None]
        sy = np.sin(yaw)[:, None]
        dxy = wp[:, :, :2] - root_p[:, None, :2]
        wy_yaw = -dxy[:, :, 0] * sy + dxy[:, :, 1] * cy
        fl_y_min = round(float(wy_yaw[:, 1].min()), 4)
        fl_y_mean = round(float(wy_yaw[:, 1].mean()), 4)
        fr_y_max = round(float(wy_yaw[:, 0].max()), 4)
        fr_y_mean = round(float(wy_yaw[:, 0].mean()), 4)

    return {
        'steps': int(len(fl)),
        'hip_mean_deg_FR_FL_RR_RL': [round(float(hp_deg[:, i].mean()), 2) for i in range(4)],
        'hip_min_deg_FR_FL_RR_RL': [round(float(hp_deg[:, i].min()), 2) for i in range(4)],
        'hip_max_deg_FR_FL_RR_RL': [round(float(hp_deg[:, i].max()), 2) for i in range(4)],
        'FL_hip_mean_deg': round(float(fl.mean()), 2),
        'FL_hip_min_deg': round(float(fl.min()), 2),
        'FL_hip_lt_m8_pct': round(float((fl < -8.0).mean() * 100.0), 2),
        'FL_y_min_m': fl_y_min,
        'FL_y_mean_m': fl_y_mean,
        'FR_y_max_m': fr_y_max,
        'FR_y_mean_m': fr_y_mean,
        'FR_plus_FL_mean_deg': round(float(fr_fl_sum.mean()), 2),
        'FR_plus_FL_abs_mean_deg': round(float(np.abs(fr_fl_sum).mean()), 2),
        'FR_plus_FL_abs_max_deg': round(float(np.abs(fr_fl_sum).max()), 2),
        'RR_plus_RL_abs_mean_deg': round(float(np.abs(rr_rl_sum).mean()), 2),
    }


def _compute_50hz_segment_metrics(d, t0, t1, dt=0.02):
    """Compute exact 50 Hz wheel-posture, wheelbase, Fz_RL range, RL flips & turning-smoothness metrics on env 0."""
    n_total = int(d['thigh_q'].shape[0])
    s0 = max(0, min(int(round(t0 / dt)), n_total - 2))
    s1 = max(s0 + 2, min(int(round(t1 / dt)), n_total))
    sl = slice(s0, s1)

    lv = d['base_lin_vel_b'][sl, 0, :].astype(np.float64)
    av = d['base_ang_vel_b'][sl, 0, :].astype(np.float64)
    rp = d['roll_pitch_deg'][sl, 0, :].astype(np.float64)
    h = d['base_rel_height'][sl, 0].astype(np.float64)
    th = d['thigh_q'][sl, 0, :].astype(np.float64)
    cf = d['calf_q'][sl, 0, :].astype(np.float64)
    wt = d['wheel_target'][sl, 0, :].astype(np.float64)
    wdq = d['wheel_dq'][sl, 0, :].astype(np.float64)
    wtau = d['wheel_torque'][sl, 0, :].astype(np.float64)
    wc = d['wheel_contact_w'][sl, 0, :, :].astype(np.float64)
    nwc = (d['non_wheel_contact_count'][sl, 0] > 0.5)

    wb_mean, wb_min, wb_max, rear_x_mean = None, None, None, None
    wp_key = 'wheel_pos_w' if 'wheel_pos_w' in d.files else ('wheel_position' if 'wheel_position' in d.files else None)
    if wp_key is not None and 'root_pos' in d.files and 'root_quat' in d.files:
        root_p = d['root_pos'][sl, 0, :].astype(np.float64)
        root_q = d['root_quat'][sl, 0, :].astype(np.float64)
        wp = d[wp_key][sl, 0, :, :].astype(np.float64)
        yaw = _yaw_from_wxyz_np(root_q)
        cy = np.cos(yaw)[:, None]
        sy = np.sin(yaw)[:, None]
        dxy = wp[:, :, :2] - root_p[:, None, :2]
        wx_yaw = dxy[:, :, 0] * cy + dxy[:, :, 1] * sy
        wb = 0.5 * (wx_yaw[:, 0] + wx_yaw[:, 1]) - 0.5 * (wx_yaw[:, 2] + wx_yaw[:, 3])
        wb_mean = round(float(wb.mean()), 4)
        wb_min = round(float(wb.min()), 4)
        wb_max = round(float(wb.max()), 4)
        rear_x_mean = round(float(wx_yaw[:, 2:4].mean()), 4)

    vx, vy = lv[:, 0], lv[:, 1]
    wy, wz = av[:, 1], av[:, 2]

    dvx_dt = float(np.sqrt(np.mean((np.diff(vx) / dt) ** 2))) if len(vx) > 1 else 0.0
    vy_sd = float(np.std(vy))
    wy_rms = float(np.sqrt(np.mean(wy ** 2)))

    wy_ac = wy - np.mean(wy)
    n_fft = len(wy_ac)
    freqs = np.fft.rfftfreq(n_fft, d=dt)
    amps = (2.0 / max(n_fft, 1)) * np.abs(np.fft.rfft(wy_ac))
    band_m = (freqs >= 5.0) & (freqs <= 12.0)
    if bool(band_m.any()):
        b_freqs = freqs[band_m]
        b_amps = amps[band_m]
        pk_i = int(np.argmax(b_amps))
        wy_pk_hz = float(b_freqs[pk_i])
        wy_pk_amp = float(b_amps[pk_i])
    else:
        wy_pk_hz, wy_pk_amp = 0.0, 0.0

    dwt = np.diff(wt, axis=0)
    arw_det = float(np.mean(np.sum((dwt / WHEEL_ACTION_SCALE) ** 2, axis=-1))) if len(dwt) > 0 else 0.0
    wtgt_ac = float(np.sqrt(np.mean((dwt / dt) ** 2))) if len(dwt) > 0 else 0.0
    dwdq = np.diff(wdq, axis=0)
    wdq_ac = float(np.sqrt(np.mean((dwdq / dt) ** 2))) if len(dwdq) > 0 else 0.0
    rl_flips = int(np.sum((wdq[:-1, 3] * wdq[1:, 3]) < 0.0)) if len(wdq) > 1 else 0

    roll = rp[:, 0]
    pitch = rp[:, 1]
    rcf_stop_pct = float((cf[:, 2:4] > -0.56).mean() * 100.0)
    dth_fr_fl = float(np.degrees(np.abs(th[:, 0] - th[:, 1])).mean())
    th_lt0_pct = float((th[:, 0:2] < 0.0).mean() * 100.0)
    all_fz = wc[:, :, 2]
    rear_fz = wc[:, 2:4, 2]
    fz_rl = wc[:, 3, 2]
    feet_contact_pct = float((all_fz > 5.0).mean() * 100.0)
    rear_air_pct = float((rear_fz < 5.0).mean() * 100.0)
    tau_mean = [round(float(wtau[:, i].mean()), 2) for i in range(4)]

    return {
        'steps': int(s1 - s0),
        't_range_s': [t0, t1],
        'wb_mean_m': wb_mean,
        'wb_min_m': wb_min,
        'wb_max_m': wb_max,
        'rear_x_yaw_mean_m': rear_x_mean,
        'vx_avg': round(float(vx.mean()), 3),
        'wz_avg': round(float(wz.mean()), 3),
        'dvx_dt': round(dvx_dt, 3),
        'vy_sd': round(vy_sd, 4),
        'wy_rms': round(wy_rms, 4),
        'wy_5_12hz_peak_hz': round(wy_pk_hz, 2),
        'wy_5_12hz_peak_amp': round(wy_pk_amp, 4),
        'Fz_RL_min_N': round(float(fz_rl.min()), 1),
        'Fz_RL_max_N': round(float(fz_rl.max()), 1),
        'Fz_RL_range_N': round(float(fz_rl.max() - fz_rl.min()), 1),
        'RL_flips': rl_flips,
        'arW_det': round(arw_det, 4),
        'wtgt_ac': round(wtgt_ac, 2),
        'wdq_ac': round(wdq_ac, 2),
        'pitch_mean_deg': round(float(pitch.mean()), 2),
        'roll_abs_p95_deg': round(float(np.percentile(np.abs(roll), 95)), 2),
        'roll_abs_max_deg': round(float(np.abs(roll).max()), 2),
        'h_mean_m': round(float(h.mean()), 4),
        'h_min_m': round(float(h.min()), 4),
        'rcfStop_pct': round(rcf_stop_pct, 2),
        'dFR_FL_deg': round(dth_fr_fl, 2),
        'th_lt0_pct': round(th_lt0_pct, 2),
        'feet_contact_fz_gt5_pct': round(feet_contact_pct, 2),
        'rear_air_fz_lt5_pct': round(rear_air_pct, 2),
        'nwc_pct': round(float(nwc.mean() * 100.0), 4),
        'tau_mean_FR_FL_RR_RL': tau_mean,
    }


def _build_6model_comparisons(new_traces_by_traj):
    all_models = dict(HISTORICAL_BASELINE_TRACES)
    all_models['H043_KD15_Polish'] = new_traces_by_traj
    turning_table = {}
    hip_table = {}
    for traj_name, segs in TURNING_SEGMENTS.items():
        turning_table[traj_name] = {}
        hip_table[traj_name] = {}
        for mname, tmap in all_models.items():
            tp = tmap.get(traj_name)
            if tp is None or not Path(tp).is_file():
                continue
            d = np.load(tp, allow_pickle=False)
            m_res = {'trace_path': str(tp)}
            for seg_name, t0, t1 in segs:
                m_res[seg_name] = _compute_50hz_segment_metrics(d, t0, t1)
            turning_table[traj_name][mname] = m_res
            hip_res = _compute_hip_alignment_metrics(d)
            hip_res['trace_path'] = str(tp)
            hip_table[traj_name][mname] = hip_res
            d.close()
    return turning_table, hip_table


def _plot_training_health(train_records, out_png: Path):
    if not train_records:
        return
    u = np.array([r['update'] for r in train_records], dtype=np.float64)
    rew = np.clip(np.array([r['mean_reward'] for r in train_records], dtype=np.float64), -0.5, 0.8)
    ee = np.clip(np.array([r['ee_err_cm'] for r in train_records], dtype=np.float64), 0.0, 25.0)
    h = np.array([r['mean_height_m'] for r in train_records], dtype=np.float64)
    h_lt40 = np.array([r.get('height_lt_0p40_frac', 0.0) for r in train_records], dtype=np.float64) * 100.0
    h_lt35 = np.array([r.get('height_lt_0p35_frac', 0.0) for r in train_records], dtype=np.float64) * 100.0
    fl_mean = np.array([r.get('fl_hip_mean_deg', np.nan) for r in train_records], dtype=np.float64)
    fl_lt8 = np.array([r.get('fl_hip_lt_m8_frac', np.nan) for r in train_records], dtype=np.float64) * 100.0
    hmir = np.array([r.get('hip_front_mirror_deg', np.nan) for r in train_records], dtype=np.float64)
    p_hi = np.array([r['pitch_highz_unloaded_deg'] if r.get('pitch_highz_unloaded_deg') is not None else np.nan for r in train_records], dtype=np.float64)
    p_mid = np.array([r['pitch_midz_unloaded_deg'] if r.get('pitch_midz_unloaded_deg') is not None else np.nan for r in train_records], dtype=np.float64)
    p_lo = np.array([r['pitch_low_or_heavy_deg'] if r.get('pitch_low_or_heavy_deg') is not None else np.nan for r in train_records], dtype=np.float64)
    r_p95 = np.array([r.get('roll_abs_p95_deg', np.nan) for r in train_records], dtype=np.float64)
    avxy = np.array([r.get('ang_vel_xy_rms', np.nan) for r in train_records], dtype=np.float64)
    nw = np.array([r['non_wheel_contact_rate'] for r in train_records], dtype=np.float64) * 100.0
    estf = np.clip(np.array([r['est_f_ee_rmse_N'] for r in train_records], dtype=np.float64), 0.0, 40.0)
    estv = np.clip(np.array([r['est_v_base_rmse_m_s'] for r in train_records], dtype=np.float64), 0.0, 0.3)
    kl = np.clip(np.array([r['mean_kl'] for r in train_records], dtype=np.float64), 0.0, 0.25)
    lr = np.array([r['learning_rate'] for r in train_records], dtype=np.float64)
    ent = np.array([r['mean_entropy'] for r in train_records], dtype=np.float64)
    lstd_max = np.array([r['log_std_max'] for r in train_records], dtype=np.float64)
    fc_pct = np.array([r.get('feet_contact_frac', np.nan) for r in train_records], dtype=np.float64) * 100.0
    wacc_rms = np.array([r.get('wheel_acc_rms', np.nan) for r in train_records], dtype=np.float64)
    std_w = np.array([r.get('std_wheel_mean', np.nan) for r in train_records], dtype=np.float64)
    std_l = np.array([r.get('std_leg_mean', np.nan) for r in train_records], dtype=np.float64)
    std_a = np.array([r.get('std_arm_mean', np.nan) for r in train_records], dtype=np.float64)

    fig, axes = plt.subplots(3, 4, figsize=(19.2, 11.4), dpi=140)
    fig.suptitle(
        'Stage 2 Clean 60N H043 KD15 Polish 4K Health (Warm-Start KD15 M8K; 6 Existing Reward Tweaks, kd_wheel=1.5)',
        fontsize=11.5, fontweight='bold',
    )

    def _marks(ax):
        ax.axvline(200, color='#888888', linestyle='--', linewidth=0.9)
        ax.axvline(3500, color='#9467bd', linestyle='-.', linewidth=0.9)
        ax.grid(True, alpha=0.3)

    ax = axes[0, 0]
    ax.plot(u, rew, color='#1f77b4', linewidth=1.0)
    _marks(ax)
    ax.set_title('Mean Step Reward')
    ax.set_xlabel('Update')

    ax = axes[0, 1]
    ax.plot(u, ee, color='#2ca02c', linewidth=1.0)
    _marks(ax)
    ax.set_title('EE Target Error (cm)')
    ax.set_xlabel('Update')

    ax = axes[0, 2]
    ax.plot(u, h, color='#2ca02c', linewidth=1.1, label='h_mean (m)')
    ax.axhline(0.43, color='#000000', linestyle=':', linewidth=1.0, label='target 0.43m')
    ax.axhline(0.37, color='#d62728', linestyle='--', linewidth=0.8, label='guard 0.37m')
    ax2 = ax.twinx()
    ax2.plot(u, h_lt40, color='#ff7f0e', linewidth=0.8, alpha=0.65, label='h<0.40m (%)')
    ax2.plot(u, h_lt35, color='#d62728', linewidth=0.9, alpha=0.9, label='h<0.35m (%)')
    _marks(ax)
    ax.set_title('Base Height (m) & h<0.40/0.35m (%)')
    ax.set_xlabel('Update')
    ax.legend(fontsize=6.5, loc='lower left')

    ax = axes[0, 3]
    ax.plot(u, fl_mean, color='#1f77b4', linewidth=1.1, label='FL_hip mean (deg)')
    ax.plot(u, hmir, color='#2ca02c', linewidth=1.0, label='|FR+FL| mean (deg)')
    ax.axhline(0.0, color='#000000', linestyle=':', linewidth=0.8)
    ax2 = ax.twinx()
    ax2.plot(u, fl_lt8, color='#d62728', linewidth=0.9, alpha=0.85, label='FL<-8deg (%)')
    _marks(ax)
    ax.set_title('Front-Left Hip Alignment & |FR+FL| (deg)')
    ax.set_xlabel('Update')
    ax.legend(fontsize=6.5, loc='best')

    ax = axes[1, 0]
    ax.plot(u, p_hi, color='#1f77b4', linewidth=1.1, label='Pitch High-Z 0N')
    ax.plot(u, p_mid, color='#17becf', linewidth=0.9, label='Pitch Mid-Z 0N')
    ax.plot(u, p_lo, color='#ff7f0e', linewidth=0.9, label='Pitch Low-Z/Heavy')
    ax.plot(u, r_p95, color='#d62728', linewidth=0.9, label='|Roll| p95')
    _marks(ax)
    ax.set_title('Conditioned Pitch & |Roll| p95 (deg)')
    ax.set_xlabel('Update')
    ax.legend(fontsize=6.5, loc='best')

    ax = axes[1, 1]
    ax.plot(u, avxy, color='#9467bd', linewidth=1.1, label='ang_vel_xy RMS (rad/s)')
    _marks(ax)
    ax.set_title('Base Roll/Pitch Rate RMS (rad/s)')
    ax.set_xlabel('Update')
    ax.legend(fontsize=6.5, loc='upper right')

    ax = axes[1, 2]
    ax.plot(u, nw, color='#d62728', linewidth=1.0, label='NWC (%)')
    ax.axhline(1.0, color='#000000', linestyle='--', linewidth=0.8, label='guard 1.0%')
    _marks(ax)
    ax.set_title('Non-Wheel Contact (%)')
    ax.set_xlabel('Update')
    ax.legend(fontsize=6.5, loc='upper right')

    ax = axes[1, 3]
    ax.plot(u, estf, color='#8c564b', linewidth=1.0, label='Est F_ee RMSE (N)')
    ax2 = ax.twinx()
    ax2.plot(u, estv, color='#17becf', linewidth=0.9, alpha=0.8, label='Est v_base RMSE (m/s)')
    _marks(ax)
    ax.set_title('Estimator RMSE (N / m/s)')
    ax.set_xlabel('Update')

    ax = axes[2, 0]
    ax.plot(u, kl, color='#e377c2', linewidth=1.0)
    ax2 = ax.twinx()
    ax2.plot(u, lr, color='#1f77b4', linewidth=0.9, alpha=0.85)
    ax2.set_yscale('log')
    _marks(ax)
    ax.set_title('PPO KL & Adaptive LR')
    ax.set_xlabel('Update')

    ax = axes[2, 1]
    ax.plot(u, ent, color='#9467bd', linewidth=1.1, label='Mean Entropy')
    ax2 = ax.twinx()
    ax2.plot(u, lstd_max, color='#d62728', linewidth=1.0, label='log_std_max')
    ax2.axhline(-0.70, color='#000000', linestyle=':', linewidth=1.0)
    _marks(ax)
    ax.set_title('Annealed Entropy & log_std_max (-0.70 cap)')
    ax.set_xlabel('Update')
    ax.legend(fontsize=6.5, loc='upper right')

    ax = axes[2, 2]
    ax.plot(u, std_l, color='#1f77b4', linewidth=1.0, label='std_leg')
    ax.plot(u, std_a, color='#ff7f0e', linewidth=1.0, label='std_arm')
    ax.plot(u, std_w, color='#2ca02c', linewidth=1.2, label='std_wheel')
    _marks(ax)
    ax.set_title('Policy Std (Leg / Arm / Wheel)')
    ax.set_xlabel('Update')
    ax.legend(fontsize=6.5, loc='best')

    ax = axes[2, 3]
    ax.plot(u, fc_pct, color='#2ca02c', linewidth=1.1, label='feet_contact (%)')
    ax2 = ax.twinx()
    ax2.plot(u, wacc_rms, color='#d62728', linewidth=0.9, alpha=0.85, label='wheel_acc RMS')
    _marks(ax)
    ax.set_title('4-Wheel Contact (%) & Wheel Acc RMS (rad/s^2)')
    ax.set_xlabel('Update')
    ax.legend(fontsize=6.5, loc='lower left')

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png)
    plt.close(fig)


def _pitch_stats(vals):
    if len(vals) == 0:
        return {'n': 0}
    a = np.asarray(vals, dtype=np.float64)
    return {
        'n': int(len(a)),
        'mean_deg': round(float(a.mean()), 2),
        'p10_deg': round(float(np.percentile(a, 10)), 2),
        'p50_deg': round(float(np.percentile(a, 50)), 2),
        'p90_deg': round(float(np.percentile(a, 90)), 2),
        'abs_lt_5deg_pct': round(float((np.abs(a) < 5.0).mean() * 100.0), 2),
        'abs_lt_10deg_pct': round(float((np.abs(a) < 10.0).mean() * 100.0), 2),
    }


def _compute_steady_mask(ee_tgt_h, main_mask, settle_steps=50):
    t_len, nenv = ee_tgt_h.shape[0], ee_tgt_h.shape[1]
    steady = np.ones((t_len, nenv), dtype=bool)
    diff = np.linalg.norm(ee_tgt_h[1:] - ee_tgt_h[:-1], axis=-1) > 0.02
    jumps = np.vstack([np.ones((1, nenv), dtype=bool), diff])
    for e in range(nenv):
        j_idx = np.where(jumps[:, e])[0]
        for j in j_idx:
            steady[j:min(j + settle_steps, t_len), e] = False
    return main_mask & steady


def _audit_trace_posture_full(trace_path: Path, slice_seconds=None):
    d = np.load(trace_path, allow_pickle=False)
    th = d['thigh_q'][:, 0, :]
    cf = d['calf_q'][:, 0, :]
    hp = d['hip_q'][:, 0, :]
    h = d['base_rel_height'][:, 0]
    root_p = d['root_pos'][:, 0, :]
    root_q = d['root_quat'][:, 0, :]
    wp = d['wheel_pos_w'][:, 0, :, :]
    wc = d['wheel_contact_w'][:, 0, :, :]
    ee_g = d['ee_goal_hybrid_pos'][:, 0, :]
    ee_err_cm = d['ee_target_hybrid_cm'][:, 0]
    fe = d['f_ext_local'][:, 0, :]
    fh = d['est_f_ee_local'][:, 0, :]
    fc = d['f_cmd_local'][:, 0, :]
    vc = d['vel_command'][:, 0, :]
    nwc = (d['non_wheel_contact_count'][:, 0] > 0.5)
    roll = d['roll_pitch_deg'][:, 0, 0]
    pitch = d['roll_pitch_deg'][:, 0, 1]

    yaw = _yaw_from_wxyz_np(root_q)
    cy = np.cos(yaw)[:, None]
    sy = np.sin(yaw)[:, None]
    dxy = wp[:, :, :2] - root_p[:, None, :2]
    wx_yaw = dxy[:, :, 0] * cy + dxy[:, :, 1] * sy
    wy_yaw = -dxy[:, :, 0] * sy + dxy[:, :, 1] * cy
    wb = 0.5 * (wx_yaw[:, 0] + wx_yaw[:, 1]) - 0.5 * (wx_yaw[:, 2] + wx_yaw[:, 3])
    rr_wx, rl_wx = wx_yaw[:, 2], wx_yaw[:, 3]
    rear_wx = wx_yaw[:, 2:4]

    rr_cf, rl_cf = cf[:, 2], cf[:, 3]
    rear_cf = cf[:, 2:4]
    rear_cf_stop = (rear_cf > -0.56)

    w_norm = np.linalg.norm(wc, axis=-1)
    rear_unload_rr = (w_norm[:, 2] <= 1.0)
    rear_unload_rl = (w_norm[:, 3] <= 1.0)
    rear_fz_lt5_pct = float((wc[:, 2:4, 2] < 5.0).mean() * 100.0)
    feet_contact_gt5_pct = float((wc[:, :, 2] > 5.0).mean() * 100.0)

    fr_th, fl_th, rr_th, rl_th = th[:, 0], th[:, 1], th[:, 2], th[:, 3]
    fr_cf, fl_cf = cf[:, 0], cf[:, 1]
    dth_front = np.degrees(np.abs(fr_th - fl_th))
    dth_rear = np.degrees(np.abs(rr_th - rl_th))
    dcf_front = np.degrees(np.abs(fr_cf - fl_cf))
    hip_f_mir = np.degrees(np.abs(hp[:, 0] + hp[:, 1]))
    hip_r_mir = np.degrees(np.abs(hp[:, 2] + hp[:, 3]))
    fl_hip_deg = np.degrees(hp[:, 1])

    ctr_m = (np.abs(ee_g[:, 1]) < 0.05) & (np.abs(fe[:, 1]) < 2.0) & (np.abs(fc[:, 1]) < 2.0) & (np.abs(vc[:, 2]) < 0.05)
    off_m = ~ctr_m

    def _sub(mask):
        if not bool(mask.any()):
            return {'n': 0}
        return {
            'n': int(mask.sum()),
            'front_thigh_abs_diff_deg_mean': round(float(dth_front[mask].mean()), 2),
            'front_thigh_abs_diff_deg_max': round(float(dth_front[mask].max()), 2),
            'rear_thigh_abs_diff_deg_mean': round(float(dth_rear[mask].mean()), 2),
            'front_calf_abs_diff_deg_mean': round(float(dcf_front[mask].mean()), 2),
            'hip_front_mirror_deg_mean': round(float(hip_f_mir[mask].mean()), 2),
            'hip_rear_mirror_deg_mean': round(float(hip_r_mir[mask].mean()), 2),
        }

    out = {
        'steps': int(len(fr_th)),
        'wheelbase_mean_m': round(float(wb.mean()), 4),
        'wheelbase_min_m': round(float(wb.min()), 4),
        'wheelbase_max_m': round(float(wb.max()), 4),
        'FL_hip_mean_deg': round(float(fl_hip_deg.mean()), 2),
        'FL_hip_min_deg': round(float(fl_hip_deg.min()), 2),
        'FL_hip_lt_m8_pct': round(float((fl_hip_deg < -8.0).mean() * 100.0), 2),
        'FL_y_min_m': round(float(wy_yaw[:, 1].min()), 4),
        'height_mean_m': round(float(h.mean()), 4),
        'height_min_m': round(float(h.min()), 4),
        'height_p05_m': round(float(np.percentile(h, 5)), 4),
        'height_lt_0p40_pct': round(float((h < 0.40).mean() * 100.0), 2),
        'height_lt_0p35_pct': round(float((h < 0.35).mean() * 100.0), 2),
        'RR_RL_wheel_x_yaw_min_m': [round(float(rr_wx.min()), 3), round(float(rl_wx.min()), 3)],
        'RR_RL_wheel_x_yaw_mean_m': [round(float(rr_wx.mean()), 3), round(float(rl_wx.mean()), 3)],
        'rear_wheel_x_yaw_min_m': round(float(rear_wx.min()), 3),
        'rear_wheel_x_lt_m0p42_pct': round(float((rear_wx < -0.42).mean() * 100.0), 2),
        'RR_RL_calf_mean_rad': [round(float(rr_cf.mean()), 3), round(float(rl_cf.mean()), 3)],
        'RR_RL_calf_max_rad': [round(float(rr_cf.max()), 3), round(float(rl_cf.max()), 3)],
        'rear_calf_at_stop_pct': round(float(rear_cf_stop.mean() * 100.0), 2),
        'roll_abs_p95_deg': round(float(np.percentile(np.abs(roll), 95)), 2),
        'roll_abs_max_deg': round(float(np.abs(roll).max()), 2),
        'pitch_mean_deg': round(float(pitch.mean()), 2),
        'FR_thigh_min_mean_max_rad': [round(float(fr_th.min()), 3), round(float(fr_th.mean()), 3), round(float(fr_th.max()), 3)],
        'FL_thigh_min_mean_max_rad': [round(float(fl_th.min()), 3), round(float(fl_th.mean()), 3), round(float(fl_th.max()), 3)],
        'frac_th_lt_0_FR_FL_pct': [round(float((fr_th < 0.0).mean() * 100.0), 2), round(float((fl_th < 0.0).mean() * 100.0), 2)],
        'frac_th_lt_0p45_FR_FL_pct': [round(float((fr_th < 0.45).mean() * 100.0), 2), round(float((fl_th < 0.45).mean() * 100.0), 2)],
        'feet_contact_fz_gt5_pct': round(feet_contact_gt5_pct, 2),
        'rear_air_fz_lt5_pct': round(rear_fz_lt5_pct, 2),
        'rear_wheel_unload_RR_RL_pct': [round(float(rear_unload_rr.mean() * 100.0), 2), round(float(rear_unload_rl.mean() * 100.0), 2)],
        'non_wheel_contact_rate': round(float(nwc.mean()), 5),
        'all_steps': _sub(np.ones(len(fr_th), dtype=bool)),
        'centered_steps': _sub(ctr_m),
        'offcenter_or_turning_steps': _sub(off_m),
    }

    if slice_seconds:
        slices = {}
        for t_s in slice_seconds:
            idx = min(max(int(round(t_s / 0.02)), 0), len(fr_th) - 1)
            slices['t_%02ds' % int(t_s)] = {
                'step': idx,
                'time_s': round(float(d['time'][idx]), 2),
                'wheelbase_m': round(float(wb[idx]), 3),
                'hip_deg_FR_FL_RR_RL': [round(float(np.degrees(hp[idx, j])), 2) for j in range(4)],
                'FL_y_m': round(float(wy_yaw[idx, 1]), 3),
                'ee_goal_xyz': [round(float(x), 3) for x in ee_g[idx]],
                'ee_tgt_err_cm': round(float(ee_err_cm[idx]), 2),
                'f_ext_local_xyz': [round(float(x), 1) for x in fe[idx]],
                'f_hat_local_xyz': [round(float(x), 1) for x in fh[idx]],
                'f_cmd_local_xyz': [round(float(x), 1) for x in fc[idx]],
                'height_m': round(float(h[idx]), 3),
                'RR_RL_wheel_x_yaw_m': [round(float(rr_wx[idx]), 3), round(float(rl_wx[idx]), 3)],
                'RR_RL_calf_rad': [round(float(rr_cf[idx]), 3), round(float(rl_cf[idx]), 3)],
                'roll_deg': round(float(roll[idx]), 2),
                'pitch_deg': round(float(pitch[idx]), 2),
                'FR_FL_thigh_rad': [round(float(fr_th[idx]), 3), round(float(fl_th[idx]), 3)],
                'FR_FL_thigh_diff_deg': round(float(np.degrees(fr_th[idx] - fl_th[idx])), 2),
                'hip_front_mirror_deg': round(float(hip_f_mir[idx]), 2),
                'rear_wheel_unload_RR_RL': [bool(rear_unload_rr[idx]), bool(rear_unload_rl[idx])],
                'non_wheel_contact': bool(nwc[idx]),
            }
        out['slices'] = slices
    d.close()
    return out


def _group_suite_b(sb_json):
    in_env = {}
    out_env = {}
    for k, v in sb_json['regimes'].items():
        if k in OUT_OF_ENVELOPE_SUITE_B_60N:
            out_env[k] = v
        else:
            in_env[k] = v
    assert len(in_env) == 33 and len(out_env) == 9, (len(in_env), len(out_env))

    def _agg(sub):
        vals = list(sub.values())
        h_vals = [x['height_mean_m'] for x in vals if x.get('height_mean_m') is not None]
        h_mins = [x['height_min_m'] for x in vals if x.get('height_min_m') is not None]
        return {
            'count': len(vals),
            'fails_non_timeout_total': int(sum(x['fails_non_timeout'] for x in vals)),
            'est_f_rmse_mean_N': round(float(np.mean([x['est_f_rmse_N'] for x in vals])), 3) if vals else None,
            'est_f_mean_l2_mean_N': round(float(np.mean([x['est_f_mean_l2_N'] for x in vals])), 3) if vals else None,
            'ee_offset_internal_mean_mm': round(float(np.mean([x['ee_offset_internal_world_rmse_m'] for x in vals]) * 1000.0), 2) if vals else None,
            'ee_offset_world_mean_mm': round(float(np.mean([x['ee_offset_world_rmse_m'] for x in vals]) * 1000.0), 2) if vals else None,
            'max_non_wheel_contact_rate': round(float(max(x['non_wheel_contact_rate'] for x in vals)), 5) if vals else None,
            'height_mean_m': round(float(np.mean(h_vals)), 4) if h_vals else None,
            'height_min_m': round(float(min(h_mins)), 4) if h_mins else None,
        }

    return {
        'in_envelope_summary': _agg(in_env),
        'out_of_envelope_stress_summary': _agg(out_env),
        'in_envelope_regimes': list(in_env.keys()),
        'out_of_envelope_stress_regimes': list(out_env.keys()),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--train-runs', nargs='+', required=True)
    p.add_argument('--suite-a-runs', nargs=6, required=True, help='6 run dirs: noforce s1,2,3 and force s1,2,3')
    p.add_argument('--suite-b-nodr', required=True)
    p.add_argument('--suite-b-playdr', required=True)
    p.add_argument('--record48-run', required=True)
    p.add_argument('--simdemo60-run', required=True)
    p.add_argument('--workspace60-run', required=True)
    p.add_argument('--force60n60-run', required=True)
    p.add_argument('--exec-tag', required=True)
    p.add_argument('--delivery-tag', default='delivery/' + DELIVERY_ID)
    a = p.parse_args()

    delivery_dir = ROOT / 'deliveries' / DELIVERY_ID
    (delivery_dir / 'report/keyframes').mkdir(parents=True, exist_ok=True)
    (delivery_dir / 'video').mkdir(parents=True, exist_ok=True)

    runs_index = {}
    total_gpu_s = 0.0
    train_records_by_u = {}
    final_ckpt_path = None
    final_ckpt_sha = None
    final_ckpt_bytes = None
    spike_updates = []

    # 0. Training runs & health plot
    for tr_str in a.train_runs:
        rd = Path(tr_str).resolve(strict=True)
        st = _read_json(rd / 'status.json')
        ln = _read_json(rd / 'launch.json')
        total_gpu_s += float(st['elapsed_s'])
        if (rd / 'training.jsonl').is_file():
            for line in (rd / 'training.jsonl').read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    u_i = int(rec['update'])
                    train_records_by_u[u_i] = rec
                    if abs(float(rec.get('mean_reward', 0.0))) > 5.0 or float(rec.get('mean_kl', 0.0)) > 1.0 or float(rec.get('est_f_ee_rmse_N', 0.0)) > 100.0:
                        spike_updates.append({
                            'update': u_i,
                            'mean_reward': rec.get('mean_reward'),
                            'mean_kl': rec.get('mean_kl'),
                            'est_f_ee_rmse_N': rec.get('est_f_ee_rmse_N'),
                            'mean_value_loss': rec.get('mean_value_loss'),
                        })
        m4k = rd / 'models/model_4000.pt'
        if m4k.is_file():
            final_ckpt_path = m4k
            final_ckpt_sha = sha256_file(m4k)
            final_ckpt_bytes = int(m4k.stat().st_size)
        runs_index[rd.name] = {
            'suite': 'train',
            'server_run_dir': str(rd),
            'gpu_uuid': ln['gpu_uuid'],
            'reason': st['reason'],
            'exit_code': st['exit_code'],
            'elapsed_s': st['elapsed_s'],
            'peak_gpu_memory_mib': st.get('peak_gpu_memory_mib'),
            'last_completed_updates': st.get('last_completed_updates'),
            'argv': ln['argv'],
            'artifacts': _collect_run_artifacts(rd, include_models=True),
        }

    assert final_ckpt_path is not None, 'Missing final model_4000.pt across train runs!'
    train_records = [train_records_by_u[k] for k in sorted(train_records_by_u)]
    health_png = delivery_dir / 'report/training_health.png'
    _plot_training_health(train_records, health_png)

    milestones = {}
    for mu in (1, 100, 200, 201, 300, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000):
        if mu in train_records_by_u:
            milestones[str(mu)] = train_records_by_u[mu]

    # 1. Independently replay all 6 Suite A runs via verbatim eval_metrics.py
    per_group = {}
    exposure_rows = []
    by_cond = {'noforce': [], 'force': []}

    nf_tgt_h_list, nf_err_w_list, nf_pitch_list, nf_steady_list = [], [], [], []
    f_tgt_z_list, f_dem_list, f_pitch_list = [], [], []
    f_label_list, f_pred_list = [], []

    for r_str in a.suite_a_runs:
        rd = Path(r_str).resolve(strict=True)
        st = _read_json(rd / 'status.json')
        ln = _read_json(rd / 'launch.json')
        m_live = _read_json(rd / 'metrics.json')
        unchanged = _read_json(rd / 'model-unchanged.json')
        assert st['reason'] == 'completed' and st['exit_code'] == 0, rd.name
        assert unchanged['all_unchanged'] is True, rd.name
        assert unchanged['checkpoint_sha256_before'] == final_ckpt_sha, 'Checkpoint SHA256 mismatch in ' + rd.name

        raw = load_chunks(rd)
        val_replay = validate_raw(raw)
        sum_replay = summarize(raw, warmup_steps=250)
        assert sum_replay == m_live['unifp_summary'], 'Replay mismatch for ' + rd.name

        steps = np.asarray(raw['step']).reshape(-1)
        nenv = raw['done'].shape[1]
        main = np.broadcast_to((steps >= 250)[:, None], (len(steps), nenv))
        force_post = np.linalg.norm(raw['force_applied_world_N'], axis=-1) > 1e-6
        force_pre = np.linalg.norm(raw['force_label_yaw_N'], axis=-1) > 1e-6

        extra_replay = dict(m_live['stage2_extra'])
        for ename, err_arr, nz_mask in [
            ('base_vx_m_s', raw['base_lin_vel_body_m_s'][..., 0:1] - raw['command_used'][..., 0:1], force_post),
            ('base_lin_vel_est_m_s', raw['base_lin_vel_pred_m_s'] - raw['base_lin_vel_label_m_s'], force_pre),
            ('ee_offset_internal_world_m', raw['ee_position_world_m'] - raw['ee_internal_offset_target_world_m'], force_post),
            ('ee_offset_hybrid_m', raw['ee_hybrid_m'] - raw['ee_internal_offset_target_hybrid_m'], force_post),
            ('target_gap_unifp_vs_internal_world_m', raw['ee_offset_target_world_m'] - raw['ee_internal_offset_target_world_m'], force_post),
        ]:
            extra_replay[ename] = {
                b: vector_stats(err_arr, main & m)
                for b, m in [('all', np.ones_like(main)), ('zero_external', ~nz_mask), ('nonzero_external', nz_mask)]
            }

        f_lbl = raw['force_label_yaw_N']
        f_prd = raw['force_pred_yaw_N']
        nz_m = main & force_pre
        ext_rms_all = float(sum_replay['exposure']['external_vector_rms_N'])
        ext_rms_nz = float(np.sqrt(np.mean(np.sum(f_lbl[nz_m] ** 2, axis=-1)))) if bool(nz_m.any()) else None
        all_est = sum_replay['metrics']['gripper_force_est_N']['all']['vector_rmse']
        nz_est = sum_replay['metrics']['gripper_force_est_N']['nonzero_external']['vector_rmse']
        extra_replay['normalized_force_est'] = {
            'external_vector_rms_all_N': ext_rms_all,
            'external_vector_rms_nonzero_N': ext_rms_nz,
            'all_rmse_over_ext_rms_all': (float(all_est / ext_rms_all) if (ext_rms_all > 1e-6 and all_est is not None) else None),
            'nonzero_rmse_over_ext_rms_nonzero': (float(nz_est / ext_rms_nz) if (ext_rms_nz and ext_rms_nz > 1e-6 and nz_est is not None) else None),
        }

        cond = m_live['condition']
        seed = int(m_live['seed'])
        total_gpu_s += float(st['elapsed_s'])

        if cond == 'noforce':
            ee_tgt_h = raw['ee_internal_offset_target_hybrid_m']
            err_w_l2 = np.linalg.norm(raw['ee_position_world_m'] - raw['ee_offset_target_world_m'], axis=-1)
            steady_m = _compute_steady_mask(ee_tgt_h, main, settle_steps=50)
            nf_tgt_h_list.append(ee_tgt_h[main])
            nf_err_w_list.append(err_w_l2[main])
            nf_pitch_list.append(raw['pitch_deg'][main])
            nf_steady_list.append(steady_m[main])
        else:
            f_ext_n = np.linalg.norm(raw['force_applied_world_N'], axis=-1)
            f_cmd_n = np.linalg.norm(raw['force_cmd_yaw_N'], axis=-1)
            f_dem = np.maximum(f_ext_n, f_cmd_n)
            f_tgt_z_list.append(raw['ee_internal_offset_target_hybrid_m'][..., 2][main])
            f_dem_list.append(f_dem[main])
            f_pitch_list.append(raw['pitch_deg'][main])
            f_label_list.append(f_lbl[main])
            f_pred_list.append(f_prd[main])

        entry = {
            'run_id': rd.name,
            'condition': cond,
            'seed': seed,
            'elapsed_s': st['elapsed_s'],
            'validation': val_replay,
            'unifp_summary': sum_replay,
            'stage2_extra': extra_replay,
        }
        per_group[rd.name] = entry
        by_cond[cond].append(entry)

        exp = sum_replay['exposure']
        wc = extra_replay['wheel_legged_companion']
        nf_est = extra_replay['normalized_force_est']
        exposure_rows.append({
            'run_id': rd.name,
            'condition': cond,
            'seed': seed,
            'samples_main': exp['samples_main'],
            'external_zero': exp['external_zero'],
            'external_nonzero': exp['external_nonzero'],
            'external_nonzero_pct': round(100.0 * exp['external_nonzero'] / max(exp['samples_main'], 1), 3),
            'command_nonzero': exp['command_nonzero'],
            'both_zero': exp['both_zero'],
            'external_vector_rms_all_N': round(ext_rms_all, 4),
            'external_vector_rms_nonzero_N': round(ext_rms_nz, 4) if ext_rms_nz is not None else '',
            'all_rel_err_pct': round(100.0 * nf_est['all_rmse_over_ext_rms_all'], 2) if nf_est['all_rmse_over_ext_rms_all'] is not None else '',
            'nz_rel_err_matched_pct': round(100.0 * nf_est['nonzero_rmse_over_ext_rms_nonzero'], 2) if nf_est['nonzero_rmse_over_ext_rms_nonzero'] is not None else '',
            'resets_main': sum_replay['resets']['resets_main'],
            'timeout_main': sum_replay['resets']['timeout'],
            'non_timeout_resets_main': extra_replay['non_timeout_resets_main'],
            'height_mean_m': round(wc['height_mean_m'], 4),
            'height_min_m': round(wc['height_min_m'], 4) if wc.get('height_min_m') is not None else '',
            'height_lt_0p40_frac': round(wc['height_lt_0p40_frac'], 5) if wc.get('height_lt_0p40_frac') is not None else '',
            'height_lt_0p35_frac': round(wc['height_lt_0p35_frac'], 5) if wc.get('height_lt_0p35_frac') is not None else '',
            'pitch_mean_deg': round(wc['pitch_mean_deg'], 2),
            'roll_abs_p95_deg': round(wc['roll_abs_p95_deg'], 2) if wc.get('roll_abs_p95_deg') is not None else '',
            'roll_abs_max_deg': round(wc['roll_abs_max_deg'], 2) if wc.get('roll_abs_max_deg') is not None else '',
            'tilt_abs_p95_deg': round(wc['tilt_abs_p95_deg'], 2),
            'tilt_abs_max_deg': round(wc['tilt_abs_max_deg'], 2),
            'non_wheel_contact_rate': round(wc['non_wheel_contact_rate'], 5),
            'dof_acc_arm_rms_mean': round(wc['dof_acc_arm_rms_mean'], 3) if wc.get('dof_acc_arm_rms_mean') is not None else '',
            'front_thigh_min_rad': round(wc['front_thigh_min_rad'], 4) if wc.get('front_thigh_min_rad') is not None else '',
            'front_thigh_lt_0_frac': round(wc['front_thigh_lt_0_frac'], 5) if wc.get('front_thigh_lt_0_frac') is not None else '',
            'front_thigh_abs_diff_deg_mean': round(wc['front_thigh_abs_diff_deg_mean'], 2) if wc.get('front_thigh_abs_diff_deg_mean') is not None else '',
            'rear_wheel_x_yaw_min_m': round(wc['rear_wheel_x_yaw_min_m'], 4) if wc.get('rear_wheel_x_yaw_min_m') is not None else '',
            'rear_wheel_x_yaw_mean_m': round(wc['rear_wheel_x_yaw_mean_m'], 4) if wc.get('rear_wheel_x_yaw_mean_m') is not None else '',
            'rear_calf_mean_rad': round(wc['rear_calf_mean_rad'], 4) if wc.get('rear_calf_mean_rad') is not None else '',
            'rear_calf_max_rad': round(wc['rear_calf_max_rad'], 4) if wc.get('rear_calf_max_rad') is not None else '',
            'rear_calf_at_stop_frac': round(wc['rear_calf_at_stop_frac'], 5) if wc.get('rear_calf_at_stop_frac') is not None else '',
        })

        runs_index[rd.name] = {
            'suite': 'suite_a',
            'condition': cond,
            'seed': seed,
            'server_run_dir': str(rd),
            'gpu_uuid': ln['gpu_uuid'],
            'reason': st['reason'],
            'exit_code': st['exit_code'],
            'elapsed_s': st['elapsed_s'],
            'peak_gpu_memory_mib': st.get('peak_gpu_memory_mib'),
            'argv': ln['argv'],
            'artifacts': _collect_run_artifacts(rd),
        }

    # Deep Diagnostics JSON
    nf_tgt_h = np.concatenate(nf_tgt_h_list, axis=0)
    nf_err_w = np.concatenate(nf_err_w_list, axis=0)
    nf_pitch = np.concatenate(nf_pitch_list, axis=0)
    nf_steady = np.concatenate(nf_steady_list, axis=0)

    z_bands = [(0.10, 0.25), (0.25, 0.40), (0.40, 0.55), (0.55, 0.70), (0.70, 0.85), (0.85, 1.06)]
    noforce_z_pitch = {}
    for zlo, zhi in z_bands:
        m = (nf_tgt_h[:, 2] >= zlo) & (nf_tgt_h[:, 2] < zhi)
        key = '[%.2f, %.2f)' % (zlo, zhi)
        st_p = _pitch_stats(nf_pitch[m])
        st_p['frac_pct'] = round(float(m.mean() * 100.0), 2)
        noforce_z_pitch[key] = st_p

    z_grid = [(0.80, 1.06), (0.60, 0.80), (0.40, 0.60), (0.25, 0.40), (0.10, 0.25)]
    x_grid = [(0.10, 0.35), (0.35, 0.55), (0.55, 0.77)]
    ws_2d = {}
    for zlo, zhi in z_grid:
        zkey = 'z_[%.2f,%.2f)' % (zlo, zhi)
        ws_2d[zkey] = {}
        for xlo, xhi in x_grid:
            xkey = 'x_[%.2f,%.2f)' % (xlo, xhi)
            m_all = (nf_tgt_h[:, 2] >= zlo) & (nf_tgt_h[:, 2] < zhi) & (nf_tgt_h[:, 0] >= xlo) & (nf_tgt_h[:, 0] < xhi)
            m_st = m_all & nf_steady
            ws_2d[zkey][xkey] = {
                'n_all': int(m_all.sum()),
                'n_steady': int(m_st.sum()),
                'all_mean_l2_mm': round(float(nf_err_w[m_all].mean() * 1000.0), 2) if bool(m_all.any()) else None,
                'steady_mean_l2_mm': round(float(nf_err_w[m_st].mean() * 1000.0), 2) if bool(m_st.any()) else None,
                'steady_rmse_mm': round(float(np.sqrt(np.mean(nf_err_w[m_st] ** 2)) * 1000.0), 2) if bool(m_st.any()) else None,
                'pitch_mean_deg': round(float(nf_pitch[m_all].mean()), 2) if bool(m_all.any()) else None,
            }
    ws_overall = {
        'all_mean_l2_mm': round(float(nf_err_w.mean() * 1000.0), 2),
        'steady_mean_l2_mm': round(float(nf_err_w[nf_steady].mean() * 1000.0), 2),
        'steady_rmse_mm': round(float(np.sqrt(np.mean(nf_err_w[nf_steady] ** 2)) * 1000.0), 2),
        'steady_p95_mm': round(float(np.percentile(nf_err_w[nf_steady], 95) * 1000.0), 2),
        'left_y_lt_m0p20_mm': round(float(nf_err_w[nf_tgt_h[:, 1] < -0.20].mean() * 1000.0), 2),
        'mid_y_mm': round(float(nf_err_w[np.abs(nf_tgt_h[:, 1]) <= 0.20].mean() * 1000.0), 2),
        'right_y_gt_p0p20_mm': round(float(nf_err_w[nf_tgt_h[:, 1] > 0.20].mean() * 1000.0), 2),
    }

    f_tgt_z = np.concatenate(f_tgt_z_list, axis=0)
    f_dem = np.concatenate(f_dem_list, axis=0)
    f_pitch = np.concatenate(f_pitch_list, axis=0)
    f_lbl_all = np.concatenate(f_label_list, axis=0)
    f_prd_all = np.concatenate(f_pred_list, axis=0)

    hi_m = f_tgt_z >= 0.70
    highz_force_pitch = {
        '0N': _pitch_stats(f_pitch[hi_m & (f_dem < 1e-3)]),
        '(0, 15]N': _pitch_stats(f_pitch[hi_m & (f_dem >= 1e-3) & (f_dem <= 15.0)]),
        '(15, 35]N': _pitch_stats(f_pitch[hi_m & (f_dem > 15.0) & (f_dem <= 35.0)]),
        '>35N': _pitch_stats(f_pitch[hi_m & (f_dem > 35.0)]),
    }

    f_lbl_norm = np.linalg.norm(f_lbl_all, axis=-1)
    f_err_all = f_prd_all - f_lbl_all
    f_err_sq = np.sum(f_err_all ** 2, axis=-1)
    f_err_l2 = np.linalg.norm(f_err_all, axis=-1)
    force_bins = {}
    for bname, mask in [
        ('zero_0N', f_lbl_norm <= 1e-6),
        ('small_(0,15]N', (f_lbl_norm > 1e-6) & (f_lbl_norm <= 15.0)),
        ('mid_(15,35]N', (f_lbl_norm > 15.0) & (f_lbl_norm <= 35.0)),
        ('high_(35,60]N', f_lbl_norm > 35.0),
        ('nonzero_all', f_lbl_norm > 1e-6),
    ]:
        if bool(mask.any()):
            b_rms = float(np.sqrt(np.mean(f_lbl_norm[mask] ** 2)))
            e_rms = float(np.sqrt(np.mean(f_err_sq[mask])))
            e_l2 = float(np.mean(f_err_l2[mask]))
            force_bins[bname] = {
                'n': int(mask.sum()),
                'ext_rms_N': round(b_rms, 3),
                'est_f_rmse_N': round(e_rms, 3),
                'est_f_mean_l2_N': round(e_l2, 3),
                'rel_err_pct': round(100.0 * e_rms / b_rms, 2) if b_rms > 1e-6 else None,
            }

    agg_rows = []
    metric_specs = [
        ('gripper_force_est_N', 'all', 'unifp'),
        ('gripper_force_est_N', 'zero_external', 'unifp'),
        ('gripper_force_est_N', 'nonzero_external', 'unifp'),
        ('ee_raw_m', 'all', 'unifp'),
        ('ee_raw_m', 'zero_external', 'unifp'),
        ('ee_raw_m', 'nonzero_external', 'unifp'),
        ('ee_offset_m', 'all', 'unifp'),
        ('ee_offset_m', 'zero_external', 'unifp'),
        ('ee_offset_m', 'nonzero_external', 'unifp'),
        ('base_xy_m_s', 'all', 'unifp'),
        ('base_yaw_rad_s', 'all', 'unifp'),
        ('base_vx_m_s', 'all', 'extra'),
        ('base_lin_vel_est_m_s', 'all', 'extra'),
        ('ee_offset_internal_world_m', 'all', 'extra'),
        ('ee_offset_internal_world_m', 'zero_external', 'extra'),
        ('ee_offset_internal_world_m', 'nonzero_external', 'extra'),
        ('ee_offset_hybrid_m', 'all', 'extra'),
        ('ee_offset_hybrid_m', 'zero_external', 'extra'),
        ('ee_offset_hybrid_m', 'nonzero_external', 'extra'),
        ('target_gap_unifp_vs_internal_world_m', 'all', 'extra'),
        ('target_gap_unifp_vs_internal_world_m', 'nonzero_external', 'extra'),
    ]

    for cond in ('noforce', 'force'):
        grp = sorted(by_cond[cond], key=lambda x: x['seed'])
        for mname, bucket, src in metric_specs:
            v_rmses, mean_l2s = [], []
            ax_rmses, ax_biases = [], []
            for g in grp:
                node = g['unifp_summary']['metrics'][mname][bucket] if src == 'unifp' else g['stage2_extra'][mname][bucket]
                v_rmses.append(node['vector_rmse'])
                mean_l2s.append(node['mean_l2'])
                if node['axis_rmse'] is not None:
                    ax_rmses.append(node['axis_rmse'])
                if node['axis_bias'] is not None:
                    ax_biases.append(node['axis_bias'])
            vr_m, vr_s = _mean_sd(v_rmses)
            l2_m, l2_s = _mean_sd(mean_l2s)
            ax_r_m = np.mean(ax_rmses, axis=0).tolist() if ax_rmses else None
            ax_b_m = np.mean(ax_biases, axis=0).tolist() if ax_biases else None
            eq_f = (KP_NOMINAL * vr_m) if (vr_m is not None and mname.startswith('ee_')) else None
            agg_rows.append({
                'condition': cond,
                'metric': mname,
                'bucket': bucket,
                'vector_rmse_mean': round(vr_m, 6) if vr_m is not None else '',
                'vector_rmse_sd': round(vr_s, 6) if vr_s is not None else '',
                'mean_l2_mean': round(l2_m, 6) if l2_m is not None else '',
                'mean_l2_sd': round(l2_s, 6) if l2_s is not None else '',
                'axis_rmse_mean': json.dumps([round(x, 6) for x in ax_r_m]) if ax_r_m else '',
                'axis_bias_mean': json.dumps([round(x, 6) for x in ax_b_m]) if ax_b_m else '',
                'equiv_force_err_N': round(eq_f, 4) if eq_f is not None else '',
            })

    # 2. Load Extended Suite B (nodr_noiseless & playdr_noisy)
    sb_nodr_dir = Path(a.suite_b_nodr).resolve(strict=True)
    sb_play_dir = Path(a.suite_b_playdr).resolve(strict=True)
    sb_nodr = _read_json(sb_nodr_dir / 'spectrum.json')
    sb_play = _read_json(sb_play_dir / 'spectrum.json')

    for tag_b, rd in (('nodr_noiseless', sb_nodr_dir), ('playdr_noisy', sb_play_dir)):
        st = _read_json(rd / 'status.json')
        ln = _read_json(rd / 'launch.json')
        unchanged = _read_json(rd / 'model-unchanged.json')
        assert st['reason'] == 'completed' and st['exit_code'] == 0
        assert unchanged['all_unchanged'] is True
        assert unchanged['checkpoint_sha256_before'] == final_ckpt_sha
        total_gpu_s += float(st['elapsed_s'])
        runs_index[rd.name] = {
            'suite': 'suite_b_extended_42',
            'mode': tag_b,
            'server_run_dir': str(rd),
            'gpu_uuid': ln['gpu_uuid'],
            'reason': st['reason'],
            'exit_code': st['exit_code'],
            'elapsed_s': st['elapsed_s'],
            'peak_gpu_memory_mib': st.get('peak_gpu_memory_mib'),
            'argv': ln['argv'],
            'artifacts': _collect_run_artifacts(rd),
        }

    degradation = {}
    for k in sb_nodr['regimes']:
        r0 = sb_nodr['regimes'][k]
        r1 = sb_play['regimes'][k]
        degradation[k] = {
            'in_envelope': k not in OUT_OF_ENVELOPE_SUITE_B_60N,
            'delta_est_f_rmse_N': round(r1['est_f_rmse_N'] - r0['est_f_rmse_N'], 4),
            'delta_ee_offset_world_m': round(r1['ee_offset_world_rmse_m'] - r0['ee_offset_world_rmse_m'], 5),
            'delta_f_eq_world_N': round(r1['delta_f_eq_world_N'] - r0['delta_f_eq_world_N'], 3),
            'delta_pitch_mean_deg': round(r1['pitch_mean_deg'] - r0['pitch_mean_deg'], 2),
        }

    # 3. Headless record48 + 3 authorized 60s videos + 6-model hip alignment & 50 Hz turning comparison
    reg_summaries = {}
    posture_audit = {}
    copied_videos = {}
    copied_keyframes = {}
    new_traces_by_traj = {}

    for tag_r, r_str, expected_video, slice_s in (
        ('record48', a.record48_run, None, (4, 12, 24, 36, 44)),
        ('simdemo60', a.simdemo60_run, 'author_simdemo60s.mp4', (10, 20, 30, 40, 50)),
        ('workspace_and_condpose60', a.workspace60_run, 'workspace_and_condpose60s.mp4', (5, 10, 18, 27, 41, 50)),
        ('force_compliance60n_60', a.force60n60_run, 'force_compliance60n_60s.mp4', (8, 18, 23, 27, 34, 42, 50)),
    ):
        rd = Path(r_str).resolve(strict=True)
        st = _read_json(rd / 'status.json')
        ln = _read_json(rd / 'launch.json')
        sm = _read_json(rd / 'summary.json')
        assert st['reason'] == 'completed' and st['exit_code'] == 0, rd.name
        assert sm['model_unchanged'] is True and sm['checkpoint_sha256'] == final_ckpt_sha, rd.name
        total_gpu_s += float(st['elapsed_s'])
        reg_summaries[tag_r] = sm
        posture_audit[tag_r] = _audit_trace_posture_full(rd / 'trace.npz', slice_seconds=slice_s)
        new_traces_by_traj[tag_r] = rd / 'trace.npz'
        runs_index[rd.name] = {
            'suite': 'regression_and_video',
            'tag': tag_r,
            'server_run_dir': str(rd),
            'gpu_uuid': ln['gpu_uuid'],
            'reason': st['reason'],
            'exit_code': st['exit_code'],
            'elapsed_s': st['elapsed_s'],
            'peak_gpu_memory_mib': st.get('peak_gpu_memory_mib'),
            'argv': ln['argv'],
            'artifacts': _collect_run_artifacts(rd),
        }
        if expected_video is not None:
            src_mp4 = rd / expected_video
            dst_mp4 = delivery_dir / 'video' / expected_video
            shutil.copy2(src_mp4, dst_mp4)
            copied_videos['video/' + expected_video] = {
                'bytes': int(dst_mp4.stat().st_size),
                'sha256': sha256_file(dst_mp4),
                'source_server_path': str(src_mp4),
            }
            for kf in sm.get('keyframes', []):
                src_kf = rd / kf['file']
                dst_kf = delivery_dir / 'report/keyframes' / kf['file']
                shutil.copy2(src_kf, dst_kf)
                copied_keyframes['report/keyframes/' + kf['file']] = {
                    'bytes': int(dst_kf.stat().st_size),
                    'sha256': sha256_file(dst_kf),
                }

    turning_50hz, hip_cmp = _build_6model_comparisons(new_traces_by_traj)

    suite_a_posture = {}
    for cond in ('noforce', 'force'):
        wcs = [g['stage2_extra']['wheel_legged_companion'] for g in by_cond[cond]]
        suite_a_posture[cond] = {
            'height_mean_m': round(float(np.mean([w['height_mean_m'] for w in wcs])), 4),
            'height_min_m': round(float(min(w['height_min_m'] for w in wcs)), 4),
            'height_lt_0p40_pct': round(float(np.mean([w['height_lt_0p40_frac'] for w in wcs]) * 100.0), 3),
            'height_lt_0p35_pct': round(float(np.mean([w['height_lt_0p35_frac'] for w in wcs]) * 100.0), 3),
            'rear_wheel_x_yaw_min_m': round(float(min(w['rear_wheel_x_yaw_min_m'] for w in wcs)), 4),
            'rear_wheel_x_yaw_mean_m': round(float(np.mean([w['rear_wheel_x_yaw_mean_m'] for w in wcs])), 4),
            'rear_wheel_x_lt_m0p42_pct': round(float(np.mean([w['rear_wheel_x_lt_m0p42_frac'] for w in wcs]) * 100.0), 3),
            'rear_calf_mean_rad': round(float(np.mean([w['rear_calf_mean_rad'] for w in wcs])), 4),
            'rear_calf_max_rad': round(float(max(w['rear_calf_max_rad'] for w in wcs)), 4),
            'rear_calf_at_stop_pct': round(float(np.mean([w['rear_calf_at_stop_frac'] for w in wcs]) * 100.0), 3),
            'roll_abs_p95_deg': round(float(np.mean([w['roll_abs_p95_deg'] for w in wcs])), 2),
            'roll_abs_max_deg': round(float(max(w['roll_abs_max_deg'] for w in wcs)), 2),
            'front_thigh_lt_0_pct': round(float(np.mean([w['front_thigh_lt_0_frac'] for w in wcs]) * 100.0), 4),
            'front_thigh_abs_diff_deg_mean': round(float(np.mean([w['front_thigh_abs_diff_deg_mean'] for w in wcs])), 2),
            'rear_wheel_unload_RR_RL_pct': [
                round(float(np.mean([w['rear_wheel_unload_frac_RR_RL'][0] for w in wcs]) * 100.0), 2),
                round(float(np.mean([w['rear_wheel_unload_frac_RR_RL'][1] for w in wcs]) * 100.0), 2),
            ],
            'non_wheel_contact_rate': round(float(np.mean([w['non_wheel_contact_rate'] for w in wcs])), 5),
        }

    # Write CSV / JSON reports
    agg_csv = delivery_dir / 'report/aggregate.csv'
    with agg_csv.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(agg_rows[0].keys()))
        w.writeheader()
        w.writerows(agg_rows)

    exp_csv = delivery_dir / 'report/exposure.csv'
    with exp_csv.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(exposure_rows[0].keys()))
        w.writeheader()
        w.writerows(exposure_rows)

    write_json(delivery_dir / 'report/per-group-results.json', {
        'plan_id': PLAN_ID,
        'delivery_id': DELIVERY_ID,
        'generated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'total_gpu_seconds': round(total_gpu_s, 2),
        'total_gpu_hours': round(total_gpu_s / 3600.0, 4),
        'suite_a_groups': per_group,
    })

    write_json(delivery_dir / 'report/workspace_and_condpose.json', {
        'plan_id': PLAN_ID,
        'delivery_id': DELIVERY_ID,
        'noforce_z_band_pitch': noforce_z_pitch,
        'noforce_workspace_2d_xz_mm': ws_2d,
        'noforce_workspace_overall_mm': ws_overall,
        'force_highz_pitch_by_demand': highz_force_pitch,
        'force_magnitude_binned_est': force_bins,
    })

    write_json(delivery_dir / 'report/force_spectrum.json', {
        'plan_id': PLAN_ID,
        'delivery_id': DELIVERY_ID,
        'anisotropic_envelope_xyz_n': [60.0, 30.0, 40.0],
        'grouping_nodr': _group_suite_b(sb_nodr),
        'grouping_playdr': _group_suite_b(sb_play),
        'nodr_noiseless': sb_nodr,
        'playdr_noisy': sb_play,
        'degradation_playdr_minus_nodr': degradation,
    })

    write_json(delivery_dir / 'report/posture_turning_audit.json', {
        'plan_id': PLAN_ID,
        'delivery_id': DELIVERY_ID,
        'note': (
            '6-model matched 50 Hz hip-alignment & turning-smoothness comparison across '
            'S1_turn, S2.2_main, Clean_60N, H043, H043_KD15, and H043_KD15_Polish.'
        ),
        'suite_a_posture': suite_a_posture,
        'trajectories': posture_audit,
        'hip_alignment_comparison': hip_cmp,
        'turning_50hz_comparison': turning_50hz,
    })

    write_json(delivery_dir / 'report/regression_summary.json', {
        'plan_id': PLAN_ID,
        'delivery_id': DELIVERY_ID,
        'training_milestones': milestones,
        'training_spike_updates': spike_updates,
        'record48': reg_summaries['record48'],
        'simdemo60': reg_summaries['simdemo60'],
        'workspace_and_condpose60': reg_summaries['workspace_and_condpose60'],
        'force_compliance60n_60': reg_summaries['force_compliance60n_60'],
    })

    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=CODE, text=True).strip()
    branch = subprocess.check_output(['git', 'branch', '--show-current'], cwd=CODE, text=True).strip()
    dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=CODE).strip())
    eval_diff = subprocess.check_output(['git', 'diff', 'main', '--', 'bootstrap/eval_metrics.py'], cwd=CODE, text=True)
    eval_diff_lines = len(eval_diff.splitlines())
    assert eval_diff_lines == 0, 'eval_metrics.py differs from main!'

    delivery_files = {}
    for rel in (
        'report/aggregate.csv',
        'report/exposure.csv',
        'report/per-group-results.json',
        'report/workspace_and_condpose.json',
        'report/force_spectrum.json',
        'report/posture_turning_audit.json',
        'report/regression_summary.json',
        'report/training_health.png',
    ):
        fp = delivery_dir / rel
        delivery_files[rel] = {'bytes': int(fp.stat().st_size), 'sha256': sha256_file(fp)}
    delivery_files.update(copied_videos)
    delivery_files.update(copied_keyframes)

    preflight_path = ROOT / 'reports/stage2_clean60n_h043_kd15_polish_preflight.json'
    preflight_info = {
        'server_path': str(preflight_path),
        'sha256': sha256_file(preflight_path) if preflight_path.is_file() else None,
        'passed': _read_json(preflight_path).get('passed') if preflight_path.is_file() else False,
    }

    index = {
        'plan_id': PLAN_ID,
        'delivery_id': DELIVERY_ID,
        'generated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'git': {
            'base_anchor': BASE_ANCHOR,
            'branch': branch,
            'head': head,
            'dirty': dirty,
            'exec_tag': a.exec_tag,
            'delivery_tag': a.delivery_tag,
        },
        'recipe_diff_vs_kd15': {
            'new_task_subclasses': 0,
            'new_reward_methods': 0,
            'task_class_reused': 'A2WStage2Clean60nTask',
            'changed_reward_params': {
                'rewards.hip_comfort_limit_rad': {'kd15': 0.25, 'polish': 0.08},
                'rewards.scales.hip_comfort': {'kd15': -1.0, 'polish': -8.0},
                'rewards.scales.hip_mirror': {'kd15': -0.2, 'polish': -1.0},
                'rewards.scales.hip_deviation': {'kd15': -0.3, 'polish': -0.6},
                'rewards.scales.ang_vel_xy': {'kd15': -0.05, 'polish': -0.25},
                'rewards.scales.wheel_acc': {'kd15': -5.0e-6, 'polish': -1.5e-5},
            },
            'short_polish_schedule': {
                'force_warmup_end_update': 0,
                'force_ramp_end_update': 0,
                'force_start_per_axis_max_xyz_n': [60.0, 30.0, 40.0],
                'max_iterations': 4000,
                'actor_freeze_updates': 200,
                'unfreeze_min_std': 0.22,
                'entropy_anneal': '0.0015 -> 0.0003 (u=200..3500)',
            },
        },
        'warmstart_source': {
            'source_delivery_id': 'a2wz1-stage2-clean60n-h043-kd15-8k-20261211',
            'checkpoint_server_path': WARMSTART_PATH,
            'checkpoint_sha256': WARMSTART_SHA256,
            'checkpoint_bytes': WARMSTART_BYTES,
            'expected_iter': 8000,
        },
        'trained_policy': {
            'checkpoint_server_path': str(final_ckpt_path),
            'checkpoint_sha256': final_ckpt_sha,
            'checkpoint_bytes': final_ckpt_bytes,
            'completed_updates': 4000,
        },
        'eval_metrics_py': {
            'path': str(CODE / 'bootstrap/eval_metrics.py'),
            'sha256': sha256_file(CODE / 'bootstrap/eval_metrics.py'),
            'diff_lines_vs_main': eval_diff_lines,
        },
        'cpu_preflight': preflight_info,
        'gpu_and_disk_summary': {
            'total_gpu_seconds': round(total_gpu_s, 2),
            'total_gpu_hours': round(total_gpu_s / 3600.0, 4),
            'budget_max_gpu_hours': 2.5,
            'disk_root_free_bytes_after_all': shutil.disk_usage('/').free,
            'disk_data_free_bytes_after_all': shutil.disk_usage('/data').free,
        },
        'runs': runs_index,
        'delivery_files': delivery_files,
        'failures': [],
    }
    write_json(delivery_dir / 'INDEX.json', index)
    print('STAGE2_CLEAN60N_H043_KD15_POLISH_ANALYZE_DONE', json.dumps({
        'delivery_dir': str(delivery_dir),
        'total_gpu_h': round(total_gpu_s / 3600.0, 4),
        'final_ckpt_sha256': final_ckpt_sha,
        'videos': list(copied_videos.keys()),
        'spike_count': len(spike_updates),
    }), flush=True)


if __name__ == '__main__':
    main()
