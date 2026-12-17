#!/usr/bin/env python3
"""Pure-CPU 3-way analyzer (Polish4K vs Stage 3A vs Stage 3B) for a2wz1-stage3b-fphys-denoise-frozen-4k-20261215.

Must be run with CUDA hidden (unset UNIFP_GPU_UUID && CUDA_VISIBLE_DEVICES="").
Independently replays Suite A chunks through verbatim bootstrap/eval_metrics.py, extracts p50/p95/clip%,
compares Suite B (42 regimes No-DR & PLAY-DR), performs 50 Hz chassis/wheel posture phase analysis across
Polish4K vs Stage 3A vs Stage 3B traces (simdemo60 P5/P8, f60n P6, ws60 P0/P3/P6, record48 P3/P4/P5),
and renders training_health.png.
"""
import json
import math
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
sys.path.insert(0, str(CODE))

from bootstrap.eval_metrics import load_chunks, summarize, validate_raw
from bootstrap.isaaclab_bringup_common import sha256_file, write_json

PLAN_ID = 'a2wz1-stage3b-fphys-denoise-frozen-4k-20261215'
EXPECTED_EVAL_METRICS_SHA256 = '3dc6291e8d8a43edf76e9bf7ff6a67abdffb53a970b9adf5c6f2db6a07963fbc'

OUT9_NAMES = {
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

FORCE_BANDS = [
    ('band_0_15N', 1e-6, 15.0),
    ('band_15_35N', 15.0, 35.0),
    ('band_35_60N', 35.0, 60.0 + 1e-3),
]

# Phase windows (seconds) for Table 3 50 Hz chassis/wheel posture regression
PHASE_WINDOWS = {
    'author_simdemo60': [('full', 0.0, 60.0), ('P5_turn_L', 25.0, 33.0), ('P8_turn_R', 48.0, 56.0)],
    'force_compliance60n_60': [('full', 0.0, 60.0), ('P6_roll30N', 45.0, 53.0)],
    'workspace_and_condpose60': [('full', 0.0, 60.0), ('P0_highZ', 0.0, 7.0), ('P3_lowZ', 23.0, 30.0), ('P6_eq60N', 44.0, 53.0)],
    'author_record48': [('full', 0.0, 48.0), ('P3_turn1', 18.0, 24.0), ('P4_turn2', 24.0, 30.0), ('P5_turn3', 30.0, 36.0)],
}


def _vec_stats_ext(err, mask):
    x = np.asarray(err, dtype=np.float64)[mask]
    if len(x) == 0:
        return {'n': 0, 'mean_l2': None, 'p50_l2': None, 'p95_l2': None, 'vector_rmse': None, 'axis_rmse': None}
    sq = np.sum(x * x, axis=-1)
    l2 = np.sqrt(sq)
    return {
        'n': int(len(x)),
        'mean_l2': float(l2.mean()),
        'p50_l2': float(np.percentile(l2, 50)),
        'p95_l2': float(np.percentile(l2, 95)),
        'vector_rmse': float(np.sqrt(sq.mean())),
        'axis_rmse': np.sqrt((x * x).mean(axis=0)).tolist(),
    }


def _replay_suite_a_run(run_dir: Path, has_fphys: bool):
    data = load_chunks(run_dir)
    val = validate_raw(data)
    summ = summarize(data, warmup_steps=250)

    steps = data['step'].reshape(-1)
    nenv = data['done'].shape[1]
    main = np.broadcast_to((steps >= 250)[:, None], (len(steps), nenv))
    gt = data['force_label_yaw_N'].astype(np.float64)
    pred = data['force_pred_yaw_N'].astype(np.float64)
    gt_norm = np.linalg.norm(gt, axis=-1)
    nz = gt_norm > 1e-6

    ext_rms_all = summ['exposure']['external_vector_rms_N']
    nz_frac = float(summ['exposure']['external_nonzero']) / max(float(summ['exposure']['samples_main']), 1.0)
    ext_rms_nz = (float(ext_rms_all) / math.sqrt(nz_frac)) if (ext_rms_all and nz_frac > 1e-9) else None

    pred_all = _vec_stats_ext(pred - gt, main)
    pred_zero = _vec_stats_ext(pred - gt, main & (~nz))
    pred_nz = _vec_stats_ext(pred - gt, main & nz)

    bands_pred = {}
    bands_fphys = {}
    for bname, lo, hi in FORCE_BANDS:
        bm = main & (gt_norm > lo) & (gt_norm <= hi)
        bands_pred[bname] = _vec_stats_ext(pred - gt, bm)
        if has_fphys and 'f_phys_pred_yaw_N' in data:
            fp = data['f_phys_pred_yaw_N'].astype(np.float64)
            bands_fphys[bname] = _vec_stats_ext(fp - gt, bm)

    fphys_overall = None
    if has_fphys and 'f_phys_pred_yaw_N' in data:
        fp = data['f_phys_pred_yaw_N'].astype(np.float64)
        fp_all = _vec_stats_ext(fp - gt, main)
        fp_z = _vec_stats_ext(fp - gt, main & (~nz))
        fp_nz = _vec_stats_ext(fp - gt, main & nz)
        fp_norm = np.linalg.norm(fp, axis=-1)
        fphys_overall = {
            'all': fp_all,
            'zero_external': fp_z,
            'nonzero_external': fp_nz,
            'clip_frac': float(np.any(np.abs(fp[main]) >= 149.99, axis=-1).mean()),
            'gt20_frac': float((fp_norm[main] > 20.0).mean()),
            'gt50_frac': float((fp_norm[main] > 50.0).mean()),
            'force_bands': bands_fphys,
        }

    done_main = data['done'].astype(bool) & main
    to_main = data['termination_flags'][..., 3].astype(bool) & main
    non_to = int((done_main & (~to_main)).sum())
    v_rmse = _vec_stats_ext(data['base_lin_vel_pred_m_s'] - data['base_lin_vel_label_m_s'], main)['vector_rmse']
    ee_int_rmse = _vec_stats_ext(data['ee_position_world_m'] - data['ee_internal_offset_target_world_m'], main)['vector_rmse']

    all_rmse = pred_all['vector_rmse']
    nz_rmse = pred_nz['vector_rmse']
    return {
        'run_dir': str(run_dir),
        'validation': val,
        'exposure': summ['exposure'],
        'external_vector_rms_nonzero_N': ext_rms_nz,
        'pred_all': pred_all,
        'pred_zero': pred_zero,
        'pred_nonzero': pred_nz,
        'all_rmse_over_ext_rms': (float(all_rmse / ext_rms_all) if (ext_rms_all and ext_rms_all > 1e-6 and all_rmse is not None) else None),
        'nonzero_rmse_over_ext_rms_nonzero': (float(nz_rmse / ext_rms_nz) if (ext_rms_nz and ext_rms_nz > 1e-6 and nz_rmse is not None) else None),
        'force_bands': bands_pred,
        'f_phys_alone': fphys_overall,
        'est_v_base_rmse_m_s': v_rmse,
        'ee_offset_world_rmse_m': summ['metrics']['ee_offset_m']['all']['vector_rmse'],
        'ee_offset_internal_world_rmse_m': ee_int_rmse,
        'base_xy_rmse_m_s': summ['metrics']['base_xy_m_s']['all']['vector_rmse'],
        'non_timeout_resets_main': non_to,
        'non_wheel_contact_rate': float(data['non_wheel_contact_any'][main].mean()),
        'height_mean_m': float(data['height_m'][main].mean()),
        'pitch_mean_deg': float(data['pitch_deg'][main].mean()),
    }


def _mean_v(runs_list, getter):
    vals = [getter(r) for r in runs_list]
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    if isinstance(vals[0], list):
        return [round(float(np.mean([v[i] for v in vals])), 4) for i in range(len(vals[0]))]
    return round(float(np.mean(vals)), 5)


def _aggregate_suite_a(runs_list, include_fphys=False):
    out = {
        'num_seeds': len(runs_list),
        'pred_all_rmse_N': _mean_v(runs_list, lambda r: r['pred_all']['vector_rmse']),
        'pred_all_mean_l2_N': _mean_v(runs_list, lambda r: r['pred_all']['mean_l2']),
        'pred_all_p50_l2_N': _mean_v(runs_list, lambda r: r['pred_all']['p50_l2']),
        'pred_all_p95_l2_N': _mean_v(runs_list, lambda r: r['pred_all']['p95_l2']),
        'pred_all_axis_rmse_N': _mean_v(runs_list, lambda r: r['pred_all']['axis_rmse']),
        'pred_zero_rmse_N': _mean_v(runs_list, lambda r: r['pred_zero']['vector_rmse']),
        'pred_zero_mean_l2_N': _mean_v(runs_list, lambda r: r['pred_zero']['mean_l2']),
        'pred_zero_p50_l2_N': _mean_v(runs_list, lambda r: r['pred_zero']['p50_l2']),
        'pred_zero_p95_l2_N': _mean_v(runs_list, lambda r: r['pred_zero']['p95_l2']),
        'pred_nonzero_rmse_N': _mean_v(runs_list, lambda r: r['pred_nonzero']['vector_rmse']),
        'pred_nonzero_axis_rmse_N': _mean_v(runs_list, lambda r: r['pred_nonzero']['axis_rmse']),
        'external_vector_rms_all_N': _mean_v(runs_list, lambda r: r['exposure']['external_vector_rms_N']),
        'external_vector_rms_nonzero_N': _mean_v(runs_list, lambda r: r['external_vector_rms_nonzero_N']),
        'all_rmse_over_ext_rms': _mean_v(runs_list, lambda r: r['all_rmse_over_ext_rms']),
        'nonzero_rmse_over_ext_rms_nonzero': _mean_v(runs_list, lambda r: r['nonzero_rmse_over_ext_rms_nonzero']),
        'force_bands_rmse_N': {
            b: _mean_v(runs_list, lambda r, bb=b: r['force_bands'][bb]['vector_rmse'])
            for b, _, _ in FORCE_BANDS
        },
        'est_v_base_rmse_m_s': _mean_v(runs_list, lambda r: r['est_v_base_rmse_m_s']),
        'ee_offset_world_rmse_m': _mean_v(runs_list, lambda r: r['ee_offset_world_rmse_m']),
        'ee_offset_internal_world_rmse_m': _mean_v(runs_list, lambda r: r['ee_offset_internal_world_rmse_m']),
        'base_xy_rmse_m_s': _mean_v(runs_list, lambda r: r['base_xy_rmse_m_s']),
        'non_timeout_resets_total': int(sum(r['non_timeout_resets_main'] for r in runs_list)),
        'non_wheel_contact_rate': _mean_v(runs_list, lambda r: r['non_wheel_contact_rate']),
        'height_mean_m': _mean_v(runs_list, lambda r: r['height_mean_m']),
        'pitch_mean_deg': _mean_v(runs_list, lambda r: r['pitch_mean_deg']),
    }
    if include_fphys and runs_list[0]['f_phys_alone'] is not None:
        out['f_phys_alone'] = {
            'all_rmse_N': _mean_v(runs_list, lambda r: r['f_phys_alone']['all']['vector_rmse']),
            'zero_rmse_N': _mean_v(runs_list, lambda r: r['f_phys_alone']['zero_external']['vector_rmse']),
            'nonzero_rmse_N': _mean_v(runs_list, lambda r: r['f_phys_alone']['nonzero_external']['vector_rmse']),
            'clip_frac': _mean_v(runs_list, lambda r: r['f_phys_alone']['clip_frac']),
            'gt20_frac': _mean_v(runs_list, lambda r: r['f_phys_alone']['gt20_frac']),
            'gt50_frac': _mean_v(runs_list, lambda r: r['f_phys_alone']['gt50_frac']),
        }
    return out


def _summarize_suite_b(spec_json_path: Path, include_fphys=False):
    d = json.loads(spec_json_path.read_text())
    regs = d['regimes']
    in33 = {k: v for k, v in regs.items() if k not in OUT9_NAMES}
    out9 = {k: v for k, v in regs.items() if k in OUT9_NAMES}
    act_in = {k: v for k, v in in33.items() if v['category'] == 'active'}

    def _agg(sub, key):
        vals = [v[key] for v in sub.values() if v.get(key) is not None]
        if not vals:
            return None
        return {'mean': round(float(np.mean(vals)), 4), 'max': round(float(np.max(vals)), 4)}

    out = {
        'mode': d['mode'],
        'total_non_timeout_fails': int(d['total_non_timeout_fails']),
        'in33_est_f_rmse_N': _agg(in33, 'est_f_rmse_N'),
        'out9_est_f_rmse_N': _agg(out9, 'est_f_rmse_N'),
        'in33_ee_int_cm': round(float(np.mean([v['ee_offset_internal_world_rmse_m'] * 100.0 for v in in33.values()])), 3),
        'B00_zero_est_f_rmse_N': regs['B00_zero_force']['est_f_rmse_N'],
        'B01_X5_est_f_rmse_N': regs['B01_pass_X_5N']['est_f_rmse_N'],
        'B02_X10_est_f_rmse_N': regs['B02_pass_X_10N']['est_f_rmse_N'],
        'B03_X20_est_f_rmse_N': regs['B03_pass_X_20N']['est_f_rmse_N'],
        'B24_roll10_est_f_rmse_N': regs['B24_roll_pass_10N_xy']['est_f_rmse_N'],
        'B25_roll20_est_f_rmse_N': regs['B25_roll_pass_20N_xy']['est_f_rmse_N'],
        'active_in_est_f_rmse_N': _agg(act_in, 'est_f_rmse_N'),
        'B37_eq60_est_f_rmse_N': regs['B37_eq_park_60N_x']['est_f_rmse_N'],
        'B41_highZ_eq60_est_f_rmse_N': regs['B41_highZ_0p85_eq60N_x']['est_f_rmse_N'],
        'regimes': regs,
    }
    if include_fphys:
        out['f_phys_alone'] = {
            'in33_rmse_N': _agg(in33, 'f_phys_rmse_N'),
            'out9_rmse_N': _agg(out9, 'f_phys_rmse_N'),
            'B00_zero_rmse_N': regs['B00_zero_force'].get('f_phys_rmse_N'),
            'B01_X5_rmse_N': regs['B01_pass_X_5N'].get('f_phys_rmse_N'),
            'B37_eq60_rmse_N': regs['B37_eq_park_60N_x'].get('f_phys_rmse_N'),
        }
    return out


def _analyze_trace_phases(run_dir: Path, traj_name: str):
    """50 Hz chassis & wheel posture phase audit directly from server trace.npz."""
    z = np.load(run_dir / 'trace.npz')
    s_json = json.loads((run_dir / 'summary.json').read_text())
    t_arr = z['time'].reshape(-1)
    lv = z['base_lin_vel_b'][:, 0, :]       # (T, 3)
    av = z['base_ang_vel_b'][:, 0, :]       # (T, 3)
    hip_deg = np.degrees(z['hip_q'][:, 0, :])  # [FR, FL, RR, RL]
    th = z['thigh_q'][:, 0, :2]             # [FR, FL]
    wc_z = z['wheel_contact_w'][:, 0, :, 2] # [FR, FL, RR, RL]
    ee_tgt = z['ee_target_hybrid_cm'][:, 0]
    ee_hyb = z['ee_hybrid_cm'][:, 0]
    f_est = z['est_f_ee_local'][:, 0, :]
    f_gt = z['applied_f_ext_local'][:, 0, :]
    v_est = z['est_v_base'][:, 0, :]
    f_phys = z['f_phys_yaw_N'][:, 0, :] if 'f_phys_yaw_N' in z else None
    nwc = (z['non_wheel_contact_count'][:, 0] > 0.5)
    h_arr = z['base_rel_height'][:, 0]
    p_arr = z['roll_pitch_deg'][:, 0, 1]

    out = {'run_dir': str(run_dir), 'fails': int(s_json['full_run']['fails_full_ep']), 'phases': {}}
    for pname, t0, t1 in PHASE_WINDOWS[traj_name]:
        m = (t_arr > t0 + 1e-6) & (t_arr <= t1 + 1e-6)
        df = f_est[m] - f_gt[m]
        dv = v_est[m] - lv[m]
        fp_rmse = None
        if f_phys is not None:
            dfp = f_phys[m] - f_gt[m]
            fp_rmse = round(float(np.sqrt(np.mean(np.sum(dfp * dfp, axis=-1)))), 3)
        # Rear wheels airborne (<1 N) fraction
        r_air = float(((wc_z[m, 2] < 1.0) | (wc_z[m, 3] < 1.0)).mean())
        out['phases'][pname] = {
            'vy_pk': round(float(np.max(np.abs(lv[m, 1]))), 4),
            'wy_pk': round(float(np.max(np.abs(av[m, 1]))), 4),
            'wz_avg': round(float(np.mean(av[m, 2])), 4),
            'FL_hip_deg': round(float(np.mean(hip_deg[m, 1])), 2),
            'th_lt_0_pct': round(float((th[m] < 0.0).mean() * 100.0), 2),
            'rAir_pct': round(r_air * 100.0, 2),
            'nwc_pct': round(float(nwc[m].mean() * 100.0), 3),
            'height_m': round(float(h_arr[m].mean()), 4),
            'pitch_deg': round(float(p_arr[m].mean()), 2),
            'ee_hyb_cm': round(float(ee_hyb[m].mean()), 3),
            'ee_tgt_cm': round(float(ee_tgt[m].mean()), 3),
            'est_f_rmse_N': round(float(np.sqrt(np.mean(np.sum(df * df, axis=-1)))), 3),
            'f_phys_rmse_N': fp_rmse,
            'est_v_rmse_m_s': round(float(np.sqrt(np.mean(np.sum(dv * dv, axis=-1)))), 4),
        }
    z.close()
    return out


def _plot_training_curves(train_jsonl: Path, out_png: Path):
    rows = [json.loads(line) for line in train_jsonl.read_text().splitlines() if line.strip()]
    u = [r['update'] for r in rows]
    f_phys = [r['f_phys_rmse_N'] for r in rows]
    f_est = [r['est_f_ee_rmse_N'] for r in rows]
    f_zero = [r['est_f_zero_rmse_N'] for r in rows]
    v_est = [r['est_v_base_rmse_m_s'] for r in rows]
    loss = [r['mean_estimator_loss'] for r in rows]
    clip = [r['f_phys_clip_frac'] * 100.0 for r in rows]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=140)
    axes[0, 0].plot(u, f_phys, label='Denoised F_phys skip RMSE (N)', color='#d95f02', alpha=0.8)
    axes[0, 0].plot(u, f_est, label='Stage 3B All Force RMSE (N)', color='#1b9e77', lw=1.8)
    axes[0, 0].plot(u, f_zero, label='Stage 3B Zero-Force RMSE (N)', color='#386cb0', lw=1.5)
    axes[0, 0].set_title('Stage 3B Force Estimation Convergence (4K Updates)')
    axes[0, 0].set_xlabel('Update')
    axes[0, 0].set_ylabel('RMSE (N)')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].plot(u, v_est, color='#386cb0', lw=1.6)
    axes[0, 1].set_title('Base Linear Velocity RMSE (m/s)')
    axes[0, 1].set_xlabel('Update')
    axes[0, 1].set_ylabel('RMSE (m/s)')
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(u, loss, color='#e7298a', lw=1.6)
    axes[1, 0].set_yscale('log')
    axes[1, 0].set_title('Robust Huber+MSE Estimator Loss (log scale)')
    axes[1, 0].set_xlabel('Update')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(u, clip, color='#7570b3', lw=1.5)
    axes[1, 1].set_title('F_phys Skip Clip Fraction (>=150 N, %)')
    axes[1, 1].set_xlabel('Update')
    axes[1, 1].set_ylabel('Clip (%)')
    axes[1, 1].grid(True, alpha=0.3)

    fig.suptitle('Stage 3B Frozen-Base Denoised F_phys + Residual MLP Training (4,000 Updates)', fontsize=13)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main():
    assert not os.environ.get('UNIFP_GPU_UUID', '').strip()
    assert os.environ.get('CUDA_VISIBLE_DEVICES', None) == ''
    em_sha = sha256_file(CODE / 'bootstrap/eval_metrics.py')
    assert em_sha == EXPECTED_EVAL_METRICS_SHA256

    manifest = json.loads(Path(os.environ['UNIFP_STAGE3B_RUN_MANIFEST']).resolve(strict=True).read_text())
    delivery = Path(manifest['delivery_dir']).resolve()
    rep = delivery / 'report'
    rep.mkdir(parents=True, exist_ok=True)

    # 1. Training summary + health plot
    train_run = Path(manifest['train_run']).resolve(strict=True)
    rows = [json.loads(line) for line in (train_run / 'training.jsonl').read_text().splitlines() if line.strip()]
    by_u = {int(r['update']): r for r in rows}
    milestones = {('u%d' % mu): by_u[mu] for mu in (1, 100, 500, 1000, 2000, 3000, 4000) if mu in by_u}
    _plot_training_curves(train_run / 'training.jsonl', rep / 'training_health.png')
    train_summary = {
        'train_run': str(train_run),
        'total_updates': len(rows),
        'actor_frozen_post_check': json.loads((train_run / 'frozen-actor-post-check.json').read_text()),
        'milestones': milestones,
        'model_4000': {
            'path': str(train_run / 'models/model_4000.pt'),
            'bytes': int((train_run / 'models/model_4000.pt').stat().st_size),
            'sha256': sha256_file(train_run / 'models/model_4000.pt'),
        },
    }
    write_json(rep / 'training_summary.json', train_summary)

    # 2. Suite A 3-way independent replay (Polish4K vs Stage 3A vs Stage 3B)
    p4k_nf = [_replay_suite_a_run(Path(p), has_fphys=False) for p in manifest['polish4k_suite_a_noforce_runs']]
    p4k_f = [_replay_suite_a_run(Path(p), has_fphys=False) for p in manifest['polish4k_suite_a_force_runs']]
    s3a_nf = [_replay_suite_a_run(Path(p), has_fphys=True) for p in manifest['stage3a_suite_a_noforce_runs']]
    s3a_f = [_replay_suite_a_run(Path(p), has_fphys=True) for p in manifest['stage3a_suite_a_force_runs']]
    s3b_nf = [_replay_suite_a_run(Path(p), has_fphys=True) for p in manifest['stage3b_suite_a_noforce_runs']]
    s3b_f = [_replay_suite_a_run(Path(p), has_fphys=True) for p in manifest['stage3b_suite_a_force_runs']]

    sa_out = {
        'eval_metrics_sha256': em_sha,
        'polish4k_noforce': _aggregate_suite_a(p4k_nf, include_fphys=False),
        'stage3a_noforce': _aggregate_suite_a(s3a_nf, include_fphys=True),
        'stage3b_noforce': _aggregate_suite_a(s3b_nf, include_fphys=True),
        'polish4k_force': _aggregate_suite_a(p4k_f, include_fphys=False),
        'stage3a_force': _aggregate_suite_a(s3a_f, include_fphys=True),
        'stage3b_force': _aggregate_suite_a(s3b_f, include_fphys=True),
        'per_seed_stage3b_noforce': s3b_nf,
        'per_seed_stage3b_force': s3b_f,
    }
    write_json(rep / 'suite_a_summary.json', sa_out)

    # 3. Suite B 3-way comparison
    sb_out = {
        'polish4k_nodr': _summarize_suite_b(Path(manifest['polish4k_suite_b_nodr_run']) / 'spectrum.json', include_fphys=False),
        'stage3a_nodr': _summarize_suite_b(Path(manifest['stage3a_suite_b_nodr_run']) / 'spectrum.json', include_fphys=True),
        'stage3b_nodr': _summarize_suite_b(Path(manifest['stage3b_suite_b_nodr_run']) / 'spectrum.json', include_fphys=True),
        'polish4k_playdr': _summarize_suite_b(Path(manifest['polish4k_suite_b_playdr_run']) / 'spectrum.json', include_fphys=False),
        'stage3a_playdr': _summarize_suite_b(Path(manifest['stage3a_suite_b_playdr_run']) / 'spectrum.json', include_fphys=True),
        'stage3b_playdr': _summarize_suite_b(Path(manifest['stage3b_suite_b_playdr_run']) / 'spectrum.json', include_fphys=True),
    }
    write_json(rep / 'suite_b_summary.json', sb_out)

    # 4. 50 Hz chassis/wheel posture regression (Polish4K vs Stage 3A vs Stage 3B)
    tr_out = {'polish4k': {}, 'stage3a': {}, 'stage3b': {}}
    for tag in ('polish4k', 'stage3a', 'stage3b'):
        for traj_name, rdir in manifest[tag + '_trace_runs'].items():
            tr_out[tag][traj_name] = _analyze_trace_phases(Path(rdir), traj_name)
    write_json(rep / 'chassis_50hz_regressions.json', tr_out)

    # 5. Copy denoising probe report
    probe_json = Path(manifest['denoise_probe_run']) / 'denoise_probe.json'
    write_json(rep / 'denoise_probe.json', json.loads(probe_json.read_text()))

    print(
        'STAGE3B_ANALYZE_COMPLETE '
        'SuiteA_noforce: P4K=%.3fN 3A=%.3fN 3B=%.3fN (p50=%.3f p95=%.3f) | '
        'SuiteA_force: P4K=%.3fN 3A=%.3fN 3B=%.3fN (nz=%.3fN) | '
        'SuiteB_playdr_in33: P4K=%.3fN 3A=%.3fN 3B=%.3fN (out9=%.3fN)'
        % (
            sa_out['polish4k_noforce']['pred_all_rmse_N'],
            sa_out['stage3a_noforce']['pred_all_rmse_N'],
            sa_out['stage3b_noforce']['pred_all_rmse_N'],
            sa_out['stage3b_noforce']['pred_all_p50_l2_N'],
            sa_out['stage3b_noforce']['pred_all_p95_l2_N'],
            sa_out['polish4k_force']['pred_all_rmse_N'],
            sa_out['stage3a_force']['pred_all_rmse_N'],
            sa_out['stage3b_force']['pred_all_rmse_N'],
            sa_out['stage3b_force']['pred_nonzero_rmse_N'],
            sb_out['polish4k_playdr']['in33_est_f_rmse_N']['mean'],
            sb_out['stage3a_playdr']['in33_est_f_rmse_N']['mean'],
            sb_out['stage3b_playdr']['in33_est_f_rmse_N']['mean'],
            sb_out['stage3b_playdr']['out9_est_f_rmse_N']['mean'],
        ),
        flush=True,
    )


if __name__ == '__main__':
    main()
