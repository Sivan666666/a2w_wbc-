#!/usr/bin/env python3
"""Pure-CPU analyzer and lightweight delivery packager for a2wz1-stage3a-fphys-resmlp-frozen-3k-20261214.

Must be run with CUDA hidden (unset UNIFP_GPU_UUID && CUDA_VISIBLE_DEVICES="").
Independently replays all Stage 3A Suite A chunks through verbatim bootstrap/eval_metrics.py,
computes matched force-band 3-way ablations (Polish4K vs F_phys alone vs Stage 3A F_phys + delta_F),
compares Suite B (42 regimes No-DR & PLAY-DR) and 4 headless closed-loop trajectories against Polish4K,
renders training/ablation figures, and writes lightweight JSON summaries + INDEX.json (NO .pt / .npz copies).
"""
import json
import math
import os
import subprocess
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

PLAN_ID = 'a2wz1-stage3a-fphys-resmlp-frozen-3k-20261214'
EXPECTED_EVAL_METRICS_SHA256 = '3dc6291e8d8a43edf76e9bf7ff6a67abdffb53a970b9adf5c6f2db6a07963fbc'
POLISH4K_DELIVERY = ROOT / 'deliveries/a2wz1-stage2-clean60n-h043-kd15-polish-4k-20261212'

# Out-of-envelope 9 regimes in 42-regime Suite B (> [60, 30, 40] N)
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


def _vec_stats(err, mask):
    x = np.asarray(err, dtype=np.float64)[mask]
    if len(x) == 0:
        return {'n': 0, 'mean_l2': None, 'vector_rmse': None, 'axis_rmse': None, 'axis_bias': None}
    sq = np.sum(x * x, axis=-1)
    return {
        'n': int(len(x)),
        'mean_l2': float(np.sqrt(sq).mean()),
        'vector_rmse': float(np.sqrt(sq.mean())),
        'axis_rmse': np.sqrt((x * x).mean(axis=0)).tolist(),
        'axis_bias': x.mean(axis=0).tolist(),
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
    all_rmse = summ['metrics']['gripper_force_est_N']['all']['vector_rmse']
    nz_rmse = summ['metrics']['gripper_force_est_N']['nonzero_external']['vector_rmse']
    z_rmse = summ['metrics']['gripper_force_est_N']['zero_external']['vector_rmse']

    bands_pred = {}
    bands_fphys = {}
    for bname, lo, hi in FORCE_BANDS:
        bm = main & (gt_norm > lo) & (gt_norm <= hi)
        bands_pred[bname] = _vec_stats(pred - gt, bm)
        if has_fphys and 'f_phys_pred_yaw_N' in data:
            fp = data['f_phys_pred_yaw_N'].astype(np.float64)
            bands_fphys[bname] = _vec_stats(fp - gt, bm)

    fphys_overall = None
    if has_fphys and 'f_phys_pred_yaw_N' in data:
        fp = data['f_phys_pred_yaw_N'].astype(np.float64)
        fp_all = _vec_stats(fp - gt, main)
        fp_z = _vec_stats(fp - gt, main & (~nz))
        fp_nz = _vec_stats(fp - gt, main & nz)
        fphys_overall = {
            'all': fp_all,
            'zero_external': fp_z,
            'nonzero_external': fp_nz,
            'all_rmse_over_ext_rms': (float(fp_all['vector_rmse'] / ext_rms_all) if (ext_rms_all and ext_rms_all > 1e-6 and fp_all['vector_rmse'] is not None) else None),
            'nonzero_rmse_over_ext_rms_nonzero': (float(fp_nz['vector_rmse'] / ext_rms_nz) if (ext_rms_nz and ext_rms_nz > 1e-6 and fp_nz['vector_rmse'] is not None) else None),
            'force_bands': bands_fphys,
        }

    done_main = data['done'].astype(bool) & main
    to_main = data['termination_flags'][..., 3].astype(bool) & main
    non_to = int((done_main & (~to_main)).sum())
    v_rmse = _vec_stats(data['base_lin_vel_pred_m_s'] - data['base_lin_vel_label_m_s'], main)['vector_rmse']
    ee_int_rmse = _vec_stats(data['ee_position_world_m'] - data['ee_internal_offset_target_world_m'], main)['vector_rmse']

    return {
        'run_dir': str(run_dir),
        'validation': val,
        'exposure': summ['exposure'],
        'external_vector_rms_nonzero_N': ext_rms_nz,
        'pred_all': summ['metrics']['gripper_force_est_N']['all'],
        'pred_zero': summ['metrics']['gripper_force_est_N']['zero_external'],
        'pred_nonzero': summ['metrics']['gripper_force_est_N']['nonzero_external'],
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


def _mean_dict(runs_list, getter):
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
        'pred_all_rmse_N': _mean_dict(runs_list, lambda r: r['pred_all']['vector_rmse']),
        'pred_all_axis_rmse_N': _mean_dict(runs_list, lambda r: r['pred_all']['axis_rmse']),
        'pred_zero_rmse_N': _mean_dict(runs_list, lambda r: r['pred_zero']['vector_rmse']),
        'pred_nonzero_rmse_N': _mean_dict(runs_list, lambda r: r['pred_nonzero']['vector_rmse']),
        'pred_nonzero_axis_rmse_N': _mean_dict(runs_list, lambda r: r['pred_nonzero']['axis_rmse']),
        'external_vector_rms_all_N': _mean_dict(runs_list, lambda r: r['exposure']['external_vector_rms_N']),
        'external_vector_rms_nonzero_N': _mean_dict(runs_list, lambda r: r['external_vector_rms_nonzero_N']),
        'all_rmse_over_ext_rms': _mean_dict(runs_list, lambda r: r['all_rmse_over_ext_rms']),
        'nonzero_rmse_over_ext_rms_nonzero': _mean_dict(runs_list, lambda r: r['nonzero_rmse_over_ext_rms_nonzero']),
        'force_bands_rmse_N': {
            b: _mean_dict(runs_list, lambda r, bb=b: r['force_bands'][bb]['vector_rmse'])
            for b, _, _ in FORCE_BANDS
        },
        'est_v_base_rmse_m_s': _mean_dict(runs_list, lambda r: r['est_v_base_rmse_m_s']),
        'ee_offset_world_rmse_m': _mean_dict(runs_list, lambda r: r['ee_offset_world_rmse_m']),
        'ee_offset_internal_world_rmse_m': _mean_dict(runs_list, lambda r: r['ee_offset_internal_world_rmse_m']),
        'base_xy_rmse_m_s': _mean_dict(runs_list, lambda r: r['base_xy_rmse_m_s']),
        'non_timeout_resets_total': int(sum(r['non_timeout_resets_main'] for r in runs_list)),
        'non_wheel_contact_rate': _mean_dict(runs_list, lambda r: r['non_wheel_contact_rate']),
        'height_mean_m': _mean_dict(runs_list, lambda r: r['height_mean_m']),
        'pitch_mean_deg': _mean_dict(runs_list, lambda r: r['pitch_mean_deg']),
    }
    if include_fphys and runs_list[0]['f_phys_alone'] is not None:
        out['f_phys_alone'] = {
            'all_rmse_N': _mean_dict(runs_list, lambda r: r['f_phys_alone']['all']['vector_rmse']),
            'all_axis_rmse_N': _mean_dict(runs_list, lambda r: r['f_phys_alone']['all']['axis_rmse']),
            'zero_rmse_N': _mean_dict(runs_list, lambda r: r['f_phys_alone']['zero_external']['vector_rmse']),
            'nonzero_rmse_N': _mean_dict(runs_list, lambda r: r['f_phys_alone']['nonzero_external']['vector_rmse']),
            'nonzero_axis_rmse_N': _mean_dict(runs_list, lambda r: r['f_phys_alone']['nonzero_external']['axis_rmse']),
            'all_rmse_over_ext_rms': _mean_dict(runs_list, lambda r: r['f_phys_alone']['all_rmse_over_ext_rms']),
            'nonzero_rmse_over_ext_rms_nonzero': _mean_dict(runs_list, lambda r: r['f_phys_alone']['nonzero_rmse_over_ext_rms_nonzero']),
            'force_bands_rmse_N': {
                b: _mean_dict(runs_list, lambda r, bb=b: r['f_phys_alone']['force_bands'][bb]['vector_rmse'])
                for b, _, _ in FORCE_BANDS
            },
        }
    return out


def _summarize_suite_b(spec_json_path: Path, include_fphys=False):
    d = json.loads(spec_json_path.read_text())
    regs = d['regimes']
    in33 = {k: v for k, v in regs.items() if k not in OUT9_NAMES}
    out9 = {k: v for k, v in regs.items() if k in OUT9_NAMES}
    act_in = {k: v for k, v in in33.items() if v['category'] == 'active'}
    eq_hi = {k: v for k, v in in33.items() if k in ('B37_eq_park_60N_x', 'B41_highZ_0p85_eq60N_x')}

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
        'eq60_est_f_rmse_N': _agg(eq_hi, 'est_f_rmse_N'),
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
            'B02_X10_rmse_N': regs['B02_pass_X_10N'].get('f_phys_rmse_N'),
            'B03_X20_rmse_N': regs['B03_pass_X_20N'].get('f_phys_rmse_N'),
            'B24_roll10_rmse_N': regs['B24_roll_pass_10N_xy'].get('f_phys_rmse_N'),
            'B25_roll20_rmse_N': regs['B25_roll_pass_20N_xy'].get('f_phys_rmse_N'),
            'active_in_rmse_N': _agg(act_in, 'f_phys_rmse_N'),
            'B37_eq60_rmse_N': regs['B37_eq_park_60N_x'].get('f_phys_rmse_N'),
            'B41_highZ_eq60_rmse_N': regs['B41_highZ_0p85_eq60N_x'].get('f_phys_rmse_N'),
        }
    return out


def _summarize_headless(run_dir: Path):
    s = json.loads((run_dir / 'summary.json').read_text())
    fm = s['full_run']
    fphys_rmse = None
    tp = run_dir / 'trace.npz'
    if tp.is_file():
        z = np.load(tp)
        if 'f_phys_yaw_N' in z and 'applied_f_ext_local' in z:
            df = z['f_phys_yaw_N'][:, 0] - z['applied_f_ext_local'][:, 0]
            fphys_rmse = round(float(np.sqrt(np.mean(np.sum(df * df, axis=-1)))), 3)
        z.close()
    return {
        'run_dir': str(run_dir),
        'fails': int(fm['fails_full_ep']),
        'ee_hybrid_cm': fm['ee_hybrid_cm'],
        'ee_target_hybrid_cm': fm['ee_target_hybrid_cm'],
        'pitch_deg': fm['pitch_deg'],
        'roll_abs_p95_deg': fm.get('roll_abs_p95_deg'),
        'height_m': fm.get('height_m', fm.get('base_rel_height_m')),
        'non_wheel_contact_rate': fm['non_wheel_contact_rate'],
        'est_f_ee_rmse_N': fm['est_f_ee_rmse_N'],
        'f_phys_rmse_N': fphys_rmse,
        'est_v_base_rmse_m_s': fm['est_v_base_rmse_m_s'],
    }


def _plot_training_curves(train_jsonl: Path, out_png: Path):
    rows = [json.loads(line) for line in train_jsonl.read_text().splitlines() if line.strip()]
    u = [r['update'] for r in rows]
    f_phys = [r['f_phys_rmse_N'] for r in rows]
    f_est = [r['est_f_ee_rmse_N'] for r in rows]
    d_f = [r['delta_f_rms_N'] for r in rows]
    v_est = [r['est_v_base_rmse_m_s'] for r in rows]
    loss = [r['mean_estimator_loss'] for r in rows]
    h = [r['mean_height_m'] for r in rows]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=140)
    axes[0, 0].plot(u, f_phys, label='F_phys alone RMSE (N)', color='#d95f02', alpha=0.85)
    axes[0, 0].plot(u, f_est, label='Stage 3A (F_phys + dF) RMSE (N)', color='#1b9e77', lw=1.8)
    axes[0, 0].plot(u, d_f, label='|delta_F| RMS (N)', color='#7570b3', ls='--', alpha=0.85)
    axes[0, 0].set_title('Force Estimation Convergence (Full [60,30,40] N + DR)')
    axes[0, 0].set_xlabel('Update')
    axes[0, 0].set_ylabel('Force (N)')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].plot(u, v_est, color='#386cb0', lw=1.6)
    axes[0, 1].set_title('Base Linear Velocity RMSE (m/s)')
    axes[0, 1].set_xlabel('Update')
    axes[0, 1].set_ylabel('RMSE (m/s)')
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(u, loss, color='#e7298a', lw=1.6)
    axes[1, 0].set_yscale('log')
    axes[1, 0].set_title('Estimator Residual MSE Loss (log scale)')
    axes[1, 0].set_xlabel('Update')
    axes[1, 0].set_ylabel('MSE')
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(u, h, color='#66a61e', lw=1.5)
    axes[1, 1].axhline(0.43, color='gray', ls=':', lw=1.0, label='Target 0.43 m')
    axes[1, 1].set_title('Frozen Base Closed-Loop Height (m)')
    axes[1, 1].set_xlabel('Update')
    axes[1, 1].set_ylabel('Height (m)')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend(fontsize=8)

    fig.suptitle('Stage 3A Frozen-Base Residual Estimator Training (3,000 Updates)', fontsize=13)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main():
    assert not os.environ.get('UNIFP_GPU_UUID', '').strip(), 'Unset UNIFP_GPU_UUID before CPU analysis!'
    assert os.environ.get('CUDA_VISIBLE_DEVICES', None) == '', 'Set CUDA_VISIBLE_DEVICES="" before CPU analysis!'

    em_sha = sha256_file(CODE / 'bootstrap/eval_metrics.py')
    assert em_sha == EXPECTED_EVAL_METRICS_SHA256, 'eval_metrics.py SHA256 mismatch!'

    cfg_path = Path(os.environ['UNIFP_STAGE3A_RUN_MANIFEST']).resolve(strict=True)
    manifest = json.loads(cfg_path.read_text())
    delivery = Path(manifest['delivery_dir']).resolve()
    rep = delivery / 'report'
    rep.mkdir(parents=True, exist_ok=True)

    # 1. Training milestones & curves
    train_run = Path(manifest['train_run']).resolve(strict=True)
    rows = [json.loads(line) for line in (train_run / 'training.jsonl').read_text().splitlines() if line.strip()]
    by_u = {int(r['update']): r for r in rows}
    milestones = {}
    for mu in (1, 100, 500, 1500, 3000):
        if mu in by_u:
            milestones['u%d' % mu] = by_u[mu]
    _plot_training_curves(train_run / 'training.jsonl', rep / 'training_health.png')
    frozen_check = json.loads((train_run / 'frozen-actor-post-check.json').read_text())
    train_summary = {
        'train_run': str(train_run),
        'total_updates': len(rows),
        'actor_frozen_post_check': frozen_check,
        'milestones': milestones,
        'model_3000': {
            'path': str(train_run / 'models/model_3000.pt'),
            'bytes': int((train_run / 'models/model_3000.pt').stat().st_size),
            'sha256': sha256_file(train_run / 'models/model_3000.pt'),
        },
    }
    write_json(rep / 'training_summary.json', train_summary)

    # 2. Suite A independent replay (Stage 3A + Polish4K matched baseline)
    s3_nf = [_replay_suite_a_run(Path(p), has_fphys=True) for p in manifest['suite_a_noforce_runs']]
    s3_f = [_replay_suite_a_run(Path(p), has_fphys=True) for p in manifest['suite_a_force_runs']]
    p4k_nf = [_replay_suite_a_run(Path(p), has_fphys=False) for p in manifest['polish4k_suite_a_noforce_runs']]
    p4k_f = [_replay_suite_a_run(Path(p), has_fphys=False) for p in manifest['polish4k_suite_a_force_runs']]

    suite_a_summary = {
        'eval_metrics_sha256': em_sha,
        'stage3a_noforce': _aggregate_suite_a(s3_nf, include_fphys=True),
        'stage3a_force': _aggregate_suite_a(s3_f, include_fphys=True),
        'polish4k_noforce': _aggregate_suite_a(p4k_nf, include_fphys=False),
        'polish4k_force': _aggregate_suite_a(p4k_f, include_fphys=False),
        'per_seed_stage3a_noforce': s3_nf,
        'per_seed_stage3a_force': s3_f,
        'per_seed_polish4k_force': p4k_f,
    }
    write_json(rep / 'suite_a_summary.json', suite_a_summary)

    # 3. Suite B 42-regime comparison
    sb_summary = {
        'stage3a_nodr': _summarize_suite_b(Path(manifest['suite_b_nodr_run']) / 'spectrum.json', include_fphys=True),
        'stage3a_playdr': _summarize_suite_b(Path(manifest['suite_b_playdr_run']) / 'spectrum.json', include_fphys=True),
        'polish4k_nodr': _summarize_suite_b(Path(manifest['polish4k_suite_b_nodr_run']) / 'spectrum.json', include_fphys=False),
        'polish4k_playdr': _summarize_suite_b(Path(manifest['polish4k_suite_b_playdr_run']) / 'spectrum.json', include_fphys=False),
    }
    write_json(rep / 'suite_b_summary.json', sb_summary)

    # 4. Headless 4-trajectory posture/turning regressions vs Polish4K
    hl_summary = {'stage3a': {}, 'polish4k': {}}
    for k, p in manifest['headless_runs'].items():
        hl_summary['stage3a'][k] = _summarize_headless(Path(p))
    for k, p in manifest['polish4k_headless_runs'].items():
        hl_summary['polish4k'][k] = _summarize_headless(Path(p))
    write_json(rep / 'headless_regressions.json', hl_summary)

    # 5. Copy physics probe JSON summary
    probe_json = Path(manifest['physics_probe_run']) / 'physics_probe.json'
    write_json(rep / 'physics_probe.json', json.loads(probe_json.read_text()))

    print(
        'STAGE3A_ANALYZE_COMPLETE '
        'SuiteA_force: Polish4K=%.3fN Fphys=%.3fN Stage3A=%.3fN | '
        'SuiteA_noforce: Polish4K=%.3fN Fphys=%.3fN Stage3A=%.3fN | '
        'SuiteB_playdr_in33: Polish4K=%.3fN Fphys=%.3fN Stage3A=%.3fN'
        % (
            suite_a_summary['polish4k_force']['pred_all_rmse_N'],
            suite_a_summary['stage3a_force']['f_phys_alone']['all_rmse_N'],
            suite_a_summary['stage3a_force']['pred_all_rmse_N'],
            suite_a_summary['polish4k_noforce']['pred_all_rmse_N'],
            suite_a_summary['stage3a_noforce']['f_phys_alone']['all_rmse_N'],
            suite_a_summary['stage3a_noforce']['pred_all_rmse_N'],
            sb_summary['polish4k_playdr']['in33_est_f_rmse_N']['mean'],
            sb_summary['stage3a_playdr']['f_phys_alone']['in33_rmse_N']['mean'],
            sb_summary['stage3a_playdr']['in33_est_f_rmse_N']['mean'],
        ),
        flush=True,
    )


if __name__ == '__main__':
    main()
