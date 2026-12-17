#!/usr/bin/env python3
"""Pure-CPU final analyzer for a2wz1-stage4-smooth-turn-reward-tuning-20261215.

Must be run with CUDA hidden (unset UNIFP_GPU_UUID && CUDA_VISIBLE_DEVICES="").
Independently:
1. Summarizes Arm A & Arm B Stage 1 PPO (4K updates, frozen Stage 3B Estimator) and Stage 3 Co-Adaptation
   (1K updates, frozen winning Actor-Critic) + renders report/training_health.png.
2. Replays Suite A chunks through verbatim bootstrap/eval_metrics.py (Polish4K vs Stage 3B vs Stage 4 Winner).
3. Compares Suite B 42-regime No-DR & PLAY-DR (Polish4K vs Stage 3B vs Stage 4 Winner).
4. Runs 50 Hz chassis/turning smoothness & posture comparison (S2.2_main, Polish4K, Stage 3B, Stage 4 Winner).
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
from bootstrap.stage4_gate_a_eval import analyze_trace as analyze_gate_a_trace

PLAN_ID = 'a2wz1-stage4-smooth-turn-reward-tuning-20261215'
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
    assert val.get('terminal_reset_masks_exact') is True, 'validate_raw failed on %s: %s' % (run_dir, val)
    assert float(val['force_frame_scale_max_abs_error_N']) <= float(val['atol_force_N']), val
    assert float(val['offset_target_max_abs_error_m']) <= float(val['atol_offset_m']), val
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


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _read_stitched_jsonl(run_dirs):
    """Stitch training.jsonl across yield-resumed run segments in chronological order (dedup by update)."""
    if isinstance(run_dirs, (str, Path)):
        run_dirs = [run_dirs]
    by_u = {}
    for rd in run_dirs:
        p = Path(rd) / 'training.jsonl'
        if p.is_file():
            for r in _read_jsonl(p):
                by_u[int(r['update'])] = r
    return [by_u[u] for u in sorted(by_u.keys())]


def _summarize_ppo_run(run_dirs):
    if isinstance(run_dirs, (str, Path)):
        run_dirs = [run_dirs]
    run_dirs = [Path(rd).resolve(strict=True) for rd in run_dirs]
    final_dir = run_dirs[-1]
    rows = _read_stitched_jsonl(run_dirs)
    by_u = {int(r['update']): r for r in rows}
    milestones = {('u%d' % mu): by_u[mu] for mu in (1, 100, 200, 500, 1000, 2000, 3000, 4000) if mu in by_u}
    m4k = final_dir / 'models/model_4000.pt'
    return {
        'run_dirs': [str(d) for d in run_dirs],
        'final_run_dir': str(final_dir),
        'total_updates': len(rows),
        'frozen_estimator_post_check': json.loads((final_dir / 'frozen-estimator-post-check.json').read_text()),
        'milestones': milestones,
        'model_4000': {
            'path': str(m4k),
            'bytes': int(m4k.stat().st_size),
            'sha256': sha256_file(m4k),
        } if m4k.is_file() else None,
    }


def _summarize_coadapt_run(run_dirs):
    if isinstance(run_dirs, (str, Path)):
        run_dirs = [run_dirs]
    run_dirs = [Path(rd).resolve(strict=True) for rd in run_dirs]
    final_dir = run_dirs[-1]
    rows = _read_stitched_jsonl(run_dirs)
    by_u = {int(r['update']): r for r in rows}
    milestones = {('u%d' % mu): by_u[mu] for mu in (1, 100, 250, 500, 750, 1000) if mu in by_u}
    mfin = final_dir / 'models/model_final.pt'
    return {
        'run_dirs': [str(d) for d in run_dirs],
        'final_run_dir': str(final_dir),
        'total_updates': len(rows),
        'frozen_actor_post_check': json.loads((final_dir / 'frozen-actor-post-check.json').read_text()),
        'milestones': milestones,
        'model_final': {
            'path': str(mfin),
            'bytes': int(mfin.stat().st_size),
            'sha256': sha256_file(mfin),
        } if mfin.is_file() else None,
    }


def _plot_training_health(arm_a_runs, arm_b_runs, coadapt_runs, winner_label: str, out_png: Path):
    ra = _read_stitched_jsonl(arm_a_runs)
    rb = _read_stitched_jsonl(arm_b_runs)
    ua = [r['update'] for r in ra]
    ub = [r['update'] for r in rb]

    rc = _read_stitched_jsonl(coadapt_runs) if coadapt_runs else []
    has_co = len(rc) > 0
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.5), dpi=140)

    # Panel 1: Mean Reward
    axes[0, 0].plot(ua, [r['mean_reward'] for r in ra], label='Arm A (H043/KD15)', color='#1b9e77', lw=1.5)
    axes[0, 0].plot(ub, [r['mean_reward'] for r in rb], label='Arm B (H046/KD10)', color='#d95f02', lw=1.5)
    axes[0, 0].axvline(200, color='#666666', ls='--', lw=1.0, label='Actor unfreeze (u=200)')
    axes[0, 0].set_title('Stage 1 PPO: Mean Episode Reward')
    axes[0, 0].set_xlabel('Update')
    axes[0, 0].set_ylabel('Mean Reward')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=8)

    # Panel 2: Height & FL_hip
    ax2 = axes[0, 1]
    ax2.plot(ua, [r['mean_height_m'] for r in ra], label='Arm A h (m)', color='#1b9e77', lw=1.5)
    ax2.plot(ub, [r['mean_height_m'] for r in rb], label='Arm B h (m)', color='#d95f02', lw=1.5)
    ax2.axhline(0.43, color='#1b9e77', ls=':', lw=1.0, alpha=0.7)
    ax2.axhline(0.46, color='#d95f02', ls=':', lw=1.0, alpha=0.7)
    ax2.set_title('Stage 1 PPO: Mean Height & Action Std')
    ax2.set_xlabel('Update')
    ax2.set_ylabel('Base Height (m)')
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8, loc='lower right')

    # Panel 3: NWC% & FL_hip
    ax3 = axes[0, 2]
    ax3.plot(ua, [r['non_wheel_contact_rate'] * 100.0 for r in ra], label='Arm A NWC (%)', color='#1b9e77', lw=1.4)
    ax3.plot(ub, [r['non_wheel_contact_rate'] * 100.0 for r in rb], label='Arm B NWC (%)', color='#d95f02', lw=1.4)
    ax3.set_title('Stage 1 PPO: Non-Wheel Contact Rate (%)')
    ax3.set_xlabel('Update')
    ax3.set_ylabel('NWC (%)')
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=8)

    # Panel 4: Frozen Stage 3B Estimator Live Rollout RMSE during Stage 1 PPO
    ax4 = axes[1, 0]
    ax4.plot(ua, [r['est_f_ee_rmse_N'] for r in ra], label='Arm A Frozen Est F RMSE (N)', color='#1b9e77', lw=1.4)
    ax4.plot(ub, [r['est_f_ee_rmse_N'] for r in rb], label='Arm B Frozen Est F RMSE (N)', color='#d95f02', lw=1.4)
    ax4.set_title('Stage 1 PPO: Frozen Stage 3B Estimator F RMSE')
    ax4.set_xlabel('Update')
    ax4.set_ylabel('Rollout Force RMSE (N)')
    ax4.grid(True, alpha=0.3)
    ax4.legend(fontsize=8)

    if has_co:
        uc = [r['update'] for r in rc]
        axes[1, 1].plot(uc, [r['f_phys_rmse_N'] for r in rc], label='Denoised F_phys skip (N)', color='#d95f02', alpha=0.75)
        axes[1, 1].plot(uc, [r['est_f_ee_rmse_N'] for r in rc], label='Co-adapted All Force (N)', color='#1b9e77', lw=1.7)
        axes[1, 1].plot(uc, [r['est_f_zero_rmse_N'] for r in rc], label='Co-adapted Zero-Force (N)', color='#386cb0', lw=1.4)
        axes[1, 1].set_title('Stage 3 Co-Adapt (%s): Force RMSE' % winner_label)
        axes[1, 1].set_xlabel('Update')
        axes[1, 1].set_ylabel('RMSE (N)')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].legend(fontsize=8)

        axes[1, 2].plot(uc, [r['mean_estimator_loss'] for r in rc], label='Huber+MSE Loss', color='#e7298a', lw=1.6)
        axes[1, 2].set_yscale('log')
        axes[1, 2].set_title('Stage 3 Co-Adapt: Estimator Loss (log)')
        axes[1, 2].set_xlabel('Update')
        axes[1, 2].set_ylabel('Loss')
        axes[1, 2].grid(True, alpha=0.3)
        axes[1, 2].legend(fontsize=8)
    else:
        axes[1, 1].text(0.5, 0.5, 'Stage 3 Co-Adaptation Not Run\n(Gate A stopped cleanly)', ha='center', va='center')
        axes[1, 1].axis('off')
        axes[1, 2].axis('off')

    fig.suptitle('Stage 4 Smooth-Turn Dual-Arm PPO (4K) + Winning Estimator Co-Adaptation (1K)', fontsize=13)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main():
    assert not os.environ.get('UNIFP_GPU_UUID', '').strip()
    assert os.environ.get('CUDA_VISIBLE_DEVICES', None) == ''
    em_sha = sha256_file(CODE / 'bootstrap/eval_metrics.py')
    assert em_sha == EXPECTED_EVAL_METRICS_SHA256

    manifest = json.loads(Path(os.environ['UNIFP_STAGE4_RUN_MANIFEST']).resolve(strict=True).read_text())
    delivery = Path(manifest['delivery_dir']).resolve()
    rep = delivery / 'report'
    rep.mkdir(parents=True, exist_ok=True)

    arm_a_runs = manifest.get('arm_a_ppo_runs') or [manifest['arm_a_ppo_run']]
    arm_b_runs = manifest.get('arm_b_ppo_runs') or [manifest['arm_b_ppo_run']]
    coadapt_runs = manifest.get('coadapt_runs') or ([manifest['coadapt_run']] if manifest.get('coadapt_run') else None)
    winner_arm = manifest.get('winner_arm')
    winner_label = manifest.get('winner_label', str(winner_arm))

    # 1. Training summary + health plot
    _plot_training_health(arm_a_runs, arm_b_runs, coadapt_runs, winner_label, rep / 'training_health.png')
    train_summary = {
        'plan_id': PLAN_ID,
        'winner_arm': winner_arm,
        'winner_label': winner_label,
        'arm_a_ppo': _summarize_ppo_run(arm_a_runs),
        'arm_b_ppo': _summarize_ppo_run(arm_b_runs),
        'winner_coadapt': _summarize_coadapt_run(coadapt_runs) if coadapt_runs else None,
    }
    write_json(rep / 'training_summary.json', train_summary)

    # 2. Gate A ablation copy
    if manifest.get('gate_a_json'):
        gate_a_data = json.loads(Path(manifest['gate_a_json']).resolve(strict=True).read_text())
        write_json(rep / 'gate_a_ablation.json', gate_a_data)

    # 3. Suite A independent replay (Polish4K vs Stage 3B vs Stage 4 Winner)
    if manifest.get('stage4_suite_a_noforce_runs'):
        p4k_nf = [_replay_suite_a_run(Path(p), has_fphys=False) for p in manifest['polish4k_suite_a_noforce_runs']]
        p4k_f = [_replay_suite_a_run(Path(p), has_fphys=False) for p in manifest['polish4k_suite_a_force_runs']]
        s3b_nf = [_replay_suite_a_run(Path(p), has_fphys=True) for p in manifest['stage3b_suite_a_noforce_runs']]
        s3b_f = [_replay_suite_a_run(Path(p), has_fphys=True) for p in manifest['stage3b_suite_a_force_runs']]
        s4_nf = [_replay_suite_a_run(Path(p), has_fphys=True) for p in manifest['stage4_suite_a_noforce_runs']]
        s4_f = [_replay_suite_a_run(Path(p), has_fphys=True) for p in manifest['stage4_suite_a_force_runs']]
        sa_out = {
            'eval_metrics_sha256': em_sha,
            'winner_arm': winner_arm,
            'polish4k_noforce': _aggregate_suite_a(p4k_nf, include_fphys=False),
            'stage3b_noforce': _aggregate_suite_a(s3b_nf, include_fphys=True),
            'stage4_noforce': _aggregate_suite_a(s4_nf, include_fphys=True),
            'polish4k_force': _aggregate_suite_a(p4k_f, include_fphys=False),
            'stage3b_force': _aggregate_suite_a(s3b_f, include_fphys=True),
            'stage4_force': _aggregate_suite_a(s4_f, include_fphys=True),
            'per_seed_stage4_noforce': s4_nf,
            'per_seed_stage4_force': s4_f,
        }
        write_json(rep / 'suite_a_summary.json', sa_out)
    else:
        sa_out = None

    # 4. Suite B 42-regime comparison
    if manifest.get('stage4_suite_b_nodr_run'):
        sb_out = {
            'winner_arm': winner_arm,
            'polish4k_nodr': _summarize_suite_b(Path(manifest['polish4k_suite_b_nodr_run']) / 'spectrum.json', include_fphys=False),
            'stage3b_nodr': _summarize_suite_b(Path(manifest['stage3b_suite_b_nodr_run']) / 'spectrum.json', include_fphys=True),
            'stage4_nodr': _summarize_suite_b(Path(manifest['stage4_suite_b_nodr_run']) / 'spectrum.json', include_fphys=True),
            'polish4k_playdr': _summarize_suite_b(Path(manifest['polish4k_suite_b_playdr_run']) / 'spectrum.json', include_fphys=False),
            'stage3b_playdr': _summarize_suite_b(Path(manifest['stage3b_suite_b_playdr_run']) / 'spectrum.json', include_fphys=True),
            'stage4_playdr': _summarize_suite_b(Path(manifest['stage4_suite_b_playdr_run']) / 'spectrum.json', include_fphys=True),
        }
        write_json(rep / 'suite_b_summary.json', sb_out)
    else:
        sb_out = None

    # 5. 50 Hz chassis & turning smoothness comparison (S2.2_main, Polish4K, Stage 3B, Stage 4 Winner)
    if manifest.get('trace_models'):
        tr_out = {}
        for mname, trajs in manifest['trace_models'].items():
            tr_out[mname] = {}
            for tname, rdir in trajs.items():
                if rdir and (Path(rdir) / 'trace.npz').is_file():
                    tr_out[mname][tname] = analyze_gate_a_trace(Path(rdir), tname)
        write_json(rep / 'chassis_50hz_regressions.json', tr_out)

    if sa_out and sb_out:
        print(
            'STAGE4_ANALYZE_COMPLETE winner=%s | '
            'SuiteA_noforce: 3B=%.3fN S4=%.3fN (p50=%.3f p95=%.3f) | '
            'SuiteA_force: 3B=%.3fN S4=%.3fN (nz=%.3fN) | '
            'SuiteB_playdr_in33: 3B=%.3fN S4=%.3fN (out9=%.3fN)'
            % (
                winner_label,
                sa_out['stage3b_noforce']['pred_all_rmse_N'],
                sa_out['stage4_noforce']['pred_all_rmse_N'],
                sa_out['stage4_noforce']['pred_all_p50_l2_N'],
                sa_out['stage4_noforce']['pred_all_p95_l2_N'],
                sa_out['stage3b_force']['pred_all_rmse_N'],
                sa_out['stage4_force']['pred_all_rmse_N'],
                sa_out['stage4_force']['pred_nonzero_rmse_N'],
                sb_out['stage3b_playdr']['in33_est_f_rmse_N']['mean'],
                sb_out['stage4_playdr']['in33_est_f_rmse_N']['mean'],
                sb_out['stage4_playdr']['out9_est_f_rmse_N']['mean'],
            ),
            flush=True,
        )
    else:
        print('STAGE4_ANALYZE_COMPLETE (diagnostic only, Gate A did not pass)', flush=True)


if __name__ == '__main__':
    main()
