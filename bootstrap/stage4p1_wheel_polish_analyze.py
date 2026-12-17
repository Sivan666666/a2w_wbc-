#!/usr/bin/env python3
"""Pure-CPU final analyzer for a2wz1-stage4p1-wheel-chatter-polish-20261216.

Generates:
- report/training_health.png (Stage 1 3K PPO + Stage 3 1K Co-Adaptation curves)
- report/training_summary.json
- report/gate_b_ablation.json
- report/suite_a_summary.json (Polish4K vs Stage 3B vs Stage 4 Final vs Stage 4.1 Final)
- report/suite_b_summary.json (Polish4K vs Stage 3B vs Stage 4 Final vs Stage 4.1 Final)
- report/chassis_50hz_regressions.json (S2.2_main vs Stage 3B vs Stage 4 Final vs Stage 4.1 Final + simdemo60 26-30s chatter)
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from bootstrap.isaaclab_bringup_common import sha256_file, write_json
from bootstrap.stage4_gate_a_eval import analyze_trace as analyze_base_trace
from bootstrap.stage4p1_gate_b_eval import analyze_simdemo60_p5_chatter
from bootstrap.stage4_smooth_turn_analyze import (
    EXPECTED_EVAL_METRICS_SHA256,
    _aggregate_suite_a,
    _read_stitched_jsonl,
    _replay_suite_a_run,
    _summarize_suite_b,
)

PLAN_ID = 'a2wz1-stage4p1-wheel-chatter-polish-20261216'


def _summarize_ppo3k(run_dirs):
    run_dirs = [Path(d).resolve(strict=True) for d in run_dirs]
    final_dir = run_dirs[-1]
    rows = _read_stitched_jsonl(run_dirs)
    by_u = {int(r['update']): r for r in rows}
    milestones = {('u%d' % mu): by_u[mu] for mu in (1, 100, 150, 500, 1000, 2000, 3000) if mu in by_u}
    m3k = final_dir / 'models/model_3000.pt'
    return {
        'run_dirs': [str(d) for d in run_dirs],
        'final_run_dir': str(final_dir),
        'total_updates': len(rows),
        'frozen_estimator_post_check': json.loads((final_dir / 'frozen-estimator-post-check.json').read_text()),
        'milestones': milestones,
        'model_3000': {
            'path': str(m3k),
            'bytes': int(m3k.stat().st_size),
            'sha256': sha256_file(m3k),
        } if m3k.is_file() else None,
    }


def _summarize_coadapt1k(run_dirs):
    run_dirs = [Path(d).resolve(strict=True) for d in run_dirs]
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


def _plot_health(ppo_runs, coadapt_runs, out_png: Path):
    rp = _read_stitched_jsonl(ppo_runs)
    up = [r['update'] for r in rp]
    rc = _read_stitched_jsonl(coadapt_runs) if coadapt_runs else []

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.5), dpi=140)

    axes[0, 0].plot(up, [r['mean_reward'] for r in rp], color='#1b9e77', lw=1.5, label='Mean Reward')
    axes[0, 0].axvline(150, color='#666666', ls='--', lw=1.0, label='Unfreeze (u=150)')
    axes[0, 0].set_title('Stage 4.1 PPO (3K): Mean Reward')
    axes[0, 0].set_xlabel('Update')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].plot(up, [r['mean_height_m'] for r in rp], color='#386cb0', lw=1.5, label='Mean Height (m)')
    axes[0, 1].axhline(0.40, color='#666666', ls=':', lw=1.0, label='0.40 m ref')
    axes[0, 1].axhline(0.43, color='#d95f02', ls=':', lw=1.0, label='0.43 m target')
    axes[0, 1].set_title('Stage 4.1 PPO: Mean Base Height (m)')
    axes[0, 1].set_xlabel('Update')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(fontsize=8)

    axes[0, 2].plot(up, [r['action_rate_wheel_rms'] for r in rp], color='#e7298a', lw=1.5, label='Wheel Action Rate [18:22] RMS')
    axes[0, 2].set_title('Stage 4.1 PPO: Wheel Action Rate [18:22]')
    axes[0, 2].set_xlabel('Update')
    axes[0, 2].grid(True, alpha=0.3)
    axes[0, 2].legend(fontsize=8)

    axes[1, 0].plot(up, [r['ang_vel_xy_rms'] for r in rp], color='#7570b3', lw=1.4, label='ang_vel_xy RMS')
    axes[1, 0].plot(up, [r['yaw_track_rmse'] for r in rp], color='#1b9e77', lw=1.4, label='yaw_track RMSE')
    axes[1, 0].set_title('Stage 4.1 PPO: Body Roll/Pitch Rate & Yaw Tracking')
    axes[1, 0].set_xlabel('Update')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(fontsize=8)

    if rc:
        uc = [r['update'] for r in rc]
        axes[1, 1].plot(uc, [r['f_phys_rmse_N'] for r in rc], color='#d95f02', alpha=0.75, label='F_phys skip (N)')
        axes[1, 1].plot(uc, [r['est_f_ee_rmse_N'] for r in rc], color='#1b9e77', lw=1.7, label='All Force RMSE (N)')
        axes[1, 1].plot(uc, [r['est_f_zero_rmse_N'] for r in rc], color='#386cb0', lw=1.4, label='Zero-Force RMSE (N)')
        axes[1, 1].set_title('Stage 3 Co-Adapt (1K): Force RMSE')
        axes[1, 1].set_xlabel('Update')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].legend(fontsize=8)

        axes[1, 2].plot(uc, [r['mean_estimator_loss'] for r in rc], color='#e7298a', lw=1.6, label='Huber+MSE Loss')
        axes[1, 2].set_yscale('log')
        axes[1, 2].set_title('Stage 3 Co-Adapt: Estimator Loss (log)')
        axes[1, 2].set_xlabel('Update')
        axes[1, 2].grid(True, alpha=0.3)
        axes[1, 2].legend(fontsize=8)
    else:
        axes[1, 1].text(0.5, 0.5, 'Stage 3 Not Run (Gate B Stopped)', ha='center', va='center')
        axes[1, 1].axis('off')
        axes[1, 2].axis('off')

    fig.suptitle('Stage 4.1 Wheel-Chatter Polish PPO (3K, Frozen Est) + Co-Adapt (1K, Frozen Actor)', fontsize=13)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main():
    assert not os.environ.get('UNIFP_GPU_UUID', '').strip()
    assert os.environ.get('CUDA_VISIBLE_DEVICES', None) == ''
    em_sha = sha256_file(CODE / 'bootstrap/eval_metrics.py')
    assert em_sha == EXPECTED_EVAL_METRICS_SHA256

    manifest = json.loads(Path(os.environ['UNIFP_STAGE4P1_RUN_MANIFEST']).resolve(strict=True).read_text())
    delivery = Path(manifest['delivery_dir']).resolve()
    rep = delivery / 'report'
    rep.mkdir(parents=True, exist_ok=True)

    ppo_runs = manifest['ppo_3k_runs']
    coadapt_runs = manifest.get('coadapt_1k_runs') or []
    _plot_health(ppo_runs, coadapt_runs, rep / 'training_health.png')
    write_json(rep / 'training_summary.json', {
        'plan_id': PLAN_ID,
        'ppo_3k': _summarize_ppo3k(ppo_runs),
        'coadapt_1k': _summarize_coadapt1k(coadapt_runs) if coadapt_runs else None,
    })

    if manifest.get('gate_b_json'):
        write_json(rep / 'gate_b_ablation.json', json.loads(Path(manifest['gate_b_json']).resolve(strict=True).read_text()))

    if manifest.get('stage4p1_suite_a_noforce_runs'):
        sa_out = {'eval_metrics_sha256': em_sha}
        for key, has_fp in [
            ('polish4k', False),
            ('stage3b', True),
            ('stage4', True),
            ('stage4p1', True),
        ]:
            nf_runs = [_replay_suite_a_run(Path(p), has_fphys=has_fp) for p in manifest[key + '_suite_a_noforce_runs']]
            f_runs = [_replay_suite_a_run(Path(p), has_fphys=has_fp) for p in manifest[key + '_suite_a_force_runs']]
            sa_out[key + '_noforce'] = _aggregate_suite_a(nf_runs, include_fphys=has_fp)
            sa_out[key + '_force'] = _aggregate_suite_a(f_runs, include_fphys=has_fp)
            if key == 'stage4p1':
                sa_out['per_seed_stage4p1_noforce'] = nf_runs
                sa_out['per_seed_stage4p1_force'] = f_runs
        write_json(rep / 'suite_a_summary.json', sa_out)
    else:
        sa_out = None

    if manifest.get('stage4p1_suite_b_nodr_run'):
        sb_out = {}
        for key, has_fp in [
            ('polish4k', False),
            ('stage3b', True),
            ('stage4', True),
            ('stage4p1', True),
        ]:
            sb_out[key + '_nodr'] = _summarize_suite_b(Path(manifest[key + '_suite_b_nodr_run']) / 'spectrum.json', include_fphys=has_fp)
            sb_out[key + '_playdr'] = _summarize_suite_b(Path(manifest[key + '_suite_b_playdr_run']) / 'spectrum.json', include_fphys=has_fp)
        write_json(rep / 'suite_b_summary.json', sb_out)
    else:
        sb_out = None

    if manifest.get('trace_models'):
        tr_out = {'simdemo60_p5_chatter': {}, 'models': {}}
        for mname, trajs in manifest['trace_models'].items():
            tr_out['models'][mname] = {}
            for tname, rdir in trajs.items():
                if rdir and (Path(rdir) / 'trace.npz').is_file():
                    tr_out['models'][mname][tname] = analyze_base_trace(Path(rdir), tname)
                    if tname == 'author_simdemo60':
                        tr_out['simdemo60_p5_chatter'][mname] = analyze_simdemo60_p5_chatter(Path(rdir))
        write_json(rep / 'chassis_50hz_regressions.json', tr_out)

    if sa_out and sb_out:
        print(
            'STAGE4P1_ANALYZE_COMPLETE | '
            'SuiteA_nf: S4=%.3fN S4.1=%.3fN (h=%.4fm resets=%d) | '
            'SuiteA_f: S4=%.3fN S4.1=%.3fN (nz=%.3fN rel=%.2f%%) | '
            'SuiteB_playdr_in33: S4=%.3fN S4.1=%.3fN (out9=%.3fN)'
            % (
                sa_out['stage4_noforce']['pred_all_rmse_N'],
                sa_out['stage4p1_noforce']['pred_all_rmse_N'],
                sa_out['stage4p1_noforce']['height_mean_m'],
                sa_out['stage4p1_noforce']['non_timeout_resets_total'],
                sa_out['stage4_force']['pred_all_rmse_N'],
                sa_out['stage4p1_force']['pred_all_rmse_N'],
                sa_out['stage4p1_force']['pred_nonzero_rmse_N'],
                sa_out['stage4p1_force']['nonzero_rmse_over_ext_rms_nonzero'] * 100.0,
                sb_out['stage4_playdr']['in33_est_f_rmse_N']['mean'],
                sb_out['stage4p1_playdr']['in33_est_f_rmse_N']['mean'],
                sb_out['stage4p1_playdr']['out9_est_f_rmse_N']['mean'],
            ),
            flush=True,
        )
    else:
        print('STAGE4P1_ANALYZE_COMPLETE (diagnostic only, Gate B stopped)', flush=True)


if __name__ == '__main__':
    main()
