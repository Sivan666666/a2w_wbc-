#!/usr/bin/env python3
"""Pure-CPU aggregator & figure generator for a2wz1-stage2-force-compliance-10k-20261204 lightweight delivery."""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
ROOT = CODE.parent

from bootstrap.isaaclab_bringup_common import sha256_file, write_json

PLAN_ID = 'a2wz1-stage2-force-compliance-10k-20261204'
DELIVERY_ID = 'a2wz1-stage2-force-compliance-10k-20261204'
STAGE1_GYM_METRICS = ROOT / 'deliveries/a2wz1-gym-turnparity-m10k-author-demo-20261204/report/metrics.json'


def _read_json(p):
    return json.loads(Path(p).read_text())


def _load_training_jsonl(train_runs):
    by_u = {}
    for tr in train_runs:
        p = Path(tr) / 'training.jsonl'
        if not p.is_file():
            continue
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            by_u[int(r['update'])] = r
    return [by_u[k] for k in sorted(by_u)]


def _plot_training(recs, out_png: Path):
    u = np.array([r['update'] for r in recs])
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2), dpi=150)
    fig.suptitle(PLAN_ID + ' — Stage 2 Warm-Start + .detach() Estimator + 3D Force/Compliance (10K)', fontsize=12)

    def _vlines(ax):
        for x, c in ((500, '#888'), (1000, '#d62728'), (3000, '#2ca02c')):
            ax.axvline(x, color=c, ls='--', lw=0.8, alpha=0.7)

    ax = axes[0, 0]
    ax.plot(u, [r['mean_reward'] for r in recs], lw=1.1, color='#1f77b4')
    _vlines(ax)
    ax.set_title('Mean Step Reward (30 Terms)')
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.plot(u, [r['est_f_ee_rmse_N'] for r in recs], lw=1.1, color='#d62728', label='F_ee RMSE (N)')
    ax2 = ax.twinx()
    ax2.plot(u, [r['est_v_base_rmse_m_s'] for r in recs], lw=1.0, color='#1f77b4', alpha=0.85, label='v_base RMSE (m/s)')
    _vlines(ax)
    ax.set_title('Detached 24x71D Estimator RMSE')
    ax.legend(loc='upper left', fontsize=8)
    ax2.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[0, 2]
    ax.plot(u, [r['ee_err_cm'] for r in recs], lw=1.1, color='#2ca02c', label='EE target err (cm)')
    ax2 = ax.twinx()
    ax2.plot(u, [r['mean_admittance_cm'] for r in recs], lw=1.0, color='#ff7f0e', alpha=0.85, label='Mean |dp| (cm)')
    _vlines(ax)
    ax.set_title('Compliant Target Tracking & Admittance Shift')
    ax.legend(loc='upper left', fontsize=8)
    ax2.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    ax.plot(u, [r['mean_height_m'] for r in recs], lw=1.1, color='#2ca02c', label='height (m)')
    ax2 = ax.twinx()
    ax2.plot(u, [r['pitch_mean_deg'] for r in recs], lw=1.0, color='#ff7f0e', label='pitch (deg)')
    ax2.plot(u, [r['roll_mean_deg'] for r in recs], lw=0.9, color='#9467bd', label='roll (deg)')
    _vlines(ax)
    ax.set_title('Base Height, Pitch & Roll')
    ax.legend(loc='upper left', fontsize=8)
    ax2.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ax.plot(u, [r['std_leg_mean'] for r in recs], lw=1.0, label='std leg')
    ax.plot(u, [r['std_arm_mean'] for r in recs], lw=1.0, label='std arm')
    ax.plot(u, [r['std_wheel_mean'] for r in recs], lw=1.0, label='std wheel')
    _vlines(ax)
    ax.set_title('Action Std (unclamped exp(log_std))')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 2]
    ax.plot(u, [r['non_wheel_contact_rate'] * 100.0 for r in recs], lw=1.1, color='#d62728', label='non-wheel (%)')
    ax2 = ax.twinx()
    ax2.plot(u, [r['force_scale'] for r in recs], lw=1.0, color='#17becf', ls=':', label='force curriculum')
    ax2.plot(u, [r['gripper_err_rad'] for r in recs], lw=0.9, color='#8c564b', label='gripper MAE (rad)')
    _vlines(ax)
    ax.set_title('Non-Wheel Contact, Force Curriculum & Gripper')
    ax.legend(loc='upper left', fontsize=8)
    ax2.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png)
    plt.close(fig)


def _plot_force_bench(force_run: Path, out_png: Path):
    D = np.load(force_run / 'trace.npz')
    t = D['time']
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.6), dpi=150)
    fig.suptitle('Stage 2 Closed-Loop 3D Force Estimation & Compliant Admittance (No-DR, Noiseless)', fontsize=12)

    panels = [
        (axes[0, 0], 4, 0, 'F1: Passive Step +10N X (env4)'),
        (axes[0, 1], 8, 1, 'F2: Passive Step +20N Y (env8)'),
        (axes[1, 0], 12, 2, 'F3: Passive Step -30N Z (env12)'),
        (axes[1, 1], 16, 0, 'F4: 3D Sinusoid X-axis (env16)'),
    ]
    for ax, ei, ax_i, title in panels:
        f_true = D['applied_f_ext_local'][:, ei, ax_i]
        f_hat = D['est_f_ee_local'][:, ei, ax_i]
        dp_true = (D['ee_hybrid_pos'][:, ei, ax_i] - D['ee_goal_hybrid_pos'][:, ei, ax_i]) * 100.0
        dp_tgt = D['admittance_delta_hybrid'][:, ei, ax_i] * 100.0
        ax.plot(t, f_true, 'k-', lw=1.4, label='F_ext true (N)')
        ax.plot(t, f_hat, 'r-', lw=1.1, alpha=0.85, label='F_hat est (N)')
        ax.set_ylabel('Force (N)')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax2 = ax.twinx()
        ax2.plot(t, dp_tgt, 'g--', lw=1.1, label='Target dp (cm)')
        ax2.plot(t, dp_true, 'b-', lw=1.0, alpha=0.85, label='Actual dp (cm)')
        ax2.set_ylabel('EE shift (cm)')
        ax.legend(loc='upper left', fontsize=7)
        ax2.legend(loc='lower right', fontsize=7)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_png)
    plt.close(fig)


def _collect_run_artifacts(run_dir: Path):
    arts = {}
    for fname in (
        'launch.json', 'status.json', 'result.json', 'summary.json',
        'effective-config.json', 'stdout.log', 'resource.jsonl',
        'training.jsonl', 'trace.npz',
        'author_record48s.mp4', 'author_simdemo60s.mp4', 'force_compliance60s.mp4',
    ):
        fp = run_dir / fname
        if fp.is_file():
            arts[fname] = {'server_path': str(fp), 'bytes': int(fp.stat().st_size), 'sha256': sha256_file(fp)}
    models_dir = run_dir / 'models'
    if models_dir.is_dir():
        for mp in sorted(models_dir.glob('model_*.pt')):
            arts['models/' + mp.name] = {'server_path': str(mp), 'bytes': int(mp.stat().st_size), 'sha256': sha256_file(mp)}
    return arts


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--train-runs', nargs='+', required=True)
    p.add_argument('--record48-run', required=True)
    p.add_argument('--simdemo60-run', required=True)
    p.add_argument('--u06-nodr-run', required=True)
    p.add_argument('--u06-playdr-run', required=True)
    p.add_argument('--force-bench-run', required=True)
    p.add_argument('--force60-run', required=True)
    p.add_argument('--exec-tag', required=True)
    p.add_argument('--delivery-tag', default='delivery/' + DELIVERY_ID)
    a = p.parse_args()

    delivery_dir = ROOT / 'deliveries' / DELIVERY_ID
    (delivery_dir / 'report/keyframes').mkdir(parents=True, exist_ok=True)
    (delivery_dir / 'video').mkdir(parents=True, exist_ok=True)

    recs = _load_training_jsonl(a.train_runs)
    assert recs and recs[-1]['update'] == 10000, 'Training did not reach 10000 updates!'
    train_png = delivery_dir / 'report/training_health_and_estimator.png'
    _plot_training(recs, train_png)

    fb_run = Path(a.force_bench_run).resolve(strict=True)
    fb_png = delivery_dir / 'report/force_compliance_step_response.png'
    _plot_force_bench(fb_run, fb_png)

    video_runs = {
        'author_record48s': Path(a.record48_run).resolve(strict=True),
        'author_simdemo60s': Path(a.simdemo60_run).resolve(strict=True),
        'force_compliance60s': Path(a.force60_run).resolve(strict=True),
    }
    eval_runs = {
        'u06_nodr': Path(a.u06_nodr_run).resolve(strict=True),
        'u06_playdr': Path(a.u06_playdr_run).resolve(strict=True),
        'force_bench': fb_run,
    }

    delivery_files = {
        'report/training_health_and_estimator.png': {'bytes': int(train_png.stat().st_size), 'sha256': sha256_file(train_png)},
        'report/force_compliance_step_response.png': {'bytes': int(fb_png.stat().st_size), 'sha256': sha256_file(fb_png)},
    }

    video_summaries = {}
    for vkey, vrun in video_runs.items():
        vs = _read_json(vrun / 'summary.json')
        vst = _read_json(vrun / 'status.json')
        assert vst['reason'] == 'completed' and vst['exit_code'] == 0
        src_mp4 = Path(vs['video']['file'])
        dst_mp4 = delivery_dir / 'video' / vs['video']['filename']
        shutil.copy2(src_mp4, dst_mp4)
        assert sha256_file(dst_mp4) == vs['video']['sha256']
        delivery_files['video/' + vs['video']['filename']] = {'bytes': vs['video']['bytes'], 'sha256': vs['video']['sha256']}
        kfs = []
        for kf in vs.get('keyframes', []):
            dst_kf = delivery_dir / 'report/keyframes' / kf['file']
            shutil.copy2(vrun / kf['file'], dst_kf)
            assert sha256_file(dst_kf) == kf['sha256']
            rel = 'report/keyframes/' + kf['file']
            delivery_files[rel] = {'bytes': int(dst_kf.stat().st_size), 'sha256': kf['sha256']}
            kfs.append({**kf, 'relative_path': rel})
        video_summaries[vkey] = {
            'run_id': vrun.name, 'elapsed_s': vst['elapsed_s'], 'video': vs['video'],
            'keyframes': kfs, 'full_run': vs['full_run'], 'phases': vs['phases'],
        }

    eval_summaries = {}
    for ekey, erun in eval_runs.items():
        es = _read_json(erun / 'summary.json')
        est = _read_json(erun / 'status.json')
        assert est['reason'] == 'completed' and est['exit_code'] == 0
        eval_summaries[ekey] = {'run_id': erun.name, 'elapsed_s': est['elapsed_s'], 'summary': es}

    all_run_dirs = [Path(r).resolve(strict=True) for r in a.train_runs] + list(video_runs.values()) + list(eval_runs.values())
    runs_index = {}
    total_gpu_s = 0.0
    for rd in all_run_dirs:
        st = _read_json(rd / 'status.json')
        ln = _read_json(rd / 'launch.json')
        total_gpu_s += float(st.get('elapsed_s', 0.0))
        runs_index[rd.name] = {
            'mode': ln['mode'],
            'server_run_dir': str(rd),
            'gpu_uuid': ln['gpu_uuid'],
            'reason': st['reason'],
            'exit_code': st['exit_code'],
            'elapsed_s': st['elapsed_s'],
            'peak_gpu_memory_mib': st.get('peak_gpu_memory_mib'),
            'argv': ln['argv'],
            'artifacts': _collect_run_artifacts(rd),
        }

    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=CODE, text=True).strip()
    branch = subprocess.check_output(['git', 'branch', '--show-current'], cwd=CODE, text=True).strip()
    main_sha = subprocess.check_output(['git', 'rev-parse', 'main'], cwd=CODE, text=True).strip()
    dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=CODE).strip())
    preflight = _read_json(ROOT / 'reports/stage2_force_preflight.json')
    s1_ref = _read_json(STAGE1_GYM_METRICS) if STAGE1_GYM_METRICS.is_file() else None

    milestones = {str(k): next((r for r in recs if r['update'] == k), None) for k in (1, 500, 501, 1000, 2000, 3000, 5000, 8000, 10000)}

    metrics = {
        'plan_id': PLAN_ID,
        'delivery_id': DELIVERY_ID,
        'generated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'git': {
            'main_merge_commit': main_sha,
            'main_milestone_tag': 'milestone/a2wz1-stage1-wheel-posture-accepted-20261204',
            'branch': branch,
            'head': head,
            'dirty': dirty,
            'exec_tag': a.exec_tag,
            'delivery_tag': a.delivery_tag,
        },
        'preflight_summary': preflight,
        'training_milestones': milestones,
        'gpu_and_disk_summary': {
            'total_gpu_seconds': round(total_gpu_s, 2),
            'total_gpu_hours': round(total_gpu_s / 3600.0, 4),
            'budget_max_gpu_hours': 4.0,
            'disk_root_free_bytes_after_all': shutil.disk_usage('/').free,
            'disk_data_free_bytes_after_all': shutil.disk_usage('/data').free,
        },
        'videos': video_summaries,
        'evals': eval_summaries,
        'stage1_gym_reference': {
            'available': s1_ref is not None,
            'record48_full': s1_ref['trajectories']['author_record48s']['full_run'] if s1_ref else None,
            'simdemo60_full': s1_ref['trajectories']['author_simdemo60s']['full_run'] if s1_ref else None,
        },
    }
    mp = delivery_dir / 'report/metrics.json'
    write_json(mp, metrics)
    delivery_files['report/metrics.json'] = {'bytes': int(mp.stat().st_size), 'sha256': sha256_file(mp)}

    index = {
        'plan_id': PLAN_ID,
        'delivery_id': DELIVERY_ID,
        'generated_utc': metrics['generated_utc'],
        'git': metrics['git'],
        'warmstart_source': {
            'checkpoint_server_path': '/data/zyf/unifp/runs/a2wz1-hipa-turn-train-a03/models/model_10000.pt',
            'checkpoint_sha256': '9dd20c6ac3d3d79b012aeea00d2259b501f78acb5346236f712be935ff20f0b4',
        },
        'preflight_report_server_path': str(ROOT / 'reports/stage2_force_preflight.json'),
        'preflight_report_sha256': sha256_file(ROOT / 'reports/stage2_force_preflight.json'),
        'runs': runs_index,
        'delivery_files': delivery_files,
        'failures': [],
    }
    write_json(delivery_dir / 'INDEX.json', index)
    print('STAGE2_ANALYZE_DONE', json.dumps({
        'delivery_dir': str(delivery_dir),
        'total_gpu_h': metrics['gpu_and_disk_summary']['total_gpu_hours'],
        'record48_fails': video_summaries['author_record48s']['full_run']['fails_full_ep'],
        'simdemo60_fails': video_summaries['author_simdemo60s']['full_run']['fails_full_ep'],
        'force60_fails': video_summaries['force_compliance60s']['full_run']['fails_full_ep'],
        'force_bench_overall': eval_summaries['force_bench']['summary']['overall_12_regimes'],
    }), flush=True)


if __name__ == '__main__':
    main()
