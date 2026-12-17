#!/usr/bin/env python3
"""Pure-CPU independent replay, training-health plotting, and lightweight delivery packager for a2wz1-stage2p1-force-polish-5k-20261205."""
import argparse
import csv
import json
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

PLAN_ID = 'a2wz1-stage2p1-force-polish-5k-20261205'
DELIVERY_ID = 'a2wz1-stage2p1-force-polish-5k-20261205'
BASE_ANCHOR = '93564f42f4d2310b56376057546fd1f5a1408c35'
KP_NOMINAL = 200.0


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


def _plot_training_health(train_records, out_png: Path):
    if not train_records:
        return
    u = np.array([r['update'] for r in train_records], dtype=np.float64)
    rew = np.array([r['mean_reward'] for r in train_records], dtype=np.float64)
    ee = np.array([r['ee_err_cm'] for r in train_records], dtype=np.float64)
    pitch = np.array([r['pitch_mean_deg'] for r in train_records], dtype=np.float64)
    t95 = np.array([r['tilt_p95_deg'] for r in train_records], dtype=np.float64)
    tmax = np.array([r['tilt_max_deg'] for r in train_records], dtype=np.float64)
    bado = np.array([r['bad_ori_resets'] for r in train_records], dtype=np.float64)
    estf = np.array([r['est_f_ee_rmse_N'] for r in train_records], dtype=np.float64)
    estv = np.array([r['est_v_base_rmse_m_s'] for r in train_records], dtype=np.float64)
    kl = np.array([r['mean_kl'] for r in train_records], dtype=np.float64)
    lr = np.array([r['learning_rate'] for r in train_records], dtype=np.float64)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2), dpi=140)
    fig.suptitle('Stage 2.1 Force-Polish 5K Training Health (Warm-Start Stage 2 M10K, Unfreeze u=200)', fontsize=13, fontweight='bold')

    def _mark_unfreeze(ax):
        ax.axvline(200, color='#888888', linestyle='--', linewidth=1.0, label='Unfreeze u=200')
        ax.grid(True, alpha=0.3)

    ax = axes[0, 0]
    ax.plot(u, rew, color='#1f77b4', linewidth=1.2)
    _mark_unfreeze(ax)
    ax.set_title('Mean Step Reward')
    ax.set_xlabel('Update')
    ax.set_ylabel('Reward')

    ax = axes[0, 1]
    ax.plot(u, ee, color='#2ca02c', linewidth=1.2)
    _mark_unfreeze(ax)
    ax.set_title('EE Target Tracking Error (Orthogonal Yaw)')
    ax.set_xlabel('Update')
    ax.set_ylabel('Mean L2 (cm)')

    ax = axes[0, 2]
    ax.plot(u, pitch, color='#ff7f0e', linewidth=1.2, label='Pitch mean')
    ax.plot(u, t95, color='#d62728', linewidth=1.2, label='Tilt p95')
    ax.plot(u, tmax, color='#9467bd', linewidth=0.8, alpha=0.65, label='Tilt max')
    ax.axhline(35.0, color='#2ca02c', linestyle=':', linewidth=1.1, label='tilt_comfort 35 deg')
    ax.axhline(57.3, color='#000000', linestyle='-.', linewidth=1.1, label='bad_ori 57.3 deg')
    _mark_unfreeze(ax)
    ax.set_title('Forward Pitch & Tilt Envelope')
    ax.set_xlabel('Update')
    ax.set_ylabel('Degrees')
    ax.legend(fontsize=7.5, loc='best')

    ax = axes[1, 0]
    ax.plot(u, bado, color='#d62728', linewidth=1.1)
    _mark_unfreeze(ax)
    ax.set_title('bad_orientation Resets / Update (4096 envs x 24)')
    ax.set_xlabel('Update')
    ax.set_ylabel('Count / update')

    ax = axes[1, 1]
    ax.plot(u, estf, color='#8c564b', linewidth=1.2, label='Est F_ee RMSE (N)')
    ax2 = ax.twinx()
    ax2.plot(u, estv, color='#17becf', linewidth=1.0, alpha=0.8, label='Est v_base RMSE (m/s)')
    _mark_unfreeze(ax)
    ax.set_title('Estimator RMSE (Force & Base Vel)')
    ax.set_xlabel('Update')
    ax.set_ylabel('Force RMSE (N)', color='#8c564b')
    ax2.set_ylabel('Vel RMSE (m/s)', color='#17becf')

    ax = axes[1, 2]
    ax.plot(u, kl, color='#e377c2', linewidth=1.1, label='Mean KL')
    ax2 = ax.twinx()
    ax2.plot(u, lr, color='#1f77b4', linewidth=1.0, alpha=0.85, label='Learning Rate')
    ax2.set_yscale('log')
    _mark_unfreeze(ax)
    ax.set_title('PPO KL & Adaptive LR')
    ax.set_xlabel('Update')
    ax.set_ylabel('Mean KL', color='#e377c2')
    ax2.set_ylabel('LR (log)', color='#1f77b4')

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_png)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--train-runs', nargs='+', required=True)
    p.add_argument('--suite-a-runs', nargs=6, required=True, help='6 run dirs: noforce s1,2,3 and force s1,2,3')
    p.add_argument('--suite-b-nodr', required=True)
    p.add_argument('--suite-b-playdr', required=True)
    p.add_argument('--record48-run', required=True)
    p.add_argument('--simdemo60-run', required=True)
    p.add_argument('--force60-run', required=True)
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
                    train_records_by_u[int(rec['update'])] = rec
        m5k = rd / 'models/model_5000.pt'
        if m5k.is_file():
            final_ckpt_path = m5k
            final_ckpt_sha = sha256_file(m5k)
            final_ckpt_bytes = int(m5k.stat().st_size)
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

    assert final_ckpt_path is not None, 'Missing final model_5000.pt across train runs!'
    train_records = [train_records_by_u[k] for k in sorted(train_records_by_u)]
    health_png = delivery_dir / 'report/training_health.png'
    _plot_training_health(train_records, health_png)

    milestones = {}
    for mu in (1, 100, 200, 201, 250, 500, 1000, 2500, 5000):
        if mu in train_records_by_u:
            milestones[str(mu)] = train_records_by_u[mu]

    # 1. Independently replay all 6 Suite A runs via verbatim eval_metrics.py
    per_group = {}
    exposure_rows = []
    by_cond = {'noforce': [], 'force': []}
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

        cond = m_live['condition']
        seed = int(m_live['seed'])
        total_gpu_s += float(st['elapsed_s'])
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
            'external_vector_rms_N': round(exp['external_vector_rms_N'], 4),
            'command_vector_rms_N': round(exp['command_vector_rms_N'], 4),
            'resets_main': sum_replay['resets']['resets_main'],
            'timeout_main': sum_replay['resets']['timeout'],
            'non_timeout_resets_main': extra_replay['non_timeout_resets_main'],
            'pitch_mean_deg': round(wc['pitch_mean_deg'], 2),
            'pitch_p95_deg': round(wc['pitch_p95_deg'], 2),
            'pitch_p99_deg': round(wc['pitch_p99_deg'], 2),
            'pitch_max_deg': round(wc['pitch_max_deg'], 2),
            'tilt_abs_p95_deg': round(wc['tilt_abs_p95_deg'], 2),
            'tilt_abs_p99_deg': round(wc['tilt_abs_p99_deg'], 2),
            'tilt_abs_max_deg': round(wc['tilt_abs_max_deg'], 2),
            'non_wheel_contact_rate': round(wc['non_wheel_contact_rate'], 5),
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

    # Aggregate Suite A across 3 seeds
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

    # 2. Load Suite B (nodr_noiseless & playdr_noisy)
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
            'suite': 'suite_b',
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
            'delta_est_f_rmse_N': round(r1['est_f_rmse_N'] - r0['est_f_rmse_N'], 4),
            'delta_ee_offset_world_m': round(r1['ee_offset_world_rmse_m'] - r0['ee_offset_world_rmse_m'], 5),
            'delta_f_eq_world_N': round(r1['delta_f_eq_world_N'] - r0['delta_f_eq_world_N'], 3),
            'delta_ee_offset_internal_world_m': round(r1['ee_offset_internal_world_rmse_m'] - r0['ee_offset_internal_world_rmse_m'], 5),
            'delta_crosstalk_mae_N': (
                round(r1['crosstalk_mae_N'] - r0['crosstalk_mae_N'], 4)
                if (r0['crosstalk_mae_N'] is not None and r1['crosstalk_mae_N'] is not None) else None
            ),
        }

    # 3. Regression runs & 2 authorized videos (record48 metrics-only, simdemo60 + video, force60 + video)
    reg_summaries = {}
    copied_videos = {}
    copied_keyframes = {}
    for tag_r, r_str, expected_video in (
        ('record48', a.record48_run, None),
        ('simdemo60', a.simdemo60_run, 'author_simdemo60s.mp4'),
        ('force60', a.force60_run, 'force_compliance60s.mp4'),
    ):
        rd = Path(r_str).resolve(strict=True)
        st = _read_json(rd / 'status.json')
        ln = _read_json(rd / 'launch.json')
        sm = _read_json(rd / 'summary.json')
        assert st['reason'] == 'completed' and st['exit_code'] == 0, rd.name
        assert sm['model_unchanged'] is True and sm['checkpoint_sha256'] == final_ckpt_sha, rd.name
        total_gpu_s += float(st['elapsed_s'])
        reg_summaries[tag_r] = sm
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

    write_json(delivery_dir / 'report/force_spectrum.json', {
        'plan_id': PLAN_ID,
        'delivery_id': DELIVERY_ID,
        'nodr_noiseless': sb_nodr,
        'playdr_noisy': sb_play,
        'degradation_playdr_minus_nodr': degradation,
    })

    write_json(delivery_dir / 'report/regression_summary.json', {
        'plan_id': PLAN_ID,
        'delivery_id': DELIVERY_ID,
        'training_milestones': milestones,
        'record48': reg_summaries['record48'],
        'simdemo60': reg_summaries['simdemo60'],
        'force60': reg_summaries['force60'],
    })

    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=CODE, text=True).strip()
    branch = subprocess.check_output(['git', 'branch', '--show-current'], cwd=CODE, text=True).strip()
    dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=CODE).strip())

    delivery_files = {}
    for rel in (
        'report/aggregate.csv',
        'report/exposure.csv',
        'report/per-group-results.json',
        'report/force_spectrum.json',
        'report/regression_summary.json',
        'report/training_health.png',
    ):
        fp = delivery_dir / rel
        delivery_files[rel] = {'bytes': int(fp.stat().st_size), 'sha256': sha256_file(fp)}
    delivery_files.update(copied_videos)
    delivery_files.update(copied_keyframes)

    preflight_path = ROOT / 'reports/stage2p1_preflight.json'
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
        'warmstart_source': {
            'checkpoint_server_path': '/data/zyf/unifp/runs/a2wz1-stage2-force-train-a03/models/model_10000.pt',
            'checkpoint_sha256': '2b7bdbb064fe966f93f5664ac962f24de07abbdda21e53b1c044a6ca2737e75d',
            'checkpoint_bytes': 18879374,
        },
        'trained_policy': {
            'checkpoint_server_path': str(final_ckpt_path),
            'checkpoint_sha256': final_ckpt_sha,
            'checkpoint_bytes': final_ckpt_bytes,
            'completed_updates': 5000,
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
    print('STAGE2P1_ANALYZE_DONE', json.dumps({
        'delivery_dir': str(delivery_dir),
        'total_gpu_h': round(total_gpu_s / 3600.0, 4),
        'final_ckpt_sha256': final_ckpt_sha,
        'videos': list(copied_videos.keys()),
    }), flush=True)


if __name__ == '__main__':
    main()
