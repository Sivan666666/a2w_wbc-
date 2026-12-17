#!/usr/bin/env python3
"""Pure-CPU independent replay, matched-denominator & workspace diagnostics, plotting, and lightweight delivery packager for a2wz1-stage2p2-condpose-force100n-10k-20261206."""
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

PLAN_ID = 'a2wz1-stage2p2-condpose-force100n-10k-20261206'
DELIVERY_ID = 'a2wz1-stage2p2-condpose-force100n-10k-20261206'
BASE_ANCHOR = '0f6b9f6fbaf71e1d1db7ff81a2032ae4e7b34f57'
WARMSTART_SHA256 = 'e25fdf8cfb2c231b9db525fdb88eaf72cbca5346bcb9875cf34da400e05bae1e'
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
    rew = np.clip(np.array([r['mean_reward'] for r in train_records], dtype=np.float64), -0.5, 0.5)
    ee = np.clip(np.array([r['ee_err_cm'] for r in train_records], dtype=np.float64), 0.0, 30.0)
    p_hi = np.array([r['pitch_highz_unloaded_deg'] if r.get('pitch_highz_unloaded_deg') is not None else np.nan for r in train_records], dtype=np.float64)
    p_lo = np.array([r['pitch_low_or_heavy_deg'] if r.get('pitch_low_or_heavy_deg') is not None else np.nan for r in train_records], dtype=np.float64)
    t95 = np.array([r['tilt_p95_deg'] for r in train_records], dtype=np.float64)
    bado = np.array([r['bad_ori_resets'] for r in train_records], dtype=np.float64)
    flim = np.array([r.get('force_norm_limit_n', 100.0) for r in train_records], dtype=np.float64)
    estf = np.clip(np.array([r['est_f_ee_rmse_N'] for r in train_records], dtype=np.float64), 0.0, 40.0)
    estv = np.clip(np.array([r['est_v_base_rmse_m_s'] for r in train_records], dtype=np.float64), 0.0, 0.3)
    kl = np.clip(np.array([r['mean_kl'] for r in train_records], dtype=np.float64), 0.0, 0.25)
    lr = np.array([r['learning_rate'] for r in train_records], dtype=np.float64)

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.4), dpi=140)
    fig.suptitle('Stage 2.2 CondPose + 100N 10K Training Health (Warm-Start S2.1 M5K, Unfreeze u=200, 100N u=3200)', fontsize=12.5, fontweight='bold')

    def _marks(ax):
        ax.axvline(200, color='#888888', linestyle='--', linewidth=0.9)
        ax.axvline(3200, color='#2ca02c', linestyle=':', linewidth=1.1)
        ax.grid(True, alpha=0.3)

    ax = axes[0, 0]
    ax.plot(u, rew, color='#1f77b4', linewidth=1.0)
    _marks(ax)
    ax.set_title('Mean Step Reward (clipped [-0.5, 0.5])')
    ax.set_xlabel('Update')
    ax.set_ylabel('Reward')

    ax = axes[0, 1]
    ax.plot(u, ee, color='#2ca02c', linewidth=1.0)
    _marks(ax)
    ax.set_title('EE Target Error (Orthogonal Yaw)')
    ax.set_xlabel('Update')
    ax.set_ylabel('Mean L2 (cm)')

    ax = axes[0, 2]
    ax.plot(u, p_hi, color='#1f77b4', linewidth=1.2, label='High-Z Unloaded Pitch')
    ax.plot(u, p_lo, color='#ff7f0e', linewidth=1.0, alpha=0.85, label='Low-Z/Heavy Pitch')
    ax.plot(u, t95, color='#d62728', linewidth=0.9, alpha=0.75, label='Tilt p95')
    ax.axhline(35.0, color='#2ca02c', linestyle=':', linewidth=1.0, label='tilt_comfort 35d')
    ax.axhline(57.3, color='#000000', linestyle='-.', linewidth=1.0, label='bad_ori 57.3d')
    _marks(ax)
    ax.set_title('Conditional Posture Separation & Tilt p95')
    ax.set_xlabel('Update')
    ax.set_ylabel('Degrees')
    ax.legend(fontsize=7.2, loc='best')

    ax = axes[1, 0]
    ax.plot(u, bado, color='#d62728', linewidth=0.9, label='bad_ori resets')
    ax2 = ax.twinx()
    ax2.plot(u, flim, color='#2ca02c', linewidth=1.3, label='Force ceiling (N)')
    _marks(ax)
    ax.set_title('bad_ori Resets & 40->100N Curriculum')
    ax.set_xlabel('Update')
    ax.set_ylabel('bad_ori / upd', color='#d62728')
    ax2.set_ylabel('Force ceiling (N)', color='#2ca02c')

    ax = axes[1, 1]
    ax.plot(u, estf, color='#8c564b', linewidth=1.0, label='Est F_ee RMSE (N)')
    ax2 = ax.twinx()
    ax2.plot(u, estv, color='#17becf', linewidth=0.9, alpha=0.8, label='Est v_base RMSE (m/s)')
    _marks(ax)
    ax.set_title('Estimator RMSE (clipped for spikes)')
    ax.set_xlabel('Update')
    ax.set_ylabel('Force RMSE (N)', color='#8c564b')
    ax2.set_ylabel('Vel RMSE (m/s)', color='#17becf')

    ax = axes[1, 2]
    ax.plot(u, kl, color='#e377c2', linewidth=1.0, label='Mean KL (<=0.25)')
    ax2 = ax.twinx()
    ax2.plot(u, lr, color='#1f77b4', linewidth=0.9, alpha=0.85, label='LR')
    ax2.set_yscale('log')
    _marks(ax)
    ax.set_title('PPO KL & Adaptive LR')
    ax.set_xlabel('Update')
    ax.set_ylabel('Mean KL', color='#e377c2')
    ax2.set_ylabel('LR (log)', color='#1f77b4')

    plt.tight_layout(rect=[0, 0, 1, 0.95])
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
    """True on main_mask steps that are at least settle_steps (1.0 s) after any target jump > 2 cm."""
    t_len, nenv = ee_tgt_h.shape[0], ee_tgt_h.shape[1]
    steady = np.ones((t_len, nenv), dtype=bool)
    diff = np.linalg.norm(ee_tgt_h[1:] - ee_tgt_h[:-1], axis=-1) > 0.02
    jumps = np.vstack([np.ones((1, nenv), dtype=bool), diff])
    for e in range(nenv):
        j_idx = np.where(jumps[:, e])[0]
        for j in j_idx:
            steady[j:min(j + settle_steps, t_len), e] = False
    return main_mask & steady


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--train-runs', nargs='+', required=True)
    p.add_argument('--suite-a-runs', nargs=6, required=True, help='6 run dirs: noforce s1,2,3 and force s1,2,3')
    p.add_argument('--suite-b-nodr', required=True)
    p.add_argument('--suite-b-playdr', required=True)
    p.add_argument('--record48-run', required=True)
    p.add_argument('--simdemo60-run', required=True)
    p.add_argument('--workspace60-run', required=True)
    p.add_argument('--force100n60-run', required=True)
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
        m10k = rd / 'models/model_10000.pt'
        if m10k.is_file():
            final_ckpt_path = m10k
            final_ckpt_sha = sha256_file(m10k)
            final_ckpt_bytes = int(m10k.stat().st_size)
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

    assert final_ckpt_path is not None, 'Missing final model_10000.pt across train runs!'
    train_records = [train_records_by_u[k] for k in sorted(train_records_by_u)]
    health_png = delivery_dir / 'report/training_health.png'
    _plot_training_health(train_records, health_png)

    milestones = {}
    for mu in (1, 100, 200, 201, 500, 1000, 1500, 2000, 3200, 5000, 6000, 8000, 10000):
        if mu in train_records_by_u:
            milestones[str(mu)] = train_records_by_u[mu]

    # 1. Independently replay all 6 Suite A runs via verbatim eval_metrics.py + deep diagnostics
    per_group = {}
    exposure_rows = []
    by_cond = {'noforce': [], 'force': []}

    # Pooled arrays for deep workspace, high-Z conditional pose, and force-band diagnostics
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

        # Strictly matched-denominator force RMS on nonzero bucket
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

    # Deep Diagnostics JSON:
    # (a) Z-band pitch on noforce (528k steps)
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

    # (b) 2D (X, Z) full & steady-state workspace tracking grid on noforce
    z_grid = [(0.80, 1.06), (0.60, 0.80), (0.40, 0.60), (0.25, 0.40), (0.10, 0.25)]
    x_grid = [(0.10, 0.35), (0.35, 0.60), (0.60, 0.91)]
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
                'all_mean_l2_cm': round(float(nf_err_w[m_all].mean() * 100.0), 3) if bool(m_all.any()) else None,
                'steady_mean_l2_cm': round(float(nf_err_w[m_st].mean() * 100.0), 3) if bool(m_st.any()) else None,
                'steady_rmse_cm': round(float(np.sqrt(np.mean(nf_err_w[m_st] ** 2)) * 100.0), 3) if bool(m_st.any()) else None,
                'pitch_mean_deg': round(float(nf_pitch[m_all].mean()), 2) if bool(m_all.any()) else None,
            }
    ws_overall = {
        'all_mean_l2_cm': round(float(nf_err_w.mean() * 100.0), 3),
        'steady_mean_l2_cm': round(float(nf_err_w[nf_steady].mean() * 100.0), 3),
        'steady_rmse_cm': round(float(np.sqrt(np.mean(nf_err_w[nf_steady] ** 2)) * 100.0), 3),
        'steady_p95_cm': round(float(np.percentile(nf_err_w[nf_steady], 95) * 100.0), 3),
        'left_y_lt_m0p20_cm': round(float(nf_err_w[nf_tgt_h[:, 1] < -0.20].mean() * 100.0), 3),
        'mid_y_cm': round(float(nf_err_w[np.abs(nf_tgt_h[:, 1]) <= 0.20].mean() * 100.0), 3),
        'right_y_gt_p0p20_cm': round(float(nf_err_w[nf_tgt_h[:, 1] > 0.20].mean() * 100.0), 3),
    }

    # (c) High-Z (z >= 0.70 m) pitch breakdown by demand force on force suite (528k steps)
    f_tgt_z = np.concatenate(f_tgt_z_list, axis=0)
    f_dem = np.concatenate(f_dem_list, axis=0)
    f_pitch = np.concatenate(f_pitch_list, axis=0)
    f_lbl_all = np.concatenate(f_label_list, axis=0)
    f_prd_all = np.concatenate(f_pred_list, axis=0)

    hi_m = f_tgt_z >= 0.70
    highz_force_pitch = {
        '0N': _pitch_stats(f_pitch[hi_m & (f_dem < 1e-3)]),
        '(0, 15]N': _pitch_stats(f_pitch[hi_m & (f_dem >= 1e-3) & (f_dem <= 15.0)]),
        '(15, 30]N': _pitch_stats(f_pitch[hi_m & (f_dem > 15.0) & (f_dem <= 30.0)]),
        '>30N': _pitch_stats(f_pitch[hi_m & (f_dem > 30.0)]),
        '>60N': _pitch_stats(f_pitch[hi_m & (f_dem > 60.0)]),
    }

    # (d) Force-magnitude-binned estimator errors on Suite A force (matched denominator per bin!)
    f_lbl_norm = np.linalg.norm(f_lbl_all, axis=-1)
    f_err_all = f_prd_all - f_lbl_all
    f_err_sq = np.sum(f_err_all ** 2, axis=-1)
    f_err_l2 = np.linalg.norm(f_err_all, axis=-1)
    force_bins = {}
    for bname, mask in [
        ('zero_0N', f_lbl_norm <= 1e-6),
        ('small_(0,15]N', (f_lbl_norm > 1e-6) & (f_lbl_norm <= 15.0)),
        ('mid_(15,45]N', (f_lbl_norm > 15.0) & (f_lbl_norm <= 45.0)),
        ('high_(45,100]N', f_lbl_norm > 45.0),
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
            'suite': 'suite_b_extended_100n',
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
            'delta_pitch_mean_deg': round(r1['pitch_mean_deg'] - r0['pitch_mean_deg'], 2),
        }

    # 3. Headless regression (record48, simdemo60) + 2 authorized 60s videos
    reg_summaries = {}
    copied_videos = {}
    copied_keyframes = {}
    for tag_r, r_str, expected_video in (
        ('record48', a.record48_run, None),
        ('simdemo60', a.simdemo60_run, None),
        ('workspace_and_condpose60', a.workspace60_run, 'workspace_and_condpose60s.mp4'),
        ('force_compliance100n_60', a.force100n60_run, 'force_compliance100n_60s.mp4'),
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

    write_json(delivery_dir / 'report/workspace_and_condpose.json', {
        'plan_id': PLAN_ID,
        'delivery_id': DELIVERY_ID,
        'noforce_z_band_pitch': noforce_z_pitch,
        'noforce_workspace_2d_xz': ws_2d,
        'noforce_workspace_overall': ws_overall,
        'force_highz_pitch_by_demand': highz_force_pitch,
        'force_magnitude_binned_est': force_bins,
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
        'training_spike_updates': spike_updates,
        'record48': reg_summaries['record48'],
        'simdemo60': reg_summaries['simdemo60'],
        'workspace_and_condpose60': reg_summaries['workspace_and_condpose60'],
        'force_compliance100n_60': reg_summaries['force_compliance100n_60'],
    })

    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=CODE, text=True).strip()
    branch = subprocess.check_output(['git', 'branch', '--show-current'], cwd=CODE, text=True).strip()
    dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=CODE).strip())

    delivery_files = {}
    for rel in (
        'report/aggregate.csv',
        'report/exposure.csv',
        'report/per-group-results.json',
        'report/workspace_and_condpose.json',
        'report/force_spectrum.json',
        'report/regression_summary.json',
        'report/training_health.png',
    ):
        fp = delivery_dir / rel
        delivery_files[rel] = {'bytes': int(fp.stat().st_size), 'sha256': sha256_file(fp)}
    delivery_files.update(copied_videos)
    delivery_files.update(copied_keyframes)

    preflight_path = ROOT / 'reports/stage2p2_preflight.json'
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
            'checkpoint_server_path': '/data/zyf/unifp/runs/a2wz1-stage2p1-train-a01/models/model_5000.pt',
            'checkpoint_sha256': WARMSTART_SHA256,
            'checkpoint_bytes': 18879140,
        },
        'trained_policy': {
            'checkpoint_server_path': str(final_ckpt_path),
            'checkpoint_sha256': final_ckpt_sha,
            'checkpoint_bytes': final_ckpt_bytes,
            'completed_updates': 10000,
        },
        'cpu_preflight': preflight_info,
        'gpu_and_disk_summary': {
            'total_gpu_seconds': round(total_gpu_s, 2),
            'total_gpu_hours': round(total_gpu_s / 3600.0, 4),
            'budget_max_gpu_hours': 4.0,
            'disk_root_free_bytes_after_all': shutil.disk_usage('/').free,
            'disk_data_free_bytes_after_all': shutil.disk_usage('/data').free,
        },
        'runs': runs_index,
        'delivery_files': delivery_files,
        'failures': [],
    }
    write_json(delivery_dir / 'INDEX.json', index)
    print('STAGE2P2_ANALYZE_DONE', json.dumps({
        'delivery_dir': str(delivery_dir),
        'total_gpu_h': round(total_gpu_s / 3600.0, 4),
        'final_ckpt_sha256': final_ckpt_sha,
        'videos': list(copied_videos.keys()),
        'spike_count': len(spike_updates),
    }), flush=True)


if __name__ == '__main__':
    main()
