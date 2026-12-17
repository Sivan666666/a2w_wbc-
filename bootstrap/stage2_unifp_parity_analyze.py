#!/usr/bin/env python3
"""Pure-CPU independent replay & aggregator for a2wz1-stage2-unifp-parity-eval-20261205."""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

os.environ['CUDA_VISIBLE_DEVICES'] = ''

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
ROOT = CODE.parent

from bootstrap.eval_metrics import load_chunks, summarize, validate_raw, vector_stats
from bootstrap.isaaclab_bringup_common import sha256_file, write_json

PLAN_ID = 'a2wz1-stage2-unifp-parity-eval-20261205'
DELIVERY_ID = 'a2wz1-stage2-unifp-parity-eval-20261205'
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


def _collect_run_artifacts(run_dir: Path):
    arts = {}
    for p in sorted(run_dir.iterdir()):
        if p.is_file():
            arts[p.name] = {'path': str(p), 'bytes': int(p.stat().st_size), 'sha256': sha256_file(p)}
    return arts


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--suite-a-runs', nargs=6, required=True, help='6 run dirs: noforce s1,2,3 and force s1,2,3')
    p.add_argument('--suite-b-nodr', required=True)
    p.add_argument('--suite-b-playdr', required=True)
    p.add_argument('--exec-tag', required=True)
    p.add_argument('--delivery-tag', default='delivery/' + DELIVERY_ID)
    a = p.parse_args()

    delivery_dir = ROOT / 'deliveries' / DELIVERY_ID
    (delivery_dir / 'report').mkdir(parents=True, exist_ok=True)

    per_group = {}
    exposure_rows = []
    runs_index = {}
    total_gpu_s = 0.0

    # 1. Independently replay all 6 Suite A runs via verbatim eval_metrics.py
    by_cond = {'noforce': [], 'force': []}
    for r_str in a.suite_a_runs:
        rd = Path(r_str).resolve(strict=True)
        st = _read_json(rd / 'status.json')
        ln = _read_json(rd / 'launch.json')
        m_live = _read_json(rd / 'metrics.json')
        unchanged = _read_json(rd / 'model-unchanged.json')
        assert st['reason'] == 'completed' and st['exit_code'] == 0, rd.name
        assert unchanged['all_unchanged'] is True, rd.name

        # Independent CPU replay from saved chunk-*.npz
        raw = load_chunks(rd)
        val_replay = validate_raw(raw)
        sum_replay = summarize(raw, warmup_steps=250)
        # Verify exact match with live metrics.json
        assert sum_replay == m_live['unifp_summary'], 'Replay mismatch for ' + rd.name

        # Independently recompute all Stage 2 extra metrics using verbatim eval_metrics.vector_stats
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
            'non_timeout_resets_main': m_live['stage2_extra']['non_timeout_resets_main'],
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

    # Aggregate Suite A across seeds (equal weight across 3 seeds, mean & sample SD ddof=1)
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

    # 2. Load Suite B (nodr_noiseless & playdr_noisy) and compute degradation delta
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

    # Write CSV/JSON reports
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

    pgr_path = delivery_dir / 'report/per-group-results.json'
    write_json(pgr_path, {
        'plan_id': PLAN_ID,
        'delivery_id': DELIVERY_ID,
        'generated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'total_gpu_seconds': round(total_gpu_s, 2),
        'total_gpu_hours': round(total_gpu_s / 3600.0, 4),
        'suite_a_groups': per_group,
    })

    fs_path = delivery_dir / 'report/force_spectrum.json'
    write_json(fs_path, {
        'plan_id': PLAN_ID,
        'delivery_id': DELIVERY_ID,
        'nodr_noiseless': sb_nodr,
        'playdr_noisy': sb_play,
        'degradation_playdr_minus_nodr': degradation,
    })

    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=CODE, text=True).strip()
    branch = subprocess.check_output(['git', 'branch', '--show-current'], cwd=CODE, text=True).strip()
    dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=CODE).strip())

    delivery_files = {}
    for rel in ('report/aggregate.csv', 'report/exposure.csv', 'report/per-group-results.json', 'report/force_spectrum.json'):
        fp = delivery_dir / rel
        delivery_files[rel] = {'bytes': int(fp.stat().st_size), 'sha256': sha256_file(fp)}

    index = {
        'plan_id': PLAN_ID,
        'delivery_id': DELIVERY_ID,
        'generated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'git': {
            'base_anchor': '0080740423c7eb661cb442ab3aa796a32b12fde8',
            'branch': branch,
            'head': head,
            'dirty': dirty,
            'exec_tag': a.exec_tag,
            'delivery_tag': a.delivery_tag,
        },
        'reused_policy': {
            'checkpoint_server_path': '/data/zyf/unifp/runs/a2wz1-stage2-force-train-a03/models/model_10000.pt',
            'checkpoint_sha256': '2b7bdbb064fe966f93f5664ac962f24de07abbdda21e53b1c044a6ca2737e75d',
            'checkpoint_bytes': 18879374,
            'all_8_groups_model_unchanged_verified': True,
        },
        'gpu_and_disk_summary': {
            'total_gpu_seconds': round(total_gpu_s, 2),
            'total_gpu_hours': round(total_gpu_s / 3600.0, 4),
            'budget_max_gpu_hours': 0.5,
            'disk_root_free_bytes_after_all': shutil.disk_usage('/').free,
            'disk_data_free_bytes_after_all': shutil.disk_usage('/data').free,
        },
        'runs': runs_index,
        'delivery_files': delivery_files,
        'failures': [],
    }
    write_json(delivery_dir / 'INDEX.json', index)
    print('STAGE2_PARITY_ANALYZE_DONE', json.dumps({
        'delivery_dir': str(delivery_dir),
        'total_gpu_h': round(total_gpu_s / 3600.0, 4),
        'suite_a_groups': len(per_group),
        'suite_b_regimes': len(sb_nodr['regimes']),
    }), flush=True)


if __name__ == '__main__':
    main()
