#!/usr/bin/env python3
"""Compute full wheel-legged & whole-body metrics from raw NPZ runs and assemble lightweight delivery."""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
ROOT = CODE.parent
RUNS = ROOT / 'runs'

from bootstrap.flat_i_contract import (
    BASELINE_COMMIT,
    BASELINE_DELIVERY,
    BASELINE_RECIPE_SHA256,
    DELIVERY_ID,
    PLAN_ID,
    RUN_PREFIX,
    STEADY_FORCE_WORLD_N,
    STEADY_REGIMES,
)
from bootstrap.wheel_pose_metrics import geometry as wheel_geometry
from bootstrap.wheel_pose_metrics import summarize as wheel_summarize


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8388608), b''):
            h.update(chunk)
    return h.hexdigest()


def load_raw_chunks(run_dir: Path):
    chunks = sorted(run_dir.glob('raw-*.npz'))
    assert chunks, f'No raw-*.npz in {run_dir}'
    keys = list(np.load(chunks[0]).files)
    data = {k: [] for k in keys}
    for p in chunks:
        with np.load(p) as z:
            for k in keys:
                data[k].append(z[k])
    return {k: np.concatenate(v, axis=0) for k, v in data.items()}


def continuous_event_stats(flag_t_e_w: np.ndarray, done_t_e: np.ndarray, dt: float = 0.02):
    """Compute continuous event durations (seconds) across (T, E, 4) boolean array, splitting on done."""
    T, E, W = flag_t_e_w.shape
    durations = []
    for e in range(E):
        for w in range(W):
            cur = 0
            for t in range(T):
                if flag_t_e_w[t, e, w]:
                    cur += 1
                else:
                    if cur > 0:
                        durations.append(cur * dt)
                        cur = 0
                if done_t_e[t, e] and cur > 0:
                    durations.append(cur * dt)
                    cur = 0
            if cur > 0:
                durations.append(cur * dt)
    if not durations:
        return {
            'event_count': 0, 'max_s': 0.0, 'mean_s': 0.0, 'p95_s': 0.0,
            'ge_0p25s': 0, 'ge_0p50s': 0, 'ge_1p00s': 0,
        }
    arr = np.array(durations, dtype=np.float64)
    return {
        'event_count': int(arr.size),
        'max_s': float(arr.max()),
        'mean_s': float(arr.mean()),
        'p95_s': float(np.quantile(arr, 0.95)),
        'ge_0p25s': int((arr >= 0.25).sum()),
        'ge_0p50s': int((arr >= 0.50).sum()),
        'ge_1p00s': int((arr >= 1.00).sum()),
    }


def rmse_vec(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum(x * x, axis=-1))))


def compute_slice_metrics(raw: dict, init: dict, t_start: int, t_end: int, env_indices=None, full_window_resets=True):
    """Compute full metrics on raw[t_start:t_end, env_indices]."""
    if env_indices is None:
        env_indices = np.arange(raw['root'].shape[1])
    else:
        env_indices = np.asarray(env_indices, dtype=int)

    def sl(key):
        return raw[key][t_start:t_end, env_indices]

    wheel_names = [str(x) for x in init['wheel_body_names'].tolist()]
    wheel_dof_idx = init['wheel_indices'].astype(int)

    root = sl('root')
    wheel_state = sl('wheel_state')
    wheel_contact_fz = sl('wheel_contact')[..., 2]
    wheel_gap = sl('wheel_gap_lower')
    base_h = sl('base_relative_height')
    roll_pitch = sl('roll_pitch')
    done = sl('done').astype(bool)
    timeout = sl('timeout').astype(bool)
    base_lin_vel = sl('base_lin_vel')
    base_ang_vel = sl('base_ang_vel')
    cmd = sl('input_command')
    ee = sl('ee')
    target = sl('target')
    offset_target = sl('offset_target')
    ee_quat = sl('ee_quat')
    target_quat = sl('target_quat')
    pred = sl('input_prediction')
    truth = sl('input_prediction_truth')
    force_w = sl('input_force_world')
    dq_wheel = sl('dq')[..., wheel_dof_idx]
    w_target = sl('wheel_target_rad_s')

    # Full-window failure counts
    if full_window_resets:
        f_done = raw['done'][:, env_indices].astype(bool)
        f_to = raw['timeout'][:, env_indices].astype(bool)
    else:
        f_done = done
        f_to = timeout
    non_timeout_failures = int((f_done & (~f_to)).sum())
    total_resets = int(f_done.sum())

    # Wheel geometry & pose
    wgeom = wheel_geometry(wheel_state, root, wheel_names)
    mask_all = np.ones(root.shape[:2], dtype=bool)
    wpose = wheel_summarize(wgeom, mask_all)

    # Support & contact
    low_gap = wheel_gap <= 0.025
    contact = wheel_contact_fz > 5.0
    air_events = continuous_event_stats(~low_gap, done, dt=0.02)
    unload_events = continuous_event_stats(~contact, done, dt=0.02)

    # Wheel speed smoothness & tracking (skip step after reset)
    valid_step = ~done[:-1]
    if valid_step.any():
        dw_tgt = np.abs(w_target[1:] - w_target[:-1])[valid_step]
        dw_act = np.abs(dq_wheel[1:] - dq_wheel[:-1])[valid_step]
        w_tgt_step_diff_mean = float(dw_tgt.mean())
        w_tgt_step_diff_rms = float(np.sqrt(np.mean(dw_tgt ** 2)))
        w_act_step_diff_mean = float(dw_act.mean())
        w_act_step_diff_rms = float(np.sqrt(np.mean(dw_act ** 2)))
    else:
        w_tgt_step_diff_mean = w_tgt_step_diff_rms = w_act_step_diff_mean = w_act_step_diff_rms = 0.0
    w_track_rmse = float(np.sqrt(np.mean((dq_wheel - w_target) ** 2)))

    # Park / zero-command residual & drift
    zero_cmd_mask = np.linalg.norm(cmd, axis=-1) <= 1e-6
    if zero_cmd_mask.any():
        park_wheel_vel_rms = float(np.sqrt(np.mean(dq_wheel[zero_cmd_mask] ** 2)))
        park_base_xy_rms = rmse_vec(base_lin_vel[..., :2][zero_cmd_mask])
    else:
        park_wheel_vel_rms = None
        park_base_xy_rms = None
    # Horizontal displacement over scored window (mean across envs)
    xy_drift_m = float(np.mean(np.linalg.norm(root[-1, :, :2] - root[0, :, :2], axis=-1)))

    # Base height & attitude
    h_in_band = (base_h >= 0.42) & (base_h <= 0.48)
    h_above = base_h > 0.48
    roll_deg = np.degrees(roll_pitch[..., 0])
    pitch_deg = np.degrees(roll_pitch[..., 1])

    # EE & Force
    ee_angle = 2.0 * np.arccos(np.clip(np.abs(np.sum(ee_quat * target_quat, axis=-1)), 0.0, 1.0))
    f_err = (pred[..., 6:9] - truth[..., 6:9]) / 0.01
    f_truth_n = truth[..., 6:9] / 0.01
    f_norm = np.linalg.norm(f_truth_n, axis=-1)
    zero_f = f_norm <= 1e-6
    nz_f = f_norm > 1e-6

    return {
        'scored_rows': int(root.shape[0] * root.shape[1]),
        'resets_full_window': total_resets,
        'non_timeout_failures_full_window': non_timeout_failures,
        # Whole-body task & force
        'xy_vector_RMSE_m_s': rmse_vec(base_lin_vel[..., :2] - cmd[..., :2]),
        'yaw_RMSE_rad_s': float(np.sqrt(np.mean((base_ang_vel[..., 2] - cmd[..., 2]) ** 2))),
        'raw_ee_pos_RMSE_m': rmse_vec(ee - target),
        'offset_ee_pos_RMSE_m': rmse_vec(ee - offset_target),
        'ee_orn_RMSE_rad': float(np.sqrt(np.mean(ee_angle ** 2))),
        'ee_orn_RMSE_deg': float(np.degrees(np.sqrt(np.mean(ee_angle ** 2)))),
        'force_est_all_RMSE_N': rmse_vec(f_err),
        'force_est_zero_RMSE_N': rmse_vec(f_err[zero_f]) if zero_f.any() else None,
        'force_est_nonzero_RMSE_N': rmse_vec(f_err[nz_f]) if nz_f.any() else None,
        'force_actual_world_RMS_N': rmse_vec(force_w),
        'force_nonzero_fraction': float(nz_f.mean()),
        # Base height & attitude
        'base_height_mean_m': float(base_h.mean()),
        'base_height_p05_p50_p95_m': np.quantile(base_h, [0.05, 0.50, 0.95]).tolist(),
        'base_height_in_042_048_frac': float(h_in_band.mean()),
        'base_height_above_048_frac': float(h_above.mean()),
        'roll_RMS_deg': float(np.sqrt(np.mean(roll_deg ** 2))),
        'pitch_RMS_deg': float(np.sqrt(np.mean(pitch_deg ** 2))),
        'roll_p95_abs_deg': float(np.quantile(np.abs(roll_deg), 0.95)),
        'pitch_p95_abs_deg': float(np.quantile(np.abs(pitch_deg), 0.95)),
        # Wheel support & rolling quality
        'four_wheel_low_gap_frac': float(low_gap.all(axis=-1).mean()),
        'per_wheel_low_gap_frac': low_gap.mean(axis=(0, 1)).tolist(),
        'four_wheel_contact_fz5_frac': float(contact.all(axis=-1).mean()),
        'per_wheel_contact_fz5_frac': contact.mean(axis=(0, 1)).tolist(),
        'continuous_air_gt25mm_events': air_events,
        'continuous_unload_le5N_events': unload_events,
        'width_band_joint_frac': wpose['width_band_joint_fraction'],
        'mirror_xy_RMS_m': wpose['mirror_xy_error_RMS_m'],
        'wheel_tilt_RMS_deg': wpose['tilt_RMS_deg'],
        'wheel_parallel_RMS_deg': wpose['parallel_RMS_deg'],
        'signed_front_rear_width_mean_m': wpose['signed_front_rear_width_mean_m'],
        'wheel_target_step_diff_mean_rad_s': w_tgt_step_diff_mean,
        'wheel_target_step_diff_rms_rad_s': w_tgt_step_diff_rms,
        'wheel_actual_step_diff_mean_rad_s': w_act_step_diff_mean,
        'wheel_actual_step_diff_rms_rad_s': w_act_step_diff_rms,
        'wheel_speed_tracking_RMSE_rad_s': w_track_rmse,
        'park_wheel_vel_RMS_rad_s': park_wheel_vel_rms,
        'park_base_xy_RMS_m_s': park_base_xy_rms,
        'window_xy_displacement_mean_m': xy_drift_m,
    }


def analyze_training(train_dir: Path):
    rows = [json.loads(line) for line in (train_dir / 'training.jsonl').read_text().splitlines() if line.strip()]
    stage_stats = {}
    for st in (1, 2, 3):
        srows = [r for r in rows if r['stage'] == st]
        if not srows:
            continue
        stage_stats[f'stage{st}'] = {
            'updates': len(srows),
            'first_update': srows[0]['update'],
            'last_update': srows[-1]['update'],
            'mean_reward_start': srows[0]['mean_reward'],
            'mean_reward_end': srows[-1]['mean_reward'],
            'total_failed': int(sum(r['failed'] for r in srows)),
            'total_ended': int(sum(r['ended'] for r in srows)),
            'last100_mean_reward': float(np.mean([r['mean_reward'] for r in srows[-100:]])),
            'last100_failed_sum': int(sum(r['failed'] for r in srows[-100:])),
        }
    return {
        'run_dir': str(train_dir),
        'total_updates': len(rows),
        'total_samples': rows[-1]['samples'],
        'total_non_timeout_failures': int(sum(r['failed'] for r in rows)),
        'total_ended_episodes': int(sum(r['ended'] for r in rows)),
        'wall_seconds': json.loads((train_dir / 'result.json').read_text())['wall_seconds'],
        'stages': stage_stats,
    }


def main():
    pipeline_path = RUNS / f'{RUN_PREFIX}-pipeline.json'
    pipeline = json.loads(pipeline_path.read_text())
    assert pipeline['completed'] and len(pipeline['evaluations']) == 9

    train_dir = Path(pipeline['training_run'])
    train_summary = analyze_training(train_dir)

    eval_metrics = {}
    steady_per_regime = {}
    seq_breakdown = {}

    for label, rpath in pipeline['evaluations'].items():
        rdir = Path(rpath)
        eff = json.loads((rdir / 'effective-config.json').read_text())
        raw = load_raw_chunks(rdir)
        with np.load(rdir / 'initialization.npz') as z:
            init = {k: z[k] for k in z.files}
        mode = eff['mode']
        T = raw['root'].shape[0]
        warmup = eff['warmup']
        eval_metrics[label] = compute_slice_metrics(raw, init, warmup, T, full_window_resets=True)
        eval_metrics[label]['run_dir'] = str(rdir)
        eval_metrics[label]['mode'] = mode
        eval_metrics[label]['condition'] = eff['condition']
        eval_metrics[label]['seed'] = eff['seed']

        if mode == 'steady':
            per_reg = {}
            for reg in STEADY_REGIMES:
                rid = reg['id']
                eids = list(range(rid * 4, rid * 4 + 4))
                per_reg[reg['name']] = compute_slice_metrics(raw, init, warmup, T, env_indices=eids, full_window_resets=True)
            steady_per_regime[label] = per_reg
        elif mode == 'sequence':
            seq_breakdown = {
                'overall_0_90s': eval_metrics[label],
                'phase1_noforce_0_45s': compute_slice_metrics(raw, init, 0, 2250, full_window_resets=False),
                'phase2_force_45_90s': compute_slice_metrics(raw, init, 2250, 4500, full_window_resets=False),
                'env0_overall': compute_slice_metrics(raw, init, 0, 4500, env_indices=[0], full_window_resets=True),
                'video_summary': json.loads((rdir / 'summary.json').read_text()),
            }

    # Aggregate Group A 3-seed means
    def mean_group(labels):
        keys = [
            'xy_vector_RMSE_m_s', 'yaw_RMSE_rad_s', 'raw_ee_pos_RMSE_m', 'offset_ee_pos_RMSE_m',
            'ee_orn_RMSE_rad', 'ee_orn_RMSE_deg', 'force_est_all_RMSE_N', 'force_est_zero_RMSE_N',
            'force_est_nonzero_RMSE_N', 'force_actual_world_RMS_N', 'base_height_mean_m',
            'base_height_in_042_048_frac', 'base_height_above_048_frac',
            'four_wheel_low_gap_frac', 'four_wheel_contact_fz5_frac',
            'width_band_joint_frac', 'mirror_xy_RMS_m', 'wheel_tilt_RMS_deg', 'wheel_parallel_RMS_deg',
            'wheel_target_step_diff_mean_rad_s', 'wheel_actual_step_diff_mean_rad_s',
            'wheel_speed_tracking_RMSE_rad_s', 'park_wheel_vel_RMS_rad_s', 'park_base_xy_RMS_m_s',
        ]
        out = {}
        for k in keys:
            vals = [eval_metrics[lb][k] for lb in labels if eval_metrics[lb][k] is not None]
            out[k] = float(np.mean(vals)) if vals else None
        out['non_timeout_failures_sum'] = int(sum(eval_metrics[lb]['non_timeout_failures_full_window'] for lb in labels))
        out['air_ge_1s_events_sum'] = int(sum(eval_metrics[lb]['continuous_air_gt25mm_events']['ge_1p00s'] for lb in labels))
        out['air_max_s'] = float(max(eval_metrics[lb]['continuous_air_gt25mm_events']['max_s'] for lb in labels))
        out['unload_ge_1s_events_sum'] = int(sum(eval_metrics[lb]['continuous_unload_le5N_events']['ge_1p00s'] for lb in labels))
        out['unload_max_s'] = float(max(eval_metrics[lb]['continuous_unload_le5N_events']['max_s'] for lb in labels))
        return out

    group_a_agg = {
        'noforce_3seed_mean': mean_group(['eval-noforce-s1', 'eval-noforce-s2', 'eval-noforce-s3']),
        'force_3seed_mean': mean_group(['eval-force-s1', 'eval-force-s2', 'eval-force-s3']),
    }

    full_metrics = {
        'plan_id': PLAN_ID,
        'training': train_summary,
        'group_a_aggregate': group_a_agg,
        'evaluations': eval_metrics,
        'group_b_steady_per_regime': steady_per_regime,
        'group_c_sequence_breakdown': seq_breakdown,
    }

    # Build lightweight delivery directory on server
    delivery_dir = ROOT / 'deliveries' / DELIVERY_ID
    report_dir = delivery_dir / 'report'
    video_dir = delivery_dir / 'video'
    report_dir.mkdir(parents=True, exist_ok=True)
    video_dir.mkdir(parents=True, exist_ok=True)

    (report_dir / 'metrics.json').write_text(json.dumps(full_metrics, indent=2) + '\n')

    # Copy ONLY the 1 required 90s MP4 video into delivery/video/
    seq_dir = Path(pipeline['evaluations']['sequence90-s1'])
    src_video = seq_dir / 'sequence90s.mp4'
    dst_video = video_dir / 'sequence90s.mp4'
    shutil.copy2(src_video, dst_video)
    video_sha = sha256_file(dst_video)

    # Collect SHA256 references to in-place server runs/<run-id>/ key artifacts (NO copying of .pt or .npz!)
    key_checkpoints = {}
    for u in (0, 4000, 8000, 12000):
        cp_p = train_dir / 'models' / f'model_{u}.pt'
        if cp_p.is_file():
            key_checkpoints[f'model_{u}.pt'] = {
                'server_path': str(cp_p),
                'bytes': cp_p.stat().st_size,
                'sha256': sha256_file(cp_p),
            }

    eval_artifacts = {}
    for label, rpath in pipeline['evaluations'].items():
        rdir = Path(rpath)
        raw_files = sorted(rdir.glob('raw-*.npz'))
        eval_artifacts[label] = {
            'run_dir': str(rdir),
            'launch_json_sha256': sha256_file(rdir / 'launch.json'),
            'effective_config_sha256': sha256_file(rdir / 'effective-config.json'),
            'summary_json_sha256': sha256_file(rdir / 'summary.json'),
            'raw_npz_count': len(raw_files),
            'raw_npz_first_sha256': sha256_file(raw_files[0]),
            'raw_npz_last_sha256': sha256_file(raw_files[-1]),
        }

    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=CODE, text=True).strip()
    branch = subprocess.check_output(['git', 'branch', '--show-current'], cwd=CODE, text=True).strip()
    train_eff = json.loads((train_dir / 'effective-config.json').read_text())
    train_launch = json.loads((train_dir / 'launch.json').read_text())

    index = {
        'delivery_id': DELIVERY_ID,
        'plan_id': PLAN_ID,
        'workflow_mode': 'single_main_repo_git_branch_tag_and_lightweight_delivery',
        'server_delivery_path': str(delivery_dir),
        'local_delivery_path': f'/Users/yu/Data/unifp/deliveries/{DELIVERY_ID}',
        'baseline': {
            'candidate': 'I',
            'execution_commit': BASELINE_COMMIT,
            'delivery': BASELINE_DELIVERY,
            'effective_recipe_sha256': BASELINE_RECIPE_SHA256,
        },
        'git': {
            'branch': branch,
            'execution_commit': train_launch['head'],
            'execution_tag': 'exec/a2wz1-flat-i-curr12k-20261130',
            'analysis_head': head,
            'delivery_tag': f'delivery/{DELIVERY_ID}',
        },
        'preflight': {
            'server_path': str(RUNS / f'{RUN_PREFIX}-cpu-preflight/result.json'),
            'sha256': sha256_file(RUNS / f'{RUN_PREFIX}-cpu-preflight/result.json'),
        },
        'training': {
            'run_dir': str(train_dir),
            'recipe_sha256': train_eff['recipe_sha256'],
            'effective_config_path': str(train_dir / 'effective-config.json'),
            'effective_config_sha256': sha256_file(train_dir / 'effective-config.json'),
            'launch_json_sha256': sha256_file(train_dir / 'launch.json'),
            'result_json_sha256': sha256_file(train_dir / 'result.json'),
            'gpu_uuid': train_launch['gpu_uuid'],
            'command': train_launch['command'],
            'key_checkpoints_in_place': key_checkpoints,
            'attempts_and_yields': pipeline['attempts'],
            'admission_deferrals': pipeline['admission_deferrals'],
        },
        'evaluations_in_place': eval_artifacts,
        'video': {
            'file': 'video/sequence90s.mp4',
            'server_source_path': str(src_video),
            'bytes': dst_video.stat().st_size,
            'sha256': video_sha,
            'frames': seq_breakdown['video_summary']['video_frames'],
            'duration_seconds': seq_breakdown['video_summary']['video_duration_seconds'],
            'nonzero_external_force_frames': seq_breakdown['video_summary']['video_nonzero_external_force_frames'],
        },
        'scope_complete': True,
        'independent_review': 'awaiting user transfer',
    }
    (delivery_dir / 'INDEX.json').write_text(json.dumps(index, indent=2) + '\n')
    print(json.dumps({
        'status': 'ok',
        'delivery_dir': str(delivery_dir),
        'group_a_noforce_offset_rmse': round(group_a_agg['noforce_3seed_mean']['offset_ee_pos_RMSE_m'], 5),
        'group_a_force_offset_rmse': round(group_a_agg['force_3seed_mean']['offset_ee_pos_RMSE_m'], 5),
        'group_a_force_est_rmse': round(group_a_agg['force_3seed_mean']['force_est_all_RMSE_N'], 4),
        'group_a_noforce_fails': group_a_agg['noforce_3seed_mean']['non_timeout_failures_sum'],
        'group_a_force_fails': group_a_agg['force_3seed_mean']['non_timeout_failures_sum'],
        'video_sha256': video_sha,
    }, indent=2))


if __name__ == '__main__':
    main()
