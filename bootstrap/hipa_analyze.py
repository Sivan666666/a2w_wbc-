#!/usr/bin/env python3
"""Comprehensive Stage A Hip-A diagnostics (per-wheel, symmetry, order, estimator) and lightweight delivery builder."""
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

from bootstrap.full_task_analysis import matrix as quat_to_mat
from bootstrap.hipa_contract import (
    BASE_REPO_ANCHOR,
    DELIVERY_ID,
    KEY_CHECKPOINTS,
    PLAN_ID,
    REFERENCE_COMMIT,
    REFERENCE_REPO,
    RUN_PREFIX,
    STEADY_REGIMES,
)
from bootstrap.wheel_pose_metrics import WHEEL_NAMES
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


def vec_stats(err: np.ndarray, scale: float = 1.0):
    mag = np.linalg.norm(err, axis=-1) * scale
    return {
        'mean': float(mag.mean()),
        'rmse': float(np.sqrt(np.mean(mag ** 2))),
        'p95': float(np.quantile(mag, 0.95)),
    }


def compute_slice_metrics(raw: dict, init: dict, t_start: int, t_end: int, env_indices=None, full_window_resets=True):
    if env_indices is None:
        env_indices = np.arange(raw['root'].shape[1])
    else:
        env_indices = np.asarray(env_indices, dtype=int)

    def sl(k):
        return raw[k][t_start:t_end, env_indices]

    wheel_names = [str(x) for x in init['wheel_body_names'].tolist()]
    dof_names = [str(x) for x in init['dof_names'].tolist()]
    # Canonical order FL, FR, RL, RR for wheel bodies and wheel DOFs
    wb_order = [wheel_names.index(n) for n in WHEEL_NAMES]
    wdof_order = [dof_names.index(n + '_joint') for n in WHEEL_NAMES]

    root = sl('root')
    wstate = sl('wheel_state')[..., wb_order, :]
    wfz = sl('wheel_contact')[..., wb_order, 2]
    wgap = sl('wheel_gap_lower')[..., wb_order]
    q = sl('q')
    dq = sl('dq')
    dq_w = dq[..., wdof_order]
    base_h = sl('base_relative_height')
    rp = sl('roll_pitch')
    done = sl('done').astype(bool)
    timeout = sl('timeout').astype(bool)
    lin_vel = sl('base_lin_vel')
    ang_vel = sl('base_ang_vel')
    cmd = sl('input_command')
    ee_w = sl('ee')
    tgt_w = sl('target')
    ee_h = sl('ee_hybrid')
    tgt_h = sl('target_hybrid')
    ee_q = sl('ee_quat')
    tgt_q = sl('target_quat')
    pred = sl('input_prediction')
    truth = sl('input_prediction_truth')

    if full_window_resets:
        f_done = raw['done'][:, env_indices].astype(bool)
        f_to = raw['timeout'][:, env_indices].astype(bool)
        f_bc = raw['base_contact'][:, env_indices].astype(bool)
        f_bo = raw['bad_orientation'][:, env_indices].astype(bool)
    else:
        f_done, f_to = done, timeout
        f_bc = sl('base_contact').astype(bool)
        f_bo = sl('bad_orientation').astype(bool)
    non_to_fails = int((f_done & (~f_to)).sum())

    # 1. Per-wheel diagnostics (FL, FR, RL, RR)
    dt = 0.02
    per_wheel = {}
    for wi, wname in enumerate(WHEEL_NAMES):
        w_dq = dq_w[..., wi]
        cum_angle_env = np.sum(np.abs(w_dq), axis=0) * dt  # rad accumulated over scored window
        per_wheel[wname] = {
            'mean_speed_rad_s': float(w_dq.mean()),
            'abs_dq_p95_rad_s': float(np.quantile(np.abs(w_dq), 0.95)),
            'cum_abs_angle_mean_rad': float(cum_angle_env.mean()),
            'fz_gt_5N_rate': float((wfz[..., wi] > 5.0).mean()),
            'gap_median_m': float(np.median(wgap[..., wi])),
        }
    four_wheel_fz5 = float((wfz > 5.0).all(axis=-1).mean())
    four_wheel_low_gap = float((wgap <= 0.025).all(axis=-1).mean())
    xy_drift_m = float(np.mean(np.linalg.norm(root[-1, :, :2] - root[0, :, :2], axis=-1)))

    # 2. Geometry, symmetry & front-rear longitudinal order (body frame)
    R_base = quat_to_mat(root[..., 3:7])  # (T, E, 3, 3)
    local_wheels = np.einsum('...ji,...kj->...ki', R_base, wstate[..., :3] - root[..., None, :3])
    # WHEEL_NAMES = (FL=0, FR=1, RL=2, RR=3)
    order_normal = (local_wheels[..., 0, 0] > local_wheels[..., 2, 0]) & (local_wheels[..., 1, 0] > local_wheels[..., 3, 0])
    wgeom = wheel_geometry(sl('wheel_state'), root, wheel_names)
    wpose = wheel_summarize(wgeom, np.ones(root.shape[:2], dtype=bool))

    roll_deg = np.degrees(rp[..., 0])
    pitch_deg = np.degrees(rp[..., 1])

    hip_idx = [dof_names.index(n) for n in ('FR_hip_joint', 'FL_hip_joint', 'RR_hip_joint', 'RL_hip_joint')]
    q_hip = q[..., hip_idx]
    hip_abs_mean = float(np.abs(q_hip).mean())
    hip_gt_025 = float((np.abs(q_hip) > 0.25).mean())

    # Left-right symmetry RMS: hip (q_FR + q_FL, q_RR + q_RL), thigh/calf (q_FL - q_FR, q_RL - q_RR)
    def j_idx(n):
        return dof_names.index(n)
    hip_sym_diff = np.stack((q[..., j_idx('FR_hip_joint')] + q[..., j_idx('FL_hip_joint')],
                             q[..., j_idx('RR_hip_joint')] + q[..., j_idx('RL_hip_joint')]), axis=-1)
    thigh_sym_diff = np.stack((q[..., j_idx('FL_thigh_joint')] - q[..., j_idx('FR_thigh_joint')],
                               q[..., j_idx('RL_thigh_joint')] - q[..., j_idx('RR_thigh_joint')]), axis=-1)
    calf_sym_diff = np.stack((q[..., j_idx('FL_calf_joint')] - q[..., j_idx('FR_calf_joint')],
                              q[..., j_idx('RL_calf_joint')] - q[..., j_idx('RR_calf_joint')]), axis=-1)

    # 3. Task & estimator metrics
    ee_h_stats_cm = vec_stats(ee_h - tgt_h, scale=100.0)
    ee_w_stats_cm = vec_stats(ee_w - tgt_w, scale=100.0)
    orn_deg = np.degrees(2.0 * np.arccos(np.clip(np.abs(np.sum(ee_q * tgt_q, axis=-1)), 0.0, 1.0)))
    orn_stats_deg = {
        'mean': float(orn_deg.mean()),
        'rmse': float(np.sqrt(np.mean(orn_deg ** 2))),
        'p95': float(np.quantile(orn_deg, 0.95)),
    }
    vel_err_x = lin_vel[..., 0] - cmd[..., 0]
    vel_err_y = lin_vel[..., 1] - cmd[..., 1]
    vel_err_yaw = ang_vel[..., 2] - cmd[..., 2]

    # Estimator errors (undo obs_scales: lin_vel=2.0, ee_hybrid=1.0, ee_force=0.01, base_force=0.01)
    est_lv_err = (pred[..., 0:3] - truth[..., 0:3]) / 2.0
    est_ee_err = (pred[..., 3:6] - truth[..., 3:6])
    est_ef_err = (pred[..., 6:9] - truth[..., 6:9]) / 0.01
    est_bf_err = (pred[..., 9:12] - truth[..., 9:12]) / 0.01

    return {
        'scored_rows': int(root.shape[0] * root.shape[1]),
        'resets_full_window': int(f_done.sum()),
        'non_timeout_failures_full_window': non_to_fails,
        'base_contact_failures': int((f_done & f_bc).sum()),
        'bad_orientation_failures': int((f_done & f_bo).sum()),
        # Per-wheel & support
        'per_wheel': per_wheel,
        'four_wheel_fz5_rate': four_wheel_fz5,
        'four_wheel_low_gap_25mm_rate': four_wheel_low_gap,
        'window_xy_drift_mean_m': xy_drift_m,
        # Geometry & symmetry
        'base_height_mean_m': float(base_h.mean()),
        'roll_mean_deg': float(roll_deg.mean()),
        'roll_rms_deg': float(np.sqrt(np.mean(roll_deg ** 2))),
        'pitch_mean_deg': float(pitch_deg.mean()),
        'pitch_rms_deg': float(np.sqrt(np.mean(pitch_deg ** 2))),
        'hip_abs_mean_rad': hip_abs_mean,
        'hip_gt_0p25_frac': hip_gt_025,
        'leg_symmetry_rms_rad': {
            'hip': float(np.sqrt(np.mean(hip_sym_diff ** 2))),
            'thigh': float(np.sqrt(np.mean(thigh_sym_diff ** 2))),
            'calf': float(np.sqrt(np.mean(calf_sym_diff ** 2))),
        },
        'front_rear_wheel_order_normal_rate': float(order_normal.mean()),
        'width_band_joint_frac': wpose['width_band_joint_fraction'],
        'mirror_xy_rms_m': wpose['mirror_xy_error_RMS_m'],
        # Task & estimator
        'ee_hybrid_pos_cm': ee_h_stats_cm,
        'ee_world_pos_cm': ee_w_stats_cm,
        'ee_orn_deg': orn_stats_deg,
        'base_vel_bias': {
            'vx_m_s': float(vel_err_x.mean()),
            'vy_m_s': float(vel_err_y.mean()),
            'yaw_rad_s': float(vel_err_yaw.mean()),
        },
        'base_vel_rmse': {
            'xy_vec_m_s': float(np.sqrt(np.mean(vel_err_x ** 2 + vel_err_y ** 2))),
            'vx_m_s': float(np.sqrt(np.mean(vel_err_x ** 2))),
            'vy_m_s': float(np.sqrt(np.mean(vel_err_y ** 2))),
            'yaw_rad_s': float(np.sqrt(np.mean(vel_err_yaw ** 2))),
        },
        'estimator_rmse': {
            'base_lin_vel_m_s': float(np.sqrt(np.mean(np.sum(est_lv_err ** 2, axis=-1)))),
            'ee_hybrid_pos_cm': float(np.sqrt(np.mean(np.sum(est_ee_err ** 2, axis=-1))) * 100.0),
            'zero_ee_force_N': float(np.sqrt(np.mean(np.sum(est_ef_err ** 2, axis=-1)))),
            'zero_base_force_N': float(np.sqrt(np.mean(np.sum(est_bf_err ** 2, axis=-1)))),
        },
    }


def analyze_training(train_segments):
    by_update = {}
    total_wall = 0.0
    for seg in train_segments:
        seg = Path(seg)
        jl = seg / 'training.jsonl'
        if jl.is_file():
            for line in jl.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    by_update[int(r['update'])] = r
        rj = seg / 'result.json'
        if rj.is_file():
            res = json.loads(rj.read_text())
            if res.get('wall_seconds') and (seg / 'training.jsonl').is_file():
                total_wall += float(res['wall_seconds'])
    rows = [by_update[u] for u in sorted(by_update)]
    milestones = {}
    for u in (1, 500, 2000, 5000, 10000):
        if u in by_update:
            r = by_update[u]
            milestones[str(u)] = {
                'mean_reward': r['mean_reward'], 'failed': r['failed'],
                'learning_rate': r['learning_rate'], 'ramp': r['low_speed_wheel_ramp'],
            }
    return {
        'run_dir': str(train_segments[-1]),
        'segments': [str(s) for s in train_segments],
        'total_updates': len(rows),
        'max_update': rows[-1]['update'],
        'total_samples': rows[-1]['samples'],
        'total_non_timeout_failures': int(sum(r['failed'] for r in rows)),
        'total_ended_episodes': int(sum(r['ended'] for r in rows)),
        'last100_mean_reward': float(np.mean([r['mean_reward'] for r in rows[-100:]])),
        'last100_failed_sum': int(sum(r['failed'] for r in rows[-100:])),
        'wall_seconds': total_wall,
        'milestones': milestones,
    }


def main():
    pipeline = json.loads((RUNS / f'{RUN_PREFIX}-pipeline.json').read_text())
    assert pipeline['completed'] and len(pipeline['evaluations']) == 6

    train_dir = Path(pipeline['training_run'])
    train_segments = [Path(s) for s in pipeline.get('training_segments', [str(train_dir)]) if (Path(s) / 'training.jsonl').is_file()]
    train_summary = analyze_training(train_segments)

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
        eval_metrics[label]['seed'] = eff['seed']
        eval_metrics[label]['model_iteration'] = eff['model_iteration']

        if mode == 'steady':
            per_reg = {}
            for reg in STEADY_REGIMES:
                rid = reg['id']
                eids = list(range(rid * 4, rid * 4 + 4))
                per_reg[reg['name']] = compute_slice_metrics(raw, init, warmup, T, env_indices=eids, full_window_resets=True)
            steady_per_regime[label] = per_reg
        elif mode == 'sequence':
            seq_breakdown = {
                'overall_0_60s': eval_metrics[label],
                'env0_0_60s': compute_slice_metrics(raw, init, 0, T, env_indices=[0], full_window_resets=True),
                'video_summary': json.loads((rdir / 'summary.json').read_text()),
            }

    # Aggregate Group B (3-seed random M10000)
    rlabels = ['random-m10000-s1', 'random-m10000-s2', 'random-m10000-s3']
    random_agg = {
        'ee_hybrid_pos_rmse_cm': float(np.mean([eval_metrics[k]['ee_hybrid_pos_cm']['rmse'] for k in rlabels])),
        'ee_hybrid_pos_mean_cm': float(np.mean([eval_metrics[k]['ee_hybrid_pos_cm']['mean'] for k in rlabels])),
        'ee_orn_rmse_deg': float(np.mean([eval_metrics[k]['ee_orn_deg']['rmse'] for k in rlabels])),
        'ee_orn_mean_deg': float(np.mean([eval_metrics[k]['ee_orn_deg']['mean'] for k in rlabels])),
        'base_xy_rmse_m_s': float(np.mean([eval_metrics[k]['base_vel_rmse']['xy_vec_m_s'] for k in rlabels])),
        'base_yaw_rmse_rad_s': float(np.mean([eval_metrics[k]['base_vel_rmse']['yaw_rad_s'] for k in rlabels])),
        'four_wheel_fz5_rate': float(np.mean([eval_metrics[k]['four_wheel_fz5_rate'] for k in rlabels])),
        'four_wheel_low_gap_25mm_rate': float(np.mean([eval_metrics[k]['four_wheel_low_gap_25mm_rate'] for k in rlabels])),
        'front_rear_wheel_order_normal_rate': float(np.mean([eval_metrics[k]['front_rear_wheel_order_normal_rate'] for k in rlabels])),
        'width_band_joint_frac': float(np.mean([eval_metrics[k]['width_band_joint_frac'] for k in rlabels])),
        'hip_gt_0p25_frac': float(np.mean([eval_metrics[k]['hip_gt_0p25_frac'] for k in rlabels])),
        'est_lin_vel_rmse_m_s': float(np.mean([eval_metrics[k]['estimator_rmse']['base_lin_vel_m_s'] for k in rlabels])),
        'est_ee_hybrid_rmse_cm': float(np.mean([eval_metrics[k]['estimator_rmse']['ee_hybrid_pos_cm'] for k in rlabels])),
        'est_zero_ee_force_rmse_N': float(np.mean([eval_metrics[k]['estimator_rmse']['zero_ee_force_N'] for k in rlabels])),
        'non_timeout_failures_sum': int(sum(eval_metrics[k]['non_timeout_failures_full_window'] for k in rlabels)),
    }

    full_metrics = {
        'plan_id': PLAN_ID,
        'training': train_summary,
        'group_b_random_3seed_mean': random_agg,
        'evaluations': eval_metrics,
        'group_a_steady_per_regime': steady_per_regime,
        'group_c_sequence': seq_breakdown,
    }

    delivery_dir = ROOT / 'deliveries' / DELIVERY_ID
    report_dir = delivery_dir / 'report'
    video_dir = delivery_dir / 'video'
    report_dir.mkdir(parents=True, exist_ok=True)
    video_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / 'metrics.json').write_text(json.dumps(full_metrics, indent=2) + '\n')

    # Copy 2 gripper closeup PNGs into delivery/report/
    closeup_dir = Path(pipeline['closeup_run'])
    closeup_meta = {}
    for png_name in ('gripper_closed_0p0rad.png', 'gripper_open_m0p785rad.png'):
        src = closeup_dir / png_name
        dst = report_dir / png_name
        shutil.copy2(src, dst)
        closeup_meta[png_name] = {'file': f'report/{png_name}', 'bytes': dst.stat().st_size, 'sha256': sha256_file(dst)}

    # Copy 60s video into delivery/video/
    seq_dir = Path(pipeline['evaluations']['sequence60-m10000-s1'])
    src_vid = seq_dir / 'sequence60s.mp4'
    dst_vid = video_dir / 'sequence60s.mp4'
    shutil.copy2(src_vid, dst_vid)
    vid_sha = sha256_file(dst_vid)

    key_cps = {}
    for u in KEY_CHECKPOINTS:
        cp_p = next((seg / 'models' / f'model_{u}.pt' for seg in reversed(train_segments) if (seg / 'models' / f'model_{u}.pt').is_file()), None)
        if cp_p is not None:
            key_cps[f'model_{u}.pt'] = {'server_path': str(cp_p), 'bytes': cp_p.stat().st_size, 'sha256': sha256_file(cp_p)}

    eval_refs = {}
    for label, rpath in pipeline['evaluations'].items():
        rdir = Path(rpath)
        raws = sorted(rdir.glob('raw-*.npz'))
        eval_refs[label] = {
            'run_dir': str(rdir),
            'launch_json_sha256': sha256_file(rdir / 'launch.json'),
            'effective_config_sha256': sha256_file(rdir / 'effective-config.json'),
            'summary_json_sha256': sha256_file(rdir / 'summary.json'),
            'raw_npz_count': len(raws),
            'raw_npz_first_sha256': sha256_file(raws[0]),
            'raw_npz_last_sha256': sha256_file(raws[-1]),
        }

    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=CODE, text=True).strip()
    branch = subprocess.check_output(['git', 'branch', '--show-current'], cwd=CODE, text=True).strip()
    train_eff = json.loads((train_dir / 'effective-config.json').read_text())
    train_launch = json.loads((train_dir / 'launch.json').read_text())

    index = {
        'delivery_id': DELIVERY_ID,
        'plan_id': PLAN_ID,
        'stage': 'Stage A (Non-force Hip-A + URDF/DAE fix + UniFP estimator pre-warming)',
        'workflow_mode': 'single_main_repo_git_branch_tag_and_lightweight_delivery',
        'server_delivery_path': str(delivery_dir),
        'local_delivery_path': f'/Users/yu/Data/unifp/deliveries/{DELIVERY_ID}',
        'reference_external': {'repo': REFERENCE_REPO, 'commit': REFERENCE_COMMIT},
        'git': {
            'base_repo_anchor': BASE_REPO_ANCHOR,
            'branch': branch,
            'execution_commit': train_launch['head'],
            'execution_tag': f'exec/{RUN_PREFIX}-20261130',
            'delivery_head': head,
            'delivery_tag': f'delivery/{DELIVERY_ID}',
        },
        'preflight': {
            'server_path': str(RUNS / f'{RUN_PREFIX}-cpu-preflight/result.json'),
            'sha256': sha256_file(RUNS / f'{RUN_PREFIX}-cpu-preflight/result.json'),
        },
        'gripper_closeups': closeup_meta,
        'training': {
            'run_dir': str(train_dir),
            'recipe_sha256': train_eff['recipe_sha256'],
            'effective_config_sha256': sha256_file(train_dir / 'effective-config.json'),
            'launch_json_sha256': sha256_file(train_dir / 'launch.json'),
            'result_json_sha256': sha256_file(train_dir / 'result.json'),
            'gpu_uuid': train_launch['gpu_uuid'],
            'command': train_launch['command'],
            'key_checkpoints_in_place': key_cps,
            'attempts_and_yields': pipeline['attempts'],
            'admission_deferrals': pipeline['admission_deferrals'],
        },
        'evaluations_in_place': eval_refs,
        'video': {
            'file': 'video/sequence60s.mp4',
            'server_source_path': str(src_vid),
            'bytes': dst_vid.stat().st_size,
            'sha256': vid_sha,
            'frames': seq_breakdown['video_summary']['video_frames'],
            'duration_seconds': seq_breakdown['video_summary']['video_duration_seconds'],
        },
        'scope_complete': True,
        'independent_review': 'awaiting user transfer',
    }
    (delivery_dir / 'INDEX.json').write_text(json.dumps(index, indent=2) + '\n')
    print(json.dumps({
        'status': 'ok',
        'delivery_dir': str(delivery_dir),
        'random_3seed_ee_cm': round(random_agg['ee_hybrid_pos_rmse_cm'], 2),
        'random_3seed_orn_deg': round(random_agg['ee_orn_rmse_deg'], 2),
        'random_3seed_fz5': round(random_agg['four_wheel_fz5_rate'], 4),
        'random_3seed_order': round(random_agg['front_rear_wheel_order_normal_rate'], 4),
        'random_3seed_fails': random_agg['non_timeout_failures_sum'],
        'video_sha256': vid_sha,
    }, indent=2))


if __name__ == '__main__':
    main()
