#!/usr/bin/env python3
"""Pure-CPU aggregator for a2wz1-isaaclab-hipa-m10k-author-demo-20261204 lightweight delivery."""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
ROOT = CODE.parent

from bootstrap.isaaclab_bringup_common import sha256_file, write_json

PLAN_ID = 'a2wz1-isaaclab-hipa-m10k-author-demo-20261204'
DELIVERY_ID = 'a2wz1-isaaclab-hipa-m10k-author-demo-20261204'
EXPECTED_ACTOR_SHA256 = '8846aea4b18668f468cb810104b5dc6b2bcd571c0b79f2173688c249091cd27e'


def _read_json(p: Path):
    return json.loads(p.read_text())


def _resource_stats(run_dir: Path):
    p = run_dir / 'resource.jsonl'
    if not p.is_file():
        return {'samples': 0, 'peak_gpu_memory_mib': 0, 'peak_gpu_util_pct': 0}
    mems, utils = [], []
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        mems.append(r.get('memory_mib', 0))
        utils.append(r.get('utilization_gpu', 0))
    return {
        'samples': len(mems),
        'peak_gpu_memory_mib': max(mems) if mems else 0,
        'peak_gpu_util_pct': max(utils) if utils else 0,
    }


def _collect_run(run_dir: Path, delivery_dir: Path):
    launch = _read_json(run_dir / 'launch.json')
    status = _read_json(run_dir / 'status.json')
    result = _read_json(run_dir / 'result.json')
    summary = _read_json(run_dir / 'summary.json')
    res = _resource_stats(run_dir)

    assert status['reason'] == 'completed' and status['exit_code'] == 0, f'Run failed: {run_dir}'
    assert result['passed'] is True, f'Result not passed: {run_dir}'
    assert summary['actor_sha256'] == EXPECTED_ACTOR_SHA256, f'Actor SHA mismatch in {run_dir}'

    # Copy authorized video into delivery/video/
    vid_src = Path(summary['video']['file'])
    vid_dst = delivery_dir / 'video' / summary['video']['filename']
    vid_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(vid_src, vid_dst)
    assert sha256_file(vid_dst) == summary['video']['sha256']

    # Copy representative keyframes into delivery/report/keyframes/
    kf_dir = delivery_dir / 'report' / 'keyframes'
    kf_dir.mkdir(parents=True, exist_ok=True)
    copied_kfs = []
    for kf in summary.get('keyframes', []):
        src = run_dir / kf['file']
        dst = kf_dir / kf['file']
        shutil.copy2(src, dst)
        assert sha256_file(dst) == kf['sha256']
        copied_kfs.append({
            'frame': kf['frame'],
            'time_s': kf['time_s'],
            'stage': kf['stage'],
            'relative_path': f'report/keyframes/{kf["file"]}',
            'sha256': kf['sha256'],
        })

    run_artifacts = {}
    for fname in ('launch.json', 'status.json', 'result.json', 'summary.json', 'env.yaml', 'stdout.log', 'resource.jsonl', 'trace.npz', summary['video']['filename']):
        fp = run_dir / fname
        if fp.is_file():
            run_artifacts[fname] = {
                'server_path': str(fp),
                'bytes': int(fp.stat().st_size),
                'sha256': sha256_file(fp),
            }

    return {
        'run_id': run_dir.name,
        'server_run_dir': str(run_dir),
        'mode': summary['mode'],
        'seed': summary['seed'],
        'gpu_uuid': launch['gpu_uuid'],
        'elapsed_s': status['elapsed_s'],
        'peak_gpu_memory_mib': max(status.get('peak_gpu_memory_mib', 0), res['peak_gpu_memory_mib']),
        'peak_torch_cuda_mib': result.get('peak_torch_cuda_mib'),
        'resource_samples': res['samples'],
        'disk_root_free_bytes_start': launch['disk_free_root_bytes'],
        'disk_root_free_bytes_end': status['disk_free_root_bytes_end'],
        'launch_argv': launch['argv'],
        'video': {
            'delivery_relative_path': f'video/{summary["video"]["filename"]}',
            'server_run_path': summary['video']['file'],
            'bytes': summary['video']['bytes'],
            'sha256': summary['video']['sha256'],
            'frames': summary['video']['frames'],
            'fps': summary['video']['fps'],
            'duration_s': summary['video']['duration_s'],
        },
        'keyframes': copied_kfs,
        'robot_total_mass_kg': summary['robot_total_mass_kg'],
        'wrist_mounts_present': summary['wrist_mounts_present'],
        'joint4_limits_rad': summary['joint4_limits_rad'],
        'urdf_asset_path': summary['urdf_asset_path'],
        'urdf_sha256': summary['urdf_sha256'],
        'usd_dir': summary['usd_dir'],
        'ee_pos_x_range': summary.get('ee_pos_x_range'),
        'full_run': summary['full_run'],
        'phases': summary['phases'],
        'run_artifacts': run_artifacts,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--record48-run', required=True)
    p.add_argument('--simdemo60-run', required=True)
    p.add_argument('--exec-tag', required=True)
    p.add_argument('--delivery-tag', default=f'delivery/{DELIVERY_ID}')
    a = p.parse_args()

    delivery_dir = ROOT / 'deliveries' / DELIVERY_ID
    (delivery_dir / 'report').mkdir(parents=True, exist_ok=True)
    (delivery_dir / 'video').mkdir(parents=True, exist_ok=True)

    rec = _collect_run(Path(a.record48_run).resolve(strict=True), delivery_dir)
    sim = _collect_run(Path(a.simdemo60_run).resolve(strict=True), delivery_dir)

    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=CODE, text=True).strip()
    branch = subprocess.check_output(['git', 'branch', '--show-current'], cwd=CODE, text=True).strip()
    dirty = bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=CODE).strip())
    a2w_head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT / 'third_party/a2w_wbc', text=True).strip()

    metrics = {
        'plan_id': PLAN_ID,
        'delivery_id': DELIVERY_ID,
        'generated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'git': {
            'code_head': head,
            'code_branch': branch,
            'code_dirty': dirty,
            'exec_tag': a.exec_tag,
            'delivery_tag': a.delivery_tag,
            'a2w_wbc_commit': a2w_head,
        },
        'reused_policy': {
            'actor_jit_server_path': '/data/zyf/unifp/runs/a2wz1-isaaclab-hipa-main10k-train-a01/train_out/stages/actor_0010000.jit',
            'actor_jit_sha256': EXPECTED_ACTOR_SHA256,
            'training_updates': 0,
            'mujoco_installed': False,
            'urdf_geometry': 'no_camera_mounts_sdk_limits',
            'usd_dir': rec['usd_dir'],
        },
        'gpu_and_disk_summary': {
            'total_gpu_seconds': round(rec['elapsed_s'] + sim['elapsed_s'], 2),
            'total_gpu_hours': round((rec['elapsed_s'] + sim['elapsed_s']) / 3600.0, 4),
            'budget_max_gpu_hours': 0.5,
            'disk_root_free_bytes_after_all': shutil.disk_usage('/').free,
            'disk_data_free_bytes_after_all': shutil.disk_usage('/data').free,
            'gpu_conflicts_or_yields': 0,
        },
        'trajectories': {
            'author_record48s': rec,
            'author_simdemo60s': sim,
        },
    }
    metrics_path = delivery_dir / 'report/metrics.json'
    write_json(metrics_path, metrics)

    delivery_files = {
        'report/metrics.json': {
            'bytes': int(metrics_path.stat().st_size),
            'sha256': sha256_file(metrics_path),
        },
        rec['video']['delivery_relative_path']: {
            'bytes': rec['video']['bytes'],
            'sha256': rec['video']['sha256'],
        },
        sim['video']['delivery_relative_path']: {
            'bytes': sim['video']['bytes'],
            'sha256': sim['video']['sha256'],
        },
    }
    for kf in rec['keyframes'] + sim['keyframes']:
        p_kf = delivery_dir / kf['relative_path']
        delivery_files[kf['relative_path']] = {
            'bytes': int(p_kf.stat().st_size),
            'sha256': kf['sha256'],
        }

    index = {
        'plan_id': PLAN_ID,
        'delivery_id': DELIVERY_ID,
        'generated_utc': metrics['generated_utc'],
        'git': {
            'base_repo_anchor': '6d6fc4983d24b3b967ccd527b6a05c52f711ab8f',
            'base_repo_anchor_tag': 'delivery/a2wz1-isaaclab-hipa-main-10k-20261204',
            'branch': branch,
            'head': head,
            'dirty': dirty,
            'exec_tag': a.exec_tag,
            'delivery_tag': a.delivery_tag,
            'a2w_wbc_commit': a2w_head,
        },
        'reused_policy': metrics['reused_policy'],
        'commands': {
            'record48': rec['launch_argv'],
            'simdemo60': sim['launch_argv'],
            'analyze': sys.argv,
        },
        'runs': {
            rec['run_id']: {
                'mode': rec['mode'],
                'server_run_dir': rec['server_run_dir'],
                'gpu_uuid': rec['gpu_uuid'],
                'elapsed_s': rec['elapsed_s'],
                'peak_gpu_memory_mib': rec['peak_gpu_memory_mib'],
                'artifacts': rec['run_artifacts'],
            },
            sim['run_id']: {
                'mode': sim['mode'],
                'server_run_dir': sim['server_run_dir'],
                'gpu_uuid': sim['gpu_uuid'],
                'elapsed_s': sim['elapsed_s'],
                'peak_gpu_memory_mib': sim['peak_gpu_memory_mib'],
                'artifacts': sim['run_artifacts'],
            },
        },
        'delivery_files': delivery_files,
        'failures': [],
    }
    write_json(delivery_dir / 'INDEX.json', index)
    print('ANALYZE_DONE', json.dumps({
        'delivery_dir': str(delivery_dir),
        'total_gpu_s': metrics['gpu_and_disk_summary']['total_gpu_seconds'],
        'record48_ee_cm': rec['full_run']['ee_hybrid_cm'],
        'simdemo60_ee_cm': sim['full_run']['ee_hybrid_cm'],
    }), flush=True)


if __name__ == '__main__':
    main()
