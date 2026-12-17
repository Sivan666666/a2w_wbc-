#!/usr/bin/env python3
"""Pure CPU analyzer, 3-way comparator, chart generator, and lightweight delivery builder for a2wz1-isaaclab-bringup-verify-20261204."""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from bootstrap.isaaclab_bringup_common import (
    BASE_REPO_ANCHOR,
    DELIVERY_ID,
    LEGS,
    PLAN_ID,
    PPO10K_EXPECTED_SHA256,
    UPSTREAM_7_CASES,
    UPSTREAM_PPO10K_LAB_REF,
    sha256_file,
    write_json,
)


def _load_json(path: Path):
    return json.loads(Path(path).read_text())


def _plot_comparison(metrics: dict, out_png: Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    reg_names = [c[0] for c in UPSTREAM_7_CASES]
    short_labels = ['U0\nstand', 'U1\nlow_ee', 'U2\npitch', 'U3\ncreep', 'U4\nfwd', 'U5\nback', 'U6\nturn']
    x = np.arange(len(reg_names))
    w = 0.25

    ref_reg = metrics['three_way_play_dr']['ppo10k_lab_author_ref']['regimes']
    lab_reg = metrics['three_way_play_dr']['ppo10k_lab_pro5000']['regimes']
    gym_reg = metrics['three_way_play_dr']['ppo10k_gym_96dfba6_play_dr']['regimes']

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), dpi=160)
    fig.suptitle('A2W+Z1 Isaac Lab Bringup: 3-Way PPO10K Native Verification & 4096-Env Throughput', fontsize=13, fontweight='bold')

    # Panel 1: U0..U6 EE hybrid error (cm)
    ax = axes[0, 0]
    ax.bar(x - w, [ref_reg[r]['ee_cm'] for r in reg_names], w, label='PPO10K-Lab (Author Ref)', color='#2b6cb0')
    ax.bar(x,     [lab_reg[r]['ee_hybrid_cm'] for r in reg_names], w, label='PPO10K-Lab (pro5000)', color='#2f855a')
    ax.bar(x + w, [gym_reg[r]['ee_hybrid_cm'] for r in reg_names], w, label='PPO10K-Gym (96dfba6)', color='#c05621')
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=9)
    ax.set_ylabel('EE Hybrid Error (cm)')
    ax.set_title('U0..U6 PLAY-DR EE Position Error (last 5s)')
    ax.grid(axis='y', alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 2: U0..U6 EE orientation error (deg)
    ax = axes[0, 1]
    ax.bar(x - w, [ref_reg[r]['orn_deg'] for r in reg_names], w, label='PPO10K-Lab (Author Ref)', color='#2b6cb0')
    ax.bar(x,     [lab_reg[r]['ee_orn_deg'] for r in reg_names], w, label='PPO10K-Lab (pro5000)', color='#2f855a')
    ax.bar(x + w, [gym_reg[r]['ee_orn_deg'] for r in reg_names], w, label='PPO10K-Gym (96dfba6)', color='#c05621')
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=9)
    ax.set_ylabel('EE Orientation Error (deg)')
    ax.set_title('U0..U6 PLAY-DR EE Orientation Error (last 5s)')
    ax.grid(axis='y', alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 3: U6 Turn kinematics (wz & vx) + S3a/S3b wz
    ax = axes[1, 0]
    u6_ref = ref_reg['U6_turn_0p50']
    u6_lab = lab_reg['U6_turn_0p50']
    u6_gym = gym_reg['U6_turn_0p50']
    s3a_lab = metrics['sequence60_comparison']['ppo10k_lab_pro5000']['S3a_turn_inplace_32p0_37p5s']
    s3a_gym = metrics['sequence60_comparison']['ppo10k_gym_96dfba6_cyl50']['stages']['S3a_turn_inplace_32_37p5s_all4']
    cats = ['U6 wz\n(tgt +0.50)', 'U6 vx drift\n(tgt 0.00)', 'S3a wz\n(tgt +0.55)', 'S3a vx drift\n(tgt 0.00)']
    cx = np.arange(len(cats))
    lab_vals = [u6_lab['wz_mean'], u6_lab['vx_mean'], s3a_lab['wz_mean'], s3a_lab['vx_mean']]
    gym_vals = [u6_gym['wz_mean'], u6_gym['vx_mean'], s3a_gym['wz_mean'], s3a_gym['vx_mean']]
    ref_vals = [u6_ref['wz'], u6_ref['vx'], np.nan, np.nan]
    ax.bar(cx[:2] - w, ref_vals[:2], w, label='PPO10K-Lab (Author Ref)', color='#2b6cb0')
    ax.bar(cx, lab_vals, w, label='PPO10K-Lab (pro5000)', color='#2f855a')
    ax.bar(cx + w, gym_vals, w, label='PPO10K-Gym (96dfba6)', color='#c05621')
    ax.axhline(0.0, color='black', linewidth=0.8)
    ax.set_xticks(cx)
    ax.set_xticklabels(cats, fontsize=9)
    ax.set_ylabel('Velocity (rad/s or m/s)')
    ax.set_title('Rapid Turning Tracking & Forward Drift: PhysX 5 vs PhysX 4')
    ax.grid(axis='y', alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 4: 4096-env Hip-A per-update throughput
    ax = axes[1, 1]
    updates = metrics['hipa_bench4096']['updates']
    u_idx = [u['completed_updates'] for u in updates]
    fps = [u['steps_per_sec'] / 1000.0 for u in updates]
    steady_fps = metrics['hipa_bench4096']['throughput']['fps_steps_per_sec_steady'] / 1000.0
    est_h = metrics['hipa_bench4096']['throughput']['estimated_10k_wall_hours_steady']
    ax.plot(u_idx, fps, marker='o', linewidth=2, color='#2f855a', label='Measured throughput')
    ax.axhline(steady_fps, linestyle='--', color='#2b6cb0', label=f'Steady mean: {steady_fps:.1f}k steps/s (~{est_h:.2f} h / 10K)')
    ax.set_xlabel('PPO Update # (4096 envs x 24 steps)')
    ax.set_ylabel('Throughput (k steps/s)')
    ax.set_title('Native Isaac Lab Hip-A 4096-Env Throughput on pro5000')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--smoke-run', required=True)
    p.add_argument('--playdr-run', required=True)
    p.add_argument('--seq60-run', required=True)
    p.add_argument('--sanity-run', required=True)
    p.add_argument('--bench-run', required=True)
    p.add_argument('--gym-metrics', default=str(ROOT / 'deliveries/a2wz1-ppo10k-gym-replay-diag-20261203/report/metrics.json'))
    p.add_argument('--delivery-dir', default=str(ROOT / 'deliveries' / DELIVERY_ID))
    p.add_argument('--exec-tag', required=True)
    p.add_argument('--delivery-tag', default='delivery/' + DELIVERY_ID)
    p.add_argument('--failed-runs', nargs='*', default=[])
    a = p.parse_args()

    smoke_dir = Path(a.smoke_run).resolve(strict=True)
    playdr_dir = Path(a.playdr_run).resolve(strict=True)
    seq60_dir = Path(a.seq60_run).resolve(strict=True)
    sanity_dir = Path(a.sanity_run).resolve(strict=True)
    bench_dir = Path(a.bench_run).resolve(strict=True)
    gym_metrics_path = Path(a.gym_metrics).resolve(strict=True)

    smoke_res = _load_json(smoke_dir / 'result.json')
    smoke_st = _load_json(smoke_dir / 'status.json')
    playdr_sum = _load_json(playdr_dir / 'summary.json')
    playdr_st = _load_json(playdr_dir / 'status.json')
    seq60_sum = _load_json(seq60_dir / 'summary.json')
    seq60_st = _load_json(seq60_dir / 'status.json')
    sanity_sum = _load_json(sanity_dir / 'summary.json')
    sanity_st = _load_json(sanity_dir / 'status.json')
    bench_sum = _load_json(bench_dir / 'summary.json')
    bench_st = _load_json(bench_dir / 'status.json')
    gym_m = _load_json(gym_metrics_path)

    deliv = Path(a.delivery_dir)
    rep = deliv / 'report'
    vid_dir = deliv / 'video'
    rep.mkdir(parents=True, exist_ok=True)
    vid_dir.mkdir(parents=True, exist_ok=True)

    # Copy sequence60s.mp4 into lightweight delivery video/
    src_video = seq60_dir / 'sequence60s.mp4'
    dst_video = vid_dir / 'sequence60s.mp4'
    shutil.copy2(src_video, dst_video)
    vid_sha = sha256_file(dst_video)
    assert vid_sha == seq60_sum['video']['sha256'], 'Copied video SHA256 mismatch'

    # Copy S3a preview image (t=34s) if present
    preview_s3a_src = seq60_dir / 'preview_0850.jpg'
    preview_s3a_info = None
    if preview_s3a_src.is_file():
        preview_s3a_dst = rep / 'sequence60_s3a_t34s.jpg'
        shutil.copy2(preview_s3a_src, preview_s3a_dst)
        preview_s3a_info = {
            'file': 'report/sequence60_s3a_t34s.jpg',
            'server_source_path': str(preview_s3a_src),
            'bytes': int(preview_s3a_dst.stat().st_size),
            'sha256': sha256_file(preview_s3a_dst),
        }

    # Build env_versions.json
    env_versions = {
        'plan_id': PLAN_ID,
        'python_executable': smoke_res['python_executable'],
        'python_version': smoke_res['python_version'],
        'torch': smoke_res['torch'],
        'packages': smoke_res['packages'],
        'isaaclab_commit': smoke_res['isaaclab_commit'],
        'a2w_wbc_commit': smoke_res['a2w_wbc_commit'],
        'training_urdf': smoke_res['training_urdf'],
        'sim_verify': smoke_res['sim_verify'],
        'kit_args': smoke_res['kit_args'],
        'disk_free_bytes': {
            'root_before_smoke': smoke_res['disk_root_free_bytes_before'],
            'root_after_smoke': smoke_res['disk_root_free_bytes_after'],
            'root_after_bench4096': bench_st.get('disk_free_root_bytes_end'),
            'data_before_smoke': smoke_res['disk_data_free_bytes_before'],
            'data_after_bench4096': bench_st.get('disk_free_data_bytes_end'),
        },
    }
    write_json(rep / 'env_versions.json', env_versions)

    # Extract Gym PLAY-DR and seq60 metrics for 3-way comparison
    gym_playdr = gym_m['ppo10k_gym_playdr']
    gym_seq60_cyl = gym_m['ppo10k_gym_sequence60']
    gym_hull = gym_m.get('ppo10k_gym_hull', {})

    metrics = {
        'plan_id': PLAN_ID,
        'delivery_id': DELIVERY_ID,
        'three_way_play_dr': {
            'ppo10k_lab_author_ref': UPSTREAM_PPO10K_LAB_REF,
            'ppo10k_lab_pro5000': {
                'run_dir': str(playdr_dir),
                'overall_7_regimes': playdr_sum['overall_7_regimes'],
                'hard_stop_check': playdr_sum['hard_stop_check'],
                'actor_parity': playdr_sum['actor_parity'],
                'regimes': playdr_sum['regimes'],
            },
            'ppo10k_gym_96dfba6_play_dr': gym_playdr,
        },
        'sequence60_comparison': {
            'ppo10k_lab_pro5000': seq60_sum['windows_all4_envs'],
            'ppo10k_lab_pro5000_env0': seq60_sum['windows_env0'],
            'ppo10k_gym_96dfba6_cyl50': gym_seq60_cyl,
            'ppo10k_gym_96dfba6_hull_u6_s3': gym_hull,
        },
        'hipa_sanity': {
            'run_dir': str(sanity_dir),
            'num_envs': sanity_sum['num_envs'],
            'iterations': sanity_sum['iterations'],
            'active_reward_count': sanity_sum['active_reward_count'],
            'active_rewards': sanity_sum['active_rewards'],
            'low_speed_mixture': sanity_sum['low_speed_mixture'],
            'reload_verify': sanity_sum['reload_verify'],
            'checkpoint_sha256': sanity_sum['checkpoint_sha256'],
            'jit_actor_sha256': sanity_sum['jit_actor_sha256'],
            'peak_torch_allocated_mib': sanity_sum['peak_torch_allocated_mib'],
            'peak_gpu_memory_mib': sanity_st.get('peak_gpu_memory_mib'),
            'exit_code': sanity_st.get('exit_code'),
        },
        'hipa_bench4096': {
            'run_dir': str(bench_dir),
            'num_envs': bench_sum['num_envs'],
            'num_steps_per_env': bench_sum['num_steps_per_env'],
            'iterations': bench_sum['iterations'],
            'env_build_s': bench_sum['env_build_s'],
            'total_learn_s': bench_sum['total_learn_s'],
            'throughput': bench_sum['throughput'],
            'peak_torch_allocated_mib': bench_sum['peak_torch_allocated_mib'],
            'peak_torch_reserved_mib': bench_sum['peak_torch_reserved_mib'],
            'peak_gpu_memory_mib': bench_st.get('peak_gpu_memory_mib'),
            'checkpoint_sha256': bench_sum['checkpoint_sha256'],
            'exit_code': bench_st.get('exit_code'),
            'updates': bench_sum['updates'],
        },
    }
    write_json(rep / 'metrics.json', metrics)

    # Generate comparison chart
    chart_path = rep / 'three_way_comparison.png'
    _plot_comparison(metrics, chart_path)

    # Build INDEX.json (report_files hashes will be added after REPORT.md & HANDOFF.md are written)
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=CODE, text=True).strip()
    branch = subprocess.check_output(['git', 'branch', '--show-current'], cwd=CODE, text=True).strip()

    def _run_record(rdir: Path):
        rec = {
            'run_dir': str(rdir),
            'launch_json_sha256': sha256_file(rdir / 'launch.json'),
            'status_json_sha256': sha256_file(rdir / 'status.json'),
            'result_json_sha256': sha256_file(rdir / 'result.json'),
        }
        for name in ('summary.json', 'env.yaml', 'agent.yaml', 'trace.npz'):
            f = rdir / name
            if f.is_file():
                rec[name.replace('.', '_') + '_sha256'] = sha256_file(f)
                rec[name.replace('.', '_') + '_bytes'] = int(f.stat().st_size)
        return rec

    failed_records = []
    for fr in a.failed_runs:
        fp = Path(fr)
        if fp.is_dir():
            entry = {'run_dir': str(fp)}
            if (fp / 'status.json').is_file():
                entry['status'] = _load_json(fp / 'status.json')
            failed_records.append(entry)

    bench_launch = _load_json(bench_dir / 'launch.json')
    smoke_launch = _load_json(smoke_dir / 'launch.json')
    exec_commit = bench_launch['head']
    index_obj = {
        'delivery_id': DELIVERY_ID,
        'plan_id': PLAN_ID,
        'stage': 'Isaac Lab (Isaac Sim 5.1.0 / PhysX 5) Stage-1 isolated bringup, native PPO10K replay, and Hip-A smoke/4096-env benchmark',
        'workflow_mode': 'single_main_repo_git_branch_tag_and_lightweight_delivery',
        'server_delivery_path': f'/data/zyf/unifp/deliveries/{DELIVERY_ID}',
        'local_delivery_path': f'/Users/yu/Data/unifp/deliveries/{DELIVERY_ID}',
        'git': {
            'base_repo_anchor': BASE_REPO_ANCHOR,
            'branch': branch,
            'smoke_execution_commit': smoke_launch['head'],
            'smoke_execution_tag': 'exec/a2wz1-isaaclab-bringup-20261204-v1',
            'execution_commit': exec_commit,
            'execution_tag': a.exec_tag,
            'delivery_head': head,
            'delivery_tag': a.delivery_tag,
        },
        'upstream_pins': {
            'isaacsim_shared_readonly': '/data/sources/isaacsim_5.1.0',
            'isaaclab_dir': '/data/zyf/unifp/third_party/IsaacLab',
            'isaaclab_commit': smoke_res['isaaclab_commit'],
            'a2w_wbc_dir': '/data/zyf/unifp/third_party/a2w_wbc',
            'a2w_wbc_commit': smoke_res['a2w_wbc_commit'],
            'isolated_venv': '/data/zyf/unifp/envs/isaaclab',
            'existing_gym_env_untouched': '/data/zyf/unifp/envs/unifp',
        },
        'reference_policy': {
            'server_path': '/data/zyf/unifp/inputs/ppo10k/model_10000.pt',
            'sha256': PPO10K_EXPECTED_SHA256,
            'actor_parity_npz_server_path': '/data/zyf/unifp/inputs/ppo10k/actor_parity.npz',
            'actor_parity_max_abs_err': playdr_sum['actor_parity']['max_abs_err'],
        },
        'runs_in_place': {
            'cuda_and_isaacsim_smoke': _run_record(smoke_dir),
            'ppo10k_play_dr_7regimes': _run_record(playdr_dir),
            'ppo10k_sequence60': _run_record(seq60_dir),
            'hipa_sanity_32envs_5updates': _run_record(sanity_dir),
            'hipa_bench_4096envs_10updates': _run_record(bench_dir),
        },
        'hipa_checkpoints_in_place': {
            'sanity_ckpt': sanity_sum['checkpoint_path'],
            'sanity_ckpt_sha256': sanity_sum['checkpoint_sha256'],
            'bench4096_ckpt': bench_sum['checkpoint_path'],
            'bench4096_ckpt_sha256': bench_sum['checkpoint_sha256'],
        },
        'failed_attempts': failed_records,
        'charts': {
            'three_way_comparison': {
                'file': 'report/three_way_comparison.png',
                'bytes': int(chart_path.stat().st_size),
                'sha256': sha256_file(chart_path),
            },
        },
        'video': {
            'file': 'video/sequence60s.mp4',
            'server_source_path': str(src_video),
            'bytes': int(dst_video.stat().st_size),
            'sha256': vid_sha,
            'frames': seq60_sum['video']['frames'],
            'fps': seq60_sum['video']['fps'],
            'duration_seconds': seq60_sum['video']['duration_s'],
        },
        'report_files': {
            'report/metrics.json': {
                'bytes': int((rep / 'metrics.json').stat().st_size),
                'sha256': sha256_file(rep / 'metrics.json'),
            },
            'report/env_versions.json': {
                'bytes': int((rep / 'env_versions.json').stat().st_size),
                'sha256': sha256_file(rep / 'env_versions.json'),
            },
        },
        'scope_complete': True,
        'independent_review': 'awaiting user transfer',
    }
    if preview_s3a_info:
        index_obj['charts']['sequence60_s3a_t34s'] = preview_s3a_info
    write_json(deliv / 'INDEX.json', index_obj)
    print('ANALYZE_COMPLETE', str(deliv), flush=True)


if __name__ == '__main__':
    main()
