#!/usr/bin/env python3
"""Pure CPU analyzer, training health curve plotter, 4-way comparator, and lightweight delivery builder for a2wz1-isaaclab-hipa-main-10k-20261204."""
import argparse
import glob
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

from bootstrap.isaaclab_bringup_common import UPSTREAM_7_CASES, sha256_file, write_json

PLAN_ID = 'a2wz1-isaaclab-hipa-main-10k-20261204'
DELIVERY_ID = 'a2wz1-isaaclab-hipa-main-10k-20261204'
BASE_REPO_ANCHOR = 'ca9bb813f2494e1e5c281d03aecdece208127798'

# Upstream Author Hip-A reference from a2w_wbc-reference/docs/evaluation/hip_a_20261125/abcd_10k.txt
# (Old wide limits + camera mounts, PS1 Isaac Lab 5.1.0, PLAY-DR 7 regimes, seed 20261123, last 5s)
AUTHOR_HIPA_LAB_REF = {
    'source': 'inputs/hip-ee10k-20261126/a2w_wbc-reference/docs/evaluation/hip_a_20261125/abcd_10k.txt',
    'geometry_note': 'historical wide Z1 limits + camera mounts (A100/PS1)',
    'stages': {
        '2000':  {'ee_hybrid_cm': 1.898, 'ee_orn_deg': 4.390, 'fails': 0, 'u6_wz': 0.35735, 'u6_vx':  0.03827, 'u6_rr_contact': 0.701, 'u6_hip_mir': [23.09, 16.14]},
        '5000':  {'ee_hybrid_cm': 1.193, 'ee_orn_deg': 2.791, 'fails': 0, 'u6_wz': 0.35248, 'u6_vx': -0.03787, 'u6_rr_contact': 0.501, 'u6_hip_mir': [7.99, 6.36]},
        '10000': {'ee_hybrid_cm': 1.511, 'ee_orn_deg': 2.828, 'fails': 0, 'u6_wz': 0.42104, 'u6_vx': -0.04971, 'u6_rr_contact': 0.554, 'u6_hip_mir': [7.14, 6.94]},
    },
    'regimes_10k': {
        'U0_stand_0p60_0p50':        {'ee_cm': 1.019, 'orn_deg': 2.127, 'vx':  0.00039, 'wz':  0.00082, 'rot_5s_deg': 0.0585, 'xy_5s_mm': 0.0935, 'rr_hip_deg': 3.768, 'rr_contact': 1.000, 'hip_mir': [1.36, 3.26], 'fails': 0},
        'U1_low_ee_0p35_0p20_p60':   {'ee_cm': 1.513, 'orn_deg': 1.472, 'vx':  0.00008, 'wz': -0.00485, 'rot_5s_deg': 0.0370, 'xy_5s_mm': 0.0483, 'rr_hip_deg': 1.581, 'rr_contact': 1.000, 'hip_mir': [1.98, 2.13], 'fails': 0},
        'U2_pitch_ee_0p65_0p50_m45': {'ee_cm': 2.414, 'orn_deg': 1.978, 'vx':  0.00052, 'wz': -0.00500, 'rot_5s_deg': 0.0556, 'xy_5s_mm': 0.1897, 'rr_hip_deg': 3.084, 'rr_contact': 1.000, 'hip_mir': [4.68, 1.72], 'fails': 0},
        'U3_creep_0p05':             {'ee_cm': 1.756, 'orn_deg': 3.688, 'vx':  0.00022, 'wz': -0.00285, 'rot_5s_deg': 0.0431, 'xy_5s_mm': 0.0792, 'rr_hip_deg': 4.975, 'rr_contact': 1.000, 'hip_mir': [1.11, 3.09], 'fails': 0},
        'U4_forward_0p50':           {'ee_cm': 1.506, 'orn_deg': 3.816, 'vx':  0.42275, 'wz':  0.02735, 'rot_5s_deg': 2731.59,'xy_5s_mm': 2154.28,'rr_hip_deg': 7.290, 'rr_contact': 1.000, 'hip_mir': [11.32, 10.83], 'fails': 0},
        'U5_backward_m0p50':         {'ee_cm': 1.428, 'orn_deg': 3.659, 'vx': -0.48694, 'wz': -0.00794, 'rot_5s_deg': 3303.97,'xy_5s_mm': 2484.00,'rr_hip_deg': 6.436, 'rr_contact': 1.000, 'hip_mir': [7.13, 11.07], 'fails': 0},
        'U6_turn_0p50':              {'ee_cm': 0.937, 'orn_deg': 3.057, 'vx': -0.04971, 'wz':  0.42104, 'rot_5s_deg': 1012.01,'xy_5s_mm': 477.96, 'rr_hip_deg': 4.198, 'rr_contact': 0.554, 'hip_mir': [7.14, 6.94], 'fails': 0},
    },
}


def _load_json(path: Path):
    return json.loads(Path(path).read_text())


def _load_tb_scalars(tb_dir: Path):
    """Extract TensorBoard scalar curves cleanly on CPU using tensorboard.backend.event_processing."""
    out = {}
    if not tb_dir.is_dir():
        return out
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        ea = EventAccumulator(str(tb_dir), size_guidance={'scalars': 0})
        ea.Reload()
        for tag in ea.Tags().get('scalars', []):
            events = ea.Scalars(tag)
            out[tag] = {
                'steps': [int(e.step) for e in events],
                'values': [float(e.value) for e in events],
            }
    except Exception as exc:
        out['_error'] = repr(exc)
    return out


def _plot_health_curves(progress: list, tb: dict, stage_evals: dict, out_png: Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5), dpi=160)
    fig.suptitle('Native Isaac Lab Hip-A (main 5d1555f, SDK Limits) 10K Training Health & Stage Evolution', fontsize=13, fontweight='bold')

    p_steps = [r['completed_updates'] for r in progress]

    # Panel 1: Mean Episode Reward (from TensorBoard) + Value Loss
    ax = axes[0, 0]
    rew_tag = next((t for t in tb if t.endswith('mean_reward') or t == 'Train/mean_reward'), None)
    if rew_tag and 'steps' in tb[rew_tag]:
        ax.plot(tb[rew_tag]['steps'], tb[rew_tag]['values'], color='#2b6cb0', linewidth=1.6, label=rew_tag)
        ax.set_ylabel('Mean Episode Reward', color='#2b6cb0')
    ax2 = ax.twinx()
    vloss = [r['losses'].get('value', np.nan) for r in progress]
    ax2.plot(p_steps, vloss, color='#c05621', alpha=0.75, linewidth=1.2, label='Value loss')
    ax2.set_ylabel('Value Loss', color='#c05621')
    ax.set_xlabel('PPO Updates')
    ax.set_title('Episode Reward & Value Loss (0..10K)')
    ax.grid(True, alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc='best')

    # Panel 2: Learning Rate & LowSpeedMixture Fractions / Weight Ramp
    ax = axes[0, 1]
    lrs = [r['learning_rate'] for r in progress]
    low_frac = [r.get('cumulative_low_frame_fraction', np.nan) for r in progress]
    zero_frac = [r.get('cumulative_zero_frame_fraction', np.nan) for r in progress]
    act_w = [abs(r.get('actual_weight', 0.0)) / 0.05 for r in progress]
    ax.plot(p_steps, low_frac, color='#2f855a', linewidth=1.5, label='Cumul. low-speed frame frac')
    ax.plot(p_steps, zero_frac, color='#3182ce', linewidth=1.3, label='Cumul. zero-cmd frame frac')
    ax.plot(p_steps, act_w, color='#805ad5', linestyle='--', linewidth=1.3, label='Low-speed wheel ramp (0->1)')
    ax.set_ylabel('Fraction / Ramp Scale')
    ax.set_ylim(-0.02, 1.08)
    ax2 = ax.twinx()
    ax2.plot(p_steps, lrs, color='#dd6b20', alpha=0.7, linewidth=1.1, label='Learning rate')
    ax2.set_ylabel('Learning Rate', color='#dd6b20')
    ax2.set_yscale('log')
    ax.set_xlabel('PPO Updates')
    ax.set_title('LowSpeedMixture(20/20/60) Ramp & Adaptive LR')
    ax.grid(True, alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc='center right')

    # Panel 3: 2K / 5K / 10K 7-Regime EE Position & Orientation vs Author Ref
    ax = axes[1, 0]
    st_keys = ['2000', '5000', '10000']
    xs = [2, 5, 10]
    ours_ee = [stage_evals[k]['overall_7_regimes']['ee_hybrid_cm'] for k in st_keys]
    ours_orn = [stage_evals[k]['overall_7_regimes']['ee_orn_deg'] for k in st_keys]
    auth_ee = [AUTHOR_HIPA_LAB_REF['stages'][k]['ee_hybrid_cm'] for k in st_keys]
    auth_orn = [AUTHOR_HIPA_LAB_REF['stages'][k]['ee_orn_deg'] for k in st_keys]
    ax.plot(xs, ours_ee, marker='o', linewidth=2, color='#2f855a', label='Ours SDK Hip-A: EE cm')
    ax.plot(xs, auth_ee, marker='s', linestyle='--', linewidth=1.8, color='#2b6cb0', label='Author Wide Hip-A: EE cm')
    ax.plot(xs, ours_orn, marker='^', linewidth=2, color='#c05621', label='Ours SDK Hip-A: Orn deg')
    ax.plot(xs, auth_orn, marker='v', linestyle='--', linewidth=1.8, color='#d69e2e', label='Author Wide Hip-A: Orn deg')
    ax.set_xticks(xs)
    ax.set_xticklabels(['2K', '5K', '10K'])
    ax.set_xlabel('Training Stage')
    ax.set_ylabel('Error (cm or deg)')
    ax.set_title('7-Regime PLAY-DR EE Tracking Evolution (2K / 5K / 10K)')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 4: 2K / 5K / 10K U6 Turn Tracking, RR Contact & Hip Mirror
    ax = axes[1, 1]
    u6_wz = [stage_evals[k]['regimes']['U6_turn_0p50']['wz_mean'] for k in st_keys]
    u6_rr_c = [stage_evals[k]['regimes']['U6_turn_0p50']['hist_contact_gt_1N_frac_FR_FL_RR_RL'][2] for k in st_keys]
    auth_wz = [AUTHOR_HIPA_LAB_REF['stages'][k]['u6_wz'] for k in st_keys]
    auth_rr = [AUTHOR_HIPA_LAB_REF['stages'][k]['u6_rr_contact'] for k in st_keys]
    ax.plot(xs, u6_wz, marker='o', linewidth=2, color='#2f855a', label='Ours U6 wz (tgt 0.50)')
    ax.plot(xs, auth_wz, marker='s', linestyle='--', linewidth=1.6, color='#2b6cb0', label='Author U6 wz')
    ax.plot(xs, u6_rr_c, marker='D', linewidth=2, color='#805ad5', label='Ours U6 RR contact frac')
    ax.plot(xs, auth_rr, marker='x', linestyle='--', linewidth=1.6, color='#d53f8c', label='Author U6 RR contact frac')
    ax.set_xticks(xs)
    ax.set_xticklabels(['2K', '5K', '10K'])
    ax.set_ylim(0.0, 1.08)
    ax.set_xlabel('Training Stage')
    ax.set_ylabel('wz (rad/s) / Contact Fraction')
    ax.set_title('U6_turn Yaw Tracking & RR Contact Evolution (2K / 5K / 10K)')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc='lower right')

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--train-run', required=True)
    p.add_argument('--eval-2k', required=True)
    p.add_argument('--eval-5k', required=True)
    p.add_argument('--eval-10k', required=True)
    p.add_argument('--seq60-run', required=True)
    p.add_argument('--ppo10k-lab-metrics', default=str(ROOT / 'deliveries/a2wz1-isaaclab-bringup-verify-20261204/report/metrics.json'))
    p.add_argument('--gym-metrics', default=str(ROOT / 'deliveries/a2wz1-ppo10k-gym-replay-diag-20261203/report/metrics.json'))
    p.add_argument('--delivery-dir', default=str(ROOT / 'deliveries' / DELIVERY_ID))
    p.add_argument('--exec-tag', required=True)
    p.add_argument('--delivery-tag', default='delivery/' + DELIVERY_ID)
    p.add_argument('--failed-runs', nargs='*', default=[])
    a = p.parse_args()

    train_dir = Path(a.train_run).resolve(strict=True)
    train_out = train_dir / 'train_out'
    e2_dir = Path(a.eval_2k).resolve(strict=True)
    e5_dir = Path(a.eval_5k).resolve(strict=True)
    e10_dir = Path(a.eval_10k).resolve(strict=True)
    seq_dir = Path(a.seq60_run).resolve(strict=True)

    train_launch = _load_json(train_dir / 'launch.json')
    train_status = _load_json(train_dir / 'status.json')
    train_manifest = _load_json(train_out / 'manifest.json')
    train_inner_status = _load_json(train_out / 'status.json')
    progress = [json.loads(line) for line in (train_out / 'progress.jsonl').read_text().splitlines() if line.strip()]
    tb_scalars = _load_tb_scalars(train_out / 'tensorboard')

    e2_sum = _load_json(e2_dir / 'summary.json')
    e5_sum = _load_json(e5_dir / 'summary.json')
    e10_sum = _load_json(e10_dir / 'summary.json')
    seq_sum = _load_json(seq_dir / 'summary.json')

    ppo10k_lab_m = _load_json(Path(a.ppo10k_lab_metrics))
    gym_m = _load_json(Path(a.gym_metrics))

    deliv = Path(a.delivery_dir)
    rep = deliv / 'report'
    vid_dir = deliv / 'video'
    rep.mkdir(parents=True, exist_ok=True)
    vid_dir.mkdir(parents=True, exist_ok=True)

    # Copy sequence60s.mp4 and preview_0850.jpg into lightweight delivery
    src_video = seq_dir / 'sequence60s.mp4'
    dst_video = vid_dir / 'sequence60s.mp4'
    shutil.copy2(src_video, dst_video)
    vid_sha = sha256_file(dst_video)
    assert vid_sha == seq_sum['video']['sha256'], 'Video SHA256 mismatch'

    preview_src = seq_dir / 'preview_0850.jpg'
    preview_info = None
    if preview_src.is_file():
        preview_dst = rep / 'sequence60_s3a_t34s.jpg'
        shutil.copy2(preview_src, preview_dst)
        preview_info = {
            'file': 'report/sequence60_s3a_t34s.jpg',
            'server_source_path': str(preview_src),
            'bytes': int(preview_dst.stat().st_size),
            'sha256': sha256_file(preview_dst),
        }

    stage_evals = {'2000': e2_sum, '5000': e5_sum, '10000': e10_sum}

    # Plot training health curves
    health_png = rep / 'training_health_curves.png'
    _plot_health_curves(progress, tb_scalars, stage_evals, health_png)

    # Collect retained stage checkpoint SHA256s in-place
    expected_stages = [0, 500, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000]
    stages_in_place = {}
    for st in expected_stages:
        ckpt = train_out / 'stages' / f'checkpoint_{st:07d}.pt'
        jit = train_out / 'stages' / f'actor_{st:07d}.jit'
        assert ckpt.is_file() and jit.is_file(), f'Missing stage {st} files in {train_out / "stages"}'
        stages_in_place[str(st)] = {
            'checkpoint_path': str(ckpt),
            'checkpoint_bytes': int(ckpt.stat().st_size),
            'checkpoint_sha256': sha256_file(ckpt),
            'actor_jit_path': str(jit),
            'actor_jit_bytes': int(jit.stat().st_size),
            'actor_jit_sha256': sha256_file(jit),
        }

    # Summarize TensorBoard reward trajectory
    rew_tag = next((t for t in tb_scalars if t.endswith('mean_reward') or t == 'Train/mean_reward'), None)
    tb_summary = {'available_tags_count': len([k for k in tb_scalars if not k.startswith('_')])}
    if rew_tag and 'values' in tb_scalars[rew_tag] and tb_scalars[rew_tag]['values']:
        vals = tb_scalars[rew_tag]['values']
        steps_tb = tb_scalars[rew_tag]['steps']
        tb_summary['mean_reward_tag'] = rew_tag
        tb_summary['mean_reward_first'] = round(vals[0], 4)
        tb_summary['mean_reward_final'] = round(vals[-1], 4)
        tb_summary['mean_reward_max'] = round(max(vals), 4)
        tb_summary['mean_reward_points'] = len(vals)
        tb_summary['mean_reward_step_range'] = [steps_tb[0], steps_tb[-1]]

    elapsed_train_s = float(train_inner_status.get('elapsed_seconds', train_status.get('elapsed_s', 0.0)))
    total_transitions = int(train_manifest.get('new_transitions', 10000 * 4096 * 24))

    metrics = {
        'plan_id': PLAN_ID,
        'delivery_id': DELIVERY_ID,
        'training_summary': {
            'run_dir': str(train_dir),
            'train_out_dir': str(train_out),
            'elapsed_learn_s': round(elapsed_train_s, 2),
            'elapsed_learn_hours': round(elapsed_train_s / 3600.0, 3),
            'elapsed_launcher_s': train_status.get('elapsed_s'),
            'elapsed_launcher_hours': round(float(train_status.get('elapsed_s', 0.0)) / 3600.0, 3),
            'mean_fps_steps_per_sec': round(total_transitions / max(elapsed_train_s, 1e-6), 1),
            'peak_gpu_memory_mib': train_status.get('peak_gpu_memory_mib'),
            'completed_updates': train_inner_status.get('completed_updates'),
            'new_transitions': total_transitions,
            'last_progress': progress[-1] if progress else None,
            'tensorboard_summary': tb_summary,
            'disk_free_root_bytes_start': train_launch.get('disk_free_root_bytes'),
            'disk_free_root_bytes_end': train_status.get('disk_free_root_bytes_end'),
            'disk_free_data_bytes_start': train_launch.get('disk_free_data_bytes'),
            'disk_free_data_bytes_end': train_status.get('disk_free_data_bytes_end'),
            'manifest': train_manifest,
        },
        'stage_evolution_play_dr': {
            '2000': {'overall': e2_sum['overall_7_regimes'], 'regimes': e2_sum['regimes']},
            '5000': {'overall': e5_sum['overall_7_regimes'], 'regimes': e5_sum['regimes']},
            '10000': {'overall': e10_sum['overall_7_regimes'], 'regimes': e10_sum['regimes']},
        },
        'four_way_comparison_10k': {
            'author_hipa_10k_lab_wide_ref': AUTHOR_HIPA_LAB_REF,
            'ours_hipa_10k_lab_sdk': {
                'run_dir': str(e10_dir),
                'overall_7_regimes': e10_sum['overall_7_regimes'],
                'regimes': e10_sum['regimes'],
            },
            'ppo10k_lab_pro5000': ppo10k_lab_m['three_way_play_dr']['ppo10k_lab_pro5000'],
            'gym_hipa_m10k_e8c9300_play_dr': gym_m['hipa_m10000_gym_playdr'],
        },
        'sequence60_comparison': {
            'ours_hipa_m10k_lab_sdk_all4': seq_sum['windows_all4_envs'],
            'ours_hipa_m10k_lab_sdk_env0': seq_sum['windows_env0'],
            'ppo10k_lab_pro5000_all4': ppo10k_lab_m['sequence60_comparison']['ppo10k_lab_pro5000'],
            'gym_hipa_m10k_e8c9300': gym_m['hipa_m10000_gym_sequence60'],
        },
    }
    write_json(rep / 'metrics.json', metrics)

    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=CODE, text=True).strip()
    branch = subprocess.check_output(['git', 'branch', '--show-current'], cwd=CODE, text=True).strip()

    def _run_rec(rdir: Path, extra_sub: str = ''):
        rec = {
            'run_dir': str(rdir),
            'launch_json_sha256': sha256_file(rdir / 'launch.json'),
            'status_json_sha256': sha256_file(rdir / 'status.json'),
        }
        base = (rdir / extra_sub) if extra_sub else rdir
        for name in ('result.json', 'summary.json', 'env.yaml', 'agent.yaml', 'manifest.json', 'trace.npz'):
            f = base / name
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

    index_obj = {
        'delivery_id': DELIVERY_ID,
        'plan_id': PLAN_ID,
        'stage': 'Isaac Lab native upstream main (5d1555f, SDK limits, pure EE-tracking) Hip-A 10K scratch training + 2K/5K/10K PLAY-DR evals + M10000 sequence60 video',
        'workflow_mode': 'single_main_repo_git_branch_tag_and_lightweight_delivery',
        'server_delivery_path': f'/data/zyf/unifp/deliveries/{DELIVERY_ID}',
        'local_delivery_path': f'/Users/yu/Data/unifp/deliveries/{DELIVERY_ID}',
        'git': {
            'base_repo_anchor': BASE_REPO_ANCHOR,
            'branch': branch,
            'execution_commit': train_launch['head'],
            'execution_tag': a.exec_tag,
            'delivery_head': head,
            'delivery_tag': a.delivery_tag,
        },
        'upstream_main_verified': {
            'a2w_wbc_dir': '/data/zyf/unifp/third_party/a2w_wbc',
            'a2w_wbc_commit': '5d1555f91b383214d2f5766fd9b16d27337d9178',
            'isaaclab_dir': '/data/zyf/unifp/third_party/IsaacLab',
            'isaaclab_commit': '47c9f95eeab90dc3611981d894d59f163191f5b1',
            'urdf_asset_path': e10_sum['urdf_asset_path'],
            'urdf_sha256': e10_sum['urdf_sha256'],
            'joint4_limits_rad': e10_sum['joint4_limits_rad'],
            'wrist_mounts_present': e10_sum['wrist_mounts_present'],
            'robot_total_mass_kg': e10_sum['robot_total_mass_kg'],
            'usd_dir': e10_sum['usd_dir'],
        },
        'runs_in_place': {
            'train_hipa_10k': _run_rec(train_dir, extra_sub='train_out'),
            'eval_play_dr_2k': _run_rec(e2_dir),
            'eval_play_dr_5k': _run_rec(e5_dir),
            'eval_play_dr_10k': _run_rec(e10_dir),
            'eval_sequence60_10k': _run_rec(seq_dir),
        },
        'retained_stage_checkpoints_in_place': stages_in_place,
        'failed_or_yielded_attempts': failed_records,
        'charts': {
            'training_health_curves': {
                'file': 'report/training_health_curves.png',
                'bytes': int(health_png.stat().st_size),
                'sha256': sha256_file(health_png),
            },
        },
        'video': {
            'file': 'video/sequence60s.mp4',
            'server_source_path': str(src_video),
            'bytes': int(dst_video.stat().st_size),
            'sha256': vid_sha,
            'frames': seq_sum['video']['frames'],
            'fps': seq_sum['video']['fps'],
            'duration_seconds': seq_sum['video']['duration_s'],
        },
        'report_files': {
            'report/metrics.json': {
                'bytes': int((rep / 'metrics.json').stat().st_size),
                'sha256': sha256_file(rep / 'metrics.json'),
            },
        },
        'scope_complete': True,
        'independent_review': 'awaiting user transfer',
    }
    if preview_info:
        index_obj['charts']['sequence60_s3a_t34s'] = preview_info
    write_json(deliv / 'INDEX.json', index_obj)
    print('HIPA_MAIN10K_ANALYZE_COMPLETE', str(deliv), flush=True)


if __name__ == '__main__':
    main()
