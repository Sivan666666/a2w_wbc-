#!/usr/bin/env python3
"""Shared-GPU launcher for a2wz1-stage2-clean60n-h043-kd15-polish-4k-20261212
(4K short polish training, Suite A/B, headless record48, and 3 authorized 60s videos)."""
import argparse
import fcntl
import json
import math
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
ROOT = CODE.parent

from bootstrap.gym_author_demo_launch import assert_available_rule, gpu_snapshot_with_total
from bootstrap.isaaclab_bringup_common import sha256_file, write_json
from bootstrap.launch import LOCKS, handle_stop, terminate

PLAN_ID = 'a2wz1-stage2-clean60n-h043-kd15-polish-4k-20261212'
RUN_PREFIX = 'a2wz1-stage2-clean60n-h043-kd15-polish'
EXPECTED_KD15_SHA256 = '612a3f276c2ad18a9a5307ef48a62c304ec3853e45f49a1d4b8a233d06e90df5'
EXPECTED_KD15_BYTES = 18879332
EXPECTED_LAB_TRACE_SHA256 = 'ddb4af16c735cd9873c7c1fd73ed517077fa01e64c00e3e6afa4be518f8a91b9'
DEFAULT_KD15_CKPT = ROOT / 'runs/a2wz1-stage2-clean60n-h043-kd15-train-a03-t1-2c8b/models/model_8000.pt'
DEFAULT_LAB_RECORD48_TRACE = ROOT / 'runs/a2wz1-isaaclab-author-demo-record48-a01/trace.npz'

VALID_MODES = (
    'train',
    'suite_a_noforce',
    'suite_a_force',
    'suite_b_nodr',
    'suite_b_playdr',
    'eval_record48_metrics',
    'video_simdemo60',
    'video_workspace_condpose60',
    'video_force60n_60',
)


def _check_training_health(log_path: Path):
    if not log_path.is_file():
        return None, True, ''
    lines = log_path.read_text().splitlines()
    if not lines:
        return None, True, ''
    try:
        rec = json.loads(lines[-1])
    except Exception:
        return None, True, ''
    for k in (
        'mean_reward',
        'mean_value_loss',
        'mean_estimator_loss',
        'learning_rate',
        'std_leg_mean',
        'std_arm_mean',
        'std_wheel_mean',
    ):
        v = rec.get(k, 0.0)
        if not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            return rec.get('update'), False, 'Non-finite %s=%s' % (k, v)
    if max(rec.get('std_leg_mean', 0.0), rec.get('std_arm_mean', 0.0), rec.get('std_wheel_mean', 0.0)) > 10.0:
        return rec.get('update'), False, 'Action std diverged > 10.0'
    upd = int(rec.get('update', 0))
    if upd > 225 and len(lines) >= 25:
        try:
            tail = [json.loads(x) for x in lines[-25:]]
            if all(float(r.get('mean_kl', 0.0)) > 0.5 for r in tail):
                return upd, False, 'Sustained KL blowup: mean_kl > 0.5 for 25 updates after unfreeze'
        except Exception:
            pass
    # Hard stop guards per TASK.md: u > 500 sustained height collapse (< 0.37 m) or NWC (> 1.0%) for 25 updates
    if upd > 500 and len(lines) >= 25:
        try:
            tail = [json.loads(x) for x in lines[-25:]]
            if all(float(r.get('mean_height_m', 1.0)) < 0.37 for r in tail):
                return upd, False, 'Sustained height collapse: mean_height_m < 0.37 m for 25 updates after u=500'
            if all(float(r.get('non_wheel_contact_rate', 0.0)) > 0.01 for r in tail):
                return upd, False, 'Sustained NWC blowup: non_wheel_contact_rate > 1.0% for 25 updates after u=500'
        except Exception:
            pass
    return upd, True, ''


def _check_admission_rule(snapshot, allow_relaxed_10pct, allow_relaxed_15pct):
    if allow_relaxed_15pct:
        if snapshot['memory_pct'] > 15.0 or snapshot['utilization'] > 15:
            raise RuntimeError('GPU exceeds user-authorized relaxed (<=15% VRAM, <=15% util) threshold: ' + json.dumps(snapshot))
        return
    assert_available_rule(snapshot, allow_relaxed_10pct)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-id', required=True)
    p.add_argument('--gpu', required=True)
    p.add_argument('--mode', choices=VALID_MODES, required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--warmstart-kd15', default=str(DEFAULT_KD15_CKPT))
    p.add_argument('--resume-ckpt', default='')
    p.add_argument('--checkpoint', default='')
    p.add_argument('--expected-iter', type=int, default=4000)
    p.add_argument('--lab-record48-trace', default=str(DEFAULT_LAB_RECORD48_TRACE))
    p.add_argument('--max-seconds', type=int, default=7200)
    p.add_argument('--allow-relaxed-10pct', action='store_true')
    p.add_argument('--allow-relaxed-15pct', action='store_true')
    p.add_argument('--min-root-free-mib', type=int, default=1536)
    p.add_argument('--min-data-free-gib', type=int, default=50)
    a = p.parse_args()

    min_root_free_bytes = int(a.min_root_free_mib) * 1024 * 1024
    min_data_free_bytes = int(a.min_data_free_gib) * 1024 * 1024 * 1024
    assert '/' not in a.run_id and a.run_id.startswith(RUN_PREFIX + '-'), 'Invalid run_id: ' + a.run_id
    run = ROOT / 'runs' / a.run_id
    assert not run.exists(), 'Run directory exists: ' + str(run)
    assert shutil.disk_usage(ROOT).free >= min_data_free_bytes, (
        'STOP CONDITION: /data free %.2f GiB < %d GiB' % (shutil.disk_usage(ROOT).free / (1024**3), a.min_data_free_gib)
    )
    assert shutil.disk_usage('/').free >= min_root_free_bytes, (
        'STOP CONDITION: / free %.1f MiB < %d MiB' % (shutil.disk_usage('/').free / (1024**2), a.min_root_free_mib)
    )
    assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=CODE).strip(), 'Commit source before launch'

    preflight_path = ROOT / 'reports/stage2_clean60n_h043_kd15_polish_preflight.json'
    assert preflight_path.is_file(), 'Run pure-CPU stage2_clean60n_h043_kd15_polish_preflight.py first!'
    assert json.loads(preflight_path.read_text()).get('passed') is True, 'Preflight did not pass!'

    ws_ckpt = None
    ws_sha = None
    res_ckpt = None
    eval_ckpt = None
    lab_trace = None

    if a.mode == 'train':
        ws_ckpt = Path(a.warmstart_kd15).resolve(strict=True)
        ws_sha = sha256_file(ws_ckpt)
        assert ws_sha == EXPECTED_KD15_SHA256 and int(ws_ckpt.stat().st_size) == EXPECTED_KD15_BYTES, (
            'STOP CONDITION: H043_KD15 M8K warmstart SHA256/bytes mismatch: ' + ws_sha
        )
        if a.resume_ckpt:
            res_ckpt = Path(a.resume_ckpt).resolve(strict=True)
    else:
        assert a.checkpoint, 'Eval/video modes require --checkpoint'
        eval_ckpt = Path(a.checkpoint).resolve(strict=True)
        if a.mode == 'eval_record48_metrics':
            lab_trace = Path(a.lab_record48_trace).resolve(strict=True)
            assert sha256_file(lab_trace) == EXPECTED_LAB_TRACE_SHA256, 'Lab record48 trace SHA256 mismatch!'

    observations = []
    admission = ROOT / 'runs' / (a.run_id + '.admission.json')

    def defer(reason):
        write_json(admission, {'samples': observations, 'started_child': False, 'reason': reason})
        raise SystemExit(os.EX_TEMPFAIL)

    def resident_stable(initial, latest):
        before = initial['process_memory_mib']
        after = latest['process_memory_mib']
        return (
            initial['uuid'] == latest['uuid']
            and set(initial['pids']) == set(latest['pids'])
            and set(before) == set(after) == {str(pid) for pid in latest['pids']}
            and all(abs(memory - before[pid]) <= 16 for pid, memory in after.items())
        )

    for i in range(3):
        current = gpu_snapshot_with_total(a.gpu)
        observations.append(current)
        try:
            _check_admission_rule(current, a.allow_relaxed_10pct, a.allow_relaxed_15pct)
        except RuntimeError as exc:
            defer(str(exc))
        if i < 2:
            time.sleep(2)
    if not all(resident_stable(observations[0], current) for current in observations):
        defer('Resident GPU processes changed during admission')

    uuid = observations[0]['uuid']
    with (LOCKS / (uuid + '.lock')).open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            defer('Shared GPU lock is already held')
        baseline = gpu_snapshot_with_total(uuid)
        try:
            _check_admission_rule(baseline, a.allow_relaxed_10pct, a.allow_relaxed_15pct)
        except RuntimeError as exc:
            defer(str(exc))
        if not resident_stable(observations[0], baseline):
            defer('Resident GPU processes changed after lock acquisition')
        write_json(admission, {'samples': observations, 'lock_recheck': baseline, 'started_child': False})

        run.mkdir(parents=True)
        env = os.environ.copy()
        env.update(
            UNIFP_GPU_UUID=uuid,
            UNIFP_RUN=str(run),
            UNIFP_PLAN_ID=PLAN_ID,
            UNIFP_TASK_VERSION='stage2_clean60n_h043_kd15_polish',
            UNIFP_EXPECTED_ITER=str(a.expected_iter),
            UNIFP_SEED=str(a.seed),
        )

        py = str(ROOT / 'envs/unifp/bin/python')
        if a.mode == 'train':
            env.update(
                UNIFP_MODE='train',
                UNIFP_WARMSTART_KD15=str(ws_ckpt),
                UNIFP_RESUME_KD15_POLISH=str(res_ckpt) if res_ckpt else '',
            )
            entry = 'stage2_clean60n_h043_kd15_polish_train.py'
        elif a.mode in ('suite_a_noforce', 'suite_a_force', 'suite_b_nodr', 'suite_b_playdr'):
            suite_map = {
                'suite_a_noforce': ('suite_a', 'noforce', '0'),
                'suite_a_force': ('suite_a', 'force', '0'),
                'suite_b_nodr': ('suite_b', 'nodr_noiseless', '1'),
                'suite_b_playdr': ('suite_b', 'playdr_noisy', '1'),
            }
            s_name, s_sub, ext_b = suite_map[a.mode]
            env.update(
                UNIFP_MODE=a.mode,
                UNIFP_PARITY_SUITE=s_name,
                UNIFP_PARITY_SUBMODE=s_sub,
                UNIFP_SUITE_B_EXTENDED=ext_b,
                UNIFP_EVAL_CHECKPOINT=str(eval_ckpt),
            )
            entry = 'stage2_unifp_parity_eval.py'
        else:
            eval_map = {
                'eval_record48_metrics': ('eval_record48', False, '1'),
                'video_simdemo60': ('eval_simdemo60', True, '0'),
                'video_workspace_condpose60': ('video_workspace_condpose60', True, '0'),
                'video_force60n_60': ('video_force60n_60', True, '0'),
            }
            s2_mode, needs_video, skip_video = eval_map[a.mode]
            env.update(
                UNIFP_MODE='force_video' if needs_video else a.mode,
                UNIFP_STAGE2_MODE=s2_mode,
                UNIFP_SKIP_VIDEO=skip_video,
                UNIFP_EVAL_CHECKPOINT=str(eval_ckpt),
                UNIFP_LAB_RECORD48_TRACE=str(lab_trace) if lab_trace else '',
            )
            entry = 'stage2_force_eval.py'

        command_repr = [py, '-B', str(CODE / 'bootstrap' / entry)]
        shell = (
            'source ' + shlex.quote(str(CODE / 'bootstrap/activate.sh')) + ' || exit $?\n'
            'exec ' + shlex.join(command_repr)
        )

        head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=CODE, text=True).strip()
        branch = subprocess.check_output(['git', 'branch', '--show-current'], cwd=CODE, text=True).strip()
        metadata = {
            'plan_id': PLAN_ID,
            'head': head,
            'branch': branch,
            'argv': sys.argv,
            'mode': a.mode,
            'seed': a.seed,
            'warmstart_kd15': str(ws_ckpt) if ws_ckpt else None,
            'warmstart_kd15_sha256': ws_sha,
            'resume_ckpt': str(res_ckpt) if res_ckpt else None,
            'eval_checkpoint': str(eval_ckpt) if eval_ckpt else None,
            'eval_checkpoint_sha256': sha256_file(eval_ckpt) if eval_ckpt else None,
            'command': command_repr,
            'shell_script': shell,
            'gpu_uuid': uuid,
            'admission_rule': {
                'allow_relaxed_15pct': bool(a.allow_relaxed_15pct),
                'allow_relaxed_10pct': bool(a.allow_relaxed_10pct),
                'max_mem': '<=15% VRAM' if a.allow_relaxed_15pct else ('<10% VRAM' if a.allow_relaxed_10pct else '<1024 MiB'),
                'max_util_pct': 15 if a.allow_relaxed_15pct else 10,
            },
            'admission': observations,
            'resident_baseline': baseline,
            'disk_free_data_bytes': shutil.disk_usage(ROOT).free,
            'disk_free_root_bytes': shutil.disk_usage('/').free,
            'min_root_free_mib': int(a.min_root_free_mib),
            'min_data_free_gib': int(a.min_data_free_gib),
            'start': time.time(),
        }
        write_json(run / 'launch.json', metadata)
        status = {'reason': 'starting', 'exit_code': None, 'peak_gpu_memory_mib': 0, 'last_completed_updates': None}
        proc = None
        t0_mono = time.monotonic()
        poll_s = 5 if a.mode == 'train' else 2
        for sig in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, handle_stop)
        try:
            with (run / 'stdout.log').open('wb') as out:
                proc = subprocess.Popen(
                    ['bash', '-c', shell], cwd=CODE, env=env,
                    stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
                )
                write_json(run / 'pid.json', {'pid': proc.pid})
                write_json(admission, {'samples': observations, 'lock_recheck': baseline, 'started_child': True})
                train_log = run / 'training.jsonl'
                while proc.poll() is None:
                    s = gpu_snapshot_with_total(uuid)
                    if s.get('memory_mib', 0) > status['peak_gpu_memory_mib']:
                        status['peak_gpu_memory_mib'] = s['memory_mib']
                    with (run / 'resource.jsonl').open('a') as f:
                        f.write(json.dumps(s) + '\n')
                    outsiders = []
                    for pid in s['pids']:
                        try:
                            if os.getpgid(pid) != proc.pid and pid not in baseline['pids']:
                                outsiders.append(pid)
                        except ProcessLookupError:
                            pass
                    growth = [
                        pid for pid, v in s['process_memory_mib'].items()
                        if pid in baseline['process_memory_mib'] and v > baseline['process_memory_mib'][pid] + 16
                    ]
                    if outsiders or growth:
                        status.update(reason='resource_yield', outsiders=outsiders, growing=growth)
                        terminate(proc)
                        break
                    if shutil.disk_usage('/').free < min_root_free_bytes:
                        status.update(reason='disk_root_low_abort')
                        terminate(proc)
                        break
                    if shutil.disk_usage(ROOT).free < min_data_free_bytes:
                        status.update(reason='disk_data_low_abort')
                        terminate(proc)
                        break
                    if a.mode == 'train':
                        upd, ok, msg = _check_training_health(train_log)
                        if upd is not None:
                            status['last_completed_updates'] = upd
                        if not ok:
                            status.update(reason='train_health_abort', detail=msg)
                            terminate(proc)
                            break
                    if time.monotonic() - t0_mono > a.max_seconds:
                        status.update(reason='timeout')
                        terminate(proc)
                        break
                    time.sleep(poll_s)
                if a.mode == 'train':
                    upd, _, _ = _check_training_health(train_log)
                    if upd is not None:
                        status['last_completed_updates'] = upd
                status['exit_code'] = proc.wait()
                if status['reason'] == 'starting':
                    status['reason'] = 'completed' if status['exit_code'] == 0 else 'failed'
        except BaseException as exc:
            if proc is not None and proc.poll() is None:
                terminate(proc)
                status['exit_code'] = proc.wait()
            status.setdefault('error', repr(exc))
            if status['reason'] == 'starting':
                status['reason'] = 'interrupted'
            raise
        finally:
            status['end'] = time.time()
            status['elapsed_s'] = round(time.monotonic() - t0_mono, 2)
            status['disk_free_root_bytes_end'] = shutil.disk_usage('/').free
            status['disk_free_data_bytes_end'] = shutil.disk_usage(ROOT).free
            write_json(run / 'status.json', status)
    if status['reason'] != 'completed':
        raise SystemExit(status['exit_code'] or 1)


if __name__ == '__main__':
    main()
