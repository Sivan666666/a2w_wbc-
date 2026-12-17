#!/usr/bin/env python3
"""Single-GPU launcher. All resource/budget parameters must be explicit."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import signal
import shutil
import subprocess
import sys
import time

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
LOCKS = Path('/data/zyf/video2door/.repro/locks')


def positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError('must be positive')
    return number


def gpu_snapshot(selector):
    row = subprocess.check_output(['nvidia-smi', '-i', selector,
        '--query-gpu=uuid,memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True).strip().split(',')
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory', '--format=csv,noheader,nounits'], text=True)
    uuid = row[0].strip()
    pids = [int(r.split(',')[1].strip()) for r in apps.splitlines() if r.split(',')[0].strip() == uuid]
    memory = {r.split(',')[1].strip(): int(r.split(',')[2].strip())
              for r in apps.splitlines() if r.split(',')[0].strip() == uuid and r.split(',')[2].strip().isdigit()}
    return {'uuid': uuid, 'memory_mib': int(row[1]), 'utilization': int(row[2]),
            'pids': pids, 'process_memory_mib': memory, 'time': time.time()}


def assert_available(snapshot):
    # User permits existing dormant contexts; keep the low-load admission limits.
    if snapshot['memory_mib'] >= 1024 or snapshot['utilization'] >= 10:
        raise RuntimeError('GPU is busy; no process was started: ' + json.dumps(snapshot))


def terminate(proc):
    # Also stop any surviving descendants after the group leader exits.
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    if proc.poll() is None:
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()


def handle_stop(signum, frame):
    raise SystemExit(128 + signum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--gpu', required=True, help='Current GPU UUID or index; never selected implicitly')
    parser.add_argument('--num-envs', required=True, type=positive)
    parser.add_argument('--mode', choices=['train', 'record', 'eval'], default='train')
    parser.add_argument('--iterations', type=positive, help='Additional PPO updates, including for resume')
    parser.add_argument('--record-seconds', type=positive)
    parser.add_argument('--eval-condition',choices=['noforce','force'])
    parser.add_argument('--eval-seconds',type=positive)
    parser.add_argument('--warmup-seconds',type=positive)
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--max-seconds', required=True, type=int, help='Wall limit including GPU import/build; 0 for explicitly update-bounded baseline')
    parser.add_argument('--baseline-audit', action='store_true')
    parser.add_argument('--tracking', choices=['wandb-offline','swanlab'], default='wandb-offline')
    parser.add_argument('--resume-checkpoint', type=Path)
    parser.add_argument('--dry-run', action='store_true', help='Print command only; no GPU queries, locks or directories')
    args = parser.parse_args()
    if args.max_seconds < 0 or (args.max_seconds == 0 and not args.baseline_audit and args.mode != 'eval'):
        parser.error('No wall limit requires explicitly update-bounded baseline or time-bounded evaluation')
    if args.baseline_audit and (args.mode != 'train' or args.tracking != 'swanlab'):
        parser.error('Baseline audit requires train and SwanLab')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,95}', args.run_id):
        parser.error('run-id must be a simple unique directory name')
    if args.seed < 0:
        parser.error('seed must be explicit and nonnegative')
    if args.mode == 'train' and args.iterations is None:
        parser.error('--iterations is required for training')
    if args.mode == 'record' and (args.record_seconds is None or not args.resume_checkpoint or args.num_envs != 1):
        parser.error('record requires --record-seconds, --resume-checkpoint and --num-envs=1')
    if args.mode == 'eval' and (args.num_envs != 64 or args.eval_seconds != 60 or args.warmup_seconds != 5
            or not args.eval_condition or not args.resume_checkpoint or args.tracking != 'swanlab'):
        parser.error('eval requires 64 envs, 60 s, 5 s warmup, explicit condition/checkpoint and SwanLab')
    run = ROOT / 'runs' / args.run_id
    command = [str(ROOT / 'envs/unifp/bin/python'), str(CODE / 'bootstrap/train.py'),
               '--task=b2z1_pos_force', '--headless', '--sim_device=cuda:0', '--rl_device=cuda:0',
               '--graphics_device_id=0', '--num_threads=2', '--num_envs=' + str(args.num_envs),
               '--max_iterations=' + str(args.iterations), '--seed=' + str(args.seed)]
    if args.mode == 'record':
        command = [str(ROOT / 'envs/unifp/bin/python'), str(CODE / 'bootstrap/record.py'),
                   '--task=b2z1_pos_force', '--headless', '--sim_device=cuda:0',
                   '--rl_device=cuda:0', '--graphics_device_id=0', '--num_threads=2',
                   '--num_envs=1', '--seed=' + str(args.seed)]
    if args.mode == 'eval':
        command = [str(ROOT / 'envs/unifp/bin/python'), str(CODE / 'bootstrap/evaluate.py'),
                   '--task=b2z1_pos_force', '--headless', '--sim_device=cuda:0', '--rl_device=cuda:0',
                   '--graphics_device_id=0', '--num_threads=2', '--num_envs=64', '--seed=' + str(args.seed)]
    if args.dry_run:
        print(json.dumps({'run': str(run), 'command': command, 'max_seconds': args.max_seconds,
                          'resume': str(args.resume_checkpoint) if args.resume_checkpoint else None,
                          'gpu_touched': False}, indent=2))
        return
    if not (ROOT / 'reports/preflight.json').is_file():
        raise RuntimeError('Complete CPU preflight first')
    if run.exists():
        raise RuntimeError('Run ID already exists; use a new one')
    if args.resume_checkpoint:
        args.resume_checkpoint = args.resume_checkpoint.resolve(strict=True)
        if ROOT.resolve() not in args.resume_checkpoint.parents:
            raise RuntimeError('Resume checkpoint must be inside this project')
    snapshots = []
    for i in range(3):
        snap = gpu_snapshot(args.gpu)
        assert_available(snap)
        snapshots.append(snap)
        if i < 2:
            time.sleep(2)
    uuid = snapshots[0]['uuid']
    if any(s['uuid'] != uuid for s in snapshots):
        raise RuntimeError('GPU selection changed')
    if any(set(s['pids']) != set(snapshots[0]['pids']) for s in snapshots):
        raise RuntimeError('Resident GPU processes changed during admission')
    # Shared lock files already exist; do not invent a separate lock namespace.
    with (LOCKS / (uuid + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        baseline = gpu_snapshot(uuid)
        assert_available(baseline)
        if set(baseline['pids']) != set(snapshots[0]['pids']):
            raise RuntimeError('Resident GPU processes changed before launch')
        run.mkdir()
        head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=CODE, text=True).strip()
        diff = subprocess.check_output(['git', 'diff', 'HEAD', '--binary'], cwd=CODE)
        (run / 'source.patch').write_bytes(diff)
        metadata = {'head': head, 'argv': sys.argv, 'command': command, 'gpu_uuid': uuid,
                    'samples': snapshots, 'resident_baseline': baseline,
                    'resource_policy': 'shared low-load GPU; yield on new foreign process or resident memory growth >16 MiB',
                    'max_seconds': args.max_seconds,
                    'baseline_audit': args.baseline_audit, 'tracking': args.tracking,
                    'disk_free_bytes': shutil.disk_usage(ROOT).free,
                    'seed': args.seed, 'started_at': time.time(),
                    'resume_checkpoint': str(args.resume_checkpoint) if args.resume_checkpoint else None}
        if args.resume_checkpoint:
            metadata['resume_sha256'] = hashlib.sha256(args.resume_checkpoint.read_bytes()).hexdigest()
        (run / 'launch.json').write_text(json.dumps(metadata, indent=2) + '\n')
        (run / 'environment.json').write_bytes((ROOT / 'reports/environment.json').read_bytes())
        env = os.environ.copy()
        env['UNIFP_GPU_UUID'] = uuid
        env['UNIFP_RUN'] = str(run)
        if args.baseline_audit:
            env['UNIFP_BASELINE_AUDIT'] = '1'
        if args.mode == 'eval':
            env['UNIFP_EVAL_CONDITION'] = args.eval_condition
            env['UNIFP_EVAL_SECONDS'] = str(args.eval_seconds)
            env['UNIFP_EVAL_WARMUP'] = str(args.warmup_seconds)
        if args.mode == 'record':
            env['UNIFP_RECORD_SECONDS'] = str(args.record_seconds)
        if args.resume_checkpoint:
            env['UNIFP_RESUME_CHECKPOINT'] = str(args.resume_checkpoint)
        else:
            env.pop('UNIFP_RESUME_CHECKPOINT', None)
        script = 'source ' + shlex.quote(str(CODE / 'bootstrap/activate.sh')) + ' || exit $?\nexec ' + shlex.join(command)
        # Python 3.8 has shlex.join; launcher may also run with system Python.
        status = {'reason': 'starting', 'exit_code': None}
        proc = None
        start = time.monotonic()
        previous_signals = {sig: signal.signal(sig, handle_stop) for sig in (signal.SIGTERM, signal.SIGHUP)}
        try:
            with (run / 'stdout.log').open('wb') as output:
                proc = subprocess.Popen(['bash', '-c', script], cwd=CODE, env=env,
                                        stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
                (run / 'pid.json').write_text(json.dumps({'pid': proc.pid, 'process_group': proc.pid}) + '\n')
                while proc.poll() is None:
                    if args.max_seconds and time.monotonic() - start >= args.max_seconds:
                        status['reason'] = 'wall_budget_exceeded'
                        terminate(proc)
                        break
                    snap = gpu_snapshot(uuid)
                    with (run / 'resource-samples.jsonl').open('a') as samples:
                        samples.write(json.dumps(snap) + '\n')
                    outsiders = []
                    for pid in snap['pids']:
                        try:
                            if os.getpgid(pid) != proc.pid and pid not in baseline['pids']:
                                outsiders.append(pid)
                        except ProcessLookupError:
                            pass
                    if outsiders:
                        status['reason'] = 'foreign_gpu_process_detected'
                        status['competing_pids'] = outsiders
                        status['contention_snapshot'] = snap
                        terminate(proc)
                        break
                    growing = [pid for pid, memory in snap.get('process_memory_mib', {}).items()
                               if pid in baseline.get('process_memory_mib', {})
                               and memory > baseline['process_memory_mib'][pid] + 16]
                    if growing:
                        status['reason'] = 'resident_gpu_memory_growth'
                        status['resident_pids'] = growing
                        terminate(proc)
                        break
                    time.sleep(min(5, max(0.1, args.max_seconds - (time.monotonic() - start))) if args.max_seconds else 5)
                if status['reason'] == 'starting':
                    status['reason'] = 'completed' if proc.returncode == 0 else 'process_failed'
                status['exit_code'] = proc.returncode
        except BaseException as exc:
            status['reason'] = type(exc).__name__ + ': ' + str(exc)
            raise
        finally:
            if proc is not None:
                terminate(proc)
                status['exit_code'] = proc.returncode
            status['wall_seconds'] = round(time.monotonic() - start, 3)
            (run / 'status.json').write_text(json.dumps(status, indent=2) + '\n')
            for sig, previous in previous_signals.items():
                signal.signal(sig, previous)
        print(json.dumps(status, indent=2))
        if status['reason'] != 'completed':
            sys.exit(1)


if __name__ == '__main__':
    main()
