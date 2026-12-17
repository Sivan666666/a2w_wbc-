#!/usr/bin/env python3
"""Stage-2 original-baseline smoke suite; one cumulative wall budget."""
import argparse
import json
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
sys.path.insert(0, str(CODE / 'bootstrap'))
from launch import gpu_snapshot, assert_available, terminate, handle_stop


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id', required=True)
    p.add_argument('--gpu', default='auto', help='auto selects a low-load GPU; existing dormant contexts allowed')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--retry-init', action='store_true', help='Retry a proven pre-update initialization failure within the original budget')
    args = p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,75}', args.run_id):
        p.error('Use a simple suite ID of at most 76 characters')
    budget = 1800
    spec = {'max_cumulative_seconds': budget, 'num_envs': 128, 'train_updates': 50,
            'resume_updates': 5, 'record_seconds': 30, 'seed': 1,
            'record_checkpoint': 'from-scratch model_50.pt',
            'resume_semantics': 'unaltered upstream; known missing training state logged separately'}
    if args.dry_run:
        print(json.dumps({'spec': spec, 'gpu_touched': False}, indent=2))
        return
    if args.gpu == 'auto':
        ids = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader'], text=True).splitlines()
        eligible = []
        for gpu in ids:
            snap = gpu_snapshot(gpu.strip())
            try:
                assert_available(snap)
            except RuntimeError:
                continue
            eligible.append(snap)
        if not eligible:
            print('No GPU satisfies the shared-server idle criteria; suite not started.')
            sys.exit(2)
        args.gpu = min(eligible, key=lambda s: (s['utilization'], s['memory_mib']))['uuid']
    suite = ROOT / 'runs' / args.run_id
    prior_seconds = 0.0
    attempt = 1
    history = []
    if suite.exists():
        if not args.retry_init:
            raise RuntimeError('Suite ID exists; inspect it before using --retry-init')
        previous = json.loads((suite / 'suite.json').read_text())
        if previous.get('completed') or not previous.get('stages'):
            raise RuntimeError('Not a failed initialization suite')
        prior_seconds = previous.get('gpu_seconds_prior_attempts', 0.0)
        for row in previous['stages']:
            run = Path(row['run'])
            if row['stage'] != 'train50' or (run / 'state-before-learn.json').exists() or list(run.rglob('*.pt')):
                raise RuntimeError('Cannot retry a suite that may have completed training updates')
            stage_status = json.loads((run / 'status.json').read_text())
            if stage_status['reason'] == 'completed':
                raise RuntimeError('Cannot restart a completed stage')
            prior_seconds += stage_status['wall_seconds']
        history = previous.get('attempt_history', []) + [{k: v for k, v in previous.items() if k != 'attempt_history'}]
        attempt = previous.get('attempt', 1) + 1
    else:
        if args.retry_init:
            raise RuntimeError('No prior suite to retry')
        suite.mkdir()
    started = time.monotonic()
    results = []
    status = {'spec': spec, 'gpu': args.gpu, 'stages': results, 'completed': False,
              'attempt': attempt, 'gpu_seconds_prior_attempts': prior_seconds, 'attempt_history': history}
    def save():
        status['wall_seconds'] = round(time.monotonic() - started, 3)
        (suite / 'suite.json').write_text(json.dumps(status, indent=2) + '\n')
    def execute(name, num_envs, iterations=None, checkpoint=None, record=False):
        remaining = int(budget - prior_seconds - (time.monotonic() - started))
        if remaining <= 0:
            raise RuntimeError('Cumulative GPU suite budget exhausted')
        run_id = args.run_id + '-' + name
        if attempt > 1:
            run_id += '-a' + str(attempt)
        cmd = [sys.executable, str(CODE / 'bootstrap/launch.py'), '--run-id', run_id,
               '--gpu', args.gpu, '--num-envs', str(num_envs), '--seed', '1',
               '--max-seconds', str(remaining)]
        if record:
            cmd += ['--mode', 'record', '--record-seconds', '30']
        else:
            cmd += ['--iterations', str(iterations)]
        if checkpoint:
            cmd += ['--resume-checkpoint', str(checkpoint)]
        row = {'stage': name, 'argv': cmd, 'run': str(ROOT / 'runs' / run_id)}
        results.append(row)
        save()
        proc = subprocess.Popen(cmd, cwd=CODE, start_new_session=True)
        try:
            proc.wait(timeout=remaining + 30)
        finally:
            terminate(proc)
        row['exit_code'] = proc.returncode
        save()
        if proc.returncode:
            raise RuntimeError('Stage failed: ' + name)
        return ROOT / 'runs' / run_id
    signal.signal(signal.SIGTERM, handle_stop)
    signal.signal(signal.SIGHUP, handle_stop)
    try:
        train = execute('train50', 128, 50)
        checkpoints = list((train / 'train').rglob('model_50.pt'))
        if len(checkpoints) != 1:
            raise RuntimeError('Expected exactly one explicit model_50.pt')
        # A failed recovery diagnostic must not suppress the baseline recording.
        try:
            execute('resume5', 128, 5, checkpoints[0])
        except RuntimeError as exc:
            status['recovery_diagnostic_error'] = str(exc)
        execute('record30', 1, checkpoint=checkpoints[0], record=True)
        status['completed'] = 'recovery_diagnostic_error' not in status
        status['baseline_completed'] = True
    except BaseException as exc:
        status['error'] = type(exc).__name__ + ': ' + str(exc)
        raise
    finally:
        save()
    print(json.dumps(status, indent=2))
    if not status['completed']:
        sys.exit(1)


if __name__ == '__main__':
    main()
