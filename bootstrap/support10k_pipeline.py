"""Run only the authorized continuation and 15 evaluations for one recipe using the shared launcher."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
ROOT = CODE.parent
RUNS = ROOT / 'runs'
DRIVER = Path('/usr/bin/python3')

from bootstrap.full_task_train import sha, write
from bootstrap.support10k_contract import BASE, BASE_HEAD, CHECKPOINTS, END, EVALUATION_GROUPS, PREFIX, RECIPES, START, arm_prefix, verified_parent

PREFLIGHT = RUNS / (PREFIX + '-cpu-01') / 'result.json'


def candidates():
    rows = subprocess.check_output(['nvidia-smi',
        '--query-gpu=uuid,memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
    candidates = []
    for row in rows.splitlines():
        uuid, used, utilization = (part.strip() for part in row.split(','))
        memory, load = int(used), int(utilization)
        if memory < 1024 and load < 10:
            candidates.append((memory, load, uuid))
    return [uuid for _, _, uuid in sorted(candidates)]


def launch(state, state_path, mode, label, checkpoint, seed=1, condition=None):
    attempt = 0
    variant = state['variant']
    prefix = arm_prefix(variant)
    while True:
        for uuid in candidates():
            attempt += 1
            name = f'{prefix}-{label}-a{attempt:02d}'
            run = RUNS / name
            assert not run.exists()
            command = [str(DRIVER), '-B', '-u', str(CODE / 'bootstrap/full_task_launch.py'),
                       '--run-id', name, '--mode', mode, '--seed', str(seed), '--gpu', uuid,
                       '--checkpoint', str(checkpoint), '--variant', variant]
            if condition:
                command.extend(('--condition', condition))
            state.update(active_run=str(run), active_mode=mode, last_command=command)
            write(state_path, state)
            with (RUNS / (name + '.driver.log')).open('xb') as output:
                proc = subprocess.run(command, cwd=CODE, stdout=output, stderr=subprocess.STDOUT)
            if proc.returncode == os.EX_TEMPFAIL and not run.exists():
                state['admission_deferrals'].append({'run': name, 'exit_code': proc.returncode})
                write(state_path, state)
                continue
            status_path = run / 'status.json'
            status = json.loads(status_path.read_text()) if status_path.is_file() else None
            state['attempts'].append({'run': str(run), 'mode': mode, 'status': status, 'exit_code': proc.returncode})
            write(state_path, state)
            if proc.returncode != 0 or status is None or status['reason'] != 'completed':
                raise RuntimeError(f'Stopped at {name}; driver exit {proc.returncode}; status {status}')
            return run
        time.sleep(30)


def main(variant):
    state_path = RUNS / (arm_prefix(variant) + '-pipeline.json')
    assert not state_path.exists()
    preflight = json.loads(PREFLIGHT.read_text())
    assert preflight['passed'] and not preflight['cuda_initialized'] and variant in preflight['variants']
    parent, binding = verified_parent(ROOT, sha)
    assert preflight['parent'] == binding
    state = {'variant': variant, 'phase': 'training', 'completed': False, 'baseline_delivery': BASE, 'baseline_head': BASE_HEAD,
             'input': binding, 'input_checkpoint': str(parent), 'preflight_sha256': sha(PREFLIGHT),
             'start_update': START, 'end_update': END, 'attempts': [], 'admission_deferrals': [], 'evaluations': []}
    write(state_path, state)
    try:
        train = launch(state, state_path, 'train', 'train', parent)
        result = json.loads((train / 'result.json').read_text())
        assert result['passed'] and result['completed_updates'] == END
        state.update(training_run=str(train), phase='evaluation')
        write(state_path, state)
        conditions = ('noforce', 'force')
        groups = [(update, condition, 1) for update in CHECKPOINTS for condition in conditions]
        groups.extend((END, condition, seed) for seed in (2, 3) for condition in conditions)
        for update, condition, seed in groups:
            tag = f'eval-m{update}-{condition}-s{seed}'
            run = launch(state, state_path, 'eval', tag, train / 'models' / f'model_{update}.pt', seed, condition)
            state['evaluations'].append(str(run))
            write(state_path, state)
        run = launch(state, state_path, 'sequence', 'sequence90', train / 'models' / f'model_{END}.pt')
        state['evaluations'].append(str(run))
        assert len(state['evaluations']) == EVALUATION_GROUPS
        state.update(phase='awaiting_report_and_freeze', completed=True, active_run=None, active_mode=None)
        write(state_path, state)
    except BaseException:
        state.update(phase='stopped_for_handback', error=traceback.format_exc())
        write(state_path, state)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('variant', choices=tuple(RECIPES))
    args = parser.parse_args()
    with (RUNS / (arm_prefix(args.variant) + '.pipeline.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(args.variant)
