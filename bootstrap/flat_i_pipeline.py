#!/usr/bin/env python3
"""Pipeline orchestrator for a2wz1-flat-i-curriculum12k-20261130 (12K training + 9-group eval + 90s video)."""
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

from bootstrap.flat_i_contract import PLAN_ID, RUN_PREFIX, TOTAL_UPDATES
from bootstrap.flat_i_train import write


def idle_gpus():
    rows = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=uuid,memory.used,utilization.gpu', '--format=csv,noheader,nounits'],
        text=True,
    )
    out = []
    for row in rows.splitlines():
        uuid, used, util = (part.strip() for part in row.split(','))
        mem, load = int(used), int(util)
        if mem < 1024 and load < 10:
            out.append((mem, load, uuid))
    return [uuid for _, _, uuid in sorted(out)]


def launch_once(state, state_path, mode, label, checkpoint='', seed=1, condition='noforce'):
    attempt = 0
    while True:
        for uuid in idle_gpus():
            attempt += 1
            run_id = f'{RUN_PREFIX}-{label}-a{attempt:02d}'
            run_dir = RUNS / run_id
            while run_dir.exists():
                attempt += 1
                run_id = f'{RUN_PREFIX}-{label}-a{attempt:02d}'
                run_dir = RUNS / run_id
            cmd = [
                str(DRIVER), '-B', '-u', str(CODE / 'bootstrap/flat_i_launch.py'),
                '--run-id', run_id, '--mode', mode, '--seed', str(seed),
                '--condition', condition, '--gpu', uuid,
            ]
            if checkpoint:
                cmd.extend(('--checkpoint', str(checkpoint)))
            state.update(active_run=str(run_dir), active_mode=mode, last_command=cmd)
            write(state_path, state)
            with (RUNS / (run_id + '.driver.log')).open('wb') as out:
                proc = subprocess.run(cmd, cwd=CODE, stdout=out, stderr=subprocess.STDOUT)
            if proc.returncode == os.EX_TEMPFAIL and not run_dir.exists():
                state['admission_deferrals'].append({'run': run_id, 'exit_code': proc.returncode, 'time': time.time()})
                write(state_path, state)
                continue
            status_path = run_dir / 'status.json'
            status = json.loads(status_path.read_text()) if status_path.is_file() else None
            state['attempts'].append({
                'run': str(run_dir), 'mode': mode, 'label': label,
                'status': status, 'exit_code': proc.returncode,
            })
            write(state_path, state)
            if status and status.get('reason') == 'resource_yield':
                # Shared-GPU yield: for training, resume from last_complete.pt if available
                if mode == 'train':
                    last_cp = run_dir / 'models' / 'last_complete.pt'
                    if last_cp.is_file():
                        checkpoint = str(last_cp)
                time.sleep(15)
                continue
            if proc.returncode != 0 or status is None or status.get('reason') != 'completed':
                raise RuntimeError(f'Stopped at {run_id}; exit={proc.returncode}; status={status}')
            return run_dir
        time.sleep(30)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stage', choices=['all', 'train', 'eval'], default='all')
    p.add_argument('--checkpoint', default='')
    args = p.parse_args()

    state_path = RUNS / f'{RUN_PREFIX}-pipeline.json'
    if state_path.is_file():
        state = json.loads(state_path.read_text())
    else:
        state = {
            'plan_id': PLAN_ID,
            'phase': 'init',
            'completed': False,
            'training_run': None,
            'final_checkpoint': None,
            'attempts': [],
            'admission_deferrals': [],
            'evaluations': {},
        }

    try:
        if args.stage in ('all', 'train'):
            state['phase'] = 'training'
            write(state_path, state)
            train_dir = launch_once(state, state_path, 'train', 'train', checkpoint=args.checkpoint, seed=1)
            res = json.loads((train_dir / 'result.json').read_text())
            assert res['passed'] and res['completed_updates'] == TOTAL_UPDATES
            final_cp = train_dir / 'models' / f'model_{TOTAL_UPDATES}.pt'
            assert final_cp.is_file()
            state.update(training_run=str(train_dir), final_checkpoint=str(final_cp), phase='trained')
            write(state_path, state)

        if args.stage in ('all', 'eval'):
            cp_path = Path(args.checkpoint or state['final_checkpoint']).resolve(strict=True)
            state['phase'] = 'evaluation'
            write(state_path, state)
            eval_jobs = [
                ('eval-noforce-s1', 'eval', 'noforce', 1),
                ('eval-noforce-s2', 'eval', 'noforce', 2),
                ('eval-noforce-s3', 'eval', 'noforce', 3),
                ('eval-force-s1', 'eval', 'force', 1),
                ('eval-force-s2', 'eval', 'force', 2),
                ('eval-force-s3', 'eval', 'force', 3),
                ('steady-noforce-s1', 'steady', 'noforce', 1),
                ('steady-force-s1', 'steady', 'force', 1),
                ('sequence90-s1', 'sequence', 'force', 1),
            ]
            for label, mode, cond, seed in eval_jobs:
                if label in state['evaluations']:
                    continue
                rdir = launch_once(state, state_path, mode, label, checkpoint=str(cp_path), seed=seed, condition=cond)
                state['evaluations'][label] = str(rdir)
                write(state_path, state)
            assert len(state['evaluations']) == 9
            state.update(phase='completed', completed=True, active_run=None, active_mode=None)
            write(state_path, state)
    except BaseException:
        state.update(phase='stopped_with_error', error=traceback.format_exc(), active_run=None)
        write(state_path, state)
        raise


if __name__ == '__main__':
    with (RUNS / f'{RUN_PREFIX}.pipeline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
