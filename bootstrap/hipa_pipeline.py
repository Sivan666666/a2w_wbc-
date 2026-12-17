#!/usr/bin/env python3
"""Pipeline orchestrator for a2wz1-flat-hipa-stagea-10k-20261130 (closeup -> 10K train -> 6-group eval + 60s video)."""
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

from bootstrap.hipa_contract import PLAN_ID, RUN_PREFIX, TOTAL_UPDATES, TRAIN_SEED
from bootstrap.hipa_train import write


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


def launch_once(state, state_path, mode, label, checkpoint='', seed=42):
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
                str(DRIVER), '-B', '-u', str(CODE / 'bootstrap/hipa_launch.py'),
                '--run-id', run_id, '--mode', mode, '--seed', str(seed), '--gpu', uuid,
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
    p.add_argument('--stage', choices=['all', 'closeup', 'train', 'eval'], default='all')
    args = p.parse_args()

    state_path = RUNS / f'{RUN_PREFIX}-pipeline.json'
    if state_path.is_file():
        state = json.loads(state_path.read_text())
    else:
        state = {
            'plan_id': PLAN_ID,
            'phase': 'init',
            'completed': False,
            'closeup_run': None,
            'training_run': None,
            'm5000_checkpoint': None,
            'm10000_checkpoint': None,
            'attempts': [],
            'admission_deferrals': [],
            'evaluations': {},
        }

    try:
        if args.stage in ('all', 'closeup') and not state.get('closeup_run'):
            state['phase'] = 'closeup'
            write(state_path, state)
            cdir = launch_once(state, state_path, 'closeup', 'closeup', seed=1)
            state.update(closeup_run=str(cdir), phase='closeup_done')
            write(state_path, state)

        if args.stage in ('all', 'train') and not state.get('m10000_checkpoint'):
            state['phase'] = 'training'
            write(state_path, state)
            tdir = launch_once(state, state_path, 'train', 'train', seed=TRAIN_SEED)
            res = json.loads((tdir / 'result.json').read_text())
            assert res['passed'] and res['completed_updates'] == TOTAL_UPDATES
            cp5k = tdir / 'models' / 'model_5000.pt'
            cp10k = tdir / 'models' / f'model_{TOTAL_UPDATES}.pt'
            assert cp5k.is_file() and cp10k.is_file()
            state.update(
                training_run=str(tdir),
                m5000_checkpoint=str(cp5k),
                m10000_checkpoint=str(cp10k),
                phase='trained',
            )
            write(state_path, state)

        if args.stage in ('all', 'eval'):
            if not state.get('training_run'):
                # Recover completed training_run & checkpoints across yield-resumed segments
                train_runs = [Path(a['run']) for a in state['attempts'] if a['mode'] == 'train' and Path(a['run']).is_dir()]
                done_runs = [Path(a['run']) for a in state['attempts'] if a['mode'] == 'train' and (a.get('status') or {}).get('reason') == 'completed']
                assert done_runs, 'No completed training run found'
                state['training_run'] = str(done_runs[-1])
                state['training_segments'] = [str(p) for p in train_runs]
                cp5k = next((p / 'models' / 'model_5000.pt' for p in reversed(train_runs) if (p / 'models' / 'model_5000.pt').is_file()), None)
                cp10k = next((p / 'models' / f'model_{TOTAL_UPDATES}.pt' for p in reversed(train_runs) if (p / 'models' / f'model_{TOTAL_UPDATES}.pt').is_file()), None)
                assert cp5k is not None and cp10k is not None, f'Missing checkpoints: cp5k={cp5k}, cp10k={cp10k}'
                state['m5000_checkpoint'] = str(cp5k)
                state['m10000_checkpoint'] = str(cp10k)
            cp5k = Path(state['m5000_checkpoint']).resolve(strict=True)
            cp10k = Path(state['m10000_checkpoint']).resolve(strict=True)
            state['phase'] = 'evaluation'
            write(state_path, state)
            eval_jobs = [
                ('steady-m5000-s1', 'steady', str(cp5k), 1),
                ('steady-m10000-s1', 'steady', str(cp10k), 1),
                ('random-m10000-s1', 'random', str(cp10k), 1),
                ('random-m10000-s2', 'random', str(cp10k), 2),
                ('random-m10000-s3', 'random', str(cp10k), 3),
                ('sequence60-m10000-s1', 'sequence', str(cp10k), 1),
            ]
            for label, mode, cp, seed in eval_jobs:
                if label in state['evaluations']:
                    continue
                rdir = launch_once(state, state_path, mode, label, checkpoint=cp, seed=seed)
                state['evaluations'][label] = str(rdir)
                write(state_path, state)
            assert len(state['evaluations']) == 6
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
