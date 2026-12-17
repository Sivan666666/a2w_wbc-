#!/usr/bin/env python3
"""Pipeline orchestrator for a2wz1-hipa-gym-turn-smooth-10k-20261203 (dual contact probe + closeup -> 10K train -> 8 evals + 60s video + collage)."""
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

from bootstrap.hipa_turn_contract import COLLAGE_STAGES, PLAN_ID, RUN_PREFIX, TOTAL_UPDATES, TRAIN_SEED
from bootstrap.hipa_turn_train import write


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


def launch_once(state, state_path, mode, label, checkpoint='', seed=42, collage_json=''):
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
                str(DRIVER), '-B', '-u', str(CODE / 'bootstrap/hipa_turn_launch.py'),
                '--run-id', run_id, '--mode', mode, '--seed', str(seed), '--gpu', uuid,
            ]
            if checkpoint:
                cmd.extend(('--checkpoint', str(checkpoint)))
            if collage_json:
                cmd.extend(('--collage-checkpoints', collage_json))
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


def _find_cp(train_runs, u):
    for p in reversed(train_runs):
        cand = p / 'models' / f'model_{u}.pt'
        if cand.is_file():
            return cand
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stage', choices=['all', 'probe', 'train', 'eval', 'train_eval'], default='all')
    args = p.parse_args()

    state_path = RUNS / f'{RUN_PREFIX}-pipeline.json'
    if state_path.is_file():
        state = json.loads(state_path.read_text())
    else:
        state = {
            'plan_id': PLAN_ID,
            'phase': 'init',
            'completed': False,
            'contact_probe_run': None,
            'training_run': None,
            'training_segments': [],
            'checkpoints': {},
            'attempts': [],
            'admission_deferrals': [],
            'evaluations': {},
            'collage_run': None,
        }

    try:
        if args.stage in ('all', 'probe') and not state.get('contact_probe_run'):
            state['phase'] = 'contact_probe'
            write(state_path, state)
            pdir = launch_once(state, state_path, 'contact_probe', 'contact-probe', seed=1)
            pres = json.loads((pdir / 'result.json').read_text())
            assert pres['passed'], pres
            state.update(contact_probe_run=str(pdir), phase='probed', active_run=None, active_mode=None)
            write(state_path, state)

        if args.stage in ('all', 'train', 'train_eval') and not state.get('checkpoints', {}).get('M10000'):
            state['phase'] = 'training'
            write(state_path, state)
            prev_trains = [Path(a['run']) for a in state['attempts'] if a['mode'] == 'train' and Path(a['run']).is_dir()]
            resume_cp = ''
            for p_dir in reversed(prev_trains):
                cand = p_dir / 'models' / 'last_complete.pt'
                if cand.is_file():
                    resume_cp = str(cand)
                    break
            tdir = launch_once(state, state_path, 'train', 'train', checkpoint=resume_cp, seed=TRAIN_SEED)
            res = json.loads((tdir / 'result.json').read_text())
            assert res['passed'] and res['completed_updates'] == TOTAL_UPDATES
            train_runs = [Path(a['run']) for a in state['attempts'] if a['mode'] == 'train' and Path(a['run']).is_dir()]
            cps = {}
            for u in COLLAGE_STAGES:
                cp = _find_cp(train_runs, u)
                assert cp is not None, f'Missing checkpoint model_{u}.pt across {train_runs}'
                cps[f'M{u}'] = str(cp)
            state.update(
                training_run=str(tdir),
                training_segments=[str(p) for p in train_runs],
                checkpoints=cps,
                phase='trained',
            )
            write(state_path, state)

        if args.stage in ('all', 'eval', 'train_eval'):
            train_runs = [Path(a['run']) for a in state['attempts'] if a['mode'] == 'train' and Path(a['run']).is_dir()]
            if not state.get('checkpoints'):
                cps = {}
                for u in COLLAGE_STAGES:
                    cp = _find_cp(train_runs, u)
                    assert cp is not None, f'Missing checkpoint model_{u}.pt'
                    cps[f'M{u}'] = str(cp)
                state['checkpoints'] = cps
            cps = state['checkpoints']
            cp2k = str(Path(cps['M2000']).resolve(strict=True))
            cp5k = str(Path(cps['M5000']).resolve(strict=True))
            cp8k = str(Path(cps['M8000']).resolve(strict=True))
            cp10k = str(Path(cps['M10000']).resolve(strict=True))

            state['phase'] = 'evaluation'
            write(state_path, state)
            eval_jobs = [
                ('steady-m2000-s1', 'steady', cp2k, 1),
                ('steady-m5000-s1', 'steady', cp5k, 1),
                ('steady-m10000-s1', 'steady', cp10k, 1),
                ('steady-playdr-m10000-s20261123', 'steady_play_dr', cp10k, 20261123),
                ('random-m10000-s1', 'random', cp10k, 1),
                ('random-m10000-s2', 'random', cp10k, 2),
                ('random-m10000-s3', 'random', cp10k, 3),
                ('sequence60-m10000-s1', 'sequence', cp10k, 1),
            ]
            for label, mode, cp, seed in eval_jobs:
                if label in state['evaluations']:
                    continue
                rdir = launch_once(state, state_path, mode, label, checkpoint=cp, seed=seed)
                state['evaluations'][label] = str(rdir)
                write(state_path, state)
            assert len(state['evaluations']) == 8

            if not state.get('collage_run'):
                state['phase'] = 'collage'
                write(state_path, state)
                cjson = json.dumps({'M2000': cp2k, 'M5000': cp5k, 'M8000': cp8k, 'M10000': cp10k})
                cdir = launch_once(state, state_path, 'collage', 'collage-m25810k', seed=1, collage_json=cjson)
                state['collage_run'] = str(cdir)
                write(state_path, state)

            state.update(phase='completed', completed=True, active_run=None, active_mode=None)
            write(state_path, state)
    except BaseException:
        state.update(phase='stopped_with_error', error=traceback.format_exc(), active_run=None)
        write(state_path, state)
        raise


if __name__ == '__main__':
    RUNS.mkdir(parents=True, exist_ok=True)
    with (RUNS / f'{RUN_PREFIX}.pipeline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
