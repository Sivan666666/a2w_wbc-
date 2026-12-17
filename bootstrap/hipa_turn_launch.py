#!/usr/bin/env python3
"""Shared-GPU launcher for a2wz1-hipa-gym-turn-smooth-10k-20261203."""
import argparse
import fcntl
import json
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

from bootstrap.hipa_turn_contract import PLAN_ID, RUN_PREFIX
from bootstrap.hipa_turn_train import sha, write
from bootstrap.launch import LOCKS, assert_available, gpu_snapshot, handle_stop, terminate


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-id', required=True)
    p.add_argument('--gpu', required=True)
    p.add_argument('--mode', choices=['contact_probe', 'train', 'steady', 'steady_play_dr', 'random', 'sequence', 'collage'], required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--checkpoint', default='')
    p.add_argument('--collage-checkpoints', default='')
    a = p.parse_args()

    assert '/' not in a.run_id and a.run_id.startswith(RUN_PREFIX + '-')
    run = ROOT / 'runs' / a.run_id
    assert not run.exists(), f'Run directory exists: {run}'
    assert shutil.disk_usage(ROOT).free > 20 * 1024**3, 'Need >=20 GiB free on /data'
    assert shutil.disk_usage('/').free > 1 * 1024**3, 'Need >=1 GiB free on /'
    assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=CODE).strip(), 'Commit source before launch'

    if a.mode in ('steady', 'steady_play_dr', 'random', 'sequence'):
        assert a.checkpoint, 'Eval modes require --checkpoint'
        checkpoint = Path(a.checkpoint).resolve(strict=True)
    else:
        checkpoint = Path(a.checkpoint).resolve(strict=True) if a.checkpoint else None
    if a.mode == 'collage':
        assert a.collage_checkpoints, 'Collage mode requires --collage-checkpoints'

    observations = []
    admission = ROOT / 'runs' / (a.run_id + '.admission.json')

    def defer(reason):
        write(admission, {'samples': observations, 'started_child': False, 'reason': reason})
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
        current = gpu_snapshot(a.gpu)
        observations.append(current)
        try:
            assert_available(current)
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
        baseline = gpu_snapshot(uuid)
        try:
            assert_available(baseline)
        except RuntimeError as exc:
            defer(str(exc))
        if not resident_stable(observations[0], baseline):
            defer('Resident GPU processes changed after lock acquisition')
        write(admission, {'samples': observations, 'lock_recheck': baseline, 'started_child': False})

        run.mkdir(parents=True)
        env = os.environ.copy()
        env.update(
            UNIFP_GPU_UUID=uuid,
            UNIFP_RUN=str(run),
            UNIFP_MODE=a.mode,
            UNIFP_SEED=str(a.seed),
            UNIFP_RESUME_CHECKPOINT=str(checkpoint) if checkpoint else '',
            UNIFP_COLLAGE_CHECKPOINTS=a.collage_checkpoints,
        )
        if a.mode == 'contact_probe':
            entry = 'hipa_turn_contact_probe.py'
        elif a.mode == 'train':
            entry = 'hipa_turn_train.py'
        else:
            entry = 'hipa_turn_eval.py'
        command = [str(ROOT / 'envs/unifp/bin/python'), '-B', str(CODE / 'bootstrap' / entry)]
        shell = 'source ' + shlex.quote(str(CODE / 'bootstrap/activate.sh')) + ' || exit $?\nexec ' + shlex.join(command)
        head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=CODE, text=True).strip()
        branch = subprocess.check_output(['git', 'branch', '--show-current'], cwd=CODE, text=True).strip()
        metadata = {
            'plan_id': PLAN_ID, 'head': head, 'branch': branch, 'argv': sys.argv,
            'mode': a.mode, 'seed': a.seed, 'command': command, 'shell_script': shell,
            'gpu_uuid': uuid, 'admission': observations, 'resident_baseline': baseline,
            'disk_free_data_bytes': shutil.disk_usage(ROOT).free,
            'disk_free_root_bytes': shutil.disk_usage('/').free,
            'checkpoint': str(checkpoint) if checkpoint else None,
            'checkpoint_sha256': sha(checkpoint) if checkpoint else None,
            'collage_checkpoints': a.collage_checkpoints or None,
            'start': time.time(),
        }
        write(run / 'launch.json', metadata)
        status = {'reason': 'starting', 'exit_code': None}
        proc = None
        for sig in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, handle_stop)
        try:
            with (run / 'stdout.log').open('wb') as out:
                proc = subprocess.Popen(
                    ['bash', '-c', shell], cwd=CODE, env=env,
                    stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
                )
                write(run / 'pid.json', {'pid': proc.pid})
                write(admission, {'samples': observations, 'lock_recheck': baseline, 'started_child': True})
                while proc.poll() is None:
                    s = gpu_snapshot(uuid)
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
                    if shutil.disk_usage(ROOT).free < 10 * 1024**3:
                        status['reason'] = 'disk_reserve'
                        terminate(proc)
                        break
                    time.sleep(5)
                if status['reason'] == 'starting':
                    status['reason'] = 'completed' if proc.returncode == 0 else 'process_failure'
                status['exit_code'] = proc.wait()
        except BaseException as exc:
            status.update(reason='launcher_exception', error=repr(exc))
            raise
        finally:
            if proc and proc.poll() is None:
                terminate(proc)
            if proc is not None:
                status['exit_code'] = proc.returncode
            status['end'] = time.time()
            write(run / 'status.json', status)
        if status['reason'] != 'completed':
            sys.exit(1)


if __name__ == '__main__':
    main()
