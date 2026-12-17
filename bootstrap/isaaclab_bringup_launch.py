#!/usr/bin/env python3
"""Shared-GPU launcher for a2wz1-isaaclab-bringup-verify-20261204 (strict '/' > 1.5 GiB & GPU yield guard)."""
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

from bootstrap.isaaclab_bringup_common import PLAN_ID, RUN_PREFIX, sha256_file, write_json
from bootstrap.launch import LOCKS, assert_available, gpu_snapshot, handle_stop, terminate

ENTRY_BY_MODE = {
    'cuda_smoke': 'isaaclab_bringup_smoke.py',
    'ppo10k_play_dr': 'isaaclab_ppo10k_eval.py',
    'ppo10k_sequence60': 'isaaclab_ppo10k_eval.py',
    'hipa_sanity': 'isaaclab_hipa_smoke.py',
    'hipa_bench4096': 'isaaclab_hipa_smoke.py',
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-id', required=True)
    p.add_argument('--gpu', required=True)
    p.add_argument('--mode', choices=sorted(ENTRY_BY_MODE.keys()), required=True)
    p.add_argument('--seed', type=int, default=20261123)
    p.add_argument('--checkpoint', default='')
    p.add_argument('--num-envs', type=int, default=0)
    p.add_argument('--iterations', type=int, default=0)
    a = p.parse_args()

    assert '/' not in a.run_id and a.run_id.startswith(RUN_PREFIX + '-'), f'Invalid run_id: {a.run_id}'
    run = ROOT / 'runs' / a.run_id
    assert not run.exists(), f'Run directory exists: {run}'
    assert shutil.disk_usage(ROOT).free > 20 * 1024**3, 'Need >=20 GiB free on /data'
    assert shutil.disk_usage('/').free > int(1.5 * 1024**3), 'STOP CONDITION: / free < 1.5 GiB'
    assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=CODE).strip(), 'Commit source before launch'

    checkpoint = Path(a.checkpoint).resolve(strict=True) if a.checkpoint else None
    if a.mode in ('ppo10k_play_dr', 'ppo10k_sequence60'):
        assert checkpoint is not None, f'Mode {a.mode} requires --checkpoint'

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
        write_json(admission, {'samples': observations, 'lock_recheck': baseline, 'started_child': False})

        run.mkdir(parents=True)
        env = os.environ.copy()
        env.update(
            UNIFP_GPU_UUID=uuid,
            UNIFP_RUN=str(run),
            UNIFP_MODE=a.mode,
            UNIFP_SEED=str(a.seed),
            UNIFP_CHECKPOINT=str(checkpoint) if checkpoint else '',
            UNIFP_NUM_ENVS=str(a.num_envs),
            UNIFP_ITERATIONS=str(a.iterations),
        )
        entry = ENTRY_BY_MODE[a.mode]
        command = [str(ROOT / 'envs/isaaclab/bin/python'), '-B', str(CODE / 'bootstrap' / entry)]
        shell = 'source ' + shlex.quote(str(CODE / 'bootstrap/activate_isaaclab.sh')) + ' || exit $?\nexec ' + shlex.join(command)
        head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=CODE, text=True).strip()
        branch = subprocess.check_output(['git', 'branch', '--show-current'], cwd=CODE, text=True).strip()
        metadata = {
            'plan_id': PLAN_ID,
            'head': head,
            'branch': branch,
            'argv': sys.argv,
            'mode': a.mode,
            'seed': a.seed,
            'num_envs': a.num_envs,
            'iterations': a.iterations,
            'command': command,
            'shell_script': shell,
            'gpu_uuid': uuid,
            'admission': observations,
            'resident_baseline': baseline,
            'disk_free_data_bytes': shutil.disk_usage(ROOT).free,
            'disk_free_root_bytes': shutil.disk_usage('/').free,
            'checkpoint': str(checkpoint) if checkpoint else None,
            'checkpoint_sha256': sha256_file(checkpoint) if checkpoint else None,
            'start': time.time(),
        }
        write_json(run / 'launch.json', metadata)
        status = {'reason': 'starting', 'exit_code': None, 'peak_gpu_memory_mib': 0}
        proc = None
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
                while proc.poll() is None:
                    s = gpu_snapshot(uuid)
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
                    root_free = shutil.disk_usage('/').free
                    data_free = shutil.disk_usage(ROOT).free
                    if data_free < 10 * 1024**3 or root_free < int(1.5 * 1024**3):
                        status.update(reason='disk_reserve', root_free_bytes=root_free, data_free_bytes=data_free)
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
            status['elapsed_s'] = round(status['end'] - metadata['start'], 2)
            status['disk_free_root_bytes_end'] = shutil.disk_usage('/').free
            status['disk_free_data_bytes_end'] = shutil.disk_usage(ROOT).free
            write_json(run / 'status.json', status)
        if status['reason'] != 'completed':
            sys.exit(1)


if __name__ == '__main__':
    main()
