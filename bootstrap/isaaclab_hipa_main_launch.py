#!/usr/bin/env python3
"""Shared-GPU launcher for a2wz1-isaaclab-hipa-main-10k-20261204 (verbatim upstream train_hips.py + stage eval + seq60)."""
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

from bootstrap.isaaclab_bringup_common import sha256_file, write_json
from bootstrap.launch import LOCKS, assert_available, gpu_snapshot, handle_stop, terminate

PLAN_ID = 'a2wz1-isaaclab-hipa-main-10k-20261204'
DELIVERY_ID = 'a2wz1-isaaclab-hipa-main-10k-20261204'
RUN_PREFIX = 'a2wz1-isaaclab-hipa-main10k'


def _check_progress_finite(progress_path: Path):
    if not progress_path.is_file():
        return None, True, ''
    lines = progress_path.read_text().splitlines()
    if not lines:
        return None, True, ''
    try:
        rec = json.loads(lines[-1])
    except Exception:
        return None, True, ''
    losses = rec.get('losses', {})
    for k, v in losses.items():
        if not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            return rec.get('completed_updates'), False, f'Non-finite loss {k}={v}'
    lr = rec.get('learning_rate', 0.0)
    if not isinstance(lr, (int, float)) or not math.isfinite(float(lr)):
        return rec.get('completed_updates'), False, f'Non-finite lr={lr}'
    return rec.get('completed_updates'), True, ''


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-id', required=True)
    p.add_argument('--gpu', required=True)
    p.add_argument('--mode', choices=['train', 'eval_stage', 'sequence60'], required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--num-envs', type=int, default=4096)
    p.add_argument('--iterations', type=int, default=10000)
    p.add_argument('--train-run', default='')
    p.add_argument('--step', type=int, default=10000)
    a = p.parse_args()

    assert '/' not in a.run_id and a.run_id.startswith(RUN_PREFIX + '-'), f'Invalid run_id: {a.run_id}'
    run = ROOT / 'runs' / a.run_id
    assert not run.exists(), f'Run directory exists: {run}'
    assert shutil.disk_usage(ROOT).free > 20 * 1024**3, 'Need >=20 GiB free on /data'
    assert shutil.disk_usage('/').free > int(1.5 * 1024**3), 'STOP CONDITION: / free < 1.5 GiB'
    assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=CODE).strip(), 'Commit source before launch'

    a2w_root = ROOT / 'third_party/a2w_wbc'
    a2w_head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=a2w_root, text=True).strip()
    assert a2w_head == '5d1555f91b383214d2f5766fd9b16d27337d9178', f'Unexpected a2w_wbc HEAD: {a2w_head}'

    train_run = None
    if a.mode in ('eval_stage', 'sequence60'):
        assert a.train_run, f'Mode {a.mode} requires --train-run'
        train_run = Path(a.train_run).resolve(strict=True)
        actor_jit = train_run / 'train_out' / 'stages' / f'actor_{a.step:07d}.jit'
        assert actor_jit.is_file(), f'Missing actor JIT: {actor_jit}'
    else:
        assert a.iterations == 10000, f'Authorized training budget is strictly 10000 updates, got {a.iterations}'
        assert a.num_envs == 4096, f'Authorized num_envs is 4096, got {a.num_envs}'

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
            UNIFP_TRAIN_RUN=str(train_run) if train_run else '',
            UNIFP_EVAL_STEP=str(a.step),
        )

        py = str(ROOT / 'envs/isaaclab/bin/python')
        if a.mode == 'train':
            # Invoke verbatim upstream reproduction/hip_a/train_hips.py --scheme a
            train_script = str(a2w_root / 'reproduction/hip_a/train_hips.py')
            train_out = str(run / 'train_out')
            shell = (
                'source ' + shlex.quote(str(CODE / 'bootstrap/activate_isaaclab.sh')) + ' || exit $?\n'
                'cd ' + shlex.quote(str(a2w_root)) + '\n'
                + shlex.quote(py) + ' reproduction/relocate_assets.py --check || exit $?\n'
                'exec ' + shlex.quote(py) + ' -B ' + shlex.quote(train_script)
                + ' --scheme a --output ' + shlex.quote(train_out)
                + f' --num_envs {a.num_envs} --iterations {a.iterations} --seed {a.seed}'
                + ' --headless --device cuda:0 --kit_args "$UNIFP_ISAACLAB_KIT_ARGS"'
            )
            command_repr = [
                py, '-B', train_script, '--scheme', 'a', '--output', train_out,
                '--num_envs', str(a.num_envs), '--iterations', str(a.iterations),
                '--seed', str(a.seed), '--headless', '--device', 'cuda:0',
                '--kit_args', '$UNIFP_ISAACLAB_KIT_ARGS',
            ]
        else:
            eval_script = str(CODE / 'bootstrap/isaaclab_hipa_main_eval.py')
            command_repr = [py, '-B', eval_script]
            shell = (
                'source ' + shlex.quote(str(CODE / 'bootstrap/activate_isaaclab.sh')) + ' || exit $?\n'
                'exec ' + shlex.join(command_repr)
            )

        head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=CODE, text=True).strip()
        branch = subprocess.check_output(['git', 'branch', '--show-current'], cwd=CODE, text=True).strip()
        metadata = {
            'plan_id': PLAN_ID,
            'head': head,
            'branch': branch,
            'a2w_wbc_commit': a2w_head,
            'argv': sys.argv,
            'mode': a.mode,
            'seed': a.seed,
            'num_envs': a.num_envs,
            'iterations': a.iterations,
            'train_run': str(train_run) if train_run else None,
            'step': a.step if train_run else None,
            'command': command_repr,
            'shell_script': shell,
            'gpu_uuid': uuid,
            'admission': observations,
            'resident_baseline': baseline,
            'disk_free_data_bytes': shutil.disk_usage(ROOT).free,
            'disk_free_root_bytes': shutil.disk_usage('/').free,
            'start': time.time(),
        }
        write_json(run / 'launch.json', metadata)
        status = {'reason': 'starting', 'exit_code': None, 'peak_gpu_memory_mib': 0, 'last_completed_updates': None}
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
                progress_file = run / 'train_out' / 'progress.jsonl'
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
                    if a.mode == 'train':
                        upd, ok, err = _check_progress_finite(progress_file)
                        if upd is not None:
                            status['last_completed_updates'] = upd
                        if not ok:
                            status.update(reason='nonfinite_training', error=err)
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
            if a.mode == 'train':
                upd, _, _ = _check_progress_finite(run / 'train_out' / 'progress.jsonl')
                if upd is not None:
                    status['last_completed_updates'] = upd
            status['end'] = time.time()
            status['elapsed_s'] = round(status['end'] - metadata['start'], 2)
            status['disk_free_root_bytes_end'] = shutil.disk_usage('/').free
            status['disk_free_data_bytes_end'] = shutil.disk_usage(ROOT).free
            write_json(run / 'status.json', status)
        if status['reason'] != 'completed':
            sys.exit(1)


if __name__ == '__main__':
    main()
