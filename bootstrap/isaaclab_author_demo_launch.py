#!/usr/bin/env python3
"""Shared-GPU launcher for a2wz1-isaaclab-hipa-m10k-author-demo-20261204 (zero-training author-demo videos & telemetry)."""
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

from bootstrap.isaaclab_bringup_common import sha256_file, write_json
from bootstrap.launch import LOCKS, handle_stop, terminate

PLAN_ID = 'a2wz1-isaaclab-hipa-m10k-author-demo-20261204'
DELIVERY_ID = 'a2wz1-isaaclab-hipa-m10k-author-demo-20261204'
RUN_PREFIX = 'a2wz1-isaaclab-author-demo'
EXPECTED_A2W_HEAD = '5d1555f91b383214d2f5766fd9b16d27337d9178'
EXPECTED_ACTOR_SHA256 = '8846aea4b18668f468cb810104b5dc6b2bcd571c0b79f2173688c249091cd27e'
DEFAULT_ACTOR_JIT = ROOT / 'runs/a2wz1-isaaclab-hipa-main10k-train-a01/train_out/stages/actor_0010000.jit'
DEFAULT_USD_DIR = ROOT / 'runs/a2wz1-isaaclab-hipa-main10k-train-a01/train_out/usd_no_camera_mounts_sdk_limits'
ROOT_FREE_MIN_BYTES = int(1.5 * 1024**3)


def gpu_snapshot_with_total(selector):
    row = subprocess.check_output(
        ['nvidia-smi', '-i', selector,
         '--query-gpu=uuid,memory.used,memory.total,utilization.gpu',
         '--format=csv,noheader,nounits'],
        text=True,
    ).strip().split(',')
    apps = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory', '--format=csv,noheader,nounits'],
        text=True,
    )
    uuid = row[0].strip()
    mem_used = int(row[1])
    mem_total = int(row[2])
    util = int(row[3])
    pids = [int(r.split(',')[1].strip()) for r in apps.splitlines() if r.split(',')[0].strip() == uuid]
    memory = {
        r.split(',')[1].strip(): int(r.split(',')[2].strip())
        for r in apps.splitlines()
        if r.split(',')[0].strip() == uuid and r.split(',')[2].strip().isdigit()
    }
    return {
        'uuid': uuid,
        'memory_mib': mem_used,
        'memory_total_mib': mem_total,
        'memory_pct': round(100.0 * mem_used / max(mem_total, 1), 3),
        'utilization': util,
        'pids': pids,
        'process_memory_mib': memory,
        'time': time.time(),
    }


def assert_available_pct(snapshot, max_mem_pct: float, max_util_pct: float):
    if snapshot['memory_pct'] >= max_mem_pct or snapshot['utilization'] >= max_util_pct:
        raise RuntimeError(
            f'GPU exceeds threshold (mem<{max_mem_pct}%, util<{max_util_pct}%): ' + json.dumps(snapshot)
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-id', required=True)
    p.add_argument('--gpu', required=True)
    p.add_argument('--mode', choices=['record48', 'simdemo60'], required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--actor-jit', default=str(DEFAULT_ACTOR_JIT))
    p.add_argument('--usd-dir', default=str(DEFAULT_USD_DIR))
    p.add_argument('--max-mem-pct', type=float, default=10.0)
    p.add_argument('--max-util-pct', type=float, default=10.0)
    a = p.parse_args()

    assert '/' not in a.run_id and a.run_id.startswith(RUN_PREFIX + '-'), f'Invalid run_id: {a.run_id}'
    run = ROOT / 'runs' / a.run_id
    assert not run.exists(), f'Run directory exists: {run}'
    assert shutil.disk_usage(ROOT).free > 20 * 1024**3, 'Need >=20 GiB free on /data'
    assert shutil.disk_usage('/').free > ROOT_FREE_MIN_BYTES, 'STOP CONDITION: / free < 1.5 GiB'
    assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=CODE).strip(), 'Commit source before launch'

    a2w_root = ROOT / 'third_party/a2w_wbc'
    a2w_head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=a2w_root, text=True).strip()
    assert a2w_head == EXPECTED_A2W_HEAD, f'Unexpected a2w_wbc HEAD: {a2w_head}'

    actor_jit = Path(a.actor_jit).resolve(strict=True)
    actor_sha = sha256_file(actor_jit)
    assert actor_sha == EXPECTED_ACTOR_SHA256, (
        f'STOP CONDITION: Actor JIT SHA256 mismatch: {actor_sha} != {EXPECTED_ACTOR_SHA256}'
    )
    usd_dir = Path(a.usd_dir).resolve(strict=True)
    assert usd_dir.is_dir(), f'Missing USD cache directory: {usd_dir}'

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
            assert_available_pct(current, a.max_mem_pct, a.max_util_pct)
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
            assert_available_pct(baseline, a.max_mem_pct, a.max_util_pct)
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
            UNIFP_ACTOR_JIT=str(actor_jit),
            UNIFP_USD_DIR=str(usd_dir),
        )

        py = str(ROOT / 'envs/isaaclab/bin/python')
        eval_script = str(CODE / 'bootstrap/isaaclab_author_demo_eval.py')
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
            'actor_jit': str(actor_jit),
            'actor_sha256': actor_sha,
            'usd_dir': str(usd_dir),
            'command': command_repr,
            'shell_script': shell,
            'gpu_uuid': uuid,
            'admission_rule': {
                'max_mem_pct': a.max_mem_pct,
                'max_util_pct': a.max_util_pct,
                'user_authorized_relaxation': 'VRAM < 10% and GPU util < 10%, retaining 3x stability check, flock, and immediate yield on outsider or >16 MiB resident growth',
            },
            'admission': observations,
            'resident_baseline': baseline,
            'disk_free_data_bytes': shutil.disk_usage(ROOT).free,
            'disk_free_root_bytes': shutil.disk_usage('/').free,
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
                    root_free = shutil.disk_usage('/').free
                    data_free = shutil.disk_usage(ROOT).free
                    if data_free < 10 * 1024**3 or root_free < ROOT_FREE_MIN_BYTES:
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
