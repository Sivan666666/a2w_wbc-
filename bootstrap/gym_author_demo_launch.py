#!/usr/bin/env python3
"""Shared-GPU launcher for a2wz1-gym-turnparity-m10k-author-demo-20261204 (Isaac Gym 1.0rc3 zero-training author-demo videos & telemetry)."""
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

PLAN_ID = 'a2wz1-gym-turnparity-m10k-author-demo-20261204'
DELIVERY_ID = 'a2wz1-gym-turnparity-m10k-author-demo-20261204'
RUN_PREFIX = 'a2wz1-gym-turnparity-author-demo'
EXPECTED_CKPT_SHA256 = '9dd20c6ac3d3d79b012aeea00d2259b501f78acb5346236f712be935ff20f0b4'
EXPECTED_CKPT_BYTES = 6161900
EXPECTED_LAB_TRACE_SHA256 = 'ddb4af16c735cd9873c7c1fd73ed517077fa01e64c00e3e6afa4be518f8a91b9'
DEFAULT_CKPT = ROOT / 'runs/a2wz1-hipa-turn-train-a03/models/model_10000.pt'
DEFAULT_LAB_RECORD48_TRACE = ROOT / 'runs/a2wz1-isaaclab-author-demo-record48-a01/trace.npz'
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


def assert_available_rule(snapshot, allow_relaxed_10pct):
    if allow_relaxed_10pct:
        if snapshot['memory_pct'] >= 10.0 or snapshot['utilization'] >= 10:
            raise RuntimeError('GPU exceeds relaxed (<10% VRAM, <10% util) threshold: ' + json.dumps(snapshot))
    else:
        if snapshot['memory_mib'] >= 1024 or snapshot['utilization'] >= 10:
            raise RuntimeError('GPU exceeds strict (<1024 MiB, <10% util) threshold: ' + json.dumps(snapshot))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-id', required=True)
    p.add_argument('--gpu', required=True)
    p.add_argument('--mode', choices=['record48', 'simdemo60'], required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--checkpoint', default=str(DEFAULT_CKPT))
    p.add_argument('--lab-record48-trace', default=str(DEFAULT_LAB_RECORD48_TRACE))
    p.add_argument('--allow-relaxed-10pct', action='store_true')
    a = p.parse_args()

    assert '/' not in a.run_id and a.run_id.startswith(RUN_PREFIX + '-'), 'Invalid run_id: ' + a.run_id
    run = ROOT / 'runs' / a.run_id
    assert not run.exists(), 'Run directory exists: ' + str(run)
    assert shutil.disk_usage(ROOT).free > 20 * 1024**3, 'Need >=20 GiB free on /data'
    assert shutil.disk_usage('/').free > ROOT_FREE_MIN_BYTES, 'STOP CONDITION: / free < 1.5 GiB'
    assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=CODE).strip(), 'Commit source before launch'

    ckpt = Path(a.checkpoint).resolve(strict=True)
    ckpt_sha = sha256_file(ckpt)
    ckpt_bytes = int(ckpt.stat().st_size)
    assert ckpt_sha == EXPECTED_CKPT_SHA256 and ckpt_bytes == EXPECTED_CKPT_BYTES, (
        'STOP CONDITION: checkpoint mismatch: %s (%d B)' % (ckpt_sha, ckpt_bytes)
    )

    lab_trace = None
    lab_trace_sha = None
    if a.mode == 'record48':
        lab_trace = Path(a.lab_record48_trace).resolve(strict=True)
        lab_trace_sha = sha256_file(lab_trace)
        assert lab_trace_sha == EXPECTED_LAB_TRACE_SHA256, (
            'STOP CONDITION: Lab record48 trace SHA256 mismatch: ' + lab_trace_sha
        )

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
            assert_available_rule(current, a.allow_relaxed_10pct)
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
            assert_available_rule(baseline, a.allow_relaxed_10pct)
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
            # UNIFP_MODE=sequence activates Vulkan graphics_device_id=0 in A2WHipATurnTask.create_sim() without modifying task code
            UNIFP_MODE='sequence',
            UNIFP_DEMO_MODE=a.mode,
            UNIFP_SEED=str(a.seed),
            UNIFP_RESUME_CHECKPOINT=str(ckpt),
            UNIFP_LAB_RECORD48_TRACE=str(lab_trace) if lab_trace else '',
        )

        py = str(ROOT / 'envs/unifp/bin/python')
        eval_script = str(CODE / 'bootstrap/gym_author_demo_eval.py')
        command_repr = [py, '-B', eval_script]
        shell = (
            'source ' + shlex.quote(str(CODE / 'bootstrap/activate.sh')) + ' || exit $?\n'
            'exec ' + shlex.join(command_repr)
        )

        head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=CODE, text=True).strip()
        branch = subprocess.check_output(['git', 'branch', '--show-current'], cwd=CODE, text=True).strip()
        metadata = {
            'plan_id': PLAN_ID,
            'head': head,
            'branch': branch,
            'argv': sys.argv,
            'mode': a.mode,
            'seed': a.seed,
            'checkpoint': str(ckpt),
            'checkpoint_sha256': ckpt_sha,
            'checkpoint_bytes': ckpt_bytes,
            'lab_record48_trace': str(lab_trace) if lab_trace else None,
            'lab_record48_trace_sha256': lab_trace_sha,
            'command': command_repr,
            'shell_script': shell,
            'gpu_uuid': uuid,
            'admission_rule': {
                'allow_relaxed_10pct': bool(a.allow_relaxed_10pct),
                'max_mem': '<10% VRAM' if a.allow_relaxed_10pct else '<1024 MiB',
                'max_util_pct': 10,
                'guardrails': '3x stability check, non-blocking flock, UUID-matched Vulkan, immediate yield on outsider or >16 MiB growth, / > 1.5 GiB',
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
