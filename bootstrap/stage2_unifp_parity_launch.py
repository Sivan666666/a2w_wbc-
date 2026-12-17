#!/usr/bin/env python3
"""Shared-GPU launcher for a2wz1-stage2-unifp-parity-eval-20261205 (zero-training Suite A & B)."""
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

from bootstrap.gym_author_demo_launch import assert_available_rule, gpu_snapshot_with_total
from bootstrap.isaaclab_bringup_common import sha256_file, write_json
from bootstrap.launch import LOCKS, handle_stop, terminate

PLAN_ID = 'a2wz1-stage2-unifp-parity-eval-20261205'
RUN_PREFIX = 'a2wz1-stage2-parity'
EXPECTED_CKPT_SHA256 = '2b7bdbb064fe966f93f5664ac962f24de07abbdda21e53b1c044a6ca2737e75d'
EXPECTED_CKPT_BYTES = 18879374
DEFAULT_CKPT = ROOT / 'runs/a2wz1-stage2-force-train-a03/models/model_10000.pt'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-id', required=True)
    p.add_argument('--gpu', required=True)
    p.add_argument('--suite', choices=['suite_a', 'suite_b'], required=True)
    p.add_argument('--submode', choices=['noforce', 'force', 'nodr_noiseless', 'playdr_noisy'], required=True)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--checkpoint', default=str(DEFAULT_CKPT))
    p.add_argument('--max-seconds', type=int, default=900)
    p.add_argument('--allow-relaxed-10pct', action='store_true')
    p.add_argument('--min-root-free-mib', type=int, default=500)
    a = p.parse_args()

    min_root_free_bytes = int(a.min_root_free_mib) * 1024 * 1024
    assert '/' not in a.run_id and a.run_id.startswith(RUN_PREFIX + '-'), 'Invalid run_id: ' + a.run_id
    run = ROOT / 'runs' / a.run_id
    assert not run.exists(), 'Run directory exists: ' + str(run)
    assert shutil.disk_usage(ROOT).free > 20 * 1024**3, 'Need >=20 GiB free on /data'
    assert shutil.disk_usage('/').free >= min_root_free_bytes, (
        'STOP CONDITION: / free %.1f MiB < %d MiB' % (shutil.disk_usage('/').free / (1024**2), a.min_root_free_mib)
    )
    assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=CODE).strip(), 'Commit source before launch'

    ckpt = Path(a.checkpoint).resolve(strict=True)
    ckpt_sha = sha256_file(ckpt)
    assert ckpt_sha == EXPECTED_CKPT_SHA256 and int(ckpt.stat().st_size) == EXPECTED_CKPT_BYTES, (
        'STOP CONDITION: checkpoint SHA256 mismatch: ' + ckpt_sha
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
            UNIFP_PARITY_SUITE=a.suite,
            UNIFP_PARITY_SUBMODE=a.submode,
            UNIFP_SEED=str(a.seed),
            UNIFP_EVAL_CHECKPOINT=str(ckpt),
        )

        py = str(ROOT / 'envs/unifp/bin/python')
        command_repr = [py, '-B', str(CODE / 'bootstrap/stage2_unifp_parity_eval.py')]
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
            'suite': a.suite,
            'submode': a.submode,
            'seed': a.seed,
            'eval_checkpoint': str(ckpt),
            'eval_checkpoint_sha256': ckpt_sha,
            'eval_checkpoint_bytes': int(ckpt.stat().st_size),
            'command': command_repr,
            'shell_script': shell,
            'gpu_uuid': uuid,
            'admission_rule': {
                'allow_relaxed_10pct': bool(a.allow_relaxed_10pct),
                'max_mem': '<10% VRAM' if a.allow_relaxed_10pct else '<1024 MiB',
                'max_util_pct': 10,
            },
            'admission': observations,
            'resident_baseline': baseline,
            'disk_free_data_bytes': shutil.disk_usage(ROOT).free,
            'disk_free_root_bytes': shutil.disk_usage('/').free,
            'min_root_free_mib': int(a.min_root_free_mib),
            'start': time.time(),
        }
        write_json(run / 'launch.json', metadata)
        status = {'reason': 'starting', 'exit_code': None, 'peak_gpu_memory_mib': 0}
        proc = None
        t0_mono = time.monotonic()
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
                    if data_free < 10 * 1024**3 or root_free < min_root_free_bytes:
                        status.update(reason='disk_reserve', root_free_bytes=root_free, min_root_free_bytes=min_root_free_bytes)
                        terminate(proc)
                        break
                    if a.max_seconds and (time.monotonic() - t0_mono) >= a.max_seconds:
                        status.update(reason='wall_budget_cap', elapsed_s=round(time.monotonic() - t0_mono, 2))
                        terminate(proc)
                        break
                    time.sleep(2)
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
