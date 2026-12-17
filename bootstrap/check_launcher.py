#!/usr/bin/env python3
"""Exercise launch safety with CPU child processes and mocked GPU inventory."""
import contextlib
import fcntl
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
spec = importlib.util.spec_from_file_location('unifp_launch_test', str(CODE / 'bootstrap/launch.py'))
launch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launch)
REAL_POPEN = subprocess.Popen
REAL_SLEEP = time.sleep


def run_case(name, behavior):
    with tempfile.TemporaryDirectory(prefix='launcher-check-', dir=str(ROOT / 'tmp')) as folder:
        root = Path(folder)
        (root / 'reports').mkdir()
        (root / 'runs').mkdir()
        (root / 'locks').mkdir()
        (root / 'reports/preflight.json').write_text('{}')
        (root / 'reports/environment.json').write_text('{}')
        lock_path = root / 'locks/GPU-CPU-TEST.lock'
        lock_path.touch()
        argv = ['launch.py', '--run-id', name, '--gpu', 'GPU-CPU-TEST',
                '--num-envs', '1', '--iterations', '1', '--seed', '1', '--max-seconds', '1']
        if behavior == 'dry-run':
            argv += ['--dry-run']
        calls = [0]
        def inventory(_):
            calls[0] += 1
            if behavior == 'dry-run':
                raise AssertionError('dry-run queried GPU')
            if behavior == 'signal' and calls[0] >= 5:
                launch.handle_stop(15, None)
            occupied = behavior == 'occupied'
            shared = behavior in ['shared-success', 'resident-growth']
            foreign = behavior == 'conflict' and calls[0] >= 5
            memory = 220 if behavior == 'resident-growth' and calls[0] >= 5 else 186
            return {'uuid': 'GPU-CPU-TEST', 'memory_mib': 5000 if occupied else 0,
                    'utilization': 50 if occupied else 0,
                    'pids': [os.getpid()] if occupied or foreign or shared else [],
                    'process_memory_mib': {str(os.getpid()): memory} if shared else {}, 'time': time.time()}
        children = []
        def child(*args, **kwargs):
            # Independent open must fail while the parent's lease is held.
            with lock_path.open('a') as other:
                try:
                    fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    raise AssertionError('Shared lock was not held during launch')
            duration = '20' if behavior in ['timeout', 'conflict', 'signal', 'resident-growth'] else '0.03'
            proc = REAL_POPEN([sys.executable, '-B', '-c', 'import time; time.sleep(' + duration + ')'],
                              stdout=kwargs['stdout'], stderr=kwargs['stderr'], start_new_session=True)
            children.append(proc)
            return proc
        expected_error = None
        held = None
        if behavior == 'locked':
            held = lock_path.open('a')
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            with patch.object(launch, 'ROOT', root), patch.object(launch, 'LOCKS', root / 'locks'), \
                 patch.object(launch, 'gpu_snapshot', inventory), patch.object(sys, 'argv', argv), \
                 patch.object(launch.subprocess, 'Popen', child), \
                 patch.object(launch.subprocess, 'check_output', return_value=b''), \
                 patch.object(launch.time, 'sleep', side_effect=lambda _: REAL_SLEEP(0.01)), \
                 contextlib.redirect_stdout(io.StringIO()):
                # check_output mock above needs the text/string contract.
                with patch.object(launch.subprocess, 'check_output', side_effect=lambda *a, **kw: 'cpu-test-head' if kw.get('text') else b''):
                    try:
                        launch.main()
                    except (RuntimeError, BlockingIOError, SystemExit) as exc:
                        expected_error = exc
        finally:
            if held:
                held.close()
        if behavior in ['occupied', 'locked']:
            assert expected_error is not None and not children
            assert not (root / 'runs' / name).exists()
        elif behavior == 'dry-run':
            assert expected_error is None and calls[0] == 0 and not children
        else:
            status = json.loads((root / 'runs' / name / 'status.json').read_text())
            reason = {'success': 'completed', 'shared-success': 'completed',
                      'resident-growth': 'resident_gpu_memory_growth', 'timeout': 'wall_budget_exceeded',
                      'conflict': 'foreign_gpu_process_detected', 'signal': 'SystemExit: 143'}[behavior]
            assert status['reason'] == reason, status
            assert children and all(p.poll() is not None for p in children)
            if behavior in ['success', 'shared-success']:
                assert expected_error is None
        with lock_path.open('a') as other:
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return {'case': name, 'passed': True, 'real_gpu_queries': 0, 'real_gpu_processes': 0}


if __name__ == '__main__':
    results = [run_case(name, name) for name in ['dry-run', 'occupied', 'locked', 'success', 'shared-success', 'resident-growth', 'timeout', 'conflict', 'signal']]
    report = {'status': 'passed', 'cases': results, 'gpu_access': False,
              'method': 'Mocked NVIDIA inventory; real CPU sleep children for lifetime/termination checks'}
    (ROOT / 'reports/launcher-checks.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
