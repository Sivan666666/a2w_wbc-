#!/usr/bin/env python3
"""Shared-GPU launcher for a2wz1-stage3a-fphys-resmlp-frozen-3k-20261214.

Modes:
- physics_probe: Pre-training No-DR + Full-DR F_phys physics-consistency probe
- train: 3,000-update frozen-base residual MLP estimator training
- suite_a_noforce / suite_a_force: UniFP-parity Suite A (64 envs x 3000 steps, 3 seeds)
- suite_b_nodr / suite_b_playdr: Extended 42-regime Suite B (No-DR + PLAY-DR)
- headless_simdemo60 / headless_record48 / headless_ws60 / headless_force60n: 4 headless closed-loop regressions (ZERO videos)
"""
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

from bootstrap.gym_author_demo_launch import assert_available_rule, gpu_snapshot_with_total
from bootstrap.isaaclab_bringup_common import sha256_file, write_json
from bootstrap.launch import LOCKS, handle_stop, terminate

PLAN_ID = 'a2wz1-stage3a-fphys-resmlp-frozen-3k-20261214'
RUN_PREFIX = 'a2wz1-stage3a-fphys'
EXPECTED_POLISH4K_SHA256 = '60eaa4f679e981ce7507129e8143f85a161d21bc9de7a2be937549bf020f36c5'
EXPECTED_POLISH4K_BYTES = 18879140
EXPECTED_LAB_TRACE_SHA256 = 'ddb4af16c735cd9873c7c1fd73ed517077fa01e64c00e3e6afa4be518f8a91b9'
DEFAULT_POLISH4K_CKPT = ROOT / 'runs/a2wz1-stage2-clean60n-h043-kd15-polish-train-a02/models/model_4000.pt'
DEFAULT_LAB_RECORD48_TRACE = ROOT / 'runs/a2wz1-isaaclab-author-demo-record48-a01/trace.npz'

VALID_MODES = (
    'physics_probe',
    'train',
    'suite_a_noforce',
    'suite_a_force',
    'suite_b_nodr',
    'suite_b_playdr',
    'headless_simdemo60',
    'headless_record48',
    'headless_ws60',
    'headless_force60n',
)


def _check_training_health(log_path: Path):
    if not log_path.is_file():
        return None, True, ''
    lines = log_path.read_text().splitlines()
    if not lines:
        return None, True, ''
    try:
        rec = json.loads(lines[-1])
    except Exception:
        return None, True, ''
    for k in (
        'mean_estimator_loss',
        'mean_v_loss',
        'mean_f_res_loss',
        'est_v_base_rmse_m_s',
        'f_phys_rmse_N',
        'est_f_ee_rmse_N',
        'delta_f_rms_N',
        'estimator_learning_rate',
    ):
        v = rec.get(k, 0.0)
        if not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            return rec.get('update'), False, 'Non-finite %s=%s' % (k, v)
    upd = int(rec.get('update', 0))
    if upd > 100 and float(rec.get('est_f_ee_rmse_N', 0.0)) > 80.0:
        return upd, False, 'Estimator force RMSE diverged > 80 N: %.3f' % float(rec['est_f_ee_rmse_N'])
    if upd > 500 and len(lines) >= 25:
        try:
            tail = [json.loads(x) for x in lines[-25:]]
            if all(float(r.get('est_f_ee_rmse_N', 0.0)) > float(r.get('f_phys_rmse_N', 0.0)) + 20.0 for r in tail):
                return upd, False, 'Sustained residual divergence: est_f_ee_rmse_N > f_phys_rmse_N + 20N for 25 updates'
        except Exception:
            pass
    return upd, True, ''


def _check_admission_rule(snapshot, allow_relaxed_10pct, allow_relaxed_15pct, allow_relaxed_20pct=False):
    if allow_relaxed_20pct:
        if snapshot['memory_pct'] >= 20.0 or snapshot['utilization'] >= 20:
            raise RuntimeError('GPU exceeds user-authorized relaxed (<20% VRAM, <20% util) threshold: ' + json.dumps(snapshot))
        return
    if allow_relaxed_15pct:
        # Strict Stage 3A AUTHORIZATION.json fallback: <=15% VRAM AND 0% utilization
        if snapshot['memory_pct'] > 15.0 or snapshot['utilization'] > 0:
            raise RuntimeError('GPU exceeds Stage 3A relaxed (<=15% VRAM, 0% util) threshold: ' + json.dumps(snapshot))
        return
    assert_available_rule(snapshot, allow_relaxed_10pct)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-id', required=True)
    p.add_argument('--gpu', required=True)
    p.add_argument('--mode', choices=VALID_MODES, required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--base-polish4k', default=str(DEFAULT_POLISH4K_CKPT))
    p.add_argument('--resume-ckpt', default='')
    p.add_argument('--checkpoint', default='')
    p.add_argument('--expected-iter', type=int, default=3000)
    p.add_argument('--total-updates', type=int, default=3000)
    p.add_argument('--lab-record48-trace', default=str(DEFAULT_LAB_RECORD48_TRACE))
    p.add_argument('--max-seconds', type=int, default=5400)
    p.add_argument('--allow-relaxed-10pct', action='store_true')
    p.add_argument('--allow-relaxed-15pct', action='store_true')
    p.add_argument('--allow-relaxed-20pct', action='store_true')
    p.add_argument('--min-root-free-mib', type=int, default=1536)
    p.add_argument('--min-data-free-gib', type=int, default=50)
    a = p.parse_args()

    min_root_free_bytes = int(a.min_root_free_mib) * 1024 * 1024
    min_data_free_bytes = int(a.min_data_free_gib) * 1024 * 1024 * 1024
    assert '/' not in a.run_id and a.run_id.startswith(RUN_PREFIX + '-'), 'Invalid run_id: ' + a.run_id
    run = ROOT / 'runs' / a.run_id
    assert not run.exists(), 'Run directory exists: ' + str(run)
    assert shutil.disk_usage(ROOT).free >= min_data_free_bytes, (
        'STOP CONDITION: /data free %.2f GiB < %d GiB' % (shutil.disk_usage(ROOT).free / (1024**3), a.min_data_free_gib)
    )
    assert shutil.disk_usage('/').free >= min_root_free_bytes, (
        'STOP CONDITION: / free %.1f MiB < %d MiB' % (shutil.disk_usage('/').free / (1024**2), a.min_root_free_mib)
    )
    assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=CODE).strip(), 'Commit source before launch'

    preflight_path = ROOT / 'reports/stage3a_fphys_preflight.json'
    assert preflight_path.is_file(), 'Run pure-CPU stage3a_fphys_preflight.py first!'
    assert json.loads(preflight_path.read_text()).get('passed') is True, 'Preflight did not pass!'

    base_ckpt = None
    base_sha = None
    res_ckpt = None
    eval_ckpt = None
    lab_trace = None

    if a.mode in ('physics_probe', 'train'):
        base_ckpt = Path(a.base_polish4k).resolve(strict=True)
        base_sha = sha256_file(base_ckpt)
        assert base_sha == EXPECTED_POLISH4K_SHA256 and int(base_ckpt.stat().st_size) == EXPECTED_POLISH4K_BYTES, (
            'STOP CONDITION: Polish4K base checkpoint SHA256/bytes mismatch: ' + base_sha
        )
        if a.mode == 'train' and a.resume_ckpt:
            res_ckpt = Path(a.resume_ckpt).resolve(strict=True)
    else:
        assert a.checkpoint, 'Eval modes require --checkpoint'
        eval_ckpt = Path(a.checkpoint).resolve(strict=True)
        if a.mode == 'headless_record48':
            lab_trace = Path(a.lab_record48_trace).resolve(strict=True)
            assert sha256_file(lab_trace) == EXPECTED_LAB_TRACE_SHA256, 'Lab record48 trace SHA256 mismatch!'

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
            _check_admission_rule(current, a.allow_relaxed_10pct, a.allow_relaxed_15pct, a.allow_relaxed_20pct)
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
            _check_admission_rule(baseline, a.allow_relaxed_10pct, a.allow_relaxed_15pct, a.allow_relaxed_20pct)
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
            UNIFP_PLAN_ID=PLAN_ID,
            UNIFP_TASK_VERSION='stage3a_fphys',
            UNIFP_EXPECTED_ITER=str(a.expected_iter),
            UNIFP_SEED=str(a.seed),
            UNIFP_TOTAL_UPDATES=str(a.total_updates),
        )

        py = str(ROOT / 'envs/unifp/bin/python')
        if a.mode == 'physics_probe':
            env.update(
                UNIFP_MODE='physics_probe',
                UNIFP_BASE_POLISH4K=str(base_ckpt),
            )
            entry = 'stage3a_fphys_probe.py'
        elif a.mode == 'train':
            env.update(
                UNIFP_MODE='train',
                UNIFP_BASE_POLISH4K=str(base_ckpt),
                UNIFP_RESUME_STAGE3A=str(res_ckpt) if res_ckpt else '',
            )
            entry = 'stage3a_fphys_train.py'
        elif a.mode in ('suite_a_noforce', 'suite_a_force', 'suite_b_nodr', 'suite_b_playdr'):
            suite_map = {
                'suite_a_noforce': ('suite_a', 'noforce', '0'),
                'suite_a_force': ('suite_a', 'force', '0'),
                'suite_b_nodr': ('suite_b', 'nodr_noiseless', '1'),
                'suite_b_playdr': ('suite_b', 'playdr_noisy', '1'),
            }
            s_name, s_sub, ext_b = suite_map[a.mode]
            env.update(
                UNIFP_MODE=a.mode,
                UNIFP_PARITY_SUITE=s_name,
                UNIFP_PARITY_SUBMODE=s_sub,
                UNIFP_SUITE_B_EXTENDED=ext_b,
                UNIFP_EVAL_CHECKPOINT=str(eval_ckpt),
            )
            entry = 'stage2_unifp_parity_eval.py'
        else:
            eval_map = {
                'headless_simdemo60': 'eval_simdemo60',
                'headless_record48': 'eval_record48',
                'headless_ws60': 'video_workspace_condpose60',
                'headless_force60n': 'video_force60n_60',
            }
            env.update(
                UNIFP_MODE=a.mode,
                UNIFP_STAGE2_MODE=eval_map[a.mode],
                UNIFP_SKIP_VIDEO='1',  # Strictly ZERO videos per TASK.md / AUTHORIZATION.json
                UNIFP_EVAL_CHECKPOINT=str(eval_ckpt),
                UNIFP_LAB_RECORD48_TRACE=str(lab_trace) if lab_trace else '',
            )
            entry = 'stage2_force_eval.py'

        command_repr = [py, '-B', str(CODE / 'bootstrap' / entry)]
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
            'base_polish4k': str(base_ckpt) if base_ckpt else None,
            'base_polish4k_sha256': base_sha,
            'resume_ckpt': str(res_ckpt) if res_ckpt else None,
            'eval_checkpoint': str(eval_ckpt) if eval_ckpt else None,
            'eval_checkpoint_sha256': sha256_file(eval_ckpt) if eval_ckpt else None,
            'command': command_repr,
            'shell_script': shell,
            'gpu_uuid': uuid,
            'admission_rule': {
                'allow_relaxed_20pct': bool(a.allow_relaxed_20pct),
                'allow_relaxed_15pct': bool(a.allow_relaxed_15pct),
                'allow_relaxed_10pct': bool(a.allow_relaxed_10pct),
                'max_mem': '<20% VRAM' if a.allow_relaxed_20pct else ('<=15% VRAM' if a.allow_relaxed_15pct else ('<10% VRAM' if a.allow_relaxed_10pct else '<1024 MiB')),
                'max_util_pct': 20 if a.allow_relaxed_20pct else (0 if a.allow_relaxed_15pct else 10),
            },
            'admission': observations,
            'resident_baseline': baseline,
            'disk_free_data_bytes': shutil.disk_usage(ROOT).free,
            'disk_free_root_bytes': shutil.disk_usage('/').free,
            'min_root_free_mib': int(a.min_root_free_mib),
            'min_data_free_gib': int(a.min_data_free_gib),
            'start': time.time(),
        }
        write_json(run / 'launch.json', metadata)
        status = {'reason': 'starting', 'exit_code': None, 'peak_gpu_memory_mib': 0, 'last_completed_updates': None}
        proc = None
        t0_mono = time.monotonic()
        poll_s = 5 if a.mode == 'train' else 2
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
                train_log = run / 'training.jsonl'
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
                    if shutil.disk_usage('/').free < min_root_free_bytes:
                        status.update(reason='disk_root_low_abort')
                        terminate(proc)
                        break
                    if shutil.disk_usage(ROOT).free < min_data_free_bytes:
                        status.update(reason='disk_data_low_abort')
                        terminate(proc)
                        break
                    if a.mode == 'train':
                        upd, ok, msg = _check_training_health(train_log)
                        if upd is not None:
                            status['last_completed_updates'] = upd
                        if not ok:
                            status.update(reason='train_health_abort', detail=msg)
                            terminate(proc)
                            break
                    if time.monotonic() - t0_mono > a.max_seconds:
                        status.update(reason='timeout')
                        terminate(proc)
                        break
                    time.sleep(poll_s)
                if a.mode == 'train':
                    upd, _, _ = _check_training_health(train_log)
                    if upd is not None:
                        status['last_completed_updates'] = upd
                status['exit_code'] = proc.wait()
                if status['reason'] == 'starting':
                    status['reason'] = 'completed' if status['exit_code'] == 0 else 'failed'
        except BaseException as exc:
            if proc is not None and proc.poll() is None:
                terminate(proc)
                status['exit_code'] = proc.wait()
            status.setdefault('error', repr(exc))
            if status['reason'] == 'starting':
                status['reason'] = 'interrupted'
            raise
        finally:
            status['end'] = time.time()
            status['elapsed_s'] = round(time.monotonic() - t0_mono, 2)
            status['disk_free_root_bytes_end'] = shutil.disk_usage('/').free
            status['disk_free_data_bytes_end'] = shutil.disk_usage(ROOT).free
            write_json(run / 'status.json', status)
    if status['reason'] != 'completed':
        raise SystemExit(status['exit_code'] or 1)


if __name__ == '__main__':
    main()
