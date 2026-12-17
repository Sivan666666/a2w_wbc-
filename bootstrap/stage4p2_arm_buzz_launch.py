#!/usr/bin/env python3
"""Shared-GPU launcher for a2wz1-stage4p2-parked-arm-buzz-polish-20261217.

Enforces:
- TMPDIR=/data/zyf/unifp/tmp, WANDB_MODE=offline
- Disk guards: root >= --min-root-free-mib (authorized 256 MiB), /data >= 30.0 GiB
- Shared GPU rules: strict (<1024 MiB & <10% util), --allow-relaxed-10pct (<10% VRAM & <10% util),
  --allow-relaxed-15pct (<=15% VRAM & 0% util); --allow-relaxed-20pct strictly unsupported.
- Non-blocking UUID flock + immediate yield on outsider or >16 MiB resident growth.
- Sets UNIFP_DISABLE_GRIPPER_SWEEP=1 on video_force60n (and gate_c_force60n) so 45-53s holds gripper at 0.0 rad
  while keeping 0-13s targets 100% identical to Stage 4.1.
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

PLAN_ID = 'a2wz1-stage4p2-parked-arm-buzz-polish-20261217'
RUN_PREFIX = 'a2wz1-stage4p2'
EXPECTED_STAGE4P1_SHA256 = '6dc317bd61bb6fff6393570fdd24c7ec259363896d20979da9db7a45b9e05a81'
EXPECTED_STAGE4P1_BYTES = 16824089
EXPECTED_LAB_TRACE_SHA256 = 'ddb4af16c735cd9873c7c1fd73ed517077fa01e64c00e3e6afa4be518f8a91b9'
DEFAULT_STAGE4P1_CKPT = ROOT / 'runs/a2wz1-stage4p1-coadapt1k-a02/models/model_final.pt'
DEFAULT_LAB_RECORD48_TRACE = ROOT / 'runs/a2wz1-isaaclab-author-demo-record48-a01/trace.npz'

VALID_MODES = (
    'train_ppo2p5k',
    'coadapt_1k',
    'gate_c_force60n',
    'gate_c_simdemo60',
    'gate_c_ws60',
    'gate_c_record48',
    'suite_a_noforce',
    'suite_a_force',
    'suite_b_nodr',
    'suite_b_playdr',
    'headless_record48',
    'video_force60n',
    'video_simdemo60',
    'video_ws60',
)


def _check_training_health(log_path: Path, is_ppo: bool):
    if not log_path.is_file():
        return None, True, ''
    lines = log_path.read_text().splitlines()
    if not lines:
        return None, True, ''
    try:
        rec = json.loads(lines[-1])
    except Exception:
        return None, True, ''
    check_keys = (
        ('mean_reward', 'mean_height_m', 'mean_value_loss', 'learning_rate', 'std_leg_mean', 'std_wheel_mean')
        if is_ppo
        else ('mean_estimator_loss', 'est_f_ee_rmse_N', 'est_v_base_rmse_m_s', 'estimator_learning_rate')
    )
    for k in check_keys:
        v = rec.get(k, 0.0)
        if not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            return rec.get('update'), False, 'Non-finite %s=%s' % (k, v)
    upd = int(rec.get('update', 0))
    if is_ppo:
        if max(rec.get('std_leg_mean', 0.0), rec.get('std_arm_mean', 0.0), rec.get('std_wheel_mean', 0.0)) > 10.0:
            return upd, False, 'Action std diverged > 10.0'
        if len(lines) >= 100:
            try:
                t100 = [json.loads(x) for x in lines[-100:]]
                if all(float(r.get('mean_height_m', 1.0)) < 0.34 for r in t100):
                    return upd, False, 'Circuit breaker: mean_height_m < 0.34 m for 100 updates'
                if all(abs(float(r.get('fl_hip_mean_deg', 0.0))) > 22.0 for r in t100):
                    return upd, False, 'Circuit breaker: |fl_hip_mean_deg| > 22 deg for 100 updates'
            except Exception:
                pass
        if len(lines) >= 200:
            try:
                t200 = [json.loads(x) for x in lines[-200:]]
                if all(float(r.get('non_wheel_contact_rate', 0.0)) > 0.02 for r in t200):
                    return upd, False, 'Circuit breaker: non_wheel_contact_rate > 2% for 200 updates'
            except Exception:
                pass
    else:
        if upd > 100 and float(rec.get('est_f_ee_rmse_N', 0.0)) > 80.0:
            return upd, False, 'Coadapt force RMSE diverged > 80 N'
    return upd, True, ''


def _check_admission_rule(snapshot, allow_relaxed_10pct, allow_relaxed_15pct):
    if allow_relaxed_15pct:
        if snapshot['memory_pct'] > 15.0 or snapshot['utilization'] > 0:
            raise RuntimeError('GPU exceeds Stage 4.2 relaxed (<=15% VRAM, 0% util) threshold: ' + json.dumps(snapshot))
        return
    assert_available_rule(snapshot, allow_relaxed_10pct)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-id', required=True)
    p.add_argument('--gpu', required=True)
    p.add_argument('--mode', choices=VALID_MODES, required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--warmstart-stage4p1', default=str(DEFAULT_STAGE4P1_CKPT))
    p.add_argument('--m2p5k-ckpt', default='')
    p.add_argument('--resume-ckpt', default='')
    p.add_argument('--checkpoint', default='')
    p.add_argument('--expected-iter', type=int, default=2500)
    p.add_argument('--total-updates', type=int, default=2500)
    p.add_argument('--hud-prefix', default='Stage4.2-ArmBuzzPolish M2.5K+E1K')
    p.add_argument('--lab-record48-trace', default=str(DEFAULT_LAB_RECORD48_TRACE))
    p.add_argument('--max-seconds', type=int, default=5400)
    p.add_argument('--allow-relaxed-10pct', action='store_true')
    p.add_argument('--allow-relaxed-15pct', action='store_true')
    p.add_argument('--min-root-free-mib', type=int, default=256)
    p.add_argument('--min-data-free-gib', type=int, default=30)
    a = p.parse_args()

    min_root_free_bytes = int(a.min_root_free_mib) * 1024 * 1024
    min_data_free_bytes = int(a.min_data_free_gib) * 1024 * 1024 * 1024
    assert '/' not in a.run_id and a.run_id.startswith(RUN_PREFIX + '-'), 'Invalid run_id: ' + a.run_id
    run = ROOT / 'runs' / a.run_id
    assert not run.exists(), 'Run directory exists: ' + str(run)
    assert shutil.disk_usage(ROOT).free >= min_data_free_bytes, 'Insufficient /data free space (<30 GiB)'
    assert shutil.disk_usage('/').free >= min_root_free_bytes, 'Insufficient / free space'
    assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=CODE).strip(), 'Commit source before launch'

    preflight_path = ROOT / 'reports/stage4p2_arm_buzz_preflight.json'
    assert preflight_path.is_file(), 'Run pure-CPU stage4p2_arm_buzz_preflight.py first!'
    assert json.loads(preflight_path.read_text()).get('passed') is True, 'Stage 4.2 preflight did not pass!'

    ws_ckpt = ws_sha = m2p5k_ckpt = res_ckpt = eval_ckpt = lab_trace = None
    if a.mode == 'train_ppo2p5k':
        ws_ckpt = Path(a.warmstart_stage4p1).resolve(strict=True)
        ws_sha = sha256_file(ws_ckpt)
        assert ws_sha == EXPECTED_STAGE4P1_SHA256 and int(ws_ckpt.stat().st_size) == EXPECTED_STAGE4P1_BYTES
        if a.resume_ckpt:
            res_ckpt = Path(a.resume_ckpt).resolve(strict=True)
    elif a.mode == 'coadapt_1k':
        assert a.m2p5k_ckpt, 'coadapt_1k requires --m2p5k-ckpt'
        m2p5k_ckpt = Path(a.m2p5k_ckpt).resolve(strict=True)
        if a.resume_ckpt:
            res_ckpt = Path(a.resume_ckpt).resolve(strict=True)
    else:
        assert a.checkpoint, 'Eval/video modes require --checkpoint'
        eval_ckpt = Path(a.checkpoint).resolve(strict=True)
        if a.mode in ('gate_c_record48', 'headless_record48'):
            lab_trace = Path(a.lab_record48_trace).resolve(strict=True)
            assert sha256_file(lab_trace) == EXPECTED_LAB_TRACE_SHA256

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
            _check_admission_rule(current, a.allow_relaxed_10pct, a.allow_relaxed_15pct)
        except RuntimeError as exc:
            defer(str(exc))
        if i and not resident_stable(observations[0], current):
            defer('Resident GPU processes changed during admission')
        if i < 2:
            time.sleep(2)

    uuid = observations[0]['uuid']
    with (LOCKS / (uuid + '.lock')).open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            defer('Shared GPU lock is already held')
        baseline = gpu_snapshot_with_total(uuid)
        try:
            _check_admission_rule(baseline, a.allow_relaxed_10pct, a.allow_relaxed_15pct)
        except RuntimeError as exc:
            defer(str(exc))
        if not resident_stable(observations[0], baseline):
            defer('Resident GPU processes changed after lock acquisition')
        write_json(admission, {'samples': observations, 'lock_recheck': baseline, 'started_child': False})

        run.mkdir(parents=True)
        (ROOT / 'tmp').mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.update(
            TMPDIR=str(ROOT / 'tmp'),
            TEMP=str(ROOT / 'tmp'),
            TMP=str(ROOT / 'tmp'),
            WANDB_MODE='offline',
            UNIFP_GPU_UUID=uuid,
            UNIFP_RUN=str(run),
            UNIFP_PLAN_ID=PLAN_ID,
            UNIFP_TASK_VERSION='stage4p2_arm_buzz',
            UNIFP_EXPECTED_ITER=str(a.expected_iter),
            UNIFP_SEED=str(a.seed),
            UNIFP_TOTAL_UPDATES=str(a.total_updates),
            UNIFP_HUD_PREFIX=a.hud_prefix,
        )

        py = str(ROOT / 'envs/unifp/bin/python')
        is_train = a.mode in ('train_ppo2p5k', 'coadapt_1k')
        is_ppo = a.mode == 'train_ppo2p5k'
        if is_ppo:
            env.update(
                UNIFP_MODE='train_ppo2p5k',
                UNIFP_STAGE4P2_PHASE='ppo_2p5k',
                UNIFP_WARMSTART_STAGE4P1=str(ws_ckpt),
                UNIFP_RESUME_STAGE4P2=str(res_ckpt) if res_ckpt else '',
            )
            entry = 'stage4p2_arm_buzz_train.py'
        elif a.mode == 'coadapt_1k':
            env.update(
                UNIFP_MODE='coadapt_1k',
                UNIFP_STAGE4P2_PHASE='coadapt_1k',
                UNIFP_M2P5K_CKPT=str(m2p5k_ckpt),
                UNIFP_RESUME_STAGE4P2=str(res_ckpt) if res_ckpt else '',
            )
            entry = 'stage4p2_arm_buzz_train.py'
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
                'gate_c_force60n': ('video_force60n_60', False, '1', '1'),
                'gate_c_simdemo60': ('eval_simdemo60', False, '1', '0'),
                'gate_c_ws60': ('video_workspace_condpose60', False, '1', '0'),
                'gate_c_record48': ('eval_record48', False, '1', '0'),
                'headless_record48': ('eval_record48', False, '1', '0'),
                'video_force60n': ('video_force60n_60', True, '0', '1'),
                'video_simdemo60': ('eval_simdemo60', True, '0', '0'),
                'video_ws60': ('video_workspace_condpose60', True, '0', '0'),
            }
            s2_mode, needs_video, skip_video, disable_grip = eval_map[a.mode]
            env.update(
                UNIFP_MODE='force_video' if needs_video else a.mode,
                UNIFP_STAGE2_MODE=s2_mode,
                UNIFP_SKIP_VIDEO=skip_video,
                UNIFP_DISABLE_GRIPPER_SWEEP=disable_grip,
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
            'warmstart_stage4p1': str(ws_ckpt) if ws_ckpt else None,
            'warmstart_stage4p1_sha256': ws_sha,
            'm2p5k_ckpt': str(m2p5k_ckpt) if m2p5k_ckpt else None,
            'm2p5k_sha256': sha256_file(m2p5k_ckpt) if m2p5k_ckpt else None,
            'eval_checkpoint': str(eval_ckpt) if eval_ckpt else None,
            'eval_checkpoint_sha256': sha256_file(eval_ckpt) if eval_ckpt else None,
            'disable_gripper_sweep': env.get('UNIFP_DISABLE_GRIPPER_SWEEP', '0') == '1',
            'command': command_repr,
            'shell_script': shell,
            'gpu_uuid': uuid,
            'admission_rule': {
                'allow_relaxed_15pct': bool(a.allow_relaxed_15pct),
                'allow_relaxed_10pct': bool(a.allow_relaxed_10pct),
                'max_mem': '<=15% VRAM' if a.allow_relaxed_15pct else ('<10% VRAM' if a.allow_relaxed_10pct else '<1024 MiB'),
                'max_util_pct': 0 if a.allow_relaxed_15pct else 10,
            },
            'min_root_free_mib': int(a.min_root_free_mib),
            'admission': observations,
            'resident_baseline': baseline,
            'disk_free_data_bytes': shutil.disk_usage(ROOT).free,
            'disk_free_root_bytes': shutil.disk_usage('/').free,
            'start': time.time(),
        }
        write_json(run / 'launch.json', metadata)
        write_json(admission, {'samples': observations, 'lock_recheck': baseline, 'started_child': True, 'run': str(run)})

        log = (run / 'stdout.log').open('w')
        proc = subprocess.Popen(
            ['bash', '-lc', shell],
            cwd=CODE,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        write_json(run / 'pid.json', {'pid': proc.pid})

        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, handle_stop)

        start = time.monotonic()
        reason = 'completed'
        extra = {}
        peak_mem = 0
        last_u = None
        baseline_pids = set(baseline['pids'])
        baseline_mem = baseline['process_memory_mib']
        train_log = run / 'training.jsonl'

        try:
            with (run / 'resource.jsonl').open('a') as rlog:
                while proc.poll() is None:
                    snap = gpu_snapshot_with_total(uuid)
                    peak_mem = max(peak_mem, int(snap['memory_mib']))
                    rlog.write(json.dumps(snap) + '\n')
                    rlog.flush()
                    outsiders = [pid for pid in snap['pids'] if pid != proc.pid and pid not in baseline_pids]
                    growing = [
                        pid for pid in baseline_pids
                        if str(pid) in snap['process_memory_mib']
                        and snap['process_memory_mib'][str(pid)] - baseline_mem[str(pid)] > 16
                    ]
                    if outsiders or growing:
                        reason = 'resource_yield'
                        extra = {'outsiders': outsiders, 'growing': growing}
                        terminate(proc)
                        break
                    if is_train:
                        last_u, ok_h, h_msg = _check_training_health(train_log, is_ppo)
                        if not ok_h:
                            reason = 'health_stop'
                            extra = {'health_error': h_msg, 'update': last_u}
                            terminate(proc)
                            break
                    if shutil.disk_usage('/').free < min(min_root_free_bytes, 1024 * 1024 * 1024):
                        reason = 'root_disk_low'
                        terminate(proc)
                        break
                    if time.monotonic() - start > a.max_seconds:
                        reason = 'timeout'
                        terminate(proc)
                        break
                    time.sleep(5)
        except BaseException as exc:
            reason = type(exc).__name__
            extra = {'error': str(exc)}
            terminate(proc)
            raise
        finally:
            if is_train:
                last_u, _, _ = _check_training_health(train_log, is_ppo)
            code = proc.wait()
            log.close()
            st = {
                'reason': reason,
                'exit_code': code,
                'peak_gpu_memory_mib': peak_mem,
                'last_completed_updates': last_u,
                **extra,
                'end': time.time(),
                'elapsed_s': round(time.monotonic() - start, 2),
                'disk_free_root_bytes_end': shutil.disk_usage('/').free,
                'disk_free_data_bytes_end': shutil.disk_usage(ROOT).free,
            }
            write_json(run / 'status.json', st)

        if reason != 'completed' or code != 0:
            raise SystemExit(code if code != 0 else 1)


if __name__ == '__main__':
    main()
