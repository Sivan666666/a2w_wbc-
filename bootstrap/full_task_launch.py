#!/usr/bin/env python3
"""Isolated full-task launcher with original shared-GPU admission and yield rules."""
import sys,os,json,time,signal,fcntl,subprocess,shlex,hashlib,shutil,argparse
from pathlib import Path
CODE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(CODE));ROOT=CODE.parent
from bootstrap.launch import gpu_snapshot,assert_available,terminate,LOCKS,handle_stop
from bootstrap.full_task_train import write,sha
from bootstrap.support10k_contract import RECIPES, arm_prefix

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);p.add_argument('--gpu',required=True);p.add_argument('--mode',choices=['train','eval','sequence'],required=True);p.add_argument('--seed',type=int,default=1);p.add_argument('--condition',choices=['noforce','force']);p.add_argument('--checkpoint')
    p.add_argument('--variant', choices=tuple(RECIPES), required=True)
    a = p.parse_args()
    assert '/' not in a.run_id and a.run_id.startswith(arm_prefix(a.variant) + '-')
    run=ROOT/'runs'/a.run_id;assert not run.exists()
    assert shutil.disk_usage(ROOT).free>30*1024**3,'Need at least30GiB free; no automatic cleanup'
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=CODE).strip(),'Commit source before launch'
    assert a.checkpoint
    if a.mode=='train':assert a.seed==1
    checkpoint = Path(a.checkpoint).resolve(strict=True)
    observations = []
    admission = ROOT / 'runs' / (a.run_id + '.admission.json')
    def defer(reason):
        write(admission, {'samples': observations, 'started_child': False, 'reason': reason})
        raise SystemExit(os.EX_TEMPFAIL)
    def resident_stable(initial, latest):
        before = initial['process_memory_mib']
        after = latest['process_memory_mib']
        return (initial['uuid'] == latest['uuid'] and set(initial['pids']) == set(latest['pids'])
                and set(before) == set(after) == {str(pid) for pid in latest['pids']}
                and all(abs(memory - before[pid]) <= 16 for pid, memory in after.items()))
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
        run.mkdir()
        env=os.environ.copy();env.update(UNIFP_GPU_UUID=uuid,UNIFP_RUN=str(run),UNIFP_MODE=a.mode,UNIFP_SEED=str(a.seed),UNIFP_EVAL_CONDITION=a.condition or '')
        env['UNIFP_RESUME_CHECKPOINT'] = str(checkpoint)
        env['UNIFP_VARIANT'] = a.variant
        entry='full_task_train.py' if a.mode=='train' else 'full_task_eval.py'
        command=[str(ROOT/'envs/unifp/bin/python'),'-B',str(CODE/'bootstrap'/entry)]
        shell='source '+shlex.quote(str(CODE/'bootstrap/activate.sh'))+' || exit $?\nexec '+shlex.join(command)
        paths=subprocess.check_output(['git','ls-files','-z'],cwd=CODE).decode().split('\0')
        metadata={'head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=CODE,text=True).strip(),'argv':sys.argv,'variant':a.variant,'command':command,'shell_script':shell,'gpu_uuid':uuid,'admission':observations,'resident_baseline':baseline,'source_sha256':{x:sha(CODE/x) for x in paths if x},'disk_free':shutil.disk_usage(ROOT).free,'checkpoint_sha256':sha(checkpoint),'start':time.time()}
        write(run/'launch.json',metadata);status={'reason':'starting','exit_code':None};proc=None
        for sig in (signal.SIGTERM,signal.SIGHUP):signal.signal(sig,handle_stop)
        try:
            with (run/'stdout.log').open('wb') as out:
                proc=subprocess.Popen(['bash','-c',shell],cwd=CODE,env=env,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
                write(run/'pid.json',{'pid':proc.pid})
                write(admission, {'samples': observations, 'lock_recheck': baseline, 'started_child': True})
                while proc.poll() is None:
                    s=gpu_snapshot(uuid)
                    with (run/'resource.jsonl').open('a') as f:f.write(json.dumps(s)+'\n')
                    outsiders=[]
                    for pid in s['pids']:
                        try:
                            if os.getpgid(pid)!=proc.pid and pid not in baseline['pids']:outsiders.append(pid)
                        except ProcessLookupError:pass
                    growth=[pid for pid,v in s['process_memory_mib'].items() if pid in baseline['process_memory_mib'] and v>baseline['process_memory_mib'][pid]+16]
                    if outsiders or growth:
                        status.update(reason='resource_yield',outsiders=outsiders,growing=growth);terminate(proc);break
                    if shutil.disk_usage(ROOT).free<10*1024**3:
                        status['reason']='disk_reserve';terminate(proc);break
                    time.sleep(5)
                if status['reason']=='starting':status['reason']='completed' if proc.returncode==0 else 'process_failure'
                status['exit_code']=proc.wait()
        except BaseException as exc:
            status.update(reason='launcher_exception', error=repr(exc))
            raise
        finally:
            if proc and proc.poll() is None:terminate(proc)
            if proc is not None:status['exit_code'] = proc.returncode
            status['end']=time.time();write(run/'status.json',status)
        if status['reason']!='completed':sys.exit(1)
if __name__=='__main__':main()
