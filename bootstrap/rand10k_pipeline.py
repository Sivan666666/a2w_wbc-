"""One10000-update training chain and exactly15 prescribed evaluation groups."""
import os,sys,json,time,subprocess,fcntl,shlex
from pathlib import Path
CODE=Path(__file__).resolve().parents[1];ROOT=CODE.parent;sys.path.insert(0,str(CODE))
from bootstrap.full_task_train import write
STATE=ROOT/'runs/a2wz1-physical-rand10k-pipeline.json'

def candidates():
    out=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    rows=[]
    for line in out.splitlines():
        u,m,v=[x.strip() for x in line.split(',')]
        if int(m)<1024 and int(v)<10:rows.append((int(m),int(v),u))
    return [x[2] for x in sorted(rows)]

def launch(mode,base,seed=1,condition=None,checkpoint=None):
    attempt=0
    while True:
        for gpu in candidates():
            attempt+=1;name=base+'-a%02d'%attempt;run=ROOT/'runs'/name
            assert not run.exists() and not (ROOT/'runs'/(name+'.driver.log')).exists()
            cmd=['python3','-u',str(CODE/'bootstrap/full_task_launch.py'),'--run-id',name,'--mode',mode,'--seed',str(seed),'--gpu',gpu]
            if checkpoint:cmd+=['--checkpoint',str(checkpoint)]
            if condition:cmd+=['--condition',condition]
            state.update(active_run=str(run),active_mode=mode,last_command=cmd);write(STATE,state)
            with (ROOT/'runs'/(name+'.driver.log')).open('wb') as f:r=subprocess.run(cmd,cwd=CODE,stdout=f,stderr=subprocess.STDOUT)
            if not (run/'status.json').exists():
                state['admission_failures'].append({'run':name,'exit_code':r.returncode});write(STATE,state)
                # Disk shortage is a stop condition, not an endless admission retry.
                import shutil
                if shutil.disk_usage(ROOT).free<=30*1024**3:raise RuntimeError('Insufficient disk for resource admission')
                continue
            status=json.loads((run/'status.json').read_text());state['attempts'].append({'run':str(run),'mode':mode,'status':status});write(STATE,state)
            if status['reason']!='completed':raise RuntimeError('Stop condition: '+str(run)+' '+json.dumps(status))
            return run
        time.sleep(30)

def main():
    global state
    assert not STATE.exists()
    state={'baseline_delivery':'a2wz1-unifp-full20k-20261124','baseline_head':'7d8f273e0e7049af0113cb85f3823ada5c855b17','phase':'training','attempts':[],'admission_failures':[],'evaluations':[],'analyses':[],'completed':False}
    write(STATE,state)
    try:
        train=launch('train','a2wz1-physical-rand10k-train')
        result=json.loads((train/'result.json').read_text());assert result['passed'] and result['completed_updates']==10000
        state.update(training_run=str(train),phase='evaluation');write(STATE,state)
        groups=[(i,c,1) for i in (2000,4000,6000,8000,10000) for c in ('noforce','force')]
        groups += [(10000,c,s) for c in ('noforce','force') for s in (2,3)]
        for iteration,condition,seed in groups:
            run=launch('eval','a2wz1-physical-rand10k-eval-m%d-%s-s%d'%(iteration,condition,seed),seed,condition,train/('models/model_%d.pt'%iteration))
            state['evaluations'].append(str(run));write(STATE,state)
        run=launch('sequence','a2wz1-physical-rand10k-sequence90',1,None,train/'models/model_10000.pt');state['evaluations'].append(str(run));state['phase']='analysis';write(STATE,state)
        for name in state['evaluations']:
            dest=ROOT/'runs'/(Path(name).name+'-analysis')
            cmd='source '+shlex.quote(str(CODE/'bootstrap/activate.sh'))+' && '+shlex.join([str(ROOT/'envs/unifp/bin/python'),'-B',str(CODE/'bootstrap/full_task_analysis.py'),name,str(dest)])
            with (ROOT/'runs'/(Path(name).name+'-analysis.log')).open('wb') as f:subprocess.run(['bash','-c',cmd],cwd=CODE,stdout=f,stderr=subprocess.STDOUT,check=True)
            state['analyses'].append(str(dest));write(STATE,state)
        state.update(phase='awaiting_report_and_freeze',completed=True);write(STATE,state)
    except BaseException:
        import traceback
        state.update(phase='stopped_for_inspection',error=traceback.format_exc());write(STATE,state);raise

if __name__=='__main__':
    with (ROOT/'runs/a2wz1-physical-rand10k.pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);main()
