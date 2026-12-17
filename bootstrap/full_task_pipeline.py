#!/usr/bin/env python3
"""One bounded task: monitor/resume resource yields, then exactly six evals and one sequence."""
import sys,os,json,time,subprocess,fcntl,shlex
from pathlib import Path
CODE=Path(__file__).resolve().parents[1];ROOT=CODE.parent
sys.path.insert(0,str(CODE))
from bootstrap.full_task_train import write
TRAIN=ROOT/'code-unifp-full20k-20261123'
STATE=ROOT/'runs/a2wz1-unifp-full20k-pipeline.json'

def wait_status(run):
 while not (run/'status.json').exists():
  time.sleep(10)
 return json.loads((run/'status.json').read_text())

def candidates():
 text=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
 rows=[]
 for line in text.splitlines():
  uuid,mem,util=[x.strip() for x in line.split(',')]
  if int(mem)<1024 and int(util)<10:rows.append((int(mem),int(util),uuid))
 return [r[2] for r in sorted(rows)]

def launch(mode,base,seed=1,condition=None,checkpoint=None):
 attempt=0
 while True:
  for gpu in candidates():
   attempt+=1;run_id=base+'-a%02d'%attempt;run=ROOT/'runs'/run_id
   assert not run.exists() and not (ROOT/'runs'/(run_id+'.driver.log')).exists()
   command=['python3','-u',str((TRAIN if mode=='train' else CODE)/'bootstrap/full_task_launch.py'),'--run-id',run_id,'--mode',mode,'--seed',str(seed),'--gpu',gpu]
   if condition:command+=['--condition',condition]
   if checkpoint:command+=['--checkpoint',str(checkpoint)]
   state['active_run']=str(run);state['active_mode']=mode;state['last_command']=command;write(STATE,state)
   with (ROOT/'runs'/(run_id+'.driver.log')).open('wb') as f:
    result=subprocess.run(command,cwd=TRAIN if mode=='train' else CODE,stdout=f,stderr=subprocess.STDOUT)
   if not (run/'status.json').exists():
    # No admitted child. Keep driver and resource samples, then wait for a stable slot.
    state['admission_failures'].append({'run_id':run_id,'exit_code':result.returncode});write(STATE,state)
    continue
   status=json.loads((run/'status.json').read_text());state['attempts'].append({'run':str(run),'mode':mode,'status':status});write(STATE,state)
   if status['reason']=='resource_yield':
    if mode=='train':
     for file in [run/'models/last_complete.pt',run/'models/model_0.pt']:
      if file.exists():checkpoint=file;break
    continue
   if status['reason']!='completed':raise RuntimeError('Task stopped: '+str(run)+' '+json.dumps(status))
   return run
  time.sleep(30)

def main():
 global state
 assert not STATE.exists(),'Use a new orchestration state after inspecting an earlier attempt'
 state={'scope':'20000 updates from scratch +6 original protocol evals +1 fixed90s sequence; no extra conditions','initial_training_run':str(ROOT/'runs/a2wz1-unifp-full20k-train-07'),'attempts':[],'admission_failures':[],'evaluations':[],'analyses':[],'phase':'training','completed':False}
 write(STATE,state)
 try:
  training=ROOT/'runs/a2wz1-unifp-full20k-train-07';status=wait_status(training)
  state['attempts'].append({'run':str(training),'mode':'train','status':status})
  if status['reason']=='resource_yield':
   cp=training/'models/last_complete.pt'
   if not cp.exists():cp=training/'models/model_0.pt'
   training=launch('train','a2wz1-unifp-full20k-train-resource-resume',checkpoint=cp)
  elif status['reason']!='completed':raise RuntimeError('Training stopped: '+json.dumps(status))
  result=json.loads((training/'result.json').read_text());assert result['passed'] and result['completed_updates']==20000
  model=training/'models/model_20000.pt';assert model.exists()
  state['final_training_run']=str(training);state['model']=str(model);state['phase']='evaluation';write(STATE,state)
  for condition in ('noforce','force'):
   for seed in (1,2,3):
    run=launch('eval','a2wz1-unifp-full20k-eval-'+condition+'-s%d'%seed,seed,condition,model)
    state['evaluations'].append(str(run));write(STATE,state)
  run=launch('sequence','a2wz1-unifp-full20k-sequence90',1,None,model);state['evaluations'].append(str(run));state['phase']='analysis';write(STATE,state)
  for name in state['evaluations']:
   output=ROOT/'runs'/(Path(name).name+'-analysis');cmd='source '+shlex.quote(str(CODE/'bootstrap/activate.sh'))+' && '+shlex.join([str(ROOT/'envs/unifp/bin/python'),'-B',str(CODE/'bootstrap/full_task_analysis.py'),name,str(output)])
   with (ROOT/'runs'/(Path(name).name+'-analysis.log')).open('wb') as f:subprocess.run(['bash','-c',cmd],cwd=CODE,stdout=f,stderr=subprocess.STDOUT,check=True)
   state['analyses'].append(str(output));write(STATE,state)
  state['phase']='awaiting_report_and_freeze';state['completed']=True;write(STATE,state)
 except BaseException:
  import traceback
  state['phase']='stopped_for_inspection';state['error']=traceback.format_exc();write(STATE,state);raise
if __name__=='__main__':
 with (ROOT/'runs/a2wz1-unifp-full20k.pipeline.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);main()
