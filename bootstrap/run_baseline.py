#!/usr/bin/env python3
"""Run one attempt of the authorized first baseline; no automatic retries."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
CODE=Path(__file__).resolve().parents[1]
ROOT=CODE.parent
ID='unifp-baseline10k-20261114'

def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',required=True)
    p.add_argument('--resume-checkpoint',type=Path)
    args=p.parse_args()
    suite=ROOT/'runs'/ID
    assert json.loads((suite/'cpu-hooks-a1/verification.json').read_text())['status']=='PASS'
    path=suite/'suite.json'
    data=json.loads(path.read_text()) if path.exists() else {
        'base_head':'ef13644aea3452151278c820b598e367d391b0ea',
        'target_completed_updates':10000,'num_envs':4096,'seed':1,
        'wall_budget':'No wall-clock quota supplied; stop at 10000 retained completed updates or a stop condition',
        'tracking':'SwanLab cloud (user replaced W&B)',
        'attempts':[],'cumulative_gpu_child_seconds':0,'cumulative_executed_updates':0}
    assert data.get('state')!='completed'
    start=0
    if args.resume_checkpoint:
        import torch
        cp=args.resume_checkpoint.resolve(strict=True)
        assert (ROOT/'runs') in cp.parents and cp.parts[len((ROOT/'runs').parts)].startswith(ID+'-train-a')
        saved=torch.load(cp,map_location='cpu')
        assert saved.get('checkpoint_version')==2 and saved.get('history_complete') is True
        start=saved['iter']
    else:
        assert not data['attempts'],'Further attempt must explicitly restore a current-suite checkpoint'
    count=10000-start
    assert count>0
    number=len(data['attempts'])+1
    run=ROOT/'runs'/(ID+'-train-a'+str(number))
    assert not run.exists()
    command=[sys.executable,str(CODE/'bootstrap/launch.py'),'--run-id',run.name,'--gpu',args.gpu,
             '--num-envs','4096','--seed','1','--iterations',str(count),'--max-seconds','0',
             '--baseline-audit','--tracking','swanlab']
    if args.resume_checkpoint:command+=['--resume-checkpoint',str(args.resume_checkpoint)]
    previous=data['attempts'][-1]['last_completed_updates'] if data['attempts'] else 0
    attempt={'run':str(run),'command':command,'started_at':time.time(),'start_completed_updates':start,
             'requested_additional_updates':count,'rollback_updates':max(0,previous-start),
             'repeated_update_range':[start+1,previous] if previous>start else None,
             'execution_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=CODE,text=True).strip()}
    data['attempts'].append(attempt);data['state']='running'
    def write():path.write_text(json.dumps(data,indent=2)+'\n')
    write()
    try:
        with (suite/('launcher-a%s.log'%number)).open('w') as log:
            result=subprocess.run(command,cwd=CODE,stdout=log,stderr=subprocess.STDOUT)
        status=json.loads((run/'status.json').read_text()) if (run/'status.json').exists() else {
            'reason':'admission_failed','wall_seconds':0,'exit_code':None}
        rows=[]
        metrics=run/'training-metrics.jsonl'
        if metrics.exists():
            for line in metrics.read_text().splitlines():
                rows.append(json.loads(line))
        end=rows[-1]['completed_updates'] if rows else start
        anomaly=run/'nonfinite.json'
        if anomaly.exists():end=max(end,json.loads(anomaly.read_text())['update'])
        attempt.update(status=status,launcher_exit_code=result.returncode,
                       last_completed_updates=end,executed_updates=end-start,ended_at=time.time())
        data['cumulative_gpu_child_seconds']+=status['wall_seconds']
        data['cumulative_executed_updates']+=end-start
        data['retained_live_completed_updates']=end
        data['cumulative_executed_samples']=data['cumulative_executed_updates']*4096*24
        data['state']='completed' if status['reason']=='completed' and end==10000 else 'stopped'
        write()
        if data['state']!='completed':sys.exit(1)
    except BaseException as exc:
        if data['state']=='running':
            data['state']='orchestrator_error';data['exception_type']=type(exc).__name__;write()
        raise
    finally:
        print(json.dumps(data,indent=2))
if __name__=='__main__':main()
