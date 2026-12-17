#!/usr/bin/env python3
"""One authorized 128-env seed=1 2+2 short test, at most 600 GPU-child seconds."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

CODE=Path(__file__).resolve().parents[1]
ROOT=CODE.parent

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--suite-id',required=True)
    parser.add_argument('--gpu',required=True)
    args=parser.parse_args()
    suite=ROOT/'runs'/args.suite_id
    # CPU regression must already be complete; no repeat or retry hidden here.
    assert json.loads((suite/'cpu-a1/verification.json').read_text())['status']=='PASS'
    record=suite/'suite.json'
    assert not record.exists()
    data={'head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=CODE,text=True).strip(),
          'gpu_child_budget_seconds':600,'cumulative_gpu_child_seconds':0,'attempts':[],
          'commands':[], 'state':'running','started_at':time.time()}
    def write():
        record.write_text(json.dumps(data,indent=2)+'\n')
    write()
    checkpoint=None
    try:
        for phase in ['train2','resume2']:
            run_id=args.suite_id+'-'+phase+'-a1'
            run=ROOT/'runs'/run_id
            # Reserve stop/cleanup overhead within the cumulative allocation.
            remaining=int(600-data['cumulative_gpu_child_seconds']-20)
            if remaining <= 0:
                raise RuntimeError('GPU cumulative budget exhausted')
            command=[sys.executable,str(CODE/'bootstrap/launch.py'),'--run-id',run_id,
                     '--gpu',args.gpu,'--num-envs','128','--seed','1','--iterations','2',
                     '--max-seconds',str(remaining)]
            if checkpoint:
                command+=['--resume-checkpoint',str(checkpoint)]
            data['commands'].append(command);write()
            with (suite/(phase+'-launcher.log')).open('w') as log:
                result=subprocess.run(command,cwd=CODE,stdout=log,stderr=subprocess.STDOUT)
            status=json.loads((run/'status.json').read_text()) if (run/'status.json').exists() else {'reason':'admission_failed','wall_seconds':0}
            data['attempts'].append({'phase':phase,'run':str(run),'launcher_exit_code':result.returncode,**status})
            data['cumulative_gpu_child_seconds']+=status['wall_seconds'];write()
            if result.returncode or status['reason']!='completed':
                raise RuntimeError('Short test stopped: '+status['reason'])
            assert data['cumulative_gpu_child_seconds']<=600
            if phase=='train2':
                checkpoint=next((run/'train').glob('*/model_2.pt'))
        command=[sys.executable,str(CODE/'bootstrap/verify_resume.py'),'--output',str(suite/'gpu-verification'),
                 '--gpu-runs',str(ROOT/'runs'/(args.suite_id+'-train2-a1')),
                 str(ROOT/'runs'/(args.suite_id+'-resume2-a1'))]
        data['commands'].append(command);write()
        with (suite/'gpu-verification.log').open('w') as log:
            subprocess.run(command,cwd=CODE,stdout=log,stderr=subprocess.STDOUT,check=True)
        data['state']='completed'
    except BaseException as exc:
        data['state']='stopped';data['error']=repr(exc)
        raise
    finally:
        data['ended_at']=time.time();write()
        print(json.dumps(data,indent=2))

if __name__=='__main__':
    main()
