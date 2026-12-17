#!/usr/bin/env python3
"""Twelve authorized groups, one child at a time; preserve and retry infrastructure interruptions."""
import argparse,json,subprocess,sys,time
from pathlib import Path
CODE=Path(__file__).resolve().parents[1];ROOT=CODE.parent
ID='unifp-fixed-eval-20261115'
BASE=ROOT/'deliveries/unifp-baseline10k-20261114/raw/runs/unifp-baseline10k-20261114-train-a2/train/Nov15_01-51-57_unifp-baseline10k-20261114-train-a2'

def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',required=True);args=p.parse_args()
    root=ROOT/'runs'/ID;root.mkdir(exist_ok=True)
    assert json.loads((root/'cpu-metrics.json').read_text())['status']=='PASS'
    index=root/'suite.json'
    data=json.loads(index.read_text()) if index.exists() else {'id':ID,'groups':{},'attempts':[],
        'authorized_groups':12,'envs_per_group':64,'simulation_seconds':60,'warmup_seconds':5,
        'seeds':[1,2,3],'models':[8000,10000],'conditions':['noforce','force'],
        'wall_limit_seconds':None,'cumulative_gpu_child_seconds':0,
        'protocol':'User-confirmed unified commands p(stop)=0.3; no base velocity kicks; original remaining randomization and gripper force recipe',
        'source_base':'489790b0bf919053ba7dab899ed36d2d9f409591'}
    assert data.get('state')!='completed','Evaluation already complete; no additional groups authorized'
    data['state']='running'
    def write():index.write_text(json.dumps(data,indent=2)+'\n')
    write()
    for condition in ['noforce','force']:
        for seed in [1,2,3]:
            for model in [8000,10000]:
                key='m%s-%s-s%s'%(model,condition,seed)
                if key in data['groups']:continue
                attempt_n=1+sum(a['group']==key for a in data['attempts'])
                run=ROOT/'runs'/(ID+'-'+key+'-a'+str(attempt_n))
                assert not run.exists()
                command=[sys.executable,str(CODE/'bootstrap/launch.py'),'--run-id',run.name,'--gpu',args.gpu,
                    '--mode','eval','--num-envs','64','--seed',str(seed),'--eval-condition',condition,
                    '--eval-seconds','60','--warmup-seconds','5','--max-seconds','0','--tracking','swanlab',
                    '--resume-checkpoint',str(BASE/('model_%d.pt'%model))]
                attempt={'group':key,'attempt':attempt_n,'run':str(run),'command':command,'started_at':time.time(),
                         'head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=CODE,text=True).strip()}
                data['attempts'].append(attempt);write()
                with (root/(key+'-a%s-launcher.log'%attempt_n)).open('w') as log:
                    result=subprocess.run(command,cwd=CODE,stdout=log,stderr=subprocess.STDOUT)
                status=json.loads((run/'status.json').read_text()) if (run/'status.json').exists() else {
                    'reason':'admission_failed','exit_code':None,'wall_seconds':0}
                attempt.update(status=status,launcher_exit_code=result.returncode,ended_at=time.time())
                data['cumulative_gpu_child_seconds']+=status['wall_seconds']
                if result.returncode or status['reason']!='completed' or not (run/'metrics.json').is_file():
                    data['state']='stopped';write();print(json.dumps(data,indent=2));sys.exit(1)
                metrics=json.loads((run/'metrics.json').read_text())
                assert metrics['status']=='completed' and metrics['control_steps']==3000
                assert metrics['exposure']['samples_main']==176000
                data['groups'][key]={'run':str(run),'metrics':str(run/'metrics.json'),'model':model,
                                     'condition':condition,'seed':seed,'successful_attempt':attempt_n}
                write()
    assert len(data['groups'])==12
    data['state']='completed';data['ended_at']=time.time();write()
    print(json.dumps(data,indent=2))
if __name__=='__main__':main()
