#!/usr/bin/env python3
"""Authorized 10000→20000 continuation and only six new fixed-policy groups."""
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path
CODE=Path(__file__).resolve().parents[1];ROOT=CODE.parent;ID='unifp-cont20k-20261115'
SOURCE_BASE='89d8f921cb96f757dead08324c50663507b3b5ad'
INITIAL=ROOT/'deliveries/unifp-baseline10k-20261114/raw/runs/unifp-baseline10k-20261114-train-a2/train/Nov15_01-51-57_unifp-baseline10k-20261114-train-a2/model_10000.pt'
INITIAL_SHA='cfd9acaec2f894b2b328e681610cf937d88e0b17a843361a901014ad628ab49a'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['train','eval'],required=True)
    p.add_argument('--gpu',required=True);p.add_argument('--checkpoint',type=Path);args=p.parse_args()
    root=ROOT/'runs'/ID;root.mkdir(exist_ok=True)
    assert json.loads((root/'preparation.json').read_text())['status']=='PASS'
    path=root/'suite.json'
    data=json.loads(path.read_text()) if path.exists() else {'id':ID,'source_base':SOURCE_BASE,
        'initial_model':str(INITIAL),'initial_sha256':INITIAL_SHA,'initial_completed_updates':10000,
        'target_completed_updates':20000,'requested_new_updates':10000,'num_envs_train':4096,'train_seed':1,
        'eval_models':[20000],'eval_conditions':['noforce','force'],'eval_seeds':[1,2,3],
        'eval_envs':64,'eval_seconds':60,'eval_warmup_seconds':5,'wall_limit_seconds':None,
        'train_attempts':[],'eval_attempts':[],'eval_groups':{},'training_completed':False,
        'cumulative_train_gpu_seconds':0,'cumulative_eval_gpu_seconds':0,'logged_train_updates':0}
    assert data.get('state')!='completed','Scope already complete'
    def write():path.write_text(json.dumps(data,indent=2)+'\n')
    def launch(command,run,attempt,env,logname):
        attempt.update(command=command,run=str(run),started_at=time.time(),environment_overrides={k:v for k,v in env.items() if k.startswith('UNIFP_AUDIT_') or k.startswith('UNIFP_EVAL_')},
            execution_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=CODE,text=True).strip())
        write()
        with (root/logname).open('w') as out:
            result=subprocess.run(command,cwd=CODE,env=env,stdout=out,stderr=subprocess.STDOUT)
        status=json.loads((run/'status.json').read_text()) if (run/'status.json').exists() else {'reason':'admission_failed','wall_seconds':0,'exit_code':None}
        attempt.update(status=status,launcher_exit_code=result.returncode,ended_at=time.time());write()
        return result.returncode==0 and status['reason']=='completed'
    if args.stage=='train':
        assert not data['training_completed']
        cp=args.checkpoint.resolve(strict=True) if args.checkpoint else INITIAL
        if not data['train_attempts']:
            assert cp==INITIAL and sha(cp)==INITIAL_SHA
        else:
            assert cp==INITIAL or (ROOT/'runs') in cp.parents and cp.parts[len((ROOT/'runs').parts)].startswith(ID+'-train-a')
        import torch
        saved=torch.load(cp,map_location='cpu')
        assert saved.get('checkpoint_version')==2 and saved.get('history_complete') is True
        start=saved['iter'];assert 10000<=start<20000
        assert saved['training_state']['global_steps']==1+24*start
        n=len(data['train_attempts'])+1;run=ROOT/'runs'/(ID+'-train-a'+str(n));assert not run.exists()
        previous=data['train_attempts'][-1]['last_logged_completed_updates'] if data['train_attempts'] else 10000
        attempt={'start_completed_updates':start,'checkpoint':str(cp),'checkpoint_sha256':sha(cp),
            'requested_additional_updates':20000-start,'rollback_updates':max(0,previous-start),
            'repeat_range':[start+1,previous] if previous>start else None}
        data['train_attempts'].append(attempt);data['state']='training'
        command=[sys.executable,str(CODE/'bootstrap/launch.py'),'--run-id',run.name,'--gpu',args.gpu,
            '--num-envs','4096','--seed','1','--iterations',str(20000-start),'--max-seconds','0',
            '--baseline-audit','--tracking','swanlab','--resume-checkpoint',str(cp)]
        env=os.environ.copy();env['UNIFP_AUDIT_GROUP']=ID;env['UNIFP_AUDIT_BASE_COMMIT']=SOURCE_BASE
        ok=launch(command,run,attempt,env,'train-a%s-launcher.log'%n)
        rows=[]
        if (run/'training-metrics.jsonl').exists():rows=[json.loads(x) for x in (run/'training-metrics.jsonl').read_text().splitlines()]
        end=rows[-1]['completed_updates'] if rows else start
        attempt['last_logged_completed_updates']=end;attempt['logged_updates']=end-start
        data['logged_train_updates']+=end-start
        data['cumulative_train_gpu_seconds']+=attempt['status']['wall_seconds']
        if ok and end==20000:
            final=next((run/'train').glob('*/model_20000.pt'))
            data['training_completed']=True;data['final_model_20000']={'file':str(final),'sha256':sha(final)}
            data['state']='training_complete'
        else:data['state']='train_stopped'
        write();print(json.dumps(data,indent=2));sys.exit(0 if data['training_completed'] else 1)
    assert data['training_completed']
    assert json.loads((root/'training-verified.json').read_text())['status']=='PASS'
    cp=Path(data['final_model_20000']['file']);assert sha(cp)==data['final_model_20000']['sha256']
    data['state']='evaluating';write()
    for condition in ['noforce','force']:
        for seed in [1,2,3]:
            key='m20000-%s-s%s'%(condition,seed)
            if key in data['eval_groups']:continue
            n=1+sum(a['group']==key for a in data['eval_attempts']);run=ROOT/'runs'/(ID+'-'+key+'-a'+str(n));assert not run.exists()
            attempt={'group':key,'attempt':n};data['eval_attempts'].append(attempt)
            command=[sys.executable,str(CODE/'bootstrap/launch.py'),'--run-id',run.name,'--gpu',args.gpu,
                '--mode','eval','--num-envs','64','--seed',str(seed),'--eval-condition',condition,
                '--eval-seconds','60','--warmup-seconds','5','--max-seconds','0','--tracking','swanlab','--resume-checkpoint',str(cp)]
            env=os.environ.copy();env['UNIFP_EVAL_GROUP']=ID+'-evaluation';env['UNIFP_EVAL_MODEL_SHA256']=sha(cp)
            ok=launch(command,run,attempt,env,key+'-a%s-launcher.log'%n)
            data['cumulative_eval_gpu_seconds']+=attempt['status']['wall_seconds']
            if not ok or not (run/'metrics.json').is_file():
                data['state']='eval_stopped';write();print(json.dumps(data,indent=2));sys.exit(1)
            result=json.loads((run/'metrics.json').read_text());assert result['control_steps']==3000 and result['exposure']['samples_main']==176000
            data['eval_groups'][key]={'run':str(run),'model':20000,'condition':condition,'seed':seed,'metrics':str(run/'metrics.json')};write()
    assert len(data['eval_groups'])==6
    data['state']='completed';data['ended_at']=time.time();write();print(json.dumps(data,indent=2))
if __name__=='__main__':main()
