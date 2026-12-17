"""Compare effective runtime recipes and verify prescribed force conditions from raw NPZ."""
import os,sys,json,hashlib
from pathlib import Path
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import numpy as np
ROOT=Path('/data/zyf/unifp')
def read(p):return json.loads(Path(p).read_text())
def diff(a,b,p=''):
    if isinstance(a,dict) and isinstance(b,dict):return sum((diff(a.get(k),b.get(k),p+'/'+k) for k in sorted(set(a)|set(b))),[])
    return [] if a==b else [{'path':p,'old':a,'new':b}]
def main():
    out=Path(sys.argv[1]);out.mkdir(exist_ok=False)
    state=read(ROOT/'runs/a2wz1-reward10k-pipeline.json');assert state['completed']
    old_path=ROOT/'deliveries/a2wz1-physical-rand10k-20261124/evidence/a2wz1-physical-rand10k-train-a01/effective-config.json'
    new_path=Path(state['training_run'])/'effective-config.json'
    old=read(old_path)['recipe'];new=read(new_path)['recipe'];changes=diff(old,new)
    allowed={'/baseline','/train/runner/experiment_name'}
    assert all(d['path'] in allowed or d['path'].startswith('/env/rewards/') for d in changes),changes
    for r in [Path(state['training_run'])]+[Path(x) for x in state['evaluations']]:
        audit=read(r/'reward-physics-audit.json');assert audit['passed'] and audit['ground']=='original rough trimesh' and audit['self_collisions']==0 and audit['push_robots']==(r==Path(state['training_run']))
        assert audit['unscaled_weights']==new['env']['rewards']['scales'] or audit['unscaled_weights']=={k:v for k,v in new['env']['rewards']['scales'].items() if v!=0}
    groups=[]
    for name,analysis in zip(state['evaluations'],state['analyses']):
        run=Path(name);cfg=read(run/'effective-config.json')
        expected=json.loads(json.dumps(new['env']));expected['env']['num_envs']=32 if cfg['sequence'] else 64;expected['seed']=cfg['seed'];expected['domain_rand']['push_robots']=False;expected['commands']['zero_vel_cmd_prob']=.3;expected['env']['teleop_mode']=cfg['sequence']
        assert cfg['env']==expected,diff(expected,cfg['env'])
        nonzero=commands=base=before=0;first=None;last=-1
        for path in sorted(run.glob('raw-*.npz')):
            with np.load(path) as data:
                assert int(data['step'][0])==last+1;last=int(data['step'][-1])
                mask=np.linalg.norm(data['force'],axis=-1)>1e-6
                nonzero+=int(mask.sum());commands+=int((np.linalg.norm(data['force_cmd'],axis=-1)>1e-6).sum())
                base+=int(np.count_nonzero(data['base_force']))
                if mask.any() and first is None:first=float(data['time'][np.nonzero(mask)[0][0]])
                if cfg['sequence']:
                    before+=int(mask[data['time']<45].sum())
                    assert not np.any(data['force_cmd'][data['time']<45])
        assert base==0 and last+1==cfg['steps']
        if cfg['sequence']:assert before==0 and first>=45 and nonzero>0 and commands>0
        elif cfg['condition']=='noforce':assert nonzero==commands==0
        else:assert nonzero>0 and commands>0
        summary=read(Path(analysis)/'summary.json')
        groups.append({'run':run.name,'model_iteration':cfg['model_iteration'],'condition':cfg['condition'],'sequence':cfg['sequence'],'first_nonzero_external_seconds':first,'all_raw_nonzero_external_rows':nonzero,'all_raw_nonzero_command_rows':commands,'base_nonzero_values':base,'contract_checks':summary['independent_contract_checks'],'raw_bindings':str(Path(analysis)/'bindings.json')})
    result={'passed':True,'scope':'CPU comparison of actual runtime recipes and complete raw force arrays; no new simulation','runtime_recipe_differences':changes,'groups':groups,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'passed':True,'groups':len(groups),'recipe_difference_paths':[d['path'] for d in changes]}))
if __name__=='__main__':main()
