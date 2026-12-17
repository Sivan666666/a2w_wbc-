"""Offline completed-budget, model and actual-property audit; no simulation."""
import os, sys, json, hashlib
from pathlib import Path
assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
import numpy as np
import torch
torch.set_num_threads(2)
ROOT = Path('/data/zyf/unifp')

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8388608), b''): h.update(b)
    return h.hexdigest()

def read(p): return json.loads(Path(p).read_text())

def main():
    out = Path(sys.argv[1]); out.mkdir(exist_ok=False)
    state = read(ROOT/'runs/a2wz1-physical-rand10k-pipeline.json')
    assert state['completed'] and len(state['evaluations']) == len(state['analyses']) == 15
    train = Path(state['training_run'])
    rows = [json.loads(line) for line in (train/'training.jsonl').read_text().splitlines()]
    assert [r['update'] for r in rows] == list(range(1,10001))
    assert all(r['finite_model_gradients_losses_and_both_optimizers'] for r in rows)
    assert all(r['samples'] == r['update']*98304 and r['global_steps'] == 24*r['update']+1 for r in rows)
    assert all(r['policy_steps'] == r['estimator_steps'] == 20 for r in rows)
    assert all(r['nonzero_force_rows'] == r['nonzero_force_command_rows'] == 0 for r in rows[:8000])
    assert all(r['nonzero_force_rows'] > 0 and r['nonzero_force_command_rows'] > 0 and r['moving_command_rows'] > 0 for r in rows[8000:])
    checkpoint_records = {r['file']:r for r in map(json.loads,(train/'checkpoints.jsonl').read_text().splitlines())}
    models = []
    for iteration in (0,2000,4000,6000,8000,10000):
        p = train/('models/model_%d.pt'%iteration); digest = sha(p)
        assert checkpoint_records[str(p)]['sha256'] == digest
        cp = torch.load(p,map_location='cpu')
        assert cp['iter'] == iteration
        assert cp['training_state']['global_steps'] == 24*iteration+1
        assert cp['training_state']['tot_timesteps'] == 98304*iteration
        steps = {key:sorted(set(int(x['step']) for x in cp[key]['state'].values())) for key in ('optimizer_state_dict','estimator_optimizer_state_dict')}
        assert all(v == ([] if iteration == 0 else [iteration*20]) for v in steps.values())
        assert all(bool(torch.isfinite(v).all()) for v in cp['model_state_dict'].values())
        models.append(dict(iteration=iteration,path=str(p),sha256=digest,optimizer_steps=steps,training_state=cp['training_state']))
    distribution = []
    for p in [train]+[Path(v) for v in state['evaluations']]:
        actual = read(p/'randomization-samples.json')['samples']; values=[]
        for r in actual:
            i,j = r['base_index'],r['gripper_index']
            a,b = np.array(r['actual_mass']),np.array(r['nominal_mass'])
            ratios = a[[i,j]]/b[[i,j]]; com = np.array(r['actual_base_com'])-r['nominal_base_com']
            assert np.all((ratios>=.9-1e-6)&(ratios<=1.1+1e-6))
            assert np.all(np.abs(com)<np.array([.05,.05,.01])+1e-6)
            keep = np.ones(len(a),dtype=bool);keep[[i,j]]=False
            assert np.allclose(a[keep],b[keep],rtol=0,atol=1e-6)
            f = np.array(r['actual_shape_frictions'])
            assert np.all((f>=.5-1e-6)&(f<=1.2+1e-6)) and np.max(abs(f-r['requested_friction']))<1e-6
            values.append([*ratios,*com,r['requested_friction']])
        v=np.array(values)
        distribution.append(dict(run=p.name,n=len(v),minimum=v.min(0).tolist(),maximum=v.max(0).tolist(),mean=v.mean(0).tolist(),std=v.std(0).tolist(),quantiles=np.quantile(v,[.05,.5,.95],axis=0).tolist(),unique_actor_friction=len(np.unique(v[:,-1])),source_sha256=sha(p/'randomization-samples.json')))
    groups=[]
    for name,analysis in zip(state['evaluations'],state['analyses']):
        p=Path(name);cfg=read(p/'effective-config.json');result=read(p/'result.json')
        assert read(p/'status.json')['reason']=='completed' and result['passed']
        assert result['steps']==(4500 if cfg['sequence'] else 3000)
        assert cfg['checkpoint_sha256']==next(m['sha256'] for m in models if m['iteration']==cfg['model_iteration'])
        assert cfg['model_has_force_training']==(cfg['model_iteration']>8000)
        assert read(p/'summary.json')['model_unchanged']
        groups.append((cfg['model_iteration'],'sequence' if cfg['sequence'] else cfg['condition'],cfg['seed']))
    expected=[(i,c,1) for i in (2000,4000,6000,8000,10000) for c in ('noforce','force')]+[(10000,c,s) for c in ('noforce','force') for s in (2,3)]+[(10000,'sequence',1)]
    assert groups==expected
    result=dict(passed=True,scope='Offline execution self-check; independent review pending',updates=10000,online_samples=983040000,first_force_update=8001,models=models,groups=groups,actual_randomization=distribution,randomization_columns=['base_mass_ratio','gripper_mass_ratio','COM_x_m','COM_y_m','COM_z_m','friction'],max_short_loop_streak=max(r['short_loop_streak'] for r in rows),max_missing_motion_streak=max(r['missing_motion_streak'] for r in rows),training_failures=sum(r['failed'] for r in rows),training_endings=sum(r['ended'] for r in rows),source_sha256=sha(__file__),cuda_initialized=torch.cuda.is_initialized())
    assert not result['cuda_initialized']
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('models','actual_randomization')}))

if __name__=='__main__': main()
