"""Check completed real stages in the parent process before allowing another PPO step."""
import json, hashlib, math
from pathlib import Path
import numpy as np
import torch

def read(p):
    return json.loads(p.read_text())

def check_stage(path, digest, iteration, schedule=None):
    status, summary = read(path/'status.json'), read(path/'summary.json')
    assert read(path/'job_exit.json')['exit_code']==0 and status['stage']=='complete'
    assert status['completed_updates']==iteration and summary['finite']
    assert summary['checkpoint_sha256']==digest and summary['num_envs']==392 and summary['steps']==1500
    def arrays(name):
        with np.load(path/name,allow_pickle=False) as z:
            items={k:z[k] for k in z.files}
        assert all(x.shape[:2]==(1500,392) and np.isfinite(x).all() for x in items.values())
        return items
    d=arrays('trace.npz')
    c=arrays('estimator_components.npz')
    assert d['arm_joint_error_deg'].shape==(1500,392,7)
    assert all(c[k].shape==(1500,392,3) for k in ['F_phy_base','F_neural_base','F_fused_base','F_truth_base'])
    real=np.linalg.norm(c['F_truth_base'],axis=-1)>.01
    valid=c['valid'].reshape(1500,392).astype(bool)
    force=np.linalg.norm(c['F_fused_base']-c['F_truth_base'],axis=-1)
    pos,angle,ok=d['ee_cm'],d['ee_deg'],d['target_valid'].astype(bool)
    failures=(d['base_contact']|d['bad_orientation']).any(axis=0)
    assert c['joint_weights'].shape==(1500,392,7)
    assert np.allclose(c['joint_weights'].mean(-1),1.,atol=1.e-5)
    uniform=np.linalg.norm(c['F_uniform_base']-c['F_truth_base'],axis=-1)
    assert (valid&real).any() and (valid&~real).any() and ok.any()
    def stat(x):
        return dict(mean=float(x.mean()),p95=float(np.percentile(x,95)),rmse=float(np.sqrt(np.mean(x*x))))
    m=dict(protocol=summary['protocol'],failed_envs=int(failures.sum()),resets=int(d['terminated'].sum()),
           uniform_active_N=stat(uniform[valid&real]),uniform_free_N=stat(uniform[valid&~real]),weight_std=float(c['joint_weights'][valid].std(-1).mean()),force_all_N=stat(force),force_active_N=stat(force[valid&real]),force_free_N=stat(force[valid&~real]),
           force_steady_N=stat(force[750:1050][(valid&real)[750:1050]]),warmup_steps=int((~valid).sum()))
    for label,col in [('forward',0),('backward',0),('turn',2)]:
        ids=[4*i+j for i,k in enumerate(summary['cases']) if k['case'].split('/')[-1].replace('disturbed_','')==label for j in range(4)]
        assert len(ids)==56
        cmd=d['velocity_command'][600:,ids,col]; actual=d['velocity'][600:,ids,col]
        m[label]=dict(command=float(cmd.mean()),actual=float(actual.mean()),mae=float(np.abs(cmd-actual).mean()))
    def ee(p,a):
        return dict(cm=stat(p),deg=stat(a),joint_fraction=float(((p<=1)&(a<=2)).mean()))
    m['clean']=ee(pos[ok&~real],angle[ok&~real])
    m['loaded']=ee(pos[ok&real],angle[ok&real])
    if schedule is not None:
        assert 'random_ee_v1' in summary['protocol']
        m['schedule_sha256']=hashlib.sha256(schedule.read_bytes()).hexdigest()
        with np.load(schedule) as s:
            age=s['age'][:,s['index']]
        end,env=np.where((age==0)&(np.arange(1500)[:,None]>0))
        assert len(end)==2746 and (age[end-1,env]>=149).all()
        t=end[:,None]+np.arange(-50,0); j=env[:,None]
        use=ok[t,j].all(1)
        assert use.any()
        for key,mask in [('last_second',use),('held_load_last_second',use&real[t,j].all(1)),('no_load_last_second',use&(~real[t,j]).all(1))]:
            if not mask.any():continue
            p=pos[t,j][mask];a=angle[t,j][mask]
            m[key]=dict(**ee(p,a),windows=int(mask.sum()),continuous_fraction=float(((p<=1)&(a<=2)).all(1).mean()))
            m[key]['continuous_2cm_3deg_fraction'] = float(((p <= 2) & (a <= 3)).all(1).mean())
        held = use & real[t,j].all(1) & valid[t,j].all(1)
        m['force_mean_N'] = dict(
            steady=float(force[t,j][held].mean()) if held.any() else None,
            active=m['force_active_N']['mean'], free=m['force_free_N']['mean'])
    return m

def check_model(cp,iteration,loss):
    def finite(x):
        if torch.is_tensor(x):return bool(torch.isfinite(x).all())
        if isinstance(x,dict):return all(finite(v) for v in x.values())
        if isinstance(x,(list,tuple)):return all(finite(v) for v in x)
        return not isinstance(x,float) or math.isfinite(x)
    assert finite(loss)
    obj=torch.load(cp,map_location='cpu',weights_only=False)
    assert obj['iteration']==iteration and list(obj['dimensions'])==[850,312,23]
    assert obj['model'] and finite(obj['model'])
    for key in ['optimizer','critic_optimizer']:
        assert obj[key]['state'] and finite(obj[key])
