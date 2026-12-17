"""Offline NumPy reconstruction from actual pre-reset reward inputs and emitted terms."""
import os,sys,json,hashlib
from pathlib import Path
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import numpy as np
ROOT=Path('/data/zyf/unifp')
def read(p):return json.loads(Path(p).read_text())
def main():
 run=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=False)
 cfg=read(run/'effective-config.json');audit=read(run/'reward-physics-audit.json');names=read(run/'reward-term-order.json');w=audit['active_reward_scales'];dt=audit['control_dt'];h=audit['physics_dt']
 maps=cfg['mappings'];li=maps['legs'];wi=maps['wheels'];ar=maps['arm'];default=np.load(run/'environment.npz')['default_q'][0]
 props=cfg['actor_properties'][0]['dof'];lo=np.array(props['lower'],dtype=np.float32);hi=np.array(props['upper'],dtype=np.float32);eff=np.array(props['effort'],dtype=np.float32)
 maxerr={};count=0;bindings={}
 for path in sorted(run.glob('trace-*.npz')):
  bindings[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
  with np.load(path) as d:
   q=d['q'];dq=d['dq'];tau=d['torques'];g=d['projected_gravity'];act=d['actions'];last=d['last_actions'];diff=d['pre_substep_dq']-dq
   expected={'tracking_lin_vel':np.exp(-np.square(d['commands'][...,:2]-d['base_lin_vel'][...,:2]).sum(-1)/.25),'tracking_ang_vel':np.exp(-np.square(d['commands'][...,2]-d['base_ang_vel'][...,2])/.25),'base_height':np.exp(-abs(d['root'][...,2]-.48)/.02),'orientation':np.square(g[...,:2]).sum(-1),'lin_vel_z':np.square(d['base_lin_vel'][...,2]),'ang_vel_xy':np.square(d['base_ang_vel'][...,:2]).sum(-1),'torques':np.square(tau[...,li]).sum(-1),'leg_power':abs(tau[...,li]*dq[...,li]).sum(-1),'dof_acc':np.square(diff[...,li]/h).sum(-1),'wheel_acc':np.square(diff[...,wi]/h).sum(-1),'dof_acc_arm':np.square((d['last_control_dq'][...,ar]-dq[...,ar])/dt).sum(-1),'action_rate':np.square(act[...,:12]-last[...,:12]).sum(-1),'action_rate_wheel':np.square(act[...,12:16]-last[...,12:16]).sum(-1),'action_rate_arm':np.square(act[...,16:]-last[...,16:]).sum(-1),'dof_vel':np.square(dq[...,li]).sum(-1),'dof_vel_arm':np.square(dq[...,ar]).sum(-1)}
   for k,ids in [('hip',li[::3]),('thigh',li[1::3]),('calf',li[2::3])]:expected[k+'_torques_max']=np.square(abs(tau[...,ids]).max(-1))
   for k,ids in [('hip_deviation',li[::3]),('thigh_calf_deviation',[li[i] for i in (1,2,4,5,7,8,10,11)])]:expected[k]=abs(q[...,ids]-default[ids]).sum(-1)*(-g[...,2]>.7)
   for k,ids,fraction in [('dof_pos_limits',li,.9),('dof_pos_limits_arm',ar,.8)]:
    mid=(lo[ids]+hi[ids])*.5;half=(hi[ids]-lo[ids])*.5*fraction
    expected[k]=(np.maximum(mid-half-q[...,ids],0)+np.maximum(q[...,ids]-mid-half,0)).sum(-1)
   expected['torque_limits_arm']=np.maximum(abs(tau[...,ar])-eff[ar]*.9,0).sum(-1)
   for k,v in expected.items():
    actual=d['weighted_reward_terms'][...,names.index(k)];pred=v*w[k];err=float(abs(actual-pred).max());maxerr[k]=max(maxerr.get(k,0),err)
    assert np.allclose(actual,pred,rtol=2e-5,atol=2e-6),(path,k,err)
   count+=int(d['q'].shape[0]*d['q'].shape[1])
 events=[json.loads(x) for x in (run/'base-push-events.jsonl').read_text().splitlines()]
 assert len(events)>0 and all(e['common_step_counter']%cfg['recipe']['env']['domain_rand']['push_interval']==0 for e in events)
 result=dict(passed=True,scope='Actual pre-reset sampled training state vs emitted weighted rewards; not all environments/substeps',rows=count,trace_sha256=bindings,max_abs_weighted_error=maxerr,push_events=len(events),first_push=events[0],last_push=events[-1],source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
 (out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':main()
