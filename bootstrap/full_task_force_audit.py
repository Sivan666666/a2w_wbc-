"""CPU audit of the original force-course boundary using immutable saved data only."""
import os,sys,json,hashlib
from pathlib import Path
CODE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(CODE))
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import numpy as np
import torch
from bootstrap.eval_metrics import offset_target

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def main():
 run=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=False)
 coverage=run/'force-coverage.jsonl';data=coverage.read_bytes();data=data[:data.rfind(b'\n')+1]
 first_external=first_command=first_one_newton=None;pre_rows=0;max_force=0.;rows=0;last=None
 for line in data.splitlines():
  r=json.loads(line);rows+=1;last=r
  assert r['base_force_max']==0.
  if r['global_steps']<=192001:
   assert r['force_nonzero']==r['force_command_nonzero']==0 and r['max_abs_N']==0.;pre_rows+=1
  if r['force_nonzero'] and first_external is None:first_external=r
  if r['force_command_nonzero'] and first_command is None:first_command=r
  if r['max_abs_N']>=1 and first_one_newton is None:first_one_newton=r
  max_force=max(max_force,r['max_abs_N'])
 assert pre_rows==8000*24
 assert first_external['update']==first_command['update']==8001 and first_one_newton
 before=run/'trace-08000.npz';after=run/'trace-08200.npz';a=np.load(before);b=np.load(after)
 assert not np.any(a['force']) and not np.any(a['force_cmd'])
 assert b['update'].min()==8001 and b['update'].max()==8200
 assert np.isfinite(b['force']).all() and np.max(np.abs(b['force']))>1 and np.max(np.abs(b['force_cmd']))>1
 assert not np.any(b['base_force']) and np.all(b['kp']==200)
 assert np.max(np.abs(b['commands'][...,9:12]-b['force_cmd']))<1e-5
 predicted=offset_target(b['target'],b['force'],b['force_cmd'],b['yaw_quat'],b['kp'])
 error=float(np.max(np.abs(predicted-b['offset_target'])));assert error<1e-4
 norms=np.linalg.norm(b['force'],axis=-1);i,j=np.unravel_index(norms.argmax(),norms.shape)
 cp_path=run/'models/model_8000.pt';cp=torch.load(cp_path,map_location='cpu')
 assert cp['iter']==8000 and cp['training_state']['global_steps']==192001
 steps={name:sorted(set(int(v['step']) for v in cp[key]['state'].values())) for name,key in [('policy','optimizer_state_dict'),('estimator','estimator_optimizer_state_dict')]}
 assert steps['policy']==steps['estimator']==[160000]
 assert cp['recipe']['env']['commands']['force_start_step']==8000 and cp['recipe']['env']['env']['num_actions']==22
 result={'passed':True,'scope':'Training aggregate prefix and sampled raw tensors; not a fixed-policy evaluation or a performance pass',
  'coverage_file':str(coverage),'coverage_prefix_bytes':len(data),'coverage_prefix_sha256':hashlib.sha256(data).hexdigest(),'coverage_rows':rows,'last_record':last,
  'pre_course_records':pre_rows,'first_nonzero_external_record':first_external,'first_nonzero_command_record':first_command,'first_at_least_one_N_record':first_one_newton,
  'global_step_convention':'coverage counter is recorded after env.step increments; applied-step counter is one less',
  'maximum_recorded_abs_external_N':max_force,'base_external_force_max_N':0.,
  'sampled_raw_peak':{'update':int(b['update'][i]),'env_id':int(j),'external_world_N':b['force'][i,j].tolist(),'command_yaw_N':b['force_cmd'][i,j].tolist()},
  'sampled_nonzero_external_rows':int((norms>1e-6).sum()),'sampled_nonzero_command_rows':int((np.linalg.norm(b['force_cmd'],axis=-1)>1e-6).sum()),
  'force_offset_reconstruction_max_abs_error_m':error,'model8000_adam_steps':steps,'model8000_training_state':cp['training_state'],
  'source_files':{str(p):sha(p) for p in [before,after,cp_path]},'audit_source_sha256':sha(__file__),'cuda_initialized':torch.cuda.is_initialized()}
 assert not result['cuda_initialized'];(out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':main()
