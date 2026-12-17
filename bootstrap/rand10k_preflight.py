"""CPU semantic/difference checks for the three authorized randomization changes."""
import os,sys,json,ast,subprocess,hashlib,types
from pathlib import Path
CODE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(CODE))
BASE='7d8f273e0e7049af0113cb85f3823ada5c855b17'
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import isaacgym
import legged_gym.envs
from isaacgym import gymapi
import numpy as np,torch
from legged_gym.utils import class_to_dict
from legged_gym.envs.a2w.full_task_config import A2WFullCfg,A2WFullPPO
from legged_gym.envs.a2w.full_task import A2WFullTask

def original(path):return subprocess.check_output(['git','show',BASE+':'+path],cwd=CODE,text=True)
def diff(a,b,path=''):
 if isinstance(a,dict) and isinstance(b,dict):
  return sum((diff(a.get(k),b.get(k),path+'/'+k) for k in sorted(set(a)|set(b))),[])
 return [] if a==b else [{'path':path,'old':a,'new':b}]
def main():
 out=Path(sys.argv[1]);out.mkdir(exist_ok=False);torch.set_num_threads(2)
 ns={};exec(compile(original('legged_gym/envs/a2w/full_task_config.py'),'<baseline-config>','exec'),ns)
 before=class_to_dict(ns['A2WFullCfg']());after=class_to_dict(A2WFullCfg());changes=diff(before,after)
 allowed={'/domain_rand/friction_range','/domain_rand/mass_scale_range','/domain_rand/mass_randomization_mode','/domain_rand/added_com_range_x','/domain_rand/added_com_range_y','/domain_rand/added_com_range_z'}
 assert {r['path'] for r in changes}==allowed,changes
 assert not after['domain_rand']['randomize_leg_mass']
 ppo_diff=diff(class_to_dict(ns['A2WFullPPO']()),class_to_dict(A2WFullPPO()))
 assert {r['path'] for r in ppo_diff}=={'/runner/experiment_name','/runner/max_iterations'}
 immutable=['legged_gym/b2_gym_learn/ppo_cse_pf/actor_critic.py','legged_gym/b2_gym_learn/ppo_cse_pf/ppo.py','legged_gym/b2_gym_learn/ppo_cse_pf/rollout_storage.py','legged_gym/b2_gym_learn/ppo_cse_pf/on_policy_runner.py','legged_gym/envs/b2/legged_robot_b2z1_pos_force.py','legged_gym/envs/b2/b2z1_pos_force_config.py','resources/robots/a2wz1/urdf/a2wz1_stance.urdf','bootstrap/eval_metrics.py']
 for p in immutable:assert (CODE/p).read_text()==original(p),p
 # Reward, command, force, reset and observation methods remain identical.
 def methods(s):
  c=next(n for n in ast.parse(s).body if isinstance(n,ast.ClassDef) and n.name=='A2WFullTask')
  return {n.name:ast.dump(n,include_attributes=False) for n in c.body if isinstance(n,ast.FunctionDef)}
 a=methods(original('legged_gym/envs/a2w/full_task.py'));b=methods((CODE/'legged_gym/envs/a2w/full_task.py').read_text())
 assert {k for k in a if a[k]!=b[k]}=={'_create_envs','_process_rigid_body_props'}
 env=A2WFullTask.__new__(A2WFullTask);env.cfg=A2WFullCfg();env.robot_base_idx=0;env.gripper_idx=2
 np.random.seed(1);samples=[]
 for i in range(4096):
  props=[types.SimpleNamespace(mass=m,com=gymapi.Vec3(.01,.02,.03)) for m in [20.,2.,.2]]
  props,labels=env._process_rigid_body_props(props,i)
  assert abs(props[0].mass-20-labels[0])<1e-10 and abs(props[2].mass-.2-labels[4])<1e-10
  assert props[1].mass==2 and np.all(labels[5:]==0)
  samples.append([props[0].mass/20,props[2].mass/.2,*labels[1:4]])
 samples=np.array(samples);assert (samples[:,:2]>=.9).all() and (samples[:,:2]<=1.1).all()
 assert (np.abs(samples[:,2:4])<=.05).all() and (np.abs(samples[:,4])<=.01).all()
 np.savez_compressed(out/'synthetic-randomization.npz',samples=samples)
 result={'passed':True,'scope':'CPU config/unchanged-method and synthetic randomization checks, not simulation','baseline':BASE,'configuration_differences':changes,'metadata_budget_differences':ppo_diff,'sample_min':samples.min(0).tolist(),'sample_max':samples.max(0).tolist(),'sample_mean':samples.mean(0).tolist(),'unchanged_files':immutable,'cuda_initialized':torch.cuda.is_initialized()}
 assert not result['cuda_initialized'];(out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':main()
