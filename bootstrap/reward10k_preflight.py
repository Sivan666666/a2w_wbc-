"""CPU-only reward equivalence, retained contract and source checks."""
import os,sys,json,ast,subprocess,types
from pathlib import Path
CODE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(CODE))
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import isaacgym
import legged_gym.envs
import torch
from legged_gym.envs.a2w.full_task import A2WFullTask
from legged_gym.envs.a2w.full_task_config import A2WFullCfg,A2WFullPPO,ACTION_NAMES
from legged_gym.utils import class_to_dict
from bootstrap.full_task_train import write
BASE='d94aecd'
def main():
 out=Path(sys.argv[1]);out.mkdir(exist_ok=False);torch.set_num_threads(2)
 for f in CODE.rglob('*.py'):ast.parse(f.read_text())
 cfg=A2WFullCfg();assert cfg.terrain.mesh_type=='trimesh' and cfg.domain_rand.push_robots and cfg.asset.self_collisions==0
 assert cfg.commands.force_start_step==8000 and cfg.env.num_actions==22
 immutable=['legged_gym/b2_gym_learn/ppo_cse_pf/'+n+'.py' for n in ('actor_critic','ppo','rollout_storage','on_policy_runner')]+['legged_gym/envs/b2/legged_robot_b2z1_pos_force.py','legged_gym/envs/b2/b2z1_pos_force_config.py','resources/robots/a2wz1/urdf/a2wz1_stance.urdf','legged_gym/robots/a2wz1_collision.py','bootstrap/eval_metrics.py']
 for n in immutable:assert (CODE/n).read_bytes()==subprocess.check_output(['git','show',BASE+':'+n],cwd=CODE),n
 before={};exec(compile(subprocess.check_output(['git','show',BASE+':legged_gym/envs/a2w/full_task_config.py'],cwd=CODE),'<baseline>','exec'),before)
 a=class_to_dict(before['A2WFullCfg']());b=class_to_dict(cfg)
 def diff(x,y,p=''):
  if isinstance(x,dict) and isinstance(y,dict):return sum((diff(x.get(k),y.get(k),p+'/'+k) for k in sorted(set(x)|set(y))),[])
  return [] if x==y else [dict(path=p,old=x,new=y)]
 changes=diff(a,b)
 assert all(r['path'].startswith('/rewards/') for r in changes),changes
 e=A2WFullTask.__new__(A2WFullTask);e.cfg=cfg;e.device='cpu';e.dof_names=list(reversed(ACTION_NAMES+('jointGripper',)));e._map_joints();e.dt=.02;e.sim_params=types.SimpleNamespace(dt=.005)
 torch.manual_seed(7);n=11;e.num_envs=n
 e.dof_pos=torch.randn(n,23);e.default_dof_pos=torch.randn(1,23);e.dof_vel=torch.randn(n,23);e.last_dof_vel=torch.randn(n,23);e.pre_substep_dof_vel=torch.randn(n,23);e.torques=torch.randn(n,23)*20
 e.hard_lower=torch.full((23,),-1.);e.hard_upper=torch.full((23,),1.);e.dof_pos_limits=torch.tensor([[-.8,.8]]*23);e.torque_limits=torch.ones(23)*30
 e.projected_gravity=torch.randn(n,3);e.commands=torch.randn(n,15);e.base_lin_vel=torch.randn(n,3);e.base_ang_vel=torch.randn(n,3);e.root_states=torch.randn(n,13);e.actions=torch.randn(n,22);e.last_actions=torch.randn(n,22)
 # Execute verbatim archived external reward function AST, providing only its data API.
 tree=ast.parse((CODE/'external/training-reference-e7b0ed8/mdp-rewards.py').read_text())
 funcs=[v for v in tree.body if isinstance(v,ast.FunctionDef)]
 ns={'torch':torch,'SceneEntityCfg':lambda *a,**k:types.SimpleNamespace(name="robot",joint_ids=slice(None))}
 exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)]+funcs,type_ignores=[])),'<external-rewards>','exec'),ns)
 data=types.SimpleNamespace(root_lin_vel_b=e.base_lin_vel,root_ang_vel_b=e.base_ang_vel,root_pos_w=e.root_states[:,:3],projected_gravity_b=e.projected_gravity,joint_pos=e.dof_pos,default_joint_pos=e.default_dof_pos,applied_torque=e.torques,joint_vel=e.dof_vel,joint_acc=(e.dof_vel-e.pre_substep_dof_vel)/.005,soft_joint_pos_limits=torch.tensor([[[-.9,.9]]*23]).repeat(n,1,1))
 asset=types.SimpleNamespace(data=data,find_joints=lambda names:(getattr(e,names),None))
 env=types.SimpleNamespace(scene={'robot':asset},command_manager=types.SimpleNamespace(get_command=lambda name:e.commands),action_manager=types.SimpleNamespace(action=e.actions,prev_action=e.last_actions))
 checks=[]
 pairs=[('tracking_lin_vel','track_lin_vel_xy_exp',dict(std=.5,command_name='base')),('tracking_ang_vel','track_ang_vel_z_exp',dict(std=.5,command_name='base')),('base_height','base_height_tracking',dict(target_height=.48,std=.02)),('orientation','flat_orientation_l2',{}),('lin_vel_z','lin_vel_z_l2',{}),('ang_vel_xy','ang_vel_xy_l2',{})]
 for local,external,kwargs in pairs:
  torch.testing.assert_close(getattr(e,'_reward_'+local)(),ns[external](env,**kwargs));checks.append(local)
 for local,external,indices in [('torques','joint_torques_l2',e.li),('leg_power','joint_power',e.li),('dof_acc','joint_acc_l2',e.li),('wheel_acc','joint_acc_l2',e.wi),('hip_deviation','joint_deviation_l1',e.li[::3]),('thigh_calf_deviation','joint_deviation_l1',e.li[[1,2,4,5,7,8,10,11]]),('dof_pos_limits','joint_pos_limits',e.li)]:
  ac=types.SimpleNamespace(name='robot',joint_ids=indices);torch.testing.assert_close(getattr(e,'_reward_'+local)(),ns[external](env,asset_cfg=ac));checks.append(local)
 for local,inds in [('hip',e.li[::3]),('thigh',e.li[1::3]),('calf',e.li[2::3])]:
  e.test_indices=inds;torch.testing.assert_close(getattr(e,'_reward_'+local+'_torques_max')(),ns['joint_torques_max'](env,'test_indices'));checks.append(local+'_torques_max')
 # Exact preserved arm and remaining old reward implementations.
 oldns={'__name__':'legged_gym.envs.a2w.baseline'};exec(compile(subprocess.check_output(['git','show',BASE+':legged_gym/envs/a2w/full_task.py'],cwd=CODE),'<old-env>','exec'),oldns)
 Old=oldns['A2WFullTask']
 def methods(text):
  c=next(x for x in ast.parse(text).body if isinstance(x,ast.ClassDef) and x.name=='A2WFullTask')
  return {x.name:ast.dump(x,include_attributes=False) for x in c.body if isinstance(x,ast.FunctionDef)}
 old_methods=methods(subprocess.check_output(['git','show',BASE+':legged_gym/envs/a2w/full_task.py'],cwd=CODE,text=True));new_methods=methods((CODE/'legged_gym/envs/a2w/full_task.py').read_text())
 for name in ('create_sim','_create_envs','_reset_dofs','compute_observations','_process_rigid_body_props','_process_dof_props'):
  assert old_methods[name]==new_methods[name],name

 for name in ('dof_acc_arm','dof_vel_arm','action_rate_arm','dof_vel'):
  torch.testing.assert_close(getattr(e,'_reward_'+name)(),getattr(Old,'_reward_'+name)(e));checks.append('retained_'+name)
 total=cfg.rewards.scales.action_rate*e._reward_action_rate()+cfg.rewards.scales.action_rate_wheel*e._reward_action_rate_wheel()+cfg.rewards.scales.action_rate_arm*e._reward_action_rate_arm()
 torch.testing.assert_close(total,-.01*(e.actions[:,:16]-e.last_actions[:,:16]).square().sum(1)-.045*(e.actions[:,16:]-e.last_actions[:,16:]).square().sum(1))
 assert not torch.cuda.is_initialized()
 write(out/'result.json',dict(passed=True,scope='CPU synthetic reward equivalence and immutable-source checks; no simulation',checks=checks,configuration_differences=changes,unchanged_files=immutable,python=sys.executable,environment_module=sys.modules[A2WFullTask.__module__].__file__,cuda_initialized=False));print('PASS',len(checks),'reward checks')
if __name__=='__main__':main()
