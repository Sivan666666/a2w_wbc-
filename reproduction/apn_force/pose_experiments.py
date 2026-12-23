"""Explicit six-run ablation profiles; never changes the canonical default entry."""
import math
import torch
from torch import nn
from force_control.learning import mlp
from .precision_dynamic import PRECISION_TERMS, DYNAMIC_TERMS, JOINT_EE, joint_pose_reward

from .mha_contact import VARIANTS,architecture_spec
from .h2_posture_rewards import PROFILES as POSTURE_PROFILES, FULL_DEFAULT15_PROFILE, HEIGHT_TARGET_PROFILES, LOW_JOINT, specification as posture_specification

PROFILES = {
 **{name:dict(conditioning='response_prediction' if flags[0] else 'cross_attention',critics=2,normalized_pose=False,pd=True,pose_reward_multiplier=.6) for name,flags in VARIANTS.items()},
 **{name:dict(conditioning='response_prediction',critics=2,normalized_pose=False,pd=True,pose_reward_multiplier=scale) for name,scale in [('response_original_pd_pose07_two',.7),('response_original_pd_pose06_two',.6)]},
 'response_standard_single': dict(conditioning='response_prediction', critics=1, normalized_pose=True, pd=False),
 'response_standard_two': dict(conditioning='response_prediction', critics=2, normalized_pose=True, pd=False),
 'response_standard_four': dict(conditioning='response_prediction', critics=4, normalized_pose=True, pd=True),
 'response_original_two': dict(conditioning='response_prediction', critics=2, normalized_pose=False, pd=False),
 'response_original_pd_two': dict(conditioning='response_prediction', critics=2, normalized_pose=False, pd=True),
 'cross_original_two': dict(conditioning='cross_attention', critics=2, normalized_pose=False, pd=False),
}
from . import prime
PROFILES[prime.C]["critics"]=3
POSITION_SCALES_M=[.50,.316,.10,.05,.02,.005]
ORIENTATION_SCALES_DEG=[50.,30.,10.,5.,2.,.5]
WEIGHTS=[4.5,5.,5.5,6.,6.5,7.]
POSITION_TERMS=tuple('standard_position_'+s for s in ['50cm','31_6cm','10cm','5cm','2cm','0_5cm'])
ORIENTATION_TERMS=tuple('standard_orientation_'+s for s in ['50deg','30deg','10deg','5deg','2deg','0_5deg'])
OLD_POSE_TERMS=('end_effector_position_tracking_exp','ee_position_medium','ee_position_fine','ee_position_wide_50cm','end_effector_orientation_tracking')
LOCOMOTION=('track_lin_vel_xy_exp','track_ang_vel_z_exp','track_base_height_exp','lin_vel_z_l2','ang_vel_xy_l2','dof_torques_l2','hip_torques_max','thigh_torques_max','calf_torques_max','dof_acc_l2','joint_power','hip_deviation','joint_deviation','flat_orientation_l2','wheel_acc_l2','hip_comfort','hip_mirror','low_speed_wheel_actual','low_speed_wheel_target')
ARM=('arm_deviation','arm_acc_l2','arm_torques_l2')
GROUP_NAMES=('locomotion','manipulation','precision','dynamic')
PD_SPEC=dict(precision_position_scales_m=[.020,.010,.005],precision_orientation_scales_rad=[.087,.035,.017],precision_weights=[2.]*6,precision_kernel='1-tanh(error/scale)',dynamic_scales=[.005,.020],dynamic_weights=[1.]*4,dynamic_kernel='1-tanh((error/scale)^2)',motion_reference=[.2,.2,.2],motion_floor=.2,force_reference_N=5.,valid='target valid and stable',ee_position='world Euclidean')

def specification(profile):
 if 'pose_reward_multiplier' in PROFILES[profile]:
  from copy import deepcopy
  scale=PROFILES[profile]['pose_reward_multiplier']
  spec=deepcopy(specification('response_original_pd_two'))
  spec.update(profile='heading_pd_pose_scale_v1/'+profile,base_profile='heading_append_six_v1/response_original_pd_two',pose_reward_multiplier=scale,scaled_terms=list(OLD_POSE_TERMS+PRECISION_TERMS+DYNAMIC_TERMS))
  spec['pose_reward']['position_weights']=[round(w*scale,10) for w in [9.,2.,3.,4.5]]
  spec['pose_reward']['orientation_weight']=round(-10.*scale,10)
  spec['precision_dynamic']['precision_weights']=[round(2.*scale,10)]*6
  spec['precision_dynamic']['dynamic_weights']=[scale]*4
  if profile in VARIANTS:
   spec.update(profile='nero_v13/'+profile,conditioning=PROFILES[profile]['conditioning'],architecture=architecture_spec(profile))
  if profile in POSTURE_PROFILES:
   spec.update(profile='pose06_h2_posture_rewards_v1/'+profile,posture_rewards=posture_specification(profile))
  if profile in (LOW_JOINT,prime.B):
   spec['joint_ee']=dict(terms=deepcopy(JOINT_EE),group='manipulation',kernel='exp(-((distance_m/position_std)^2+(angle_rad/angle_std)^2))',
                         distance='world Euclidean',angle='shortest rotation',valid='target valid and stable',weights_are_final=True)
  if profile==prime.CD:
   from lc_a_terrain.radius import SPEC as radius_spec
   spec['training_ee_sampling']=deepcopy(radius_spec)
   spec['pose_reward']['position_weights']=[5.4, 1.2, 1.8, 2.7]
   spec['pose_reward']['orientation_weight']=-6.0
   spec['posture_rewards']['default_angle_penalties'].update(multiplier='0.5 + height_smoothstep*(1 - 0.5*speed_smoothstep)',height_range_m=[.20,.45],command_xy_speed_range_mps=[.10,.50])
  if profile in (prime.DC,prime.CD):
   spec['scaled_terms']=list(OLD_POSE_TERMS+DYNAMIC_TERMS)
   spec['precision_dynamic'].update(precision_weights=[],precision_position_scales_m=[],precision_orientation_scales_rad=[],precision_kernel='1/(1+max(d/s,a/t)^2)',bottleneck=prime.BOT)
  if profile==prime.B:spec['joint_ee']['kernel']='1/(1+(distance_m/position_std)^2+(angle_rad/angle_std)^2)'
  if profile==prime.C:spec.update(critics=3,advantage='independent standardized GAE weighted .50/.25/.25',schedule=None)
  return spec
 p=PROFILES[profile]
 return dict(profile='heading_append_six_v1/'+profile,**p,actor_fusion='append',terrain_actor=False,
  ee_height_reference='scan_mean187_v1',pose_reward=(dict(name='standardized_pose_v1',position_scales_m=POSITION_SCALES_M,orientation_scales_deg=ORIENTATION_SCALES_DEG,weights=WEIGHTS,kernel='exp(-(error/scale)^2)',normalization='none; weighted sum; each pose component maximum 34.5',position_error='link0 XY plus world Z',orientation_error='shortest world rotation angle') if p['normalized_pose'] else dict(name='original_position_orientation_minus10',position_scales_m=[math.sqrt(.1),.1,.05,.5],position_weights=[9.,2.,3.,4.5],orientation_weight=-10.)),
  precision_dynamic=PD_SPEC if p['pd'] else None,advantage=('global normalize sum of raw group GAE' if p['critics']==2 else 'separate group normalization, weighted sum, no second normalization' if p['critics']==4 else 'global normalize single GAE'),
  schedule=dict(first_pd_update=10001,full_pd_update=10100,increment=.0015,final=[.35,.35,.15,.15],all_values_train_from_update=1) if p['critics']==4 else None)

def standard_orientation_reward(env,scale):
 from isaaclab.utils.math import quat_error_magnitude
 pose=env.command_manager.get_term('ee_pose');robot=env.scene['robot']
 theta=quat_error_magnitude(robot.data.body_quat_w[:,pose.body_idx],pose.world_orientation)
 return torch.exp(-(theta/scale).square())*pose.valid_target

def configure(cfg,audit,profile):
 from copy import deepcopy
 from isaaclab.managers import RewardTermCfg
 from force_control.isaac import reward_spec
 from lc_a_terrain.heading_pose import orientation_reward
 p=PROFILES[profile];before=reward_spec(cfg)
 if p['normalized_pose']:
  base=deepcopy(cfg.rewards.end_effector_position_tracking_exp)
  for n in OLD_POSE_TERMS:setattr(cfg.rewards,n,None)
  for name,scale,weight in zip(POSITION_TERMS,POSITION_SCALES_M,WEIGHTS):
   term=deepcopy(base);term.weight=weight;term.params['std']=scale;setattr(cfg.rewards,name,term)
  for name,scale,weight in zip(ORIENTATION_TERMS,ORIENTATION_SCALES_DEG,WEIGHTS):
   setattr(cfg.rewards,name,RewardTermCfg(func=standard_orientation_reward,weight=weight,params={'scale':math.radians(scale)}))
 else:
  cfg.rewards.end_effector_orientation_tracking.func=orientation_reward
  cfg.rewards.end_effector_orientation_tracking.weight=-10.
 if p['pd']:
  from .precision_dynamic import configure_rewards
  cfg=configure_rewards(cfg)
 if 'pose_reward_multiplier' in p:
  for name in OLD_POSE_TERMS+PRECISION_TERMS+DYNAMIC_TERMS:
   term=getattr(cfg.rewards,name)
   term.weight=round(term.weight*p['pose_reward_multiplier'],10)
 if profile in (LOW_JOINT,prime.B):
  for name,term in JOINT_EE.items():
   setattr(cfg.rewards,name,RewardTermCfg(func=prime.rational_joint if profile==prime.B else joint_pose_reward,weight=term['weight'],
            params=dict(position_std=term['position_std'],angle_std=term['angle_std'])))
 if profile in (prime.DC,prime.CD):
  for name in PRECISION_TERMS:setattr(cfg.rewards,name,None)
  for name,v in prime.BOT.items():
   setattr(cfg.rewards,name,RewardTermCfg(func=prime.bottleneck,weight=v['weight'],params={k:x for k,x in v.items() if k!='weight'}))
 changed = set(OLD_POSE_TERMS)
 if profile in POSTURE_PROFILES:
  from .h2_posture_rewards import configure_rewards as configure_posture
  cfg=configure_posture(cfg,profile)
  changed.update(('hip_mirror','track_base_height_exp'))
  if profile == FULL_DEFAULT15_PROFILE:changed.update(('hip_deviation','joint_deviation'))
 if profile==prime.CD:
  for n in ('hip_deviation','joint_deviation'):
   term=getattr(cfg.rewards,n)
   term.func=prime.dynamic_default
   term.params['hip']=n=='hip_deviation'
   changed.add(n)
 if profile==prime.CD:cfg.rewards.velocity_bonus=RewardTermCfg(func=prime.velocity_bonus,weight=1.)
 after=reward_spec(cfg)
 for name,value in before.items():
  if name not in changed:assert after[name]==value,('unrelated reward changed',name)
 assert len(after)==int(profile==prime.CD)+-3*int(profile in (prime.DC,prime.CD))+(36 if p['normalized_pose'] else 29)+(10 if p['pd'] else 0)+int(profile in HEIGHT_TARGET_PROFILES)+len(JOINT_EE)*int(profile in (LOW_JOINT,prime.B))
 audit.update(before_experiment=before,after=after,experiment_spec=specification(profile))
 return cfg,audit

def actor_weights(completed_updates):
 # These weights apply to the NEXT update; completed=10000 -> update10001.
 alpha=min(.15,max(0.,(int(completed_updates)+1-10000)*.0015))
 return [.5-alpha,.5-alpha,alpha,alpha]

def combine_advantages(adv,critics,completed_updates):
 if critics==1:return (adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
 if critics==2:
  total=adv.sum(-1);return (total-total.mean())/(total.std(unbiased=False)+1e-8)
 normalized=(adv-adv.mean((0,1)))/(adv.std((0,1),unbiased=False)+1e-8)
 weights=[.5,.25,.25] if critics==3 else actor_weights(completed_updates)
 return (normalized*adv.new_tensor(weights)).sum(-1)

class IndependentValues(nn.Module):
 def __init__(self,input_dim,count):
  super().__init__();self.names=('locomotion','position','orientation') if count==3 else GROUP_NAMES[:count];self.heads=nn.ModuleDict({n:mlp(input_dim,[512,256,128],1) for n in self.names})
 def forward(self,x):return torch.cat([self.heads[n](x) for n in self.names],-1)

def make_policy(history_dim,critic_dim,action_dim,cfg,*,profile):
 from .cross_policy import CrossPolicy
 from .response_policy import ResponsePolicy
 p=PROFILES[profile];cls=ResponsePolicy if p['conditioning']=='response_prediction' else CrossPolicy
 if profile in VARIANTS:
  from .mha_contact import MultiHeadContactPolicy
  model=MultiHeadContactPolicy(history_dim,critic_dim,action_dim,cfg,profile)
 else:model=cls(history_dim,critic_dim,action_dim,cfg,'append')
 model.critic_count=p['critics'];model.experiment_spec=specification(profile)
 if model.critic_count>1:model.critic=IndependentValues(history_dim+critic_dim,model.critic_count)
 return model

class RewardPartition:
 def __init__(self,env,profile):
  self.env=env;self.profile=profile;manager=env.reward_manager;self.compute_total=manager.compute
  p=PROFILES[profile];names=list(manager.active_terms)
  manipulation=list(ARM)+list(POSITION_TERMS+ORIENTATION_TERMS if p['normalized_pose'] else OLD_POSE_TERMS)
  self.group_terms=[list(LOCOMOTION),manipulation]
  if profile in HEIGHT_TARGET_PROFILES:self.group_terms[0].append('flat_excess_tilt')
  if profile in (LOW_JOINT,prime.B):self.group_terms[1].extend(JOINT_EE)
  if p['critics']==4:self.group_terms += [list(PRECISION_TERMS),list(DYNAMIC_TERMS)]
  elif profile in (prime.DC,prime.CD):self.group_terms[1]+=list(prime.BOT)+list(DYNAMIC_TERMS)
  elif p['pd']:self.group_terms[1]+=list(PRECISION_TERMS+DYNAMIC_TERMS)
  if profile==prime.CD:self.group_terms[0].append('velocity_bonus')
  self.arm_common=[]
  if profile==prime.C:
   # Split the three arm regularizers and the arm action/limit costs exactly in half.
   orient=[n for n in self.group_terms[1] if 'orientation' in n]
   pos=[n for n in self.group_terms[1] if n not in orient and n not in ARM]
   self.arm_common=[names.index(n) for n in ARM]
   self.group_terms=[self.group_terms[0],pos,orient]
  from .residual import EXTRA
  self.group_terms[1]+=list(EXTRA)
  expected=[names[j] for j in self.arm_common]+[n for g in self.group_terms for n in g]+['action_rate_l2','dof_pos_limits']
  assert len(expected)==len(set(expected)) and sorted(names)==sorted(expected),('reward partition mismatch',set(names)^set(expected))
  self.columns=[[names.index(n) for n in g] for g in self.group_terms]
  self.shared_columns=[names.index(n) for n in ['action_rate_l2','dof_pos_limits']]
  self.arm_ids=env.armids;self.arm_actions=[];offset=0
  for n in env.action_manager.active_terms:
   t=env.action_manager.get_term(n);ids=t._joint_ids
   if isinstance(ids,slice):ids=list(range(env.apn_robot.num_joints))[ids]
   self.arm_actions.extend(offset+i for i,j in enumerate(ids) if j in self.arm_ids);offset+=t.action_dim
  assert self.arm_actions==list(range(12,19)) and offset==23
  manager.compute=self.compute
 def compute(self,dt):
  from .benchopts import cache_reward
  self.env._bench_reward_cache_active=cache_reward();self.env._bench_ee_errors=None
  try:total=self.compute_total(dt)
  finally:self.env._bench_reward_cache_active=False
  manager=self.env.reward_manager;terms=manager._step_reward*dt
  groups=torch.stack([terms[:,cols].sum(-1) for cols in self.columns],-1)
  actions=self.env.action_manager;delta=(actions.action-actions.prev_action)[:,self.arm_actions];data=self.env.apn_robot.data
  q=data.joint_pos[:,self.arm_ids];limits=data.soft_joint_pos_limits[:,self.arm_ids]
  violation=(limits[...,0]-q).clamp_min(0)+(q-limits[...,1]).clamp_min(0)
  arm_shared=dt*(delta.square().sum(-1)*manager.get_term_cfg('action_rate_l2').weight+violation.sum(-1)*manager.get_term_cfg('dof_pos_limits').weight)
  if self.arm_common:
   common=.5*(arm_shared+terms[:,self.arm_common].sum(-1))
   groups[:,1]+=common
   groups[:,2]+=common
  else:groups[:,1]+=arm_shared
  groups[:,0]+=terms[:,self.shared_columns].sum(-1)-arm_shared
  if not torch.isfinite(groups).all() or not torch.allclose(groups.sum(-1),total,atol=2e-6,rtol=2e-5):raise AssertionError('Grouped rewards do not reconstruct total')
  self.env.extras['group_rewards']=groups
  return total
