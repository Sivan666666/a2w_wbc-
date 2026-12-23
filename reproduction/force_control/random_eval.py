"""Frozen EE/force protocol. Capture pre-reset state and report modes separately."""
import math, json, time, hashlib
from pathlib import Path
import numpy as np
import torch
from isaaclab.utils.math import quat_apply_inverse, quat_mul, quat_error_magnitude
from isaaclab.envs.mdp.commands import UniformVelocityCommand
from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.mdp.pose_command_wbc import UniformPoseWBCCommand
from .isaac import ForceCommand, term

# name, x, z, pitch_deg, vx, yaw_rate, force_xyz (None -> position mode)
CASES = [
 ('stand',.6,.5,0,0,0,None), ('low_ee',.35,.2,60,0,0,None),
 ('pitch_ee',.65,.5,-45,0,0,None), ('creep',.6,.5,0,.05,0,None),
 ('forward',.6,.5,0,.5,0,None), ('backward',.6,.5,0,-.5,0,None),
 ('turn',.6,.5,0,0,.5,None),
 ('force_zero',.6,.5,0,0,0,(0,0,0)),
 *[(f'force_{axis}_{sign:+d}',.6,.5,0,0,0,tuple(sign*20 if j==i else 0 for j in range(3)))
   for i,axis in enumerate('xyz') for sign in [-1,1]],
 ('force_diagonal_pos',.6,.5,0,0,0,(20,20,20)),
 ('force_diagonal_neg',.6,.5,0,0,0,(-20,-20,-20)),
 ('force_forward',.6,.5,0,.5,0,(20,0,0)),
 ('force_backward',.6,.5,0,-.5,0,(20,0,0)),
 ('force_turn',.6,.5,0,0,.5,(0,20,0)),
]
POSITION_CASES = [case for case in CASES if case[-1] is None]
DISTURBANCE_CASES = POSITION_CASES + [('disturbed_' + case[0], *case[1:]) for case in POSITION_CASES]

def cases_for(cfg):
 if hasattr(cfg,'evaluation_cases'):return cfg.evaluation_cases
 return DISTURBANCE_CASES if cfg.commands.ee_force.position_disturbance else CASES

PER_CASE=4
clock_s=0.

def alpha():return min(max((clock_s-8.)/4.,0.),1.)

class EvalPose(UniformPoseWBCCommand):
 def _resample_command(self,env_ids):self._update_command()
 def _update_command(self):
  a=alpha()
  for j,(_,x,z,pitch,_,_,_) in enumerate(cases_for(self._env.cfg)):
   ang=math.radians(pitch)*a
   self.pose_command[j*PER_CASE:(j+1)*PER_CASE]=torch.tensor([.6+(x-.6)*a,0,.5+(z-.5)*a,math.cos(ang/2),0,math.sin(ang/2),0],device=self.device)

class EvalVelocity(UniformVelocityCommand):
 def _resample_command(self,env_ids):self._update_command()
 def _update_command(self):
  if not hasattr(self,'eval_vel_table'):
   values=[(vx,0.,yaw) for _,_,_,_,vx,yaw,_ in cases_for(self._env.cfg)]
   table=[[[x*min(max((i*self._env.step_dt-8.)/4.,0.),1.) for x in v] for v in values] for i in range(1500)]
   self.eval_vel_table=torch.tensor(table,device=self.device).repeat_interleave(PER_CASE,dim=1)
  self.vel_command_b.copy_(self.eval_vel_table[min(1499,round(clock_s/self._env.step_dt))])

class EvalForce(ForceCommand):
 def _resample_command(self,env_ids):
  super()._resample_command(env_ids)
  self._update_command()
 def _update_command(self):
  self.state.kp[:]=100.;self.state.kd[:]=10.;self.state.free[:]=False
  for j,case in enumerate(cases_for(self._env.cfg)):
   sl=slice(j*PER_CASE,(j+1)*PER_CASE);force=case[-1]
   self.state.mode[sl]=force is not None
   self.state.command[sl]=0 if force is None else torch.tensor(force,device=self.device)*alpha()

class EvalDisturbance(ForceCommand):
 """Repeat identical world-frame pulls across checkpoints, even after an episode reset."""
 def __init__(self,cfg,env):
  super().__init__(cfg,env)
  generator = torch.Generator(device='cpu').manual_seed(20261127)
  count = len(POSITION_CASES)*PER_CASE
  directions = torch.nn.functional.normalize(torch.randn(count,3,generator=generator),dim=1)
  magnitudes = torch.tensor([10.,20.,40.,60.]).repeat(len(POSITION_CASES))
  base_targets = (directions*magnitudes[:,None]).to(self.device)
  self.eval_targets = torch.zeros(env.num_envs,3,device=self.device)
  self.disturbed_mask = torch.zeros(env.num_envs,dtype=torch.bool,device=self.device)
  names=[c[0] for c in POSITION_CASES]
  for j,case in enumerate(cases_for(env.cfg)):
   name=case[0].split('/')[-1]
   if name.startswith('disturbed_'):
    i=names.index(name[len('disturbed_'):]);sl=slice(j*PER_CASE,(j+1)*PER_CASE)
    self.eval_targets[sl]=base_targets[i*PER_CASE:(i+1)*PER_CASE]
    self.disturbed_mask[sl]=True

 def _update_command(self):
  # The evaluation clock is global. Do not restart the load schedule after falls.
  state=self.state
  state.disturbance_enabled[:]=self.disturbed_mask
  state.free.zero_()
  state.target[:]=self.eval_targets
  state.age.fill_(clock_s-14.)
  state.ramp.fill_(1.)
  state.direct_hold.fill_(6.)

def configure(cfg):
 # Freeze the original direct-force test, regardless of the training force field.
 if cfg.commands.ee_force.position_disturbance:
  cfg.commands.ee_force.force_options['position_disturbance_kind']='direct_world_force_v1'
  if hasattr(cfg.commands,'disturbance_anchor'):cfg.commands.disturbance_anchor=None
 cfg.scene.num_envs=len(cases_for(cfg))*PER_CASE;cfg.seed=20261127;cfg.episode_length_s=31.
 cfg.commands.ee_pose.class_type=EvalPose;cfg.commands.base_velocity.class_type=EvalVelocity
 cfg.commands.ee_force.class_type=EvalDisturbance if cfg.commands.ee_force.position_disturbance else EvalForce
 cfg.observations.policy.enable_corruption=False
 return cfg

def statistics(x):
 x=np.asarray(x)
 return {'bias':np.mean(x,axis=(0,1)).tolist(),'mae':np.mean(np.abs(x),axis=(0,1)).tolist(),
         'rmse':np.sqrt(np.mean(x*x,axis=(0,1))).tolist(),'abs_p95':np.percentile(np.abs(x),95,axis=(0,1)).tolist()}

@torch.inference_mode()
def evaluate(env,model,out,checkpoint,steps=1500):
 global clock_s
 out=Path(out);robot=env.scene['robot'];pose=env.command_manager.get_term('ee_pose');fc=term(env)
 arm=robot.find_joints([f'joint{i}' for i in range(1,8)],preserve_order=True)[0]
 leg_names=[f'{leg}_{joint}_joint' for leg in ['FR','FL','RR','RL'] for joint in ['hip','thigh','calf']]
 legs=robot.find_joints(leg_names,preserve_order=True)[0]
 position_action=env.action_manager.get_term('joint_pos');position_ids=robot.find_joints(position_action.cfg.joint_names,preserve_order=True)[0]
 cases=cases_for(env.cfg);disturbed=fc.state.position_disturbance
 rows=[];estimate=None;original=env.reward_manager.compute
 def capture(dt):
  reward=original(dt);d=robot.data;ee=d.body_pos_w[:,pose.body_idx];lq=d.body_quat_w[:,pose.link0_idx]
  local=quat_apply_inverse(lq,ee-d.body_pos_w[:,pose.link0_idx]);pc=pose.command
  # Record both historical link0-reference metric and actual reward root-reference metric.
  error_cm=torch.cat((local[:,:2]-pc[:,:2],ee[:,2:3]-pc[:,2:3]),-1)*100
  ori=quat_error_magnitude(d.body_quat_w[:,pose.body_idx],quat_mul(lq,pc[:,3:]))*180/math.pi
  ori_root=quat_error_magnitude(d.body_quat_w[:,pose.body_idx],quat_mul(d.root_quat_w,pc[:,3:]))*180/math.pi
  if hasattr(pose,'world_orientation'):
   ori=quat_error_magnitude(d.body_quat_w[:,pose.body_idx],pose.world_orientation)*180/math.pi
   ori_root=ori
  qtarget=d.joint_pos.clone();qtarget[:,position_ids]=position_action.processed_actions
  vals={'ee_error_xyz_cm':error_cm,'ee_cm':error_cm.norm(dim=-1),'ee_deg':ori,'ee_deg_root_reference':ori_root,
        'force_command_N':fc.state.command,'force_applied_N':fc.state.external_yaw,'force_estimated_N':estimate[:,3:6],
        'force_mode':fc.state.mode,'velocity_command':env.command_manager.get_command('base_velocity'),
        'velocity':torch.cat((d.root_lin_vel_b[:,:2],d.root_ang_vel_b[:,2:3]),-1),
        'arm_joint_error_deg':(d.joint_pos[:,arm]-qtarget[:,arm])*180/math.pi,
        'leg_joint_error_deg':(d.joint_pos[:,legs]-qtarget[:,legs])*180/math.pi,
        'terminated':env.termination_manager.terminated,'timeout':env.termination_manager.time_outs,
        'base_contact':env.termination_manager.get_term('base_contact'),'bad_orientation':env.termination_manager.get_term('bad_orientation')}
  if hasattr(pose,'valid_target'):
   vals['target_valid']=pose.valid_target
   vals['ee_prescribed']=torch.cat((pose.pose_command[:,:2],pose.height_relative[:,None],pose.heading_orientation),-1)
   vals['base_gravity']=d.projected_gravity_b
   vals['ee_target_world']=pose.target_world(pose.all_ids)[0]
  if disturbed:
   vals['field_active']=fc.state.field_active
   vals['force_applied_world_N']=fc.state.external_w
  rows.append({k:v.detach().cpu().numpy().copy() for k,v in vals.items()});return reward
 clock_s=0.;obs,_=env.reset(seed=20261127);rows=[];env.reward_manager.compute=capture
 # Log actor's pre-action estimate and paired pre-action truth separately from post-physics tracking.
 pretruth=[]
 try:
  for i in range(steps):
   clock_s=i*env.step_dt
   globals()['ee_next_step']=min(i+1,steps-1)
   if disturbed:fc._update_command()
   estimate=model.estimator(obs['policy']);pretruth.append(obs['estimator'][:,3:6].cpu().numpy().copy())
   obs,_,_,_,_=env.step(model(obs['policy']))
   if i%250==0:(out/'status.json').write_text(json.dumps({'stage':'evaluating','control_step':i,'total_steps':steps,'updated_at':time.time()}))
 finally:env.reward_manager.compute=original
 data={k:np.stack([row[k] for row in rows]) for k in rows[0]};data['force_estimator_target_N']=np.stack(pretruth)
 for k,v in data.items():
  if not np.isfinite(v).all():raise FloatingPointError(k)
 assert data['ee_cm'].shape==(steps,len(cases)*PER_CASE)
 if disturbed:
  mask=fc.disturbed_mask.cpu().numpy()
  assert not data['force_mode'].any() and not data['force_command_N'].any()
  assert not data['field_active'][:,~mask].any() and data['field_active'][:,mask].all()
  times=np.arange(steps)*env.step_dt
  envelope=np.clip(np.minimum(times-14.,22.-times),0.,1.)
  targets=fc.eval_targets.cpu().numpy()
  np.testing.assert_allclose(data['force_applied_world_N'],
                             envelope[:,None,None]*targets[None,:,:],atol=1e-4)
  assert not data['force_applied_world_N'][:,~mask].any()
 np.savez_compressed(out/'trace.npz',**data)
 results=[]
 for j,case in enumerate(cases):
  sl=slice(j*PER_CASE,(j+1)*PER_CASE);entry={'case':case[0],'mode':'position' if case[-1] is None else 'force','command':case[1:],
    'failure_events':int(data['terminated'][:,sl].sum()),'failure_base_contact':int(data['base_contact'][:,sl].sum()),'failure_bad_orientation':int(data['bad_orientation'][:,sl].sum())}
  for label,window in [('full',slice(None)),('last5s',slice(-min(250,steps),None))]:
   get=lambda key:data[key][window,sl]
   entry[label]={
    'ee_position_cm':statistics(get('ee_cm')),'ee_orientation_deg_link0':statistics(get('ee_deg')),
    'ee_orientation_deg_root':statistics(get('ee_deg_root_reference')),
    'force_estimation_N':statistics(get('force_estimated_N')-get('force_estimator_target_N')),
    'force_estimation_vector_norm_N':statistics(np.linalg.norm(get('force_estimated_N')-get('force_estimator_target_N'),axis=-1)),
    'base_velocity_error':statistics(get('velocity')-get('velocity_command')),
    'arm_joint_error_deg':statistics(get('arm_joint_error_deg')),'dog_leg_joint_error_deg':statistics(get('leg_joint_error_deg'))}
   if disturbed:
    entry[label]['disturbance_magnitude_N']=statistics(np.linalg.norm(get('force_applied_N'),axis=-1))
   else:
    tracking_error=get('force_applied_N')-get('force_command_N')
    entry[label]['force_tracking_N']=statistics(tracking_error)
    entry[label]['force_tracking_vector_norm_N']=statistics(np.linalg.norm(tracking_error,axis=-1))
  if disturbed and steps*env.step_dt >= 30.:
   error=data['ee_cm'][:,sl]
   dt=env.step_dt
   end=lambda seconds:round(seconds/dt)
   pre=error[end(13):end(14)].mean(axis=0)
   entry['pull_response']={
    'world_target_N':data['force_applied_world_N'][end(16),sl].tolist(),
    'preload_mean_cm_per_env':pre.tolist(),
    'onset_peak_cm_per_env':error[end(14):end(16)].max(axis=0).tolist(),
    'settled_load_mean_cm_per_env':error[end(19):end(21)].mean(axis=0).tolist(),
    'recovery_seconds_per_env':[],
   }
   for n in range(PER_CASE):
    recovered=error[end(22):,n] <= pre[n]+1.
    width=end(.5)
    windows=np.lib.stride_tricks.sliding_window_view(recovered,width).all(axis=-1)
    candidates=np.flatnonzero(windows)
    failed=data['terminated'][:,sl][end(13):,n].any()
    entry['pull_response']['recovery_seconds_per_env'].append(
     float(candidates[0]*dt) if candidates.size and not failed else None)
  if 'target_valid' in data:
   valid=data['target_valid'][:,sl]
   entry['target_valid_fraction']=float(valid.mean())
   entry['valid_target_ee_position_cm']=statistics(data['ee_cm'][:,sl][valid].reshape(-1,1)) if valid.any() else None
   entry['valid_target_ee_orientation_deg']=statistics(data['ee_deg'][:,sl][valid].reshape(-1,1)) if valid.any() else None
  results.append(entry)
 summary={'protocol':'7 position + 12 force cases; 4 env each; 30s; seed20261127; 0-8s neutral, 8-12s ramp, then hold; field Kp100/Kd10; force-zero case retains spring; noise off; existing training randomization retained',
  'steps':steps,'num_envs':env.num_envs,'case_count':len(cases),'finite':True,'checkpoint_sha256':hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
  'force_frame':'external force ON robot in base-yaw axes; sign opposite robot-on-environment reaction',
  'timing':'force tracking and EE measured pre-reset after physics; force estimate compared with paired pre-action estimator truth',
  'comparison_note':'EE position metrics assess position-mode cases; force-mode EE position is diagnostic only, not a commanded position tracking score. Both orientation references retained explicitly.',
  'cases':results}
 if disturbed:
  summary['protocol']='7 pose/velocity commands with and without direct world-frame EE force; 4 env each; 30s; seed20261127; pose/velocity ramp 8-12s; loads ramp up 14-15s, hold 15-21s, ramp down 21-22s, then zero; noise off'
  summary['recovery_definition']='First time after unloading with EE error <= pre-load mean + 1 cm for 0.5 s; null for failure from baseline onward or no recovery by end.'
  summary['timing']='Applied disturbance and pose measured pre-reset after physics; force estimates scored against paired pre-action truth.'
  summary['comparison_note']='Compare each disturbed case with the same pose and velocity command in its clean group. External force is a disturbance.'
 (out/'summary.json').write_text(json.dumps(summary,indent=2));return summary
