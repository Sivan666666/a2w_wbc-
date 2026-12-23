"""Train and evaluate the NERO NR1 residual with frozen N1 and NF9."""
import argparse,json,sys,os,time,traceback,hashlib,subprocess,xml.etree.ElementTree as ET
from pathlib import Path
from dataclasses import asdict
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser()
p.add_argument('--output',required=True);p.add_argument('--variant',default='residual_inputs',choices=['apn','residual_inputs','residual','mlp','mobile_physics','fixed_fusion','fixed_physics'])
p.add_argument('--mode',choices=['smoke','train','stage'],default='smoke');p.add_argument('--num_envs',type=int,default=16);p.add_argument('--seed',type=int,default=42)
p.add_argument('--iterations',type=int);p.add_argument('--steps',type=int,default=80);p.add_argument('--checkpoint');p.add_argument('--resume')
p.add_argument('--eval-interval',type=int,default=10000);p.add_argument('--eval-steps',type=int,default=1500)
p.add_argument('--preflight',action='store_true',help='Bounded train/resume integration check, at most 10 total updates')
p.add_argument('--position-disturbance', action='store_true', default=None,
               help='Track pose under an independent spring using residual_inputs')
p.add_argument('--sensor-noise-off',action='store_true')
p.add_argument('--control-task',choices=['position','mixed'],default='position')
p.add_argument('--terrain',action='store_true',default=True)
p.add_argument('--terrain-actor',action='store_true')
p.add_argument('--experiment',default='nero_v13_n1_horizontal_nr1_nf9',choices=['nero_v13_n1_horizontal_nr1_nf9'])
p.add_argument('--actor-conditioning',choices=['film','cross_attention','response_prediction'],default='response_prediction')
p.add_argument('--actor-fusion',choices=['none','replace','append'],default='append',help='NERO A: fused append')
boost=p.add_mutually_exclusive_group()
boost.add_argument('--position-reward-boost',dest='position_reward_boost',action='store_true',default=None,help='Terrain default: position weights 9/2/3 plus 50cm kernel weight4.5')
boost.add_argument('--no-position-reward-boost',dest='position_reward_boost',action='store_false',help='Explicit terrain ablation: original position weights, no 50cm term')
AppLauncher.add_app_launcher_args(p);a=p.parse_args()
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
if (a.actor_conditioning,a.actor_fusion,a.control_task,a.variant,a.terrain_actor)!=('response_prediction','append','position','residual_inputs',False):
 p.error('This bundle only supports the seven-axis NERO A configuration')
if a.position_disturbance is None:a.position_disturbance=a.control_task=='position'
if a.control_task=='mixed' and a.position_disturbance:p.error('Position disturbance cannot be mixed force control')
if a.terrain_actor:a.terrain=True
if a.actor_conditioning in ('cross_attention','response_prediction') and a.actor_fusion=='none':p.error('Cross-attention requires --actor-fusion replace or append')
if a.actor_fusion!='none' and (not a.terrain or a.terrain_actor or a.variant!='residual_inputs' or not a.position_disturbance):p.error('FiLM requires --terrain (critic-only), residual_inputs and spring position control')
if a.position_reward_boost is None:a.position_reward_boost=a.terrain
if a.position_reward_boost and not a.terrain:p.error('Position reward boost requires terrain')
if a.position_disturbance and a.variant != 'residual_inputs':p.error('--position-disturbance requires --variant residual_inputs')
if a.mode=='train' and (a.iterations is None or a.iterations<1):p.error('Explicit total iterations required')
if a.mode=='stage' and not a.checkpoint:p.error('Stage requires checkpoint')
if a.resume and a.mode!='train':p.error('Resume is only for train')
if a.checkpoint and a.mode!='stage':p.error('Checkpoint is only for stage; use --resume for training')
if a.num_envs<1:p.error('num_envs must be positive')
if a.preflight and (a.mode!='train' or a.iterations is None or a.iterations>10):p.error('Preflight requires train mode and at most 10 total updates')
if a.steps<1 or a.eval_steps<1 or a.eval_interval<0:p.error('Invalid steps')
out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=False)
def save(n,x):
 path=out/n;tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2));tmp.replace(path)
save('status.json',{'stage':'starting'})
app=AppLauncher(a).app
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,numpy as np
from force_control.isaac import make_cfg,term
from apn_force.model import APNConfig,Policy
from apn_force.learning import Learner
from apn_force.isaac import APNEnv
if a.terrain_actor:
 from apn_force.terrain_policy import TerrainPolicy as Policy,TerrainLearner as Learner
if a.actor_fusion!='none':
 from functools import partial
 from apn_force.film_policy import FiLMPolicy,FiLMLearner as Learner
 from apn_force.film_env import FiLMEnv as APNEnv
 if a.actor_conditioning=='cross_attention':
  from apn_force.cross_policy import CrossPolicy as FiLMPolicy,CrossLearner as Learner
 if a.actor_conditioning=='response_prediction':
  from apn_force.response_policy import ResponsePolicy as FiLMPolicy,ResponseLearner as Learner
  from apn_force.response_env import ResponseEnv as APNEnv
 Policy=partial(FiLMPolicy,fusion=a.actor_fusion)

from apn_force.pose_experiments import PROFILES,specification,make_policy,RewardPartition
assert a.terrain and not a.terrain_actor and a.actor_fusion=='append' and a.position_disturbance
assert a.actor_conditioning==PROFILES[a.experiment]['conditioning']
from functools import partial
Policy=partial(make_policy,profile=a.experiment)
from apn_force.mha_contact import VARIANTS
if a.experiment in VARIANTS:
 from apn_force.mha_contact import MultiHeadContactLearner as Learner
 if VARIANTS[a.experiment][1]:
  from apn_force.h2_env import H2Env as APNEnv


from apn_force.residual import PARENT_PATH,Learner,Residual,specification,configure as configure_residual
def args_of(obs):
 keys=['policy','apn_history','apn_phy','apn_gate','apn_rotation']
 if a.actor_fusion!='none':keys.append('film_history')
 return [obs[k] for k in keys]
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def model_hash(m):
 h=hashlib.sha256()
 for k,v in m.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()

ENV=None
def main():
 global ENV
 import random
 random.seed(a.seed);torch.set_num_threads(4);torch.manual_seed(a.seed);np.random.seed(a.seed)
 if a.preflight:
  from apn_force.pose_experiments import actor_weights,combine_advantages
  for completed,expected in [(0,[.5,.5,0,0]),(9999,[.5,.5,0,0]),(10000,[.4985,.4985,.0015,.0015]),(10099,[.35,.35,.15,.15]),(30000,[.35,.35,.15,.15])]:
   torch.testing.assert_close(torch.tensor(actor_weights(completed)),torch.tensor(expected),atol=1e-7,rtol=0)
  sample=torch.tensor([[[1.,4.],[3.,2.]],[[2.,8.],[6.,1.]]]);total=sample.sum(-1)
  torch.testing.assert_close(combine_advantages(sample,2,0),(total-total.mean())/total.std(unbiased=False))
  save('brief_checks.json',{'schedule_boundaries':True,'two_raw_gae_sum_then_normalize':True,'no_export_preflight':True})
 if a.mode=='stage' and os.environ.get('NERO_RANDOM_EE')=='1':
  import lc_a_terrain.random_stage as stage_module
 else:
  import lc_a_terrain.stage as stage_module
 from force_control.training_task import resolve_task,load_metadata
 training_control_task=resolve_task(a.mode,a.control_task,load_metadata(a.resume or a.checkpoint),a.position_disturbance)
 if a.resume or a.checkpoint:
  meta=load_metadata(a.resume or a.checkpoint)
  from lc_a_terrain.heading_pose import ORIENTATION_SPEC
  assert meta.get('ee_orientation_spec')==ORIENTATION_SPEC and meta.get('experiment_spec')==specification(a.experiment),'Frozen checkpoint identity mismatch'
 config=APNConfig(variant=a.variant,sensor_noise=not a.sensor_noise_off)
 from force_control.core import ForceConfig
 from force_control.mixed import MixedLoads,SPEC as LOAD_SPEC,PROFILE as disturbance_kind
 cfg,audit=make_cfg(a.device,a.num_envs,ForceConfig(position_disturbance_kind='independent_spring_v1'),position_disturbance=a.position_disturbance);cfg.seed=a.seed
 if a.terrain:
  from lc_a_terrain.config import make_cfg as terrain_cfg
  if a.terrain_actor:from lc_a_terrain_actor.config import make_cfg as terrain_cfg
  cfg,audit=terrain_cfg(a.device,a.num_envs,a.seed,base_cfg=(cfg,audit),position_reward_boost=a.position_reward_boost)
  if a.position_disturbance:
   # Independent anchor uses the same terrain-relative sampling domain as the EE goal.
   # The commanded EE target and all its reward/observation settings are unchanged.
   import copy
   cfg.commands.disturbance_anchor=copy.deepcopy(cfg.commands.ee_pose)
   from lc_a_terrain.world_pose import GroundPoseCommand as LegacyAnchor
   cfg.commands.disturbance_anchor.class_type=LegacyAnchor
 from apn_force.pose_experiments import configure as configure_experiment
 cfg,audit=configure_experiment(cfg,audit,a.experiment)
 cfg,audit=configure_residual(cfg,audit,a.experiment)
 if a.mode=='stage':
  from force_control.stage_eval import configure
  if a.terrain:configure=stage_module.configure
  cfg=configure(cfg)
 cfg.scene.terrain.visual_material=None;cfg.scene.sky_light.spawn.texture_file=None
 original=Path(cfg.scene.robot.spawn.asset_path);tree=ET.parse(original)
 for mesh in tree.getroot().iter('mesh'):
  path=original.parent/'meshes'/Path(mesh.get('filename')).name;assert path.is_file();mesh.set('filename',str(path))
 tree.write(out/'model.urdf',encoding='utf-8',xml_declaration=True)
 cfg.scene.robot.spawn.asset_path=str(out/'model.urdf');cfg.scene.robot.spawn.usd_dir=str(out/'usd');cfg.log_dir=str(out)
 if a.mode!='train':cfg.observations.policy.enable_corruption=False
 save('reward_audit.json',audit);save('apn_config.json',asdict(config))
 env=APNEnv(cfg=cfg);ENV=env
 if a.terrain and a.mode=='stage':
  set_origins=stage_module.set_origins
  set_origins(env)
 env.attach(original,config)
 if a.mode=='train':
  env.mixed_loads=MixedLoads(env.num_envs,env.device)
  term(env).mixed=env.mixed_loads
 sampler=None
 if a.experiment=='double_b' and a.mode=='train':
  sampler=env.command_manager.get_term('ee_pose')
  sampler.difficulty=torch.full((27,),5.,device=env.device)
  sampler.bin_id=torch.full((env.num_envs,),-1,dtype=torch.long,device=env.device)
  sampler.cost=torch.zeros_like(sampler.difficulty);sampler.samples=torch.zeros_like(sampler.cost)
 obs,_=env.reset(seed=a.seed)
 assert env.step_dt==.02 and env.physics_dt==.005
 dims=[obs['policy'].shape[1],obs['critic'].shape[1],env.action_manager.total_action_dim];assert dims==[850,312,23],dims
 model=Residual(*dims,config,a.experiment,PARENT_PATH).to(a.device)
 env.prev_u=torch.zeros(env.num_envs,23,device=env.device)
 env.applied_u=torch.zeros_like(env.prev_u)
 model.action_limit.bind(env.action_manager)
 from apn_force.residual import frozen_hash
 model.frozen_sha256=frozen_hash(model.base)
 learner=Learner(model,config)
 if model.critic_count>1:
  partition=RewardPartition(env,a.experiment)
  save('reward_partition.json',{'groups':partition.group_terms,'arm_common_split_equally':bool(partition.arm_common),'shared_terms_split_by_arm7':True,'assert_sum_every_step':True})
 if a.resume or a.checkpoint:
  metadata=learner.load(a.resume or a.checkpoint)
  if sampler is not None:sampler.difficulty.copy_(sampler.difficulty.new_tensor(metadata['difficulty']))
  if metadata.get('position_disturbance',False) != a.position_disturbance:
   raise ValueError('Checkpoint control task differs from requested task')
  if a.position_disturbance and metadata.get('disturbance') != disturbance_kind:
   raise ValueError('Checkpoint disturbance differs; use its frozen source for historical evaluation/resume')
  assert metadata['nominal_urdf_sha256']==digest(original),'Nominal physics changed'
  assert metadata.get('terrain',False)==a.terrain and metadata.get('terrain_actor',False)==a.terrain_actor,'Terrain architecture mismatch'
  assert metadata.get('position_reward_boost',False)==a.position_reward_boost,'Position rewards mismatch'
  if a.resume and a.terrain:
   if metadata.get('ee_height_reference') != 'scan_mean187_v1':
    raise ValueError('Terrain height reference differs; resume historical runs with their frozen source')
   from lc_a_terrain.config import restore_terrain
   restore_terrain(env,metadata['terrain_state']);obs,_=env.reset(seed=a.seed)
   learner.load(a.resume)
 env.training_step_offset=learner.iteration*learner.cfg.steps
 if a.actor_fusion!='none':
  env.bind_film_model(model);obs=env.pack(obs)
 manifest={'variant':a.variant,'apn_config':asdict(config),'dimensions':dims,'force_input':'existing WBC policy history','force_input_dimensions':[10,85],'sensor_dimensions':None if config.variant=='mlp' else [10,44],'gate_dimensions':44,'sample_hz':50,'policy_hz':50,'physics_hz':200,'history_span_seconds':.2,'nominal_urdf_sha256':digest(original),'nominal_fixed_not_simulator_inertia':True,'physics_frontend_enabled':config.variant!='mlp','gravity_feedforward':False,'force_frame_internal':'base yaw' if config.variant=='mlp' else 'link0','force_frame_policy':'base yaw','torque_feedback':'last completed physics substep explicit PD applied torque, with optional noise; not total reaction','sim_imu':'link0-origin coordinate acceleration finite difference at 50Hz, gyro, gravity; hardware requires calibrated IMU transport','reset_warmup_frames':config.history,'sensor_noise':False if config.variant=='mlp' else config.sensor_noise,'wbc_observation_corruption':cfg.observations.policy.enable_corruption,'seed':a.seed,'num_envs':env.num_envs,'initial_iteration':learner.iteration,'total_updates':a.iterations,'checkpoint':a.resume or a.checkpoint,'initial_optimizer_states':len(learner.optimizer.state),'initial_estimator_optimizer_states':0,'actor_initial_sha256':model_hash(model.actor),'ppo':asdict(learner.cfg),'source_sha256':{x.name:digest(x) for x in Path(__file__).parent.glob('*.py')},'reward_base':'LC latest: arm_deviation position mode only; other LC rewards and sampler unchanged','force_training':'supervised_only_ppo_detached', 'force_hidden_layers':[256,128,64,64], 'formal_training':a.mode=='train' and not a.preflight ,'preflight':a.preflight,'reset_note':'environment/sensor history reset on resume; no bitwise PhysX continuity claim'}
 if a.variant=='residual_inputs':
  manifest.update(force_input='10 aligned frames: WBC + link0 physics force + measured torque + measured-minus-nominal torque',force_input_dimensions=[10,102],sensor_dimensions=[10,17],extra_feature_scale=.05)
 from lc_a_terrain.heading_pose import ORIENTATION_PROFILE,ORIENTATION_SPEC
 manifest.update(experiment_spec=specification(a.experiment),critic_count=model.critic_count,ee_orientation_profile=ORIENTATION_PROFILE,ee_orientation_spec=ORIENTATION_SPEC,reward_term_count=len(audit['after']))
 manifest.update(training_control_task=training_control_task,terrain=a.terrain,terrain_actor=a.terrain_actor,position_reward_boost=a.position_reward_boost)
 manifest.update(actor_fusion=a.actor_fusion,actor_conditioning=a.actor_conditioning if a.actor_fusion!='none' else 'none')
 if a.actor_fusion!='none':
  manifest.update(film_profile='force_history_film_v1',actor_input_dim=model.actor_input_dim,film_force_history=[10,3],film_history_frame='base yaw at each sample timestamp',film_history_scale=.05,film_proprio_features=128,film_force_features=64,film_zero_initial_modulation=True,film_history_reset='zero padding; append current estimate after reset; no previous episode samples')
 if a.actor_conditioning in ('cross_attention','response_prediction'):
  for k in ['film_profile','film_proprio_features','film_force_features','film_zero_initial_modulation','film_force_history','film_history_frame','film_history_scale','film_history_reset']:manifest.pop(k,None)
  manifest.update(conditioning_profile=model.conditioning_profile,force_history_shape=[10,3],force_history_scale=.05,force_history_frame='base yaw at each sample timestamp',force_history_reset='zero padding; no prior episode data',force_query_dim=128,proprio_tokens=[10,128],attention_heads=1,position_encoding='fixed_sinusoidal_10x128_oldest_to_newest',force_gru='128 hidden, zero state per 10-frame window',fusion='LayerNorm(mean(tokens)+W1(cross)+W2(force_query))')
 if a.actor_conditioning=='response_prediction':
  manifest.update(response_spec=model.response_spec,response_head=[128,128,60],response_training_only=True)
  from apn_force.response import SPEC
  assert abs(cfg.rewards.track_lin_vel_xy_exp.params['std']-SPEC['velocity_xy_std'])<1e-10
  # Response target/loss scales intentionally remain the original D specification.
  # Changing environment pose reward does not change auxiliary prediction loss.
 if a.experiment in VARIANTS:
  manifest.update(architecture_spec=model.architecture_spec,contact_spec=model.contact_spec,h2_spec=getattr(model,'h2_spec',None),
   attention_heads=1,attention_head_dim=128,force_history_scale=.05,actor_direct_force_scale=1.,force_loss_scale_N=20.,
   h2_enabled=hasattr(model,'h2_matrix'),response_enabled=hasattr(model,'response_head'),auxiliary_heads_training_only=True)
 manifest['history_encoder_parameters']=sum(p.numel() for p in model.cross.parameters())
 manifest['policy_all_parameters']=sum(p.numel() for p in model.parameters())
 if not manifest['attention_heads']:
  for key in ('force_query_dim','proprio_tokens','position_encoding','force_gru'):manifest.pop(key,None)
  manifest.update(fusion='history_mlp',history_mlp=[880,248,128])
 from apn_force.benchopts import SPEC as SPEED_SPEC
 from apn_force.observer import SPEC as OBS
 from apn_force.residual import OBSERVER_PATH,OBSERVER_SHA
 manifest.update(force_training='frozen_nf9',residual_spec=model.experiment_spec,observer=OBS,closed_loop=env.closed,
   observer_checkpoint=OBSERVER_PATH,observer_sha256=OBSERVER_SHA,observer_iteration=6000,force_input_dimensions=[24,88],
   reset_warmup_frames=24,torque_feedback='NF9 four-substep average',history_span_seconds=.48,
   force_input='24 frames with moving-base momentum prior',sensor_dimensions=[24,17],gate_dimensions=49,force_loss_scale_N=50.)
 manifest.pop('force_hidden_layers',None)
 manifest.pop('extra_feature_scale',None)
 manifest['evaluation_updates']=[2000,5000,10000,20000]
 manifest.update(action_feedback='post_actor_nero23_urdf_wheel50_v1',position_target_limits_rad=cfg.actions.joint_pos.clip,wheel_target_limit_rad_s=50.,policy_action_min=model.action_limit.lower[0].tolist(),policy_action_max=model.action_limit.upper[0].tolist(),ppo_action='raw_gaussian_sample',h2_action='bounded_command')
 manifest['throughput_optimization']=SPEED_SPEC
 manifest['training_terrain_proportions']={k:v.proportion for k,v in cfg.scene.terrain.terrain_generator.sub_terrains.items()}
 if a.terrain:manifest['ee_height_reference']='scan_mean187_v1'
 manifest['position_disturbance'] = a.position_disturbance
 if a.position_disturbance:
  manifest.update(reward_base='A position rewards in every environment', field_parameters=asdict(term(env).state.cfg), disturbance=disturbance_kind,
                  evaluation_disturbance='direct_world_force_v1',anchor_sampling='independent legacy world-RPY sampler; mean187 height and original terrain filter')
 manifest.update(mixed_loads=LOAD_SPEC,active_disturbance=disturbance_kind if a.mode=='train' else 'direct_world_force_v1')
 manifest.update(frozen_parent=True,parent_checkpoint=PARENT_PATH,parent_sha256='5c1c3e5695c78347c81db7b9f3f1fad354a8745bf1f9585f8fa160441d2eb684',parent_iteration=20000,trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
 save('manifest.json',manifest)
 def checkpoint(name):
  metadata=dict(manifest)
  if sampler is not None:metadata['difficulty']=sampler.difficulty.tolist()
  if a.terrain:
   from lc_a_terrain.config import save_terrain
   metadata['terrain_state']=save_terrain(env)
  learner.save(out/name,metadata)
  if not a.preflight:learner.verify_frozen()
 if a.mode=='smoke':
  if a.terrain:
   from lc_a_terrain.verify_heading_pose import verify
   checks,obs=verify(env);save('world_pose_verification.json',checks)
  # Independently cross-check nominal FK/J against PhysX, including frame/point.
  from isaaclab.utils.math import matrix_from_quat
  from apn_force.physics import mv
  robot=env.apn_robot;d=robot.data;R=matrix_from_quat(d.body_link_quat_w[:,env.link0]);zero=torch.zeros(env.num_envs,3,device=env.device)
  q=d.joint_pos[:,env.armids];zq=torch.zeros_like(q);g=mv(R.transpose(-1,-2),torch.tensor(cfg.sim.gravity,device=env.device).expand(env.num_envs,3))
  gtau,J,ee=env.frontend.physics.compute(q,zq,zq,zero,zero,zero,g)
  ei=term(env).ee;ee_measured=mv(R.transpose(-1,-2),d.body_link_pos_w[:,ei]-d.body_link_pos_w[:,env.link0])
  # World positions span hundreds of metres at 4096 envs. Account for float32
  # cancellation in the PhysX link-position subtraction, not kinematic error.
  fk_atol=2e-5+4*torch.finfo(d.body_link_pos_w.dtype).eps*float(d.body_link_pos_w.abs().max())
  torch.testing.assert_close(ee,ee_measured,atol=fk_atol,rtol=2e-5)
  jac=robot.root_physx_view.get_jacobians()[:,ei,:3,[i+6 for i in env.armids]]
  # The arm columns are invariant to the floating base columns; massless EE has COM at its origin.
  J_measured=R.transpose(-1,-2)@jac
  # PhysX Jacobian lever arms use the same world-position differences.
  torch.testing.assert_close(J,J_measured,atol=fk_atol,rtol=2e-5)
  sim_g=robot.root_physx_view.get_gravity_compensation_forces()[:,[i+6 for i in env.armids]]
  torch.testing.assert_close(gtau,sim_g,atol=.02,rtol=.005)
  physics_reference={'fk_max_abs_m':float((ee-ee_measured).abs().max()),'fk_world_float_tolerance_m':fk_atol,'jacobian_max_abs':float((J-J_measured).abs().max()),'gravity_torque_max_abs_Nm':float((gtau-sim_g).abs().max())}
  c=term(env);ids=torch.arange(env.num_envs,device=env.device);mask=ids%2==0
  c.override={'disturbance_enabled':mask,'mode':mask,'free':torch.zeros_like(mask),'command':torch.tensor([20.,-10.,30.],device=env.device).expand(env.num_envs,-1)};c._update_command()
  if a.position_disturbance:
   last_wrench = torch.zeros_like(c.state.external_w)
   apply_force = c.apply_force
   def record_wrench():
    apply_force()
    last_wrench.copy_(c.state.external_w)
   c.apply_force = record_wrench
   assert cfg.commands.disturbance_anchor is not None
  start=env.sample_count;initial=env.frontend.history.clone();maxforce=0.;samples=[]
  for _ in range(max(40,a.steps)):
   with torch.no_grad():obs,r,d,t,_=env.step(model(*args_of(obs)))
   assert all(torch.isfinite(v).all() for v in obs.values()) and torch.isfinite(r).all()
   if a.position_disturbance:
    from force_control.isaac import masked_pose_command
    assert not c.state.mode.any() and not c.command.any()
    torch.testing.assert_close(masked_pose_command(env),env.command_manager.get_command('ee_pose'))
    assert c.state.external_w.abs().max() <= c.state.cfg.force_limit_n
    assert not c.state.external_w[~mask].any()
    # APN labels use the yaw at the end of the completed physics interval.
    from force_control.core import yaw_rotate, yaw_angle
    world_label = yaw_rotate(obs['estimator'][:,3:6], yaw_angle(env.apn_robot.data.root_quat_w))
    ongoing=~(d|t)
    torch.testing.assert_close(world_label[ongoing],last_wrench[ongoing],atol=2e-4,rtol=1e-4)
   maxforce=max(maxforce,float(c.state.external_w.abs().max()));samples.append(env.sample_count)
  if a.position_disturbance:c.apply_force = apply_force
  assert env.sample_count-start==max(40,a.steps),'Not exactly 50Hz'
  assert env.physics_sample_count>=4*(env.sample_count-start)
  assert maxforce>0 and obs['apn_valid'].sum()>0
  if config.variant=='residual_inputs':
   h=obs['apn_history'];assert h.shape==(env.num_envs,10,17)
   valid=obs['apn_valid'].bool()
   torch.testing.assert_close(h[valid,-1,:3],obs['apn_phy'][valid])
   torch.testing.assert_close(h[valid,-1,3:10],obs['apn_gate'][valid,:7])
   torch.testing.assert_close(h[valid,-1,10:],obs['apn_gate'][valid,14:21])
  else:
   assert obs['apn_history'].numel()==0
  if config.variant=='mlp':
   assert obs['policy'].data_ptr()==env.pack(obs)['policy'].data_ptr()
   assert not env.frontend.history.any(), 'Pure WBC MLP must not sample extra sensors'
  paired=(obs['apn_rotation']@obs['apn_force_truth'][:,:,None]).squeeze(-1)
  torch.testing.assert_close(paired,obs['estimator'][:,3:6],atol=1e-4,rtol=1e-4)
  # No label mutation can affect actor inputs or inference.
  with torch.no_grad():before=model(*args_of(obs)).clone();obs['apn_force_truth'].add_(12345);after=model(*args_of(obs));torch.testing.assert_close(before,after)
  resetids=ids[:max(1,env.num_envs//2)];env._reset_idx(resetids)
  assert not env.frontend.history[resetids].any() and not env.frontend.phy[resetids].any()
  c.override=None;obs,_=env.reset();oldhash=model_hash(model.actor);nnold=model_hash(model.estimator);forceold=model_hash(model.estimator.force_head);gateold=model_hash(model.estimator.gate);losses=[]
  for _ in range(5):
   batch,obs=learner.collect(env,obs);losses.append(learner.update(batch))
  assert oldhash!=model_hash(model.actor) and nnold!=model_hash(model.estimator)
  force_changed=forceold!=model_hash(model.estimator.force_head);gate_changed=gateold!=model_hash(model.estimator.gate)
  assert force_changed==model.estimator.learn_force
  assert gate_changed==(a.variant=='apn')
  checkpoint('smoke_checkpoint.pt')
  restored=Learner(Policy(*dims,config).to(a.device),config);restored.load(out/'smoke_checkpoint.pt')
  assert all(torch.equal(v,restored.model.state_dict()[k]) for k,v in model.state_dict().items())
  ex=torch.jit.load(str(out/'smoke_checkpoint.jit'),map_location=a.device)
  with torch.no_grad():torch.testing.assert_close(ex(*args_of(obs)),model(*args_of(obs)))
  save('smoke_result.json',{'pass':True,'variant':a.variant,'updates':learner.iteration,'actor_changed':True,'estimator_changed':True,'force_head_changed':force_changed,'gate_changed':gate_changed,'finite':True,'losses':losses,'physics_reference':physics_reference,'sensor_hz':50,'no_gt_leak_test':True,'partial_reset_cleared':True,'checkpoint_export_parity':True,'maximum_applied_force_N':maxforce,'physics_substeps':env.physics_sample_count,'sensor_samples':env.sample_count,'no_trained_accuracy_claim':True,'formal_training_started':False,'force_input':manifest['force_input'],'no_extra_sensor_sampling':config.variant=='mlp','empty_duplicate_history':obs['apn_history'].numel()==0})
 elif a.mode=='stage':
  from force_control.stage_eval import evaluate
  if a.terrain:evaluate=stage_module.evaluate
  diagnostics=[]
  class Adapter:
   def estimator(self,h):
    with torch.no_grad():
     f=env.shadow;est,nnf,alpha,fused=model.estimator.components(h,f.history,f.phy,f.gate,env.apn_rotation)
     diagnostics.append({'F_uniform_base':model.estimator.last_uniform.cpu().numpy().copy(),'joint_weights':model.estimator.last_weight.cpu().numpy().copy(),'F_phy_base':f.phy.cpu().numpy().copy(),'F_neural_base':nnf.cpu().numpy().copy(),'F_fused_base':fused.cpu().numpy().copy(),'F_truth_base':env.apn_truth.cpu().numpy().copy(),'alpha':alpha.cpu().numpy().copy(),'valid':(f.age>=24).cpu().numpy().copy()})
     return est
   def policy_input(self,obs):return obs['policy']
   def __call__(self,h):
    args=[h,env.shadow.history,env.shadow.phy,env.shadow.gate,env.apn_rotation]
    if a.actor_fusion!='none':args.append(env.film_history.history)
    return model.deterministic(env,*args)
  adapter=Adapter();summary=evaluate(env,adapter,out,a.checkpoint,a.steps)
  from apn_force.physics import check_solver_status
  check_solver_status()
  summary['protocol']=summary['protocol'].replace('30s;',f'{a.steps*env.step_dt:g}s;').replace('noise off','policy observation noise off; APN sensor noise '+('unused (WBC history only)' if config.variant=='mlp' else 'on' if config.sensor_noise else 'off'))
  diag={k:np.stack([d[k] for d in diagnostics]) for k in diagnostics[0]}
  assert all(np.isfinite(v).all() for v in diag.values())
  np.savez_compressed(out/'estimator_components.npz',**diag)
  summary['apn']={'variant':a.variant,'sample_hz':50,'history_frames':24,'internal_force_frame':'base yaw' if config.variant=='mlp' else 'link0','physics_component_computed':config.variant!='mlp','neural_output_semantics':'residual' if model.estimator.residual else 'full force' if model.estimator.learn_force else 'unused','valid_samples':int(diag['valid'].sum()),'alpha_mean':float(diag['alpha'].mean()),'force_vector_rmse_N_valid':float(np.sqrt(np.mean(np.sum((diag['F_fused_base']-diag['F_truth_base'])[diag['valid']]**2,axis=-1)))) if diag['valid'].any() else None}
  summary.update(estimator_kind='nf9',closed_loop=True,experiment_spec=specification(a.experiment),ee_orientation_spec=ORIENTATION_SPEC)
  save('summary.json',summary)

 else:
  if learner.iteration>=a.iterations:raise ValueError('Already at total budget')
  train_s=0.;eval_s=0.;index={}
  while learner.iteration<a.iterations:
   tic=time.monotonic();batch,obs=learner.collect(env,obs);loss=learner.update(batch);train_s+=time.monotonic()-tic
   if sampler is not None:
    avg=sampler.cost/sampler.samples.clamp_min(1)
    sampler.difficulty.lerp_(torch.where(sampler.samples>0,avg,sampler.difficulty),.05)
    loss.update(difficulty_min=float(sampler.difficulty.min()),difficulty_max=float(sampler.difficulty.max()),active_bins=int((sampler.samples>0).sum()))
    sampler.samples.zero_();sampler.cost.zero_()
   now=learner.iteration;progress={'stage':'training','completed_updates':now,'total_updates':a.iterations,'loss':loss,'updated_at':time.time(),'training_seconds':train_s,'evaluation_seconds':eval_s,'real_samples_total':now*24*env.num_envs,'imagined_samples':0}
   if now==1 or now%100==1:
    with (out/'prime_metrics.jsonl').open('a') as stream:
     stream.write(json.dumps(dict(iteration=now,loss=loss),allow_nan=False)+'\n')
   if now==1 or now%10==0 or 'draws' not in locals():
    draws=dict(zip(('zero','direct','spring'),env.mixed_loads.count.tolist()))
   progress['load_draws']=draws
   save('status.json',progress)
   evaluate_now=a.eval_interval>0 and (now%a.eval_interval==0 or now in (2000,5000))
   if now%500==0 or now==a.iterations or evaluate_now:checkpoint(f'checkpoint_{now:07d}.pt')
   if evaluate_now:
    cp=out/f'checkpoint_{now:07d}.pt';stage=out/'evaluation'/f'stage_{now:07d}'
    cmd=[sys.executable,str(Path(__file__).resolve()),'--mode','stage','--variant',a.variant,'--checkpoint',str(cp),'--output',str(stage),'--steps',str(a.eval_steps),'--headless','--device',a.device]
    if a.position_disturbance:cmd.append('--position-disturbance')
    cmd+=['--control-task',a.control_task,'--experiment',a.experiment]
    if a.terrain:cmd.append('--terrain-actor' if a.terrain_actor else '--terrain')
    if a.actor_fusion!='none':cmd+=['--actor-fusion',a.actor_fusion,'--actor-conditioning',a.actor_conditioning]
    cmd.append('--position-reward-boost' if a.position_reward_boost else '--no-position-reward-boost')
    if a.sensor_noise_off:cmd.append('--sensor-noise-off')
    if a.kit_args:cmd+=['--kit_args',a.kit_args]
    save('status.json',dict(progress,stage='evaluating'));tic=time.monotonic()
    with (out/f'eval_{now:07d}.log').open('w') as f:rc=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT).returncode
    eval_s+=time.monotonic()-tic
    if rc:raise RuntimeError(f'Evaluation failed {rc}; checkpoint preserved')
    stage_status=json.loads((stage/'status.json').read_text());assert stage_status['stage']=='complete','Evaluation did not complete'
    summary=json.loads((stage/'summary.json').read_text());assert summary['finite'] and summary['checkpoint_sha256']==digest(cp)
    index[str(now)]={'exit_code':rc,'summary':str(stage/'summary.json'),'checkpoint_sha256':digest(cp)};save('evaluation_index.json',index)
    from apn_force.nero_review import check_model,check_stage
    check_model(cp,now,loss)
    sig=digest(cp)
    fixed=check_stage(stage,sig,now)
    schedule=Path(__file__).resolve().with_name('schedule.npz')
    rnd=out/'random_ee'/stage.name
    rnd.parent.mkdir(exist_ok=True)
    extra=cmd.copy();extra[extra.index('--output')+1]=str(rnd)
    child_env=dict(os.environ,NERO_RANDOM_EE='1',RANDOM_EE_SCHEDULE=str(schedule))
    tic=time.monotonic()
    with (out/f'random_{now:07d}.log').open('w') as f:
     subprocess.run(extra,env=child_env,stdout=f,stderr=subprocess.STDOUT,check=True)
    eval_s+=time.monotonic()-tic
    rand=check_stage(rnd,sig,now,schedule)
    passed=all(v['failed_envs']<392 for v in (fixed,rand))
    save(f'nero_review_{now:07d}.json',dict(iteration=now,checkpoint_sha256=sig,finite_model_and_both_adams=True,fixed=fixed,random_ee=rand,passed=passed))
    if not passed:raise RuntimeError('All environments failed in a NERO evaluation. Hold at checkpoint for review.')

   if now%10==0:print(json.dumps(progress),flush=True)
  save('training_complete.json',{'updates':learner.iteration,'training_seconds':train_s,'evaluation_seconds':eval_s,'real_samples_total':learner.iteration*24*env.num_envs,'imagined_samples':0})
 save('status.json',{'stage':'complete','mode':a.mode,'variant':a.variant,'completed_updates':learner.iteration,'updated_at':time.time()})
exit_code=0
try:main()
except BaseException:
 exit_code=1;save('status.json',{'stage':'failed','traceback':traceback.format_exc()});traceback.print_exc()
finally:
 try:
  if ENV is not None:ENV.close()
 except BaseException:
  exit_code=1;save('status.json',{'stage':'failed','traceback':traceback.format_exc()});traceback.print_exc()
 save('job_exit.json',{'exit_code':exit_code,'finished_at':time.time()})
 # Isaac Sim shutdown_and_release_framework terminates Python with code 0.
 # Preserve failure codes before that native shutdown; the OS releases this
 # isolated failed process's resources. Never apply this to another process.
 if exit_code:
  sys.stdout.flush();sys.stderr.flush();os._exit(exit_code)
 app.close()
sys.exit(exit_code)
