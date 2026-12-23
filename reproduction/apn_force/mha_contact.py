"""Single head CA or MLP, contact force, optional Response and observed-trajectory H2."""
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F
from force_control.learning import mlp
from .model import Estimator
from .action_feedback import ActionLimiter
from .benchopts import update_fast
from .cross_policy import ForceQueryCross,CrossPolicy,CrossLearner
from .response import SPEC as RESPONSE_SPEC,response_loss
from .h2 import specification as h2_specification,component_scale,observed_motion_loss

VARIANTS={'pose06_contact_mha_full':(True,True),'pose06_contact_mha_no_aux':(False,False),
 'pose06_contact_mha_response_only':(True,False),'pose06_contact_mha_h2_only':(False,True),
 'pose06_contact_mha_h2_only_posture':(False,True),
 'pose06_contact_mha_full_posture':(True,True),
 'pose06_contact_mha_full_posture_default15':(True,True),
 'pose06_contact_mha_full_height_target':(True,True),
 'pose06_low_base24':(True,True),
 'pose06_low_joint24':(True,True)}
from . import prime
VARIANTS.update({key:(True,True) for key in prime.PROFILES})
VARIANTS[prime.CD]=(True,True)
CONTACT_SPEC=dict(profile='residual_final_force_soft_contact_v1',threshold_N=.01,
 gate='sigmoid(linear64to1) from original residual encoder64',
 output='g*(physics_force+residual_force)',force_loss='original normalized final-force MSE; no extra raw residual MSE',
 bce_weight=1.,force_mse_weight=1.,mask='same estimator valid/warmup mask',
 gradient='force MSE and BCE update contact gate; force branch excluded from PPO',extra_simulation_steps=0)
CONSISTENCY_SPEC=dict(profile='h2_observed_one_step_future_force_consistency_v1',horizon_steps=1,
 original_response='unchanged five-horizon head and loss',
 conditional_head='fused128+executed_action23+future_actual_force3 ->128->128->12 normalized next-step motion',
 target='actual observed next-step motion; true-force conditioning training-only',
 h2='original H2 force-affine one-step observed-motion reconstruction',
 consistency='q(context,F+delta)-q(context,F)-J(context)*delta/20N in normalized response coordinates',
 delta='six +/-1N Cartesian basis offsets to FUTURE interval force input only',
 weights=dict(original_response=1.,h2_dynamics=1.,conditional_response=1.,consistency=1.,matrix_l2=1e-4),
 history_perturbed=False,simulation_perturbed=False,extra_simulation_steps=0,
 gradient='consistency trains conditional head, J and shared fused feature; no teacher matrix labels',
 interpretation='observational conditional response coefficient, not certified causal physical derivative')

FORCE_SCALES=dict(ca_history_N=20.,actor_direct_N=1.,h2_true_force_N=20.0,force_loss_N=20.,
 estimator_extra_history_scale=.05,residual_output_scale_N=20.,physical_evaluation_unit='N')

def architecture_spec(profile):
 response,h2=VARIANTS[profile]
 return dict(profile='nero_v13/'+profile,action_feedback='post_actor_nero23_urdf_wheel50_v1',training_loads='mixed_55direct_20spring_25zero_v1',response_enabled=response,h2_enabled=h2,
  prime=copy.deepcopy(prime.SPECS.get(profile)),attention_heads=1,attention_head_dim=128,actor_feature='history_velocity_optional_force_fused_optional_ee',actor_dim=1016,base_velocity='z_t -> 128 -> 64 -> 3',explicit_ee=False,implicit_ee=True,force_estimator=True,fusion_kind='force_query_ca',
  contact=copy.deepcopy(CONTACT_SPEC),force_scales=copy.deepcopy(FORCE_SCALES),
  response_spec=copy.deepcopy(RESPONSE_SPEC) if response else None,
  h2_spec=h2_specification(False) if h2 else None,consistency_head=h2,consistency=CONSISTENCY_SPEC if h2 else None,extra_simulation_steps=0)

class ContactEstimator(Estimator):
 def __init__(self,history_dim,cfg):
  super().__init__(history_dim,cfg)
  del self.aux
  self.contact_head=nn.Linear(64,1)
  nn.init.zeros_(self.contact_head.weight);nn.init.zeros_(self.contact_head.bias)
 def force_components(self,h,phy,z):
  features=self.encoder(h);residual=self.force_head(features)*20.
  probability=torch.sigmoid(self.contact_head(features))
  return residual,probability,probability*(phy+residual)
 def components(self,h,x,phy,z,rotation):
  residual,gate,force=self.force_components(self.force_input(h,x),phy,z)
  projected=(rotation@force.unsqueeze(-1)).squeeze(-1)
  pad=torch.zeros_like(projected)
  return torch.cat((pad,projected,pad),-1),residual,gate,force
 def for_policy(self,h,x,phy,z,rotation):
  with torch.no_grad():
   return self.components(h,x,phy,z,rotation)[0]
 def supervision(self,h,x,phy,z,rotation,target,force_truth_base,valid):
  h=h[:,:self.input_history_dim]
  features=self.encoder(self.force_input(h,x));residual=self.force_head(features)*20.;logits=self.contact_head(features).squeeze(-1)
  probability=torch.sigmoid(logits);force=probability[:,None]*(phy+residual)
  mask=valid.float();den=mask.sum().clamp_min(1)
  mse=(((force-force_truth_base)/20.).square().mean(-1)*mask).sum()/den
  truth=(force_truth_base.norm(dim=-1)>.01).float()
  bce=(F.binary_cross_entropy_with_logits(logits,truth,reduction='none')*mask).sum()/den
  self.latest_contact_metrics=dict(contact_bce=bce.detach(),contact_force_mse=mse.detach(),contact_probability_mean=(probability*mask).sum().detach()/den,
    contact_truth_fraction=(truth*mask).sum().detach()/den)
  return mse+bce,torch.stack((mse.detach(),bce.detach(),probability.mean().detach()))

class MultiHeadContactPolicy(CrossPolicy):
 def __init__(self,h,c,a,cfg,profile):
  super().__init__(h,c,a,cfg,'append')
  response,h2=VARIANTS[profile]
  self.cross=ForceQueryCross();self.estimator=ContactEstimator(h,cfg)
  self.actor_conditioning='response_prediction' if response else 'cross_attention'
  self.conditioning_profile='nero_v13/'+profile
  self.architecture_spec=architecture_spec(profile);self.contact_spec=CONTACT_SPEC
  if response:
   self.response_head=mlp(128,[128],60);self.response_spec=copy.deepcopy(RESPONSE_SPEC)
  if h2:
   self.conditional_response=mlp(154,[128,128],12)
   self.h2_matrix=mlp(128,[128],36);self.h2_baseline=mlp(873,[256,128],12)
   self.h2_spec=h2_specification(False);self.register_buffer('h2_scale',component_scale())
  self.velocity_head=mlp(128,[128,64],3)
  self.actor_input_dim=1016
  self.actor=prime.StateActor()
  self.action_limit=ActionLimiter()
  self.state_decoder=mlp(32,[64],6)
 def distribution(self,h,x,phy,z,rotation,force_history):
  mu=self.actor(self.policy_features(h,x,phy,z,rotation,force_history))
  return torch.distributions.Normal(mu,self.log_std.exp().expand_as(mu))
 def forward(self,h,x,phy,z,rotation,force_history):
  return self.action_limit(self.actor(self.policy_features(h,x,phy,z,rotation,force_history)))
 def policy_features(self,h,x,phy,z,rotation,force_history):
  fused=self.cross(h,force_history)
  velocity=self.velocity_head(fused)
  force=self.estimator.for_policy(h,x,phy,z,rotation)[:,3:6]
  if update_fast():
   self._bench_fused=fused
   self._bench_velocity=velocity
  return torch.cat((h,velocity,force,fused),-1)

class MultiHeadContactExport(nn.Module):
 def __init__(self,model):
  super().__init__()
  self.action_limit=copy.deepcopy(model.action_limit).cpu()
  self.velocity_head=copy.deepcopy(model.velocity_head).cpu()
  self.estimator=copy.deepcopy(model.estimator).cpu()
  self.cross=copy.deepcopy(model.cross).cpu();self.actor=copy.deepcopy(model.actor).cpu()
 def forward(self,h,x,phy,z,rotation,force_history):
  fused=self.cross(h,force_history)
  velocity=self.velocity_head(fused)
  force=self.estimator.for_policy(h,x,phy,z,rotation)[:,3:6]
  return self.action_limit(self.actor(torch.cat((h,velocity,force,fused),-1)))
 @torch.jit.export
 def estimate(self,h,x,phy,z,rotation):return self.estimator(h,x,phy,z,rotation)
 @torch.jit.export
 def attention_weights(self,h,force_history):return self.cross.attend(h,force_history)[1]

class MultiHeadContactLearner(CrossLearner):
 def auxiliary_loss(self,b):
  fused=self.model._bench_fused if update_fast() else self.model.cross(b['h'],b['fh'])
  if update_fast():self.model._bench_fused=None
  velocity=self.model._bench_velocity if update_fast() else self.model.velocity_head(fused)
  if update_fast():self.model._bench_velocity=None
  loss=(velocity-b['target'][:,:3]).square().mean()
  metrics={'base_velocity_mse':loss}
  if hasattr(self.model,'state_decoder'):
   from .response import rotation_error_sq
   y=self.model.state_decoder(self.model.actor.encoder(fused))
   t=b['ee_label']
   lp=((y[:,:3]-t[:,:3])/.1).square().sum(-1).mean()
   la=rotation_error_sq(y[:,3:],t[:,3:]).mean()/.04
   loss=loss+lp+la
   metrics.update(ee_state_loss=lp+la,ee_state_pos_mse=lp*.01,ee_state_rot_mse=la*.04)
  if hasattr(self.model,'response_head'):
   pred=self.model.response_head(fused).reshape(-1,5,12)
   lr,rm=response_loss(pred,b['response_target'],b['response_valid'])
   loss=loss+lr;metrics.update(rm,response_loss=lr,response_valid_fraction=b['response_valid'].float().mean())
  if hasattr(self.model,'h2_matrix'):
   m=self.model;z=fused
   j=m.h2_matrix(z).reshape(-1,12,3);force=b['h2_force']/20.;valid=b['response_valid'][:,0]&b['h2_force_valid']
   baseline=m.h2_baseline(torch.cat((b['h'],b['h2_action']),-1));affine=baseline+torch.bmm(j,force.unsqueeze(-1)).squeeze(-1)
   lh,hm=observed_motion_loss(affine/m.h2_scale,b['response_target'][:,0],valid)
   context=torch.cat((z,b['h2_action']),-1);q=m.conditional_response(torch.cat((context,force),-1))
   lq,_=observed_motion_loss(q/m.h2_scale,b['response_target'][:,0],valid)
   deltas=torch.cat((torch.eye(3,device=z.device),-torch.eye(3,device=z.device)),0)/20.
   # Six signed basis directions, batched over the same observations.
   inputs=torch.cat((context[:,None].expand(-1,6,-1),force[:,None]+deltas),-1)
   qp=m.conditional_response(inputs.reshape(-1,154)).reshape(-1,6,12)
   err=(qp-q[:,None]-torch.matmul(deltas,j.transpose(1,2))).square().mean((1,2))
   lc=(err*valid).sum()/valid.sum().clamp_min(1)
   reg=j.square().mean()*1e-4
   metrics.update(hm,h2_dynamics_loss=lh,future_force_response_loss=lq,consistency_loss=lc,h2_matrix_regularization=reg,
    h2_valid_fraction=valid.float().mean(),h2_force_rms_N=b['h2_force'].square().mean().sqrt(),h2_matrix_rms=j.square().mean().sqrt())
   loss=loss+lh+lq+lc+reg
  return loss,metrics
 def export(self,path):torch.jit.script(MultiHeadContactExport(self.model).eval()).save(str(path))
