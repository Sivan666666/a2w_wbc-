"""Read-only force recording during the four already scheduled physical substeps."""
import torch
from .response_env import ResponseEnv
from .response import conjugate,rotate,yaw_quat
from force_control.isaac import term

class H2Env(ResponseEnv):
 def attach(self,nominal_urdf,config):
  super().attach(nominal_urdf,config)
  self.h2_force_sum=torch.zeros(self.num_envs,3,device=self.device)
  self.h2_force_samples=0
  original=self.scene.update
  def update(dt):
   original(dt)
   if self.in_control_step:
    # ForceCommand.apply_force already applied this value before this physics step.
    self.h2_force_sum.add_(term(self).state.external_w)
    self.h2_force_samples+=1
  self.scene.update=update
 def step(self,action):
  self.h2_force_sum.zero_();self.h2_force_samples=0
  q0=yaw_quat(self.apn_robot.data.root_quat_w).clone()
  result=super().step(action)
  self.h2_applied_force=rotate(conjugate(q0),self.h2_force_sum/max(1,self.h2_force_samples)).detach().clone()
  self.h2_force_complete=self.h2_force_samples==self.cfg.decimation
  if hasattr(self,'prev_u'):
   self.prev_u.copy_(self.applied_u)
   self.prev_u[result[2]|result[3]]=0.
  return result
