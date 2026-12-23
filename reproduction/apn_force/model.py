"""Six estimators, identical actor/critic interface; no force truth at inference."""
from dataclasses import dataclass,asdict
import torch
from torch import nn
from torch.distributions import Normal
from force_control.learning import mlp
from force_control.inference import POLICY_TERMS

VARIANTS=('apn','residual_inputs','residual','mlp','mobile_physics','fixed_fusion','fixed_physics')
@dataclass
class APNConfig:
    variant:str='residual_inputs'
    history:int=10
    architecture:str="wbc10_4hidden_supervised_force_v2"
    damping:float=.03
    fixed_weight:float=.5
    sample_dt:float=.02
    derivative_alpha:float=.25
    sensor_noise:bool=True
    q_noise:float=.0005
    qd_noise:float=.005
    torque_noise:float=.05
    accel_noise:float=.03
    gyro_noise:float=.002
    armature:float=.01
    def __post_init__(self):
        if self.variant not in VARIANTS:raise ValueError(self.variant)
        if self.history!=10 or self.sample_dt<=0 or self.damping<=0:raise ValueError('Invalid timing/damping')
        if not 0<self.derivative_alpha<=1 or not 0<=self.fixed_weight<=1:raise ValueError('Invalid filter/fusion')

class Estimator(nn.Module):
    def __init__(self,history_dim,cfg):
        super().__init__();self.variant=cfg.variant;self.fixed_weight=cfg.fixed_weight;self.input_history_dim=history_dim
        self.aux=mlp(history_dim,[256,128],6)  # base velocity and EE position unchanged targets
        self.use_force_history = cfg.variant == 'residual_inputs'
        self.residual = cfg.variant in ('residual', 'residual_inputs')
        self.learn_force = self.residual or cfg.variant in ('apn', 'mlp', 'fixed_fusion')
        self.history_length = cfg.history
        self.term_blocks = [width * cfg.history for _, width in POLICY_TERMS]
        input_dim = history_dim + (17 * cfg.history if self.use_force_history else 0)
        self.encoder=mlp(input_dim,[256,128,64],64)
        self.encoder.add_module("last_activation",nn.ELU())
        self.force_head=nn.Linear(64,3)
        self.gate=mlp(44,[64,32],1)
        # Fixed physical units normalization, not rollout-dependent batch statistics.
        self.register_buffer('gate_scale',torch.tensor([.05]*9+[.05]*21+[.1]*3+[.1]*3+[.1]*7+[10.]))
        nn.init.zeros_(self.gate[-1].weight);nn.init.zeros_(self.gate[-1].bias)
        if not self.learn_force:
            for p in list(self.encoder.parameters())+list(self.force_head.parameters()):p.requires_grad_(False)
        if self.variant!='apn':
            for p in self.gate.parameters():p.requires_grad_(False)
    def force_input(self,h,x):
        if not self.use_force_history:
            return h
        # Isaac supplies one chronological block per WBC observation term.
        frames = [block.reshape(h.shape[0], self.history_length, -1)
                  for block in h.split(self.term_blocks, dim=1)]
        frames.append(x * 0.05)  # fixed input scales: 20 N and 20 Nm
        return torch.cat(frames, dim=-1).flatten(1)

    def force_components(self,h,phy,z):
        nn_force=torch.zeros_like(phy)
        if self.learn_force:nn_force=self.force_head(self.encoder(h))*20.
        alpha=torch.zeros_like(phy[:,:1])
        if self.variant=='apn':
            gate_input=torch.cat((phy,nn_force,phy-nn_force,z),-1)
            alpha=torch.sigmoid(self.gate(gate_input*self.gate_scale));force=alpha*phy+(1-alpha)*nn_force
        elif self.residual:force=phy+nn_force
        elif self.variant=='mlp':force=nn_force
        elif self.variant=='fixed_fusion':
            alpha=torch.ones_like(alpha)*self.fixed_weight;force=alpha*phy+(1-alpha)*nn_force
        else:alpha=torch.ones_like(alpha);force=phy
        return nn_force,alpha,force
    def components(self,h,x,phy,z,rotation):
        h=h[:,:self.input_history_dim]
        aux=self.aux(h);nn_force,alpha,force=self.force_components(self.force_input(h,x),phy,z)
        force_yaw=force if self.variant=='mlp' else (rotation@force.unsqueeze(-1)).squeeze(-1)
        return torch.cat((aux[:,:3],force_yaw,aux[:,3:]),-1),nn_force,alpha,force
    def for_policy(self,h,x,phy,z,rotation):
        # PPO can learn how to USE force, but cannot alter force estimation or gating.
        h=h[:,:self.input_history_dim]
        aux=self.aux(h)
        with torch.no_grad():
            _,_,force=self.force_components(self.force_input(h,x),phy,z)
            force_yaw=force if self.variant=='mlp' else (rotation@force.unsqueeze(-1)).squeeze(-1)
        return torch.cat((aux[:,:3],force_yaw,aux[:,3:]),-1)
    def forward(self,h,x,phy,z,rotation):return self.components(h,x,phy,z,rotation)[0]
    def supervision(self,h,x,phy,z,rotation,target,force_truth_base,valid):
        est,nnf,alpha,fused=self.components(h,x,phy,z,rotation)
        aux=((est[:,:3]-target[:,:3])**2).mean()+((10*(est[:,6:]-target[:,6:]))**2).mean()
        def mse(y,t):return (((.05*(y-t))**2).mean(-1)*valid).sum()/valid.sum().clamp(min=1)
        neural=aux*0;fusion=aux*0
        if self.variant in ('apn','fixed_fusion'):
            neural=mse(nnf,force_truth_base);fusion=mse(fused,force_truth_base)
        elif self.residual:neural=mse(nnf,force_truth_base-phy)
        elif self.variant=='mlp':neural=mse(nnf,force_truth_base)
        return aux+neural+fusion,torch.stack((aux.detach(),neural.detach(),fusion.detach(),alpha.mean().detach()))

class Policy(nn.Module):
    def __init__(self,history_dim,critic_dim,action_dim,cfg):
        super().__init__();self.history_dim=history_dim;self.critic_dim=critic_dim;self.action_dim=action_dim
        self.estimator=Estimator(history_dim,cfg);self.actor=mlp(history_dim+9,[512,256,128],action_dim)
        self.critic=mlp(history_dim+critic_dim,[512,256,128],1);self.log_std=nn.Parameter(torch.zeros(action_dim))
    def forward(self,h,x,phy,z,rotation):return self.actor(torch.cat((h,self.estimator.for_policy(h,x,phy,z,rotation)),-1))
    def distribution(self,h,x,phy,z,rotation):return Normal(self(h,x,phy,z,rotation),self.log_std.exp().expand(h.shape[0],-1))
    def value(self,h,c):return self.critic(torch.cat((h,c),-1)).squeeze(-1)

class Export(nn.Module):
    """Deployment reuses WBC history; physical variants also supply nominal physics, never GT."""
    def __init__(self,model):
        super().__init__();import copy
        self.estimator=copy.deepcopy(model.estimator).cpu();self.actor=copy.deepcopy(model.actor).cpu()
    def forward(self,h,x,phy,z,rotation):return self.actor(torch.cat((h,self.estimator.for_policy(h,x,phy,z,rotation)),-1))
    @torch.jit.export
    def estimate(self,h,x,phy,z,rotation):return self.estimator(h,x,phy,z,rotation)
