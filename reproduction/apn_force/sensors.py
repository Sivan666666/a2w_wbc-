"""Causal sensor frontend shared by simulation and deployment adapters.

The simulator adapter differentiates link0-origin velocity to emulate a virtual
IMU mounted at link0. Only noisy acceleration/gyro/gravity are estimator inputs;
world velocity and force truth never enter physics, MLP or gate inputs.
A hardware adapter must transport the actual IMU to link0 with calibrated lever
arm/extrinsics, and supply coordinate acceleration (proper acceleration + g).
"""
import torch
from .physics import mv,estimate_force


class Frontend:
    def __init__(self,n,physics,cfg):
        self.physics=physics;self.cfg=cfg;self.n=n
        kw={'device':physics.device,'dtype':physics.dtype}
        self.history=torch.zeros(n,cfg.history,17 if cfg.variant == "residual_inputs" else 44,**kw)
        self.previous_qd=torch.zeros(n,7,**kw);self.previous_omega=torch.zeros(n,3,**kw)
        self.filtered_qdd=torch.zeros_like(self.previous_qd);self.filtered_alpha=torch.zeros_like(self.previous_omega)
        self.age=torch.zeros(n,device=physics.device,dtype=torch.long)
        self.phy=torch.zeros(n,3,**kw);self.gate=torch.zeros(n,35,**kw)
        self.nominal_tau=torch.zeros(n,7,**kw);self.jacobian=torch.zeros(n,3,7,**kw)
    def reset(self,ids):
        for name in ('history','previous_qd','previous_omega','filtered_qdd','filtered_alpha','age','phy','gate','nominal_tau','jacobian'):getattr(self,name)[ids]=0
    def noise(self,x,sigma):return x+torch.randn_like(x)*sigma if self.cfg.sensor_noise else x.clone()
    @torch.no_grad()
    def push(self,q,qd,tau,previous_action,omega_w,acc_b,gravity_b,R_world_base):
        c=self.cfg;fresh=self.age==0
        q=self.noise(q,c.q_noise);qd=self.noise(qd,c.qd_noise);tau=self.noise(tau,c.torque_noise)
        omega_w=self.noise(omega_w,c.gyro_noise);acc_b=self.noise(acc_b,c.accel_noise)
        qdd=(qd-self.previous_qd)/c.sample_dt;alpha_w=(omega_w-self.previous_omega)/c.sample_dt
        qdd[fresh]=0;alpha_w[fresh]=0
        self.filtered_qdd.lerp_(qdd,c.derivative_alpha);self.filtered_alpha.lerp_(alpha_w,c.derivative_alpha)
        omega_b=mv(R_world_base.transpose(-1,-2),omega_w);alpha_b=mv(R_world_base.transpose(-1,-2),self.filtered_alpha)
        if c.variant=='mlp':
            # Pure neural force has no physical input: do not compute unused RNEA/DLS/SVD.
            nominal=torch.zeros_like(tau);J=torch.zeros_like(self.jacobian)
            phy=torch.zeros_like(self.phy);res=torch.zeros_like(tau);sigma=torch.zeros_like(tau[:,:1])
        else:
            nominal,J,_=self.physics.compute(q,qd,self.filtered_qdd,omega_b,alpha_b,acc_b,gravity_b,fixed_base=c.variant=='fixed_physics')
            phy,res,sigma=estimate_force(J,tau,nominal,c.damping)
        if c.variant == 'residual_inputs':
            # All channels use this same post-physics sample, before reset/warmup masking.
            frame = torch.cat((phy, tau, res), dim=-1)
        else:
            frame=torch.cat((q,qd,self.filtered_qdd,tau,previous_action,acc_b,omega_b,gravity_b/9.81),-1)
        self.history=torch.cat((self.history[:,1:],frame[:,None]),dim=1)
        self.previous_qd.copy_(qd);self.previous_omega.copy_(omega_w);self.age+=1
        self.nominal_tau=nominal;self.jacobian=J;self.phy=phy
        self.gate=torch.cat((tau,nominal,res,acc_b,omega_b,qd,sigma),-1)
        # Derivative/history warmup: do not emit large reset transients to actor.
        invalid=self.age<c.history;self.phy[invalid]=0;self.gate[invalid]=0
        return self.history,self.phy,self.gate,self.age>=c.history
