"""Causal sensor frontend shared by simulation and deployment adapters.

The simulator adapter differentiates link0-origin velocity to emulate a virtual
IMU mounted at link0. Only noisy acceleration/gyro/gravity are estimator inputs;
world velocity and force truth never enter physics, MLP or gate inputs.
A hardware adapter must transport the actual IMU to link0 with calibrated lever
arm/extrinsics, and supply coordinate acceleration (proper acceleration + g).
"""
import torch
from .physics import mv,dls_map
from .observer import GMO_GAIN,DIRECTION_DT


class Frontend:
    def __init__(self,n,physics,cfg):
        self.physics=physics;self.cfg=cfg;self.n=n
        kw={'device':physics.device,'dtype':physics.dtype}
        self.history=torch.zeros(n,24,88,**kw)
        self.extra=torch.zeros(n,17,**kw)
        self.momentum_hat=torch.zeros(n,7,**kw);self.previous_omega=torch.zeros(n,3,**kw)
        self.previous_beta=torch.zeros_like(self.momentum_hat);self.filtered_alpha=torch.zeros_like(self.previous_omega)
        self.age=torch.zeros(n,device=physics.device,dtype=torch.long)
        self.phy=torch.zeros(n,3,**kw);self.gate=torch.zeros(n,49,**kw)
        self.nominal_tau=torch.zeros(n,7,**kw);self.jacobian=torch.zeros(n,3,7,**kw)
    def reset(self,ids):
        for name in ('history','extra','momentum_hat','previous_omega','previous_beta','filtered_alpha','age','phy','gate','nominal_tau','jacobian'):getattr(self,name)[ids]=0
    def noise(self,x,sigma):return x+torch.randn_like(x)*sigma if self.cfg.sensor_noise else x.clone()
    @torch.no_grad()
    def push(self,q,qd,tau,previous_action,omega_w,acc_b,gravity_b,R_world_base):
        c=self.cfg;fresh=self.age==0
        q=self.noise(q,c.q_noise);qd=self.noise(qd,c.qd_noise);tau=self.noise(tau,c.torque_noise)
        omega_w=self.noise(omega_w,c.gyro_noise);acc_b=self.noise(acc_b,c.accel_noise)
        assert c.variant=='residual_inputs'
        dt=c.sample_dt
        alpha_w=(omega_w-self.previous_omega)/dt
        alpha_w[fresh]=0
        self.filtered_alpha.lerp_(alpha_w,c.derivative_alpha)
        Rt=R_world_base.transpose(-1,-2)
        p,beta,J=self.physics.momentum_terms(q,qd,mv(Rt,omega_w),mv(Rt,self.filtered_alpha),
                                             acc_b,gravity_b,DIRECTION_DT)
        # p_dot = tau_motor - beta + J.T F. The motor torque is already an interval mean.
        # Solve r=K*(p-p_hat) implicitly, synchronizing p_hat to p on each reset.
        predicted=self.momentum_hat+dt*(tau-.5*(self.previous_beta+beta))
        predicted=torch.where(fresh[:,None],p,predicted)
        disturbance=(GMO_GAIN/(1.+GMO_GAIN*dt))*(p-predicted)
        self.momentum_hat.copy_(predicted+dt*disturbance)
        self.previous_beta.copy_(beta)
        self.previous_omega.copy_(omega_w)
        self.age+=1
        proj=dls_map(J,c.damping)
        phy=mv(proj,disturbance)
        # Retain NF3 sign convention for the last seven history features.
        self.extra=torch.cat((phy/50.,(tau/20.).clamp(-4.,4.),(-disturbance/20.).clamp(-4.,4.)),1)
        self.nominal_tau=beta;self.jacobian=J;self.phy=phy
        self.gate=torch.cat((disturbance,J.flatten(1),proj.flatten(1)),1)
        # Derivative/history warmup: do not emit large reset transients to actor.
        invalid=self.age<c.history;self.phy[invalid]=0;self.gate[invalid]=0
        return self.history,self.phy,self.gate,self.age>=c.history
