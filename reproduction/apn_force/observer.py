"""NERO 50 Hz force observer. No simulator truth enters inference."""
import torch
from torch import nn

GMO_GAIN=50.0
DIRECTION_DT=0.001
SPEC = dict(profile='nf9', weight_floor=.1, consistency_scale_Nm=1., confidence_loss_weight=.05, prior='moving_base_generalized_momentum', gain_per_s=GMO_GAIN,
            directional_dt=DIRECTION_DT, integration='implicit_euler_trapezoidal_bias', history=[24,88], torque_substeps=4, lags=[1,2,4,8,16],
            frame='link0', damping=.03, force_scale_N=50., torque_scale_Nm=20.,
            contact_gate=False, ppo_gradient=False, torque_loss_weight=1.)

class Observer(nn.Module):
    learn_force=True
    residual=True
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(24*88,512),nn.ELU(),nn.Linear(512,256),nn.ELU(),nn.Linear(256,128),nn.ELU())
        self.recent=nn.Sequential(nn.Linear(38*6,256),nn.ELU(),nn.Linear(256,128),nn.ELU())
        self.combine=nn.Sequential(nn.Linear(256,192),nn.ELU(),nn.Linear(192,128),nn.ELU())
        self.force_head=nn.Linear(128,7)
        nn.init.zeros_(self.force_head.weight)
        nn.init.zeros_(self.force_head.bias)

        # Equal initial weights recover NF8 exactly, including the damping term.
        self.reliability=nn.Sequential(nn.Linear(135,64),nn.ELU(),nn.Linear(64,7))
        nn.init.zeros_(self.reliability[-1].weight)
        nn.init.zeros_(self.reliability[-1].bias)

    def weighted(self,x,phy,z):
        # Frames hold 71 proprioceptive channels + 3 prior + 7 torque + 7 imbalance.
        arm=torch.cat((x[:,:,18:25],x[:,:,37:44],x[:,:,60:67],x[:,:,71:]),2)
        now=arm[:,-1]
        change=torch.cat((now,now-arm[:,-2],now-arm[:,-3],now-arm[:,-5],now-arm[:,-9],now-arm[:,-17]),1)
        embedding=self.combine(torch.cat((self.encoder(x.flatten(1)),self.recent(change)),1))
        correction=self.force_head(embedding)
        # z contains estimated external joint torque from the momentum observer, J, and its damped inverse map.
        tau=z[:,:7]+20.*correction
        solve=z[:,28:49].reshape(-1,3,7)
        from .physics import dls_map
        J=z[:,7:28].reshape(-1,3,7)
        uniform=torch.bmm(solve,tau.unsqueeze(-1)).squeeze(-1)
        mismatch=(tau-torch.bmm(J.transpose(1,2),uniform.unsqueeze(-1)).squeeze(-1)).detach()
        cue=torch.log1p(mismatch.abs()/SPEC['consistency_scale_Nm'])
        logits=self.reliability(torch.cat((embedding,cue),dim=1))
        logp=torch.log_softmax(logits,dim=1)
        floor=SPEC['weight_floor']
        weight=floor+(1.-floor)*7.*logp.exp()
        root=weight.sqrt()
        projection=dls_map(J*root.unsqueeze(1),SPEC['damping'])
        force=torch.bmm(projection,(tau*root).unsqueeze(-1)).squeeze(-1)
        return force,tau,uniform,weight,logp

    def predict(self,x,phy,z):
        force,tau,uniform,weight,_=self.weighted(x,phy,z)
        self.last_uniform=uniform.detach()
        self.last_weight=weight.detach()
        return force,tau

    def components(self,h,x,phy,z,rotation):
        force,_=self.predict(x,phy,z)
        rotated=torch.bmm(rotation,force.unsqueeze(-1)).squeeze(-1)
        pad=torch.zeros_like(force)
        # Adapter keeps the legacy layout. Alpha=1 means no contact gate.
        return torch.cat((pad,rotated,pad),-1),force-phy,torch.ones_like(force[:,:1]),force

    def forward(self,h,x,phy,z,rotation):
        return self.components(h,x,phy,z,rotation)[0]

    def for_policy(self,h,x,phy,z,rotation):
        return self.forward(h,x,phy,z,rotation).detach()

    def supervision(self,h,x,phy,z,rotation,target,force_truth_base,valid):
        force,tau,uniform,weight,logp=self.weighted(x,phy,z)
        w=valid.flatten().float()*(1+.5*torch.exp(-force_truth_base.norm(dim=1)/10))
        den=w.sum().clamp_min(1.)
        # Directly regress the desired residual (F_true - F_phy).
        e2=(((force-phy)-(force_truth_base-phy))/50.).square().sum(1)
        force_loss=(w*((e2+.0001).sqrt()+.5*e2)).sum()/den
        tau_loss=force_loss.new_zeros(())
        J=z[:,7:28].reshape(-1,3,7)
        gt=torch.bmm(J.transpose(1,2),force_truth_base.unsqueeze(-1)).squeeze(-1)
        err=((tau-gt)/20.).square().mean(1)
        tau_loss=(w*err).sum()/den
        # Corrected torque error against simulator labels is available only in training.
        residual=(tau.detach()-gt.detach())/SPEC['consistency_scale_Nm']
        target_logp=torch.log_softmax(-torch.log1p(residual.square()),dim=1)
        kl=(target_logp.exp()*(target_logp-logp)).sum(1)
        reliability_loss=(w*kl).sum()/den
        loss=force_loss+tau_loss+SPEC['confidence_loss_weight']*reliability_loss
        self.latest_estimator_metrics=dict(force_regression=force_loss.detach(),torque_regression=tau_loss.detach(),
            confidence_kl=reliability_loss.detach(),
            weight_spread=weight.detach().std(1,unbiased=False).mean(),
            estimator_valid_fraction=valid.float().mean())
        return loss,torch.stack((force_loss.detach(),tau_loss.detach()))
