"""Frozen 20K nominal with bounded, separately optimized residual PPO."""
import hashlib, math, os, random
from dataclasses import asdict
from pathlib import Path
import torch
import numpy as np
from torch import nn
from torch.distributions import Normal
from force_control.learning import mlp
from .learning import PPOConfig
from .pose_experiments import IndependentValues, make_policy, specification as base_spec, combine_advantages
from .precision_dynamic import ee_errors, precision_reward


BASE='nero_v13_n1_horizontal_nr1_nf9'
SHA='5c1c3e5695c78347c81db7b9f3f1fad354a8745bf1f9585f8fa160441d2eb684'
DIMS={BASE:23}
FILTER=.8
CHECKPOINT_DIR = Path(os.environ.get("NERO_CHECKPOINT_DIR", Path(__file__).resolve().parents[2] / "checkpoints")).expanduser().resolve()
PARENT_PATH = str(CHECKPOINT_DIR / "horizontal_20000.pt")
OBSERVER_PATH = str(CHECKPOINT_DIR / "nf9_6000.pt")
OBSERVER_SHA='89d41835c19d7aee7a1b229310c86269ab206220b89f46c7918abae86b1e9f8d'
FINE={'res_pos_20mm':(.02,False,2.),'res_pos_10mm':(.01,False,4.),
      'res_ori_2deg':(math.radians(2),True,2.),'res_ori_1deg':(math.radians(1),True,4.)}
EXTRA=(*FINE,'res_move_load_pose','res_joint_pose','res_magnitude','res_change')
def move_load_pose(env):
    from force_control.isaac import term
    d,a,valid=ee_errors(env)
    loaded=term(env).state.external_w.norm(dim=-1)>.01
    return valid*loaded*(4./(1.+torch.maximum(d/.02,a/math.radians(2)).square())
                         +6./(1.+torch.maximum(d/.01,a/math.radians(1)).square()))
def specification(profile):
    return dict(profile=profile,parent_sha256=SHA,parent='V13 Full N1 horizontal 20K',observer_sha256=OBSERVER_SHA,observer_iteration=6000,input_blocks=[850,128,23,23],
        actor=[1024,256,128],heads=[16,7],filter_prev_weight=FILTER,legs_rad=.05,arm_rad=.10,
        wheels_rad_s=1.,precision={k:list(v) for k,v in FINE.items()},magnitude=-.2,change=-.2,
        joint=[.01,math.radians(2),4.],loaded_weights=[4.,6.],load_threshold_N=.01)
def joint_pose(env):
    d,a,valid=ee_errors(env)
    return torch.exp(-(d/.01).square()-(a/math.radians(2)).square())*valid

def penalty(env,change=False):
    if not hasattr(env,'applied_u'):return torch.zeros(env.num_envs,device=env.device)
    x=env.applied_u-env.prev_u if change else env.applied_u
    return x.square().mean(-1)

def configure(cfg,audit,profile):
    from isaaclab.managers import RewardTermCfg
    from force_control.isaac import reward_spec
    assert cfg.actions.joint_pos.scale==.25 and cfg.actions.wheel_vel.scale==5.
    for name,(scale,ori,w) in FINE.items():
        setattr(cfg.rewards,name,RewardTermCfg(func=precision_reward,weight=w,params=dict(scale=scale,orientation=ori)))
    cfg.rewards.res_move_load_pose=RewardTermCfg(func=move_load_pose,weight=1.)
    cfg.rewards.res_joint_pose=RewardTermCfg(func=joint_pose,weight=4.)
    cfg.rewards.res_magnitude=RewardTermCfg(func=penalty,weight=-.2)
    cfg.rewards.res_change=RewardTermCfg(func=penalty,weight=-.2,params={'change':True})
    after=reward_spec(cfg)
    assert set(after).difference(audit['after'])==set(EXTRA)
    audit.update(after=after,experiment_spec=specification(profile))
    return cfg,audit

def frozen_hash(module):
    digest=hashlib.sha256()
    for k,v in module.state_dict().items():
        digest.update(k.encode());digest.update(v.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()

class MultiRate(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(1024,256),nn.ELU(),nn.Linear(256,128),nn.ELU())
        self.body=mlp(128,[64],16)
        self.arm=mlp(128,[64],7)
        for head in (self.body,self.arm):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
    def forward(self,x):
        h=self.encoder(x)
        u=self.body(h)
        return torch.cat((u[:,:12],self.arm(h),u[:,12:]),-1)

class Residual(nn.Module):
    def __init__(self,h,c,a,cfg,profile,parent):
        super().__init__()
        assert (h,c,a)==(850,312,23)
        self.experiment_spec=specification(profile)
        self.n=DIMS[profile]
        self.base=make_policy(h,c,a,cfg,profile=BASE)
        assert hashlib.sha256(Path(parent).read_bytes()).hexdigest()==SHA
        ck=torch.load(parent,map_location='cpu',weights_only=False)
        assert ck['iteration']==20000 and ck['dimensions']==[850,312,23]
        # Original horizontal N1 predates the two action limiter buffers.
        state=dict(ck['model'])
        assert set(self.base.state_dict())-set(state)=={'action_limit.lower','action_limit.upper'}
        state.update({'action_limit.lower':self.base.action_limit.lower,'action_limit.upper':self.base.action_limit.upper})
        self.base.load_state_dict(state,strict=True)
        from .observer import Observer
        assert hashlib.sha256(Path(OBSERVER_PATH).read_bytes()).hexdigest()==OBSERVER_SHA
        source=torch.load(OBSERVER_PATH,map_location='cpu',weights_only=False)
        assert source['iteration']==6000 and source['parent_sha256']=='f992de1596d5e35fb5ac5b1f116f835d82088ee9321171c859c51423f9358905'
        with torch.random.fork_rng(devices=[]):
            observer=Observer()
        observer.load_state_dict({k[9:]:v for k,v in source['model'].items() if k.startswith('observer.')},strict=True)
        self.base.estimator=observer
        self.base.eval().requires_grad_(False)
        self.frozen_sha256=None  # computed once after binding the physical limits

        self.preview=False
        self.actor_input_dim=1024
        self.preview_encoder=nn.Identity()
        self.actor=MultiRate()
        self.log_std=nn.Parameter(torch.full((self.n,),math.log(.1)))
        self.critic_count=2
        self.critic=IndependentValues(h+c+self.n,2)
        self.register_buffer('raw_scale',torch.tensor([.05/.25]*12+[.10/.25]*7+[1./5.]*4))
        for key in ('conditioning_profile','contact_spec','response_spec','h2_spec'):
            setattr(self,key,getattr(self.base,key))
        self.architecture_spec=dict(parent=self.base.architecture_spec,residual=self.experiment_spec)
    @property
    def estimator(self):return self.base.estimator

    @torch.no_grad()
    def inputs(self,h,x,phy,z,rotation,fh,prev):
        assert x.shape[1:]==(24,88) and z.shape[-1]==49
        features=self.base.policy_features(h,x,phy,z,rotation,fh)
        nominal=self.base.action_limit(self.base.actor(features))
        blocks=[h,features[:,-128:],nominal,prev]
        if self.preview:
            # Store predictions, not stale encodings. Refit the encoder in every PPO minibatch.
            blocks.append(self.base.response_head(features[:,-128:]))
        return torch.cat(blocks,-1),nominal

    def mean_action(self,features):
        if self.preview:
            features=torch.cat((features[:,:1024],self.preview_encoder(features[:,1024:])),dim=-1)
        return self.actor(features)

    def applied(self,raw,prev):
        u=raw.tanh()
        if self.preview:return u
        slow=FILTER*prev+(1.-FILTER)*u
        return torch.cat((slow[:,:12],u[:,12:19],slow[:,19:]),-1)

    def head_norm(self):
        if self.preview:return self.actor[-1].weight.detach().norm()
        return torch.cat((self.actor.body[-1].weight,self.actor.arm[-1].weight),0).detach().norm()

    def distribution(self,features):
        return Normal(self.mean_action(features),self.log_std.clamp(-6.,0.).exp())

    def compose(self,nominal,u):
        return self.base.action_limit(nominal+u*self.raw_scale)

    @property
    def action_limit(self):return self.base.action_limit
    @property
    def cross(self):return self.base.cross
    @property
    def response_head(self):return self.base.response_head
    @property
    def h2_matrix(self):return self.base.h2_matrix

    @torch.no_grad()
    def deterministic(self,env,*args):
        features,nominal=self.inputs(*args,env.prev_u)
        env.applied_u=self.applied(self.mean_action(features),env.prev_u)
        cmd=self.compose(nominal,env.applied_u)
        env.applied_u=(cmd-nominal)/self.raw_scale
        return cmd

class Learner:
    def __init__(self,model,config):
        self.model=model;self.config=config
        self.cfg=PPOConfig(learning_rate=3.e-4,entropy_coef=.001)
        self.iteration=0;self.learning_rate=self.cfg.learning_rate
        self.parameters=[*model.actor.parameters(),*model.preview_encoder.parameters(),model.log_std]
        self.optimizer=torch.optim.Adam(self.parameters,lr=self.learning_rate)
        self.critic_optimizer=torch.optim.Adam(model.critic.parameters(),lr=self.cfg.learning_rate)
        assert not any(p.requires_grad for p in model.base.parameters())
        assert sum(p.numel() for p in model.parameters() if p.requires_grad)==sum(p.numel() for p in self.parameters+list(model.critic.parameters()))

    @torch.no_grad()
    def collect(self,env,obs):
        c=self.cfg;m=self.model
        rows=[]
        for _ in range(c.steps):
            h=obs['policy']
            actor,nominal=m.inputs(h,obs['apn_history'],obs['apn_phy'],obs['apn_gate'],obs['apn_rotation'],obs['film_history'],env.prev_u)
            critic=torch.cat((h,obs['critic'],env.prev_u),-1)
            dist=m.distribution(actor);raw=dist.sample()
            env.applied_u=m.applied(raw,env.prev_u)
            value=m.critic(critic)
            cmd=m.compose(nominal,env.applied_u)
            env.applied_u=(cmd-nominal)/m.raw_scale
            obs,_,terminated,timeout,info=env.step(cmd)
            r=info['group_rewards']+c.gamma*value*timeout[:,None].float()
            rows.append(dict(actor=actor,critic=critic,raw=raw,mu=dist.mean,sigma=dist.stddev,
                logp=dist.log_prob(raw).sum(-1),value=value,r=r,done=terminated|timeout))
        from .physics import check_solver_status
        check_solver_status()
        batch={k:torch.stack([b[k] for b in rows]) for k in rows[0]}
        nextv=m.critic(torch.cat((obs['policy'],obs['critic'],env.prev_u),-1))
        gae=torch.zeros_like(nextv);adv=torch.empty_like(batch['r'])
        for i in reversed(range(c.steps)):
            live=(~batch['done'][i]).float()[:,None]
            delta=batch['r'][i]+c.gamma*nextv*live-batch['value'][i]
            gae=delta+c.gamma*c.lam*live*gae;adv[i]=gae;nextv=batch['value'][i]
        batch['returns']=adv+batch['value']
        batch['adv']=combine_advantages(adv,2,self.iteration)
        return {k:v.flatten(0,1) for k,v in batch.items()},obs

    def update(self,batch):
        c=self.cfg;logs=[];n=len(batch['raw'])
        for _ in range(c.epochs):
            for idx in torch.tensor_split(torch.randperm(n,device=batch['raw'].device),c.minibatches):
                b={k:v[idx] for k,v in batch.items()}
                dist=self.model.distribution(b['actor'])
                with torch.no_grad():
                    kl=torch.distributions.kl_divergence(Normal(b['mu'],b['sigma']),dist).sum(-1).mean()
                    if kl>2*c.desired_kl:self.learning_rate=max(1.e-5,self.learning_rate/1.5)
                    elif 0<kl<c.desired_kl/2:self.learning_rate=min(1.e-3,self.learning_rate*1.5)
                    self.optimizer.param_groups[0]['lr']=self.learning_rate
                # The tanh transform is fixed. Its Jacobian cancels in the likelihood ratio.
                ratio=(dist.log_prob(b['raw']).sum(-1)-b['logp']).exp()
                policy=torch.maximum(-b['adv']*ratio,-b['adv']*ratio.clamp(1-c.clip,1+c.clip)).mean()
                actor_loss=policy-c.entropy_coef*dist.entropy().sum(-1).mean()
                value=self.model.critic(b['critic'])
                clipped=b['value']+(value-b['value']).clamp(-c.clip,c.clip)
                vl=torch.maximum((value-b['returns']).square(),(clipped-b['returns']).square()).mean()
                if not torch.isfinite(actor_loss+vl+kl):raise FloatingPointError('nonfinite residual PPO')
                self.optimizer.zero_grad();self.critic_optimizer.zero_grad()
                (actor_loss+c.value_coef*vl).backward()
                nn.utils.clip_grad_norm_(self.parameters,c.max_grad_norm,error_if_nonfinite=True)
                nn.utils.clip_grad_norm_(self.model.critic.parameters(),c.max_grad_norm,error_if_nonfinite=True)
                self.optimizer.step();self.critic_optimizer.step()
                logs.append(torch.stack((policy.detach(),vl.detach(),kl)))
        self.iteration+=1
        result=dict(zip(('surrogate','value_loss','kl'),torch.stack(logs).mean(0).cpu().tolist()))
        prev=batch['actor'][:,1001:1024]
        u=self.model.applied(batch['raw'],prev)
        mean_u=self.model.applied(batch['mu'],prev)
        result['body_rms']=float(torch.cat((u[:,:12],u[:,19:]),-1).square().mean().sqrt())
        result['arm_rms']=float(u[:,12:19].square().mean().sqrt())
        if self.model.preview:result['response_prediction_rms']=float(batch['actor'][:,1024:].square().mean().sqrt())
        result.update(critic_count=2,learning_rate=self.learning_rate,residual_rms=float(u.square().mean().sqrt()),
          correction_mean_abs=float(mean_u.abs().mean()),actor_head_norm=float(self.model.head_norm()),
          residual_std=float(self.model.log_std.detach().exp().mean()))
        if self.iteration in (1,3) or self.iteration%500==0: self.verify_frozen()
        return result

    def verify_frozen(self):
        assert frozen_hash(self.model.base)==self.model.frozen_sha256
        assert all(p.grad is None for p in self.model.base.parameters())

    def save(self,path,metadata):
        self.verify_frozen()
        state=dict(dimensions=[850,312,23],model=self.model.state_dict(),optimizer=self.optimizer.state_dict(),critic_optimizer=self.critic_optimizer.state_dict(),
            parent_sha256=SHA,frozen_sha256=self.model.frozen_sha256,iteration=self.iteration,learning_rate=self.learning_rate,
            experiment_spec=self.model.experiment_spec,critic_count=2,ppo_config=asdict(self.cfg),apn_config=asdict(self.config),
            metadata=metadata,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
            python_rng=random.getstate(),numpy_rng=np.random.get_state())
        tmp=path.with_suffix('.pt.part');torch.save(state,tmp);tmp.replace(path)

    def load(self,path):
        state=torch.load(path,map_location='cpu',weights_only=False)
        assert state['parent_sha256']==SHA and state['experiment_spec']==self.model.experiment_spec
        assert state['ppo_config']==asdict(self.cfg) and state['apn_config']==asdict(self.config)
        self.model.load_state_dict(state['model']);self.verify_frozen()
        self.optimizer.load_state_dict(state['optimizer']);self.critic_optimizer.load_state_dict(state['critic_optimizer'])
        self.iteration=state['iteration'];self.learning_rate=state['learning_rate']
        torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])
        random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng'])
        return state['metadata']
