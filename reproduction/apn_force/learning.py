"""Concurrent PPO and supervision; force encoder/head/gate are supervised only."""
from dataclasses import dataclass,asdict
import torch
import random, numpy as np
from torch import nn
from .model import Export
from .benchopts import rollout_fast, update_fast
@dataclass
class PPOConfig:
    steps:int=24
    epochs:int=5
    minibatches:int=4
    clip:float=.2
    gamma:float=.99
    lam:float=.95
    value_coef:float=1.
    entropy_coef:float=.005
    learning_rate:float=.001
    estimator_learning_rate:float=.001
    desired_kl:float=.01
    max_grad_norm:float=1.


class Learner:
    def __init__(self,model,apn_config,cfg=None):
        self.apn_config=apn_config
        self.model=model;self.cfg=cfg or PPOConfig();self.iteration=0
        self.ppo_parameters=[p for name,p in model.named_parameters()
                             if p.requires_grad and not name.startswith(("estimator.encoder.","estimator.force_head.","estimator.gate.","estimator.contact_head."))]
        self.optimizer=torch.optim.Adam(self.ppo_parameters,lr=self.cfg.learning_rate)
        self.estimator_optimizer=torch.optim.Adam(model.estimator.parameters(),lr=self.cfg.estimator_learning_rate)
        self.learning_rate=self.cfg.learning_rate

    def policy_distribution(self,h,x,phy,z,rotation,force_history=None):
        if getattr(self.model,'actor_fusion','none') != 'none':
            if force_history is None:raise ValueError('FiLM requires stored rollout force history')
            return self.model.distribution(h,x,phy,z,rotation,force_history)
        return self.model.distribution(h,x,phy,z,rotation)

    @torch.no_grad()
    def collect(self,env,obs):
        data={k:[] for k in ['h','c','target','a','logp','mu','sigma','value','r','done','x','phy','z','rotation','force_truth','valid']}
        critics=getattr(self.model,'critic_count',1)
        use_film=getattr(self.model,'actor_fusion','none') != 'none'
        if use_film:data['fh']=[]
        use_response=hasattr(self.model,'response_head')
        use_h2=hasattr(self.model,'h2_matrix')
        use_targets=use_response or use_h2
        h2_actions=[];h2_forces=[];h2_valid=[]
        response_states=[];ee_labels=[]
        for _ in range(self.cfg.steps):
            if hasattr(self.model,'state_decoder'):
                from .prime import state_target
                ee_labels.append(state_target(env))
            if use_targets:response_states.append(env.response_state().detach().clone())
            h=obs['policy'];c=obs['critic'];target=obs['estimator'];x=obs['apn_history'];phy=obs['apn_phy'];z=obs['apn_gate'];rotation=obs['apn_rotation'];dist=self.policy_distribution(h,x,phy,z,rotation,obs.get('film_history'))
            # The likelihood belongs to the raw Gaussian draw. Only the command is projected.
            action=dist.sample()
            command=self.model.action_limit(action)
            v=self.model.value(h,c)
            # Freeze the PRE-ACTION snapshot before env.step can reset tensor buffers.
            pre=[h,c,target,action,dist.log_prob(action).sum(-1),dist.mean,dist.stddev,v,x,phy,z,rotation,obs['apn_force_truth'],obs['apn_valid']]
            pre=[v.detach().clone() for v in pre]
            if use_film:fh=obs['film_history'].detach().clone()
            nxt,r,terminated,timeout,info=env.step(command)
            if use_h2:
                h2_actions.append(command)
                h2_forces.append(env.h2_applied_force.detach().clone())
                h2_valid.append(torch.full((env.num_envs,),env.h2_force_complete,dtype=torch.bool,device=env.device))
            # Match A/RSL timeout convention: bootstrap stored pre-step value.
            if critics>1:
                grouped=info['group_rewards']
                if not rollout_fast() and not torch.allclose(grouped.sum(-1),r,atol=2e-6,rtol=2e-5):raise AssertionError('Reward reconstruction failed')
                r=grouped+self.cfg.gamma*v*timeout.float().unsqueeze(-1)
            else:r=r+self.cfg.gamma*v*timeout.float()
            values=pre[:8]+[r,terminated|timeout]+pre[8:]
            if use_film:values.append(fh)
            for k,x in zip(data,values):data[k].append(x.detach() if rollout_fast() else x.detach().clone())
            obs=nxt
        from .physics import check_solver_status
        check_solver_status()
        data={k:torch.stack(v) for k,v in data.items()}
        if ee_labels:data['ee_label']=torch.stack(ee_labels)
        if use_targets:
            from .response import build_targets
            response_states.append(env.response_state().detach().clone())
            data['response_target'],data['response_valid']=build_targets(torch.stack(response_states),data['done'])
        if use_h2:
            data['h2_action']=torch.stack(h2_actions)
            data['h2_force']=torch.stack(h2_forces);data['h2_force_valid']=torch.stack(h2_valid)
        last=self.model.value(obs['policy'],obs['critic']);gae=torch.zeros_like(last);returns=torch.empty_like(data['r'])
        for i in reversed(range(self.cfg.steps)):
            live=(~data['done'][i]).float();nextv=last if i==self.cfg.steps-1 else data['value'][i+1]
            if critics>1:live=live.unsqueeze(-1)
            delta=data['r'][i]+self.cfg.gamma*nextv*live-data['value'][i]
            gae=delta+self.cfg.gamma*self.cfg.lam*live*gae;returns[i]=gae+data['value'][i]
        data['returns']=returns;adv=returns-data['value'];
        from .pose_experiments import combine_advantages,actor_weights,GROUP_NAMES
        data['adv']=combine_advantages(adv,critics,self.iteration)
        self.last_group_diagnostics={'critic_count':critics}
        if critics==3:
            GROUP_NAMES=('locomotion','position','orientation')
            self.last_group_diagnostics['actor_advantage_weights']=[.5,.25,.25]
            data['group_adv']=(adv-adv.mean((0,1)))/(adv.std((0,1),unbiased=False)+1e-8)
        if critics>1:
            for j,name in enumerate(GROUP_NAMES[:critics]):
                self.last_group_diagnostics['reward_mean_'+name]=float(data['r'][...,j].mean())
                self.last_group_diagnostics['adv_std_'+name]=float(adv[...,j].std(unbiased=False))
        if critics==4:self.last_group_diagnostics['actor_advantage_weights']=actor_weights(self.iteration)
        return {k:v.flatten(0,1) for k,v in data.items()},obs

    def update(self,batch):
        c=self.cfg;n=len(batch['a']);logs=[];aux_logs=[];contact_logs=[]
        if n<c.minibatches:raise ValueError('Too few samples for minibatches')
        for _ in range(c.epochs):
            perm=torch.randperm(n,device=batch['a'].device)
            for idx in torch.tensor_split(perm,c.minibatches):
                b={k:v[idx] for k,v in batch.items()};dist=self.policy_distribution(b['h'],b['x'],b['phy'],b['z'],b['rotation'],b.get('fh'));value=self.model.value(b['h'],b['c'])
                with torch.no_grad():
                    kl=torch.sum(torch.log(dist.stddev/b['sigma']+1e-5)+(b['sigma'].square()+(b['mu']-dist.mean).square())/(2*dist.stddev.square())-.5,-1).mean()
                    if kl>2*c.desired_kl:self.learning_rate=max(1e-5,self.learning_rate/1.5)
                    elif 0<kl<c.desired_kl/2:self.learning_rate=min(1e-2,self.learning_rate*1.5)
                    for g in self.optimizer.param_groups:g['lr']=self.learning_rate
                ratio=(dist.log_prob(b['a']).sum(-1)-b['logp']).exp()
                if 'group_adv' in b and not logs and self.iteration%100==0:
                    # First minibatch, before any optimization. No parameter or RNG changes.
                    vectors=[]
                    for j in range(3):
                        grads=torch.autograd.grad(-(b['group_adv'][:,j]*ratio).mean(),tuple(self.model.actor.parameters()),retain_graph=True)
                        vectors.append(torch.cat([g.detach().reshape(-1) for g in grads]))
                    for i,j,tag in [(0,1,'lp'),(0,2,'lo'),(1,2,'po')]:
                        self.last_group_diagnostics['actor_grad_cos_'+tag]=float(torch.nn.functional.cosine_similarity(vectors[i],vectors[j],dim=0))
                surrogate=torch.maximum(-b['adv']*ratio,-b['adv']*ratio.clamp(1-c.clip,1+c.clip)).mean()
                clipped=b['value']+(value-b['value']).clamp(-c.clip,c.clip)
                vl=torch.maximum((value-b['returns']).square(),(clipped-b['returns']).square()).mean()
                loss=surrogate+c.value_coef*vl-c.entropy_coef*dist.entropy().sum(-1).mean()
                if hasattr(self.model,'response_head') or hasattr(self.model,'h2_matrix') or hasattr(self.model,'state_decoder'):
                    aux_loss,aux_metrics=self.auxiliary_loss(b)
                    loss=loss+aux_loss
                    aux_logs.append({k:v.detach() if update_fast() else float(v.detach()) for k,v in aux_metrics.items()})
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite PPO/response loss')
                self.optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(self.ppo_parameters,c.max_grad_norm);self.optimizer.step()
                # Force branch and gate are excluded from PPO; supervision below updates them.
                el,terms=self.model.estimator.supervision(b['h'],b['x'],b['phy'],b['z'],b['rotation'],b['target'],b['force_truth'],b['valid'])
                if not torch.isfinite(el):raise FloatingPointError('Nonfinite estimator loss')
                self.estimator_optimizer.zero_grad();el.backward();nn.utils.clip_grad_norm_(self.model.estimator.parameters(),c.max_grad_norm);self.estimator_optimizer.step()
                if hasattr(self.model.estimator,'latest_contact_metrics'):
                    contact_logs.append({k:v.detach() if update_fast() else float(v) for k,v in self.model.estimator.latest_contact_metrics.items()})
                logs.append(torch.stack((surrogate.detach(),vl.detach(),el.detach(),kl.detach())) if update_fast() else [float(surrogate.detach()),float(vl.detach()),float(el.detach()),float(kl)])
        self.iteration+=1
        if update_fast():
            names=['surrogate','value_loss','estimator_loss','kl']
            values=list(torch.stack(logs).mean(0).unbind())
            for entries in (aux_logs,contact_logs):
                if entries:
                    for key in entries[0]:
                        names.append(key);values.append(torch.stack([entry[key] for entry in entries]).mean())
            result=dict(zip(names,torch.stack(values).cpu().tolist()))
            result['learning_rate']=self.learning_rate
        else:
            x=torch.tensor(logs).mean(0)
            result=dict(zip(['surrogate','value_loss','estimator_loss','kl'],x.tolist()))|{'learning_rate':self.learning_rate}
            if aux_logs:result.update({k:sum(v[k] for v in aux_logs)/len(aux_logs) for k in aux_logs[0]})
            if contact_logs:result.update({k:sum(v[k] for v in contact_logs)/len(contact_logs) for k in contact_logs[0]})
        result.update(getattr(self,'last_group_diagnostics',{}))
        return result

    def save(self,path,metadata=None):
        torch.save({'architecture_spec':getattr(self.model,'architecture_spec',None),'h2_spec':getattr(self.model,'h2_spec',None),'contact_spec':getattr(self.model,'contact_spec',None),'experiment_spec':getattr(self.model,'experiment_spec',None),'critic_count':getattr(self.model,'critic_count',1),'schedule_completed_updates':self.iteration,'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'response_spec':getattr(self.model,'response_spec',None),'actor_conditioning':getattr(self.model,'actor_conditioning','film' if getattr(self.model,'actor_fusion','none')!='none' else 'none'),'conditioning_profile':getattr(self.model,'conditioning_profile',None),'actor_fusion':getattr(self.model,'actor_fusion','none'),'film_profile':'force_history_film_v1' if getattr(self.model,'actor_fusion','none')!='none' and getattr(self.model,'actor_conditioning','film')=='film' else None,'model':self.model.state_dict(),'optimizer':self.optimizer.state_dict(),'estimator_optimizer':self.estimator_optimizer.state_dict(),'iteration':self.iteration,'learning_rate':self.learning_rate,'ppo_config':asdict(self.cfg),'apn_config':asdict(self.apn_config),'dimensions':[self.model.history_dim,self.model.critic_dim,self.model.action_dim],'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,'metadata':metadata},path)

    def load(self,path):
        s=torch.load(path,map_location=next(self.model.parameters()).device,weights_only=False)
        for key in ['architecture_spec','h2_spec','contact_spec']:
            if s.get(key)!=getattr(self.model,key,None):raise ValueError(key+' mismatch')
        if s.get('experiment_spec')!=getattr(self.model,'experiment_spec',None):raise ValueError('Experiment identity mismatch')
        if s.get('critic_count')!=getattr(self.model,'critic_count',1):raise ValueError('Critic count mismatch')
        if s.get('schedule_completed_updates')!=s['iteration']:raise ValueError('Schedule clock mismatch')
        fusion=getattr(self.model,'actor_fusion','none')
        if s.get('actor_fusion','none')!=fusion:raise ValueError('Actor fusion mismatch')
        conditioning=getattr(self.model,'actor_conditioning','film' if fusion!='none' else 'none')
        if s.get('actor_conditioning','film' if s.get('actor_fusion','none')!='none' else 'none')!=conditioning:raise ValueError('Actor conditioning mismatch')
        if conditioning in ('cross_attention','response_prediction'):
            if s.get('conditioning_profile')!=self.model.conditioning_profile:raise ValueError('Cross-attention profile mismatch')
        elif fusion!='none' and s.get('film_profile')!='force_history_film_v1':raise ValueError('FiLM profile mismatch')
        if conditioning=='response_prediction' and s.get('response_spec')!=self.model.response_spec:raise ValueError('Response loss/target specification mismatch')
        if s['apn_config']!=asdict(self.apn_config):raise ValueError('APN config mismatch')
        if s['ppo_config']!=asdict(self.cfg):raise ValueError('PPO configuration mismatch')
        if s['dimensions']!=[self.model.history_dim,self.model.critic_dim,self.model.action_dim]:raise ValueError('Observation/action ABI mismatch')
        self.model.load_state_dict(s['model']);self.optimizer.load_state_dict(s['optimizer']);self.estimator_optimizer.load_state_dict(s['estimator_optimizer'])
        self.iteration=s['iteration'];self.learning_rate=s['learning_rate'];torch.set_rng_state(s['torch_rng'].cpu())
        if s['cuda_rng'] is not None and torch.cuda.is_available():torch.cuda.set_rng_state_all([v.cpu() for v in s['cuda_rng']])
        random.setstate(s['python_rng']);np.random.set_state(s['numpy_rng'])
        return s['metadata']

    def export(self,path):torch.jit.script(Export(self.model).eval()).save(str(path))
