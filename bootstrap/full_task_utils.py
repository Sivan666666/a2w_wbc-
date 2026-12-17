import copy, hashlib, json, math, time
from pathlib import Path

def append(path,data):
    with Path(path).open("a") as f: f.write(json.dumps(data)+"\n")

def cpu_tree(obj):
    import torch
    if torch.is_tensor(obj):return obj.detach().cpu().clone()
    if isinstance(obj,dict):return {k:cpu_tree(v) for k,v in obj.items()}
    if isinstance(obj,list):return [cpu_tree(v) for v in obj]
    if isinstance(obj,tuple):return tuple(cpu_tree(v) for v in obj)
    return copy.deepcopy(obj)


def finite_tree(obj):
    import torch
    tensors=[];scalars=[]
    def visit(v):
        if torch.is_tensor(v):tensors.append(v)
        elif isinstance(v,dict):
            for x in v.values():visit(x)
        elif isinstance(v,(list,tuple)):
            for x in v:visit(x)
        elif isinstance(v,float):scalars.append(v)
    visit(obj)
    groups={}
    for t in tensors:
        if t.is_floating_point() or t.is_complex():groups.setdefault((t.device,t.dtype),[]).append(t.detach().flatten())
    return all(math.isfinite(v) for v in scalars) and all(bool(torch.isfinite(torch.cat(v)).all()) for v in groups.values())


def compare_exact(a,b,path='root'):
    import torch
    if torch.is_tensor(a):assert torch.is_tensor(b) and a.shape==b.shape and a.dtype==b.dtype and torch.equal(a.cpu(),b.cpu()),path
    elif isinstance(a,dict):
        assert a.keys()==b.keys(),path
        for k in a:compare_exact(a[k],b[k],path+'.'+str(k))
    elif isinstance(a,(tuple,list)):
        assert type(a)==type(b) and len(a)==len(b),path
        for i,(x,y) in enumerate(zip(a,b)):compare_exact(x,y,path+'.'+str(i))
    else:assert a==b,(path,a,b)


def model_hash(model):
    h=hashlib.sha256()
    for k,v in model.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


class UpdateAudit:
    def __init__(self,r):
        import torch
        self.r=r;self.current=None
        self.original_clip=torch.nn.utils.clip_grad_norm_
        def clip(*args,**kwargs):
            norm=self.original_clip(*args,**kwargs)
            if not bool(torch.isfinite(norm)):raise FloatingPointError('Nonfinite pre-clip policy gradient norm')
            if self.current is not None:self.current['policy_preclip_norm'].append(float(norm))
            return norm
        torch.nn.utils.clip_grad_norm_=clip
        for label,opt in (('policy',r.alg.optimizer),('estimator',r.alg.adaptation_module_optimizer)):
            original=opt.step
            def step(*args,_label=label,_opt=opt,_original=original,**kwargs):
                grads=[p.grad.detach().flatten() for g in _opt.param_groups for p in g['params'] if p.grad is not None]
                if not grads:raise RuntimeError('Optimizer called without any gradient')
                vector=torch.cat(grads)
                if not bool(torch.isfinite(vector).all()):raise FloatingPointError('Nonfinite '+_label+' gradients')
                norm=float(vector.norm())
                result=_original(*args,**kwargs)
                self.current[_label+'_steps']+=1;self.current[_label+'_gradient_norm'].append(norm)
                append(self.r.audit_run/'optimizer-events.jsonl',dict(update_in_progress=self.r.completed_updates+1,optimizer=_label,
                    optimizer_call_in_update=self.current[_label+'_steps'],gradient_norm=norm,submission_returned=True,time=time.time()))
                return result
            opt.step=step
    def begin(self):
        self.current=dict(policy_steps=0,estimator_steps=0,policy_gradient_norm=[],estimator_gradient_norm=[],policy_preclip_norm=[])
        self.before={k:v.detach().clone() for k,v in self.r.alg.actor_critic.named_parameters()}
    def finish(self,losses):
        import torch
        r=self.r
        if self.current['policy_steps']!=20 or self.current['estimator_steps']!=20:raise RuntimeError('Unexpected original PPO/estimator optimizer step count')
        assert finite_tree(losses) and finite_tree(r.alg.actor_critic.state_dict()) and finite_tree(r.alg.optimizer.state_dict()) and finite_tree(r.alg.adaptation_module_optimizer.state_dict())
        assert bool((r.alg.actor_critic.std>0).all())
        delta={}
        for prefix in ('actor_body','critic_body','adaptation_encoder_module','adaptation_decoder_module','std'):
            tensors=[((v.detach()-self.before[k])**2).sum() for k,v in r.alg.actor_critic.named_parameters() if k==prefix or k.startswith(prefix+'.')]
            delta[prefix]=float(torch.stack(tensors).sum().sqrt())
        current=self.current
        for key in ('policy_gradient_norm','estimator_gradient_norm','policy_preclip_norm'):
            values=current.pop(key);current[key+'_min']=min(values);current[key+'_max']=max(values)
        current['parameter_delta_L2']=delta;current['finite_model_gradients_losses_and_both_optimizers']=True
        current['policy_optimizer_state_entries']=len(r.alg.optimizer.state);current['estimator_optimizer_state_entries']=len(r.alg.adaptation_module_optimizer.state)
        current['std_min']=float(r.alg.actor_critic.std.min());current['std_mean']=float(r.alg.actor_critic.std.mean())
        self.before=None;self.current=None;return current
