"""Observational hooks for the authorized first baseline; no policy/physics changes."""
import hashlib
import json
import math
import os
from pathlib import Path
import time


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def append(path, data):
    with path.open('a') as out:
        out.write(json.dumps(data, allow_nan=False) + '\n')


def finite_tree(tree):
    import torch
    tensors=[]
    scalars=[]
    def collect(value):
        if isinstance(value, torch.Tensor):
            if value.is_floating_point() or value.is_complex():
                tensors.append(torch.isfinite(value).all())
        elif isinstance(value, dict):
            for item in value.values(): collect(item)
        elif isinstance(value, (tuple, list)):
            for item in value: collect(item)
        elif isinstance(value, float):
            scalars.append(math.isfinite(value))
    collect(tree)
    # Optimizer step tensors may live on CPU; combine per device.
    devices={str(t.device) for t in tensors}
    return all(scalars) and all(bool(torch.stack([t for t in tensors if str(t.device)==d]).all()) for d in devices)


def install(runner, run):
    import torch
    import swanlab
    import contextlib
    import io
    from torch.utils.tensorboard import SummaryWriter
    env=runner.env
    assert env.num_envs==4096
    threshold=env.cfg.commands.force_start_step*24
    start_iteration=runner.current_learning_iteration
    start_steps=env.global_steps
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        swanlab.login(api_key=Path('/data/zyf/unifp/.private/swanlab-api-key').read_text().strip(),save=False)
    tracking=swanlab.init(project='UniFP',experiment_name=run.name,
        group=os.environ.get('UNIFP_AUDIT_GROUP','unifp-baseline10k-20261114'),mode='cloud',public=False,
        config=json.loads((run/'effective-config.json').read_text()),
        logdir=str(run/'swanlog'),settings=swanlab.Settings(
            disk_io_dir=run,security_mask=True,log_proxy_type='none'))
    assert tracking.mode == 'cloud'
    write_json(run/'swanlab.json',{'url':tracking.public.cloud.experiment_url,'id':tracking.id,'mode':'cloud',
                                 'sdk_version':swanlab.__version__})
    class ScalarWriter:
        def __init__(self):
            self.writer=SummaryWriter(log_dir=runner.log_dir,flush_secs=10)
            self.scalars={}
        def add_scalar(self,tag,value,step,*args,**kwargs):
            self.scalars[tag]=float(value)
            return self.writer.add_scalar(tag,value,step,*args,**kwargs)
        def __getattr__(self,name):
            return getattr(self.writer,name)
    runner.writer=ScalarWriter()  # Skip the original W&B initializer; retain its TensorBoard logger.
    clock=time.monotonic()
    state={'first_nonzero':False,'submissions':0,'samples':0}
    forces_dir=run/'force-evidence'
    forces_dir.mkdir()
    write_json(run/'audit-contract.json', {'base_commit':os.environ.get('UNIFP_AUDIT_BASE_COMMIT','ef13644aea3452151278c820b598e367d391b0ea'),
               'num_envs':env.num_envs,'steps_per_update':runner.num_steps_per_env,
               'force_threshold':threshold,'force_condition':'global_steps > threshold',
               'frame':'gymapi.GLOBAL_SPACE; forces as supplied to PhysX, not contact sensor readings',
               'start_iteration':start_iteration,'start_global_steps':start_steps,
               'scope':'training observations only; no independent evaluation or video',
               'finite_check':'all model and both optimizer state tensors/scalars every completed update'})
    gym=env.gym
    class GymRecorder:
        def __getattr__(self,name):
            return getattr(gym,name)
        def apply_rigid_body_force_tensors(self,*args,**kwargs):
            step=env.global_steps
            sample=(step in [threshold-1,threshold,threshold+1] or step%2400==0
                    or (step>threshold and not state['first_nonzero']))
            self.pending=None
            if sample:
                forces=env.forces.detach().cpu().clone()
                if not bool(torch.isfinite(forces).all()):
                    torch.save({'forces_world':forces,'global_steps':step},forces_dir/'nonfinite.pt')
                    raise FloatingPointError('Non-finite force submission')
                norms=forces.norm(dim=-1)
                nonzero=int((norms>0).sum())
                reason=('first_nonzero' if nonzero and not state['first_nonzero'] else 'threshold_or_periodic')
                # Keep the first substep per sampled control step, plus first nonzero.
                if step!=getattr(self,'last_recorded_step',None) or reason=='first_nonzero':
                    name='force-%09d-%06d.pt'%(step,state['samples'])
                    payload={'global_steps':step,'force_condition':step>threshold,
                             'forces_world':forces,'commands_xyz':env.commands[:,9:12].detach().cpu().clone(),
                             'gripper_idx':env.gripper_idx,'base_idx':env.robot_base_idx,
                             'reason':reason,'coordinate_space':'GLOBAL_SPACE'}
                    torch.save(payload,forces_dir/name)
                    self.pending={'file':name,'global_steps':step,'force_condition':step>threshold,
                                  'nonzero_body_vectors':nonzero,'max_force_norm':float(norms.max()),
                                  'reason':reason,'submission_index':state['submissions']}
                    state['samples']+=1
                    state['first_nonzero'] |= bool(nonzero)
                    self.last_recorded_step=step
            result=gym.apply_rigid_body_force_tensors(*args,**kwargs)
            state['submissions']+=1
            if self.pending is not None:
                self.pending['apply_return']=repr(result)
                self.pending['apply_returned_normally']=True
            if result is False:
                append(forces_dir/'rejected-submissions.jsonl', self.pending or {'global_steps':step})
                raise RuntimeError('PhysX force submission rejected')
            return result
        def simulate(self,*args,**kwargs):
            result=gym.simulate(*args,**kwargs)
            if getattr(self,'pending',None) is not None:
                self.pending['simulate_returned_normally']=True
                self.pending['time']=time.time()
                append(forces_dir/'submissions.jsonl',self.pending)
                self.pending=None
            return result
    env.gym=GymRecorder()
    original_update=runner.alg.update
    def update():
        result=original_update()
        finite={'losses':finite_tree(result),'model':finite_tree(runner.alg.actor_critic.state_dict()),
                'ppo_optimizer':finite_tree(runner.alg.optimizer.state_dict()),
                'estimator_optimizer':finite_tree(runner.alg.adaptation_module_optimizer.state_dict())}
        completed=runner.current_learning_iteration+1
        record={'completed_updates':completed,'global_steps':env.global_steps,
                'attempt_completed_updates':completed-start_iteration,
                'attempt_samples':(completed-start_iteration)*env.num_envs*runner.num_steps_per_env,
                'value_loss':float(result[0]),'surrogate_loss':float(result[1]),
                'adaptation_loss':float(result[2]),'adaptation_components':result[3],
                'learning_rate':runner.alg.learning_rate,'finite':finite,
                'elapsed_seconds':time.monotonic()-clock,'time':time.time(),
                'torch_allocated_bytes':torch.cuda.memory_allocated(),
                'torch_reserved_bytes':torch.cuda.memory_reserved(),
                'torch_peak_allocated_bytes':torch.cuda.max_memory_allocated(),
                'force_submission_calls':state['submissions'],'nonzero_force_observed':state['first_nonzero']}
        if not all(finite.values()):
            # Keep anomalous tensors without calling it a resumable checkpoint.
            torch.save({'model':runner.alg.actor_critic.state_dict(),
                        'ppo':runner.alg.optimizer.state_dict(),
                        'estimator':runner.alg.adaptation_module_optimizer.state_dict(),
                        'update':completed},run/'nonfinite-state.pt')
            write_json(run/'nonfinite.json',{'update':completed,'finite':finite,'losses_repr':repr(result)})
            raise FloatingPointError('Non-finite training state')
        append(run/'training-metrics.jsonl',record)
        return result
    runner.alg.update=update
    original_log=runner.log
    def log(locs):
        original_log(locs)
        for tag,value in {'Audit/global_steps':env.global_steps,
                          'Audit/completed_updates':runner.current_learning_iteration+1,
                          'Audit/nonzero_force_observed':int(state['first_nonzero']),
                          'Audit/cuda_peak_allocated_bytes':torch.cuda.max_memory_allocated()}.items():
            runner.writer.add_scalar(tag,value,locs['it'])
        swanlab.log(runner.writer.scalars,step=runner.current_learning_iteration+1)
        runner.writer.scalars.clear()
    runner.log=log
    original_save=runner.save
    def save(path,infos=None):
        original_save(path,infos)
        p=Path(path)
        append(run/'checkpoints.jsonl',{'file':str(p),'completed_updates':runner.current_learning_iteration,
            'global_steps':env.global_steps,'bytes':p.stat().st_size,
            'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'time':time.time()})
    runner.save=save
