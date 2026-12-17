#!/usr/bin/env python3
"""M8000-to-M13000 original PPO continuation with full-state and fail-stop evidence."""
import os,sys,json,time,hashlib,traceback,random,signal
from pathlib import Path
CODE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(CODE))
def json_default(x):
    if hasattr(x,"tolist"):return x.tolist()
    if hasattr(x,"item"):return x.item()
    raise TypeError(type(x).__name__)
def write(p,x):
    tmp=Path(str(p)+'.tmp');tmp.write_text(json.dumps(x,indent=2,default=json_default)+'\n');tmp.replace(p)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for x in iter(lambda:f.read(8388608),b''):h.update(x)
    return h.hexdigest()

def build(n,seed,evaluation=False,variant=None):
    import isaacgym
    import legged_gym.envs  # Initialize registry before importing utils.
    from isaacgym import gymapi
    import torch,numpy as np
    from legged_gym.utils import class_to_dict
    from isaacgym import gymutil
    from legged_gym.envs.a2w.full_task_config import A2WFullCfg,A2WFullPPO
    from legged_gym.envs.a2w.full_task import A2WFullTask
    torch.set_num_threads(2);torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    cfg=A2WFullCfg();cfg.env.num_envs=n;cfg.seed=seed
    if variant is not None:
        configure_variant(cfg, variant)
    if evaluation:
        cfg.domain_rand.push_robots=False
        cfg.commands.zero_vel_cmd_prob=.3
    train=A2WFullPPO();train.seed=seed
    sim=gymapi.SimParams();gymutil.parse_sim_config(class_to_dict(cfg.sim),sim)
    sim.use_gpu_pipeline=True;sim.physx.use_gpu=True;sim.physx.num_threads=2
    env=A2WFullTask(cfg,sim,gymapi.SIM_PHYSX,'cuda:0',True)
    assert Path(sys.modules[type(env).__module__].__file__).resolve()==CODE/'legged_gym/envs/a2w/full_task.py'
    assert Path(legged_gym.__file__).resolve()==CODE/'legged_gym/__init__.py'
    assert env.cfg.terrain.mesh_type=='trimesh' and env.cfg.domain_rand.push_robots==(not evaluation)
    assert env.cfg.asset.self_collisions==0 and env.cfg.commands.force_start_step==8000
    expected={k:v for k,v in class_to_dict(env.cfg.rewards.scales).items() if v!=0}
    assert set(env.reward_names)==set(expected)
    assert all(abs(env.reward_scales[k]-v*env.dt)<1e-10 for k,v in expected.items())
    run=Path(os.environ['UNIFP_RUN'])
    write(run/'reward-physics-audit.json',dict(passed=True,active_reward_scales=env.reward_scales,unscaled_weights=expected,ground='original rough trimesh',self_collisions=env.cfg.asset.self_collisions,fixed_filters=env.collision_filter_audit,push_robots=env.cfg.domain_rand.push_robots,force_start_update=env.cfg.commands.force_start_step,environment_module=sys.modules[type(env).__module__].__file__,control_dt=env.dt,physics_dt=env.sim_params.dt))
    return env,train

def configure_variant(cfg, variant):
    from bootstrap.support10k_contract import MIRROR_SCALE, RECIPES

    front_width, rear_width, weights = RECIPES[variant]
    cfg.rewards.wheel_pose = {**cfg.rewards.wheel_pose, 'front_width_scale_m': front_width,
                              'rear_width_scale_m': rear_width, 'position_scale_m': MIRROR_SCALE}
    for name, weight in weights.items():
        setattr(cfg.rewards.scales, name, weight)


def randomize_start_episode_age(env):
    import torch

    env.episode_length_buf = torch.randint_like(
        env.episode_length_buf, high=int(env.max_episode_length))


def main():
    import isaacgym
    import legged_gym.envs  # Initialize registry before importing utils.
    import torch,numpy as np
    from legged_gym.utils import class_to_dict
    from legged_gym.b2_gym_learn.ppo_cse_pf.on_policy_runner import OnPolicyRunner
    from bootstrap.full_task_utils import UpdateAudit,cpu_tree,finite_tree,compare_exact,append
    from bootstrap.verify_resume import snapshot
    from bootstrap.support10k_contract import AGE_POLICY, BASE_HEAD, END, START, validate_recipe, verified_parent
    run=Path(os.environ['UNIFP_RUN']);models=run/'models';models.mkdir()
    env=None;runner=None;writer=None;status={'completed_updates':None,'passed':False};started=time.monotonic();samples=[]
    def interrupted(signum, frame):
        raise InterruptedError(f'Training interrupted by signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        variant = os.environ['UNIFP_VARIANT']
        env,train=build(4096,1,variant=variant)
        recipe={'env':class_to_dict(env.cfg),'train':class_to_dict(train),'baseline':BASE_HEAD,'startup_episode_age':AGE_POLICY,'variant':variant}
        fingerprint=hashlib.sha256(json.dumps(recipe,sort_keys=True,default=json_default).encode()).hexdigest()
        write(run/'effective-config.json',dict(recipe=recipe,recipe_sha256=fingerprint,python=sys.executable,torch=torch.__version__,module_paths={'torch':torch.__file__,'environment':sys.modules[type(env).__module__].__file__,'isaacgym':isaacgym.__file__},cache_environment={k:v for k,v in os.environ.items() if k in ['PYTHONPATH','TORCH_EXTENSIONS_DIR','XDG_CACHE_HOME','TMPDIR','CUDA_CACHE_PATH','UNIFP_ROOT','UNIFP_CODE']},
            mappings={'actions':env.ai.tolist(),'legs':env.li.tolist(),'wheels':env.wi.tolist(),'arm':env.ari.tolist(),'gripper':env.gi,'bodies':env.body_names_to_idx},
            collision_filter=env.collision_filter_audit,actor_properties=env.actor_properties))
        np.savez_compressed(run/'environment.npz',terrain_heightfield=env.terrain.height_field_raw,origins=env.env_origins.cpu().numpy(),mass_parameters=env.mass_params_tensor.cpu().numpy(),friction=env.friction_coeffs_tensor.cpu().numpy(),motor_strength=env.motor_strength.cpu().numpy(),default_q=env.default_dof_pos.cpu().numpy(),kp=env.p_gains.cpu().numpy(),kd=env.d_gains.cpu().numpy())
        write(run/'reward-term-order.json',env.reward_names)
        write(run/'randomization-samples.json',{'samples':env.randomization_samples,'mass_label_semantics':'actual minus nominal mass in kg; unchanged privileged-observation contract'})
        runner=OnPolicyRunner(env,class_to_dict(train),log_dir=None,device=env.device)
        runner.audit_run=run;runner.completed_updates=0
        np.savez_compressed(run/'initial-state.npz',root=env.root_states.cpu().numpy(),dof=env.dof_state.cpu().numpy(),obs=env.get_observations()['obs'].cpu().numpy())
        audit=UpdateAudit(runner)
        resume = Path(os.environ['UNIFP_RESUME_CHECKPOINT']).resolve(strict=True)
        parent, binding = verified_parent(CODE.parent, sha)
        assert resume == parent
        saved = torch.load(resume, map_location='cpu')
        validate_recipe(saved, recipe, compare_exact)
        fresh_episode_max = int(env.episode_length_buf.max())
        assert fresh_episode_max <= 1
        runner.load(str(resume))
        compare_exact(saved['model_state_dict'], cpu_tree(runner.alg.actor_critic.state_dict()))
        compare_exact(saved['optimizer_state_dict'], cpu_tree(runner.alg.optimizer.state_dict()))
        compare_exact(saved['estimator_optimizer_state_dict'], cpu_tree(runner.alg.adaptation_module_optimizer.state_dict()))
        compare_exact(saved['training_state'], runner.training_state_dict())
        assert runner.current_learning_iteration == START
        assert runner.resume_status == 'complete_training_state'
        randomize_start_episode_age(env)
        compare_exact(saved['training_state'], runner.training_state_dict())
        startup_ages = env.episode_length_buf.cpu().numpy().copy()
        physical_ages = env.physical_episode_steps.cpu().numpy().copy()
        assert 0 <= startup_ages.min() < startup_ages.max() < env.max_episode_length
        assert physical_ages.max() <= 1
        np.savez_compressed(run/'startup-episode-ages.npz', episode_length=startup_ages,
            physical_steps=physical_ages, max_episode_length=np.array(env.max_episode_length))
        runner.completed_updates = runner.current_learning_iteration
        status['completed_updates'] = runner.completed_updates
        write(run/'resume.json', {**binding, 'checkpoint': str(resume), 'updates': START,
            'variant': variant, 'old_recipe_sha256': saved['recipe_sha256'], 'new_recipe_sha256': fingerprint,
            'state': runner.training_state_dict(), 'fresh_episode_max_control_steps': fresh_episode_max,
            'startup_episode_age': AGE_POLICY, 'first_rollout_age_min_max': [int(startup_ages.min()), int(startup_ages.max())],
            'first_rollout_unique_ages': int(np.unique(startup_ages).size),
            'physical_age_min_max': [int(physical_ages.min()), int(physical_ages.max())],
            'optimizer_lrs': [[group['lr'] for group in optimizer.param_groups] for optimizer in
                (runner.alg.optimizer, runner.alg.adaptation_module_optimizer)],
            'verified_exact': ['model', 'policy Adam', 'estimator Adam', 'training state'],
            'scope': 'Restored learner, both Adam states, rates, and task counters. Physical episodes, histories, and RNG start fresh.'})
        del saved
        def save(path,kind):
            runner.current_learning_iteration=runner.completed_updates
            temp=path.with_suffix('.tmp')
            runner.save(str(temp))
            cp=torch.load(temp,map_location='cpu');cp['recipe_sha256']=fingerprint;cp['recipe']=recipe
            temp=path.with_suffix('.tmp');torch.save(cp,temp);temp.replace(path)
            append(run/'checkpoints.jsonl',{'file':str(path),'sha256':sha(path),'iteration':runner.completed_updates,'kind':kind})
        save(models/('model_%d.pt'%runner.completed_updates),'initial_or_resume')
        obs=env.get_observations();loop_streak=0;coverage_streak=0;force_streak=0
        from torch.utils.tensorboard import SummaryWriter
        writer=SummaryWriter(str(run/'tensorboard'))
        for update in range(runner.completed_updates+1,END+1):
            t=time.monotonic();reward_sum=0.;ended=short=failed=old=move=force_rows=cmd_force_rows=0;min_age=10**9;max_age=0
            reward_terms_sum=torch.zeros(len(env.reward_names),device=env.device);force_max=0.
            write(run/'in-progress.json',{'update':update,'stage':'rollout'})
            for step in range(24):
                with torch.no_grad():
                    action=runner.alg.act(obs['obs'],obs['privileged_obs'],obs['obs_pred'])
                    before=obs;command=env.commands[:,:3].clone()
                    obs,reward,done,info=env.step(action)
                    assert finite_tree((obs,reward,action,env.root_states,env.dof_state,env.forces))
                    runner.alg.process_env_step(reward,done,info)
                    assert torch.equal(runner.alg.storage.observations[step],before['obs'])
                    reward_terms_sum+=torch.stack([env.last_reward_terms[k].sum() for k in env.reward_names])
                    c=env.capture
                    if update <= 8000 and (c['force'].abs().max() > 0 or c['force_cmd'].abs().max() > 0):
                        raise RuntimeError('Unexpected force before the restored curriculum gate')
                    ages=c['physical_episode_steps'];term=c['done'].bool();ended+=int(term.sum());short+=int((term&(ages<=5)).sum())
                    failed+=int((term&~c['timeout']).sum());old+=int((ages>=10).sum());move+=int((command.norm(dim=1)>.1).sum())
                    force_rows+=int((c['force'].norm(dim=1)>1e-6).sum());cmd_force_rows+=int((c['force_cmd'].norm(dim=1)>1e-6).sum());force_max=max(force_max,float(c['force'].abs().max()))
                    min_age=min(min_age,int(ages.min()));max_age=max(max_age,int(ages.max()));reward_sum+=float(reward.sum())
                    # All-environment aggregate each step, representative raw tensors each update.
                    append(run/'force-coverage.jsonl',{'update':update,'step':step,'global_steps':env.global_steps,'force_nonzero':int((c['force'].norm(dim=1)>1e-6).sum()),'force_command_nonzero':int((c['force_cmd'].norm(dim=1)>1e-6).sum()),'max_abs_N':float(c['force'].abs().max()),'base_force_max':float(c['base_force'].abs().max())})
                    if step==23:
                        row={k:v[:8].cpu().numpy() for k,v in c.items()};row['weighted_reward_terms']=torch.stack([env.last_reward_terms[k][:8] for k in env.reward_names],dim=-1).cpu().numpy();row['update']=np.array(update);samples.append(row)
            with torch.no_grad():runner.alg.compute_returns(obs['privileged_obs'])
            write(run/'in-progress.json',{'update':update,'stage':'optimizer'})
            audit.begin();losses=runner.alg.update();auditrow=audit.finish(losses)
            runner.completed_updates=update;runner.current_learning_iteration=update;runner.tot_timesteps=update*24*4096;runner.tot_time+=time.monotonic()-t
            loop=ended>=4096 and short/max(ended,1)>=.95 and old/(24*4096)<=.001
            loop_streak=loop_streak+1 if loop else 0
            coverage_streak=coverage_streak+1 if move==0 else 0
            force_streak = force_streak + 1 if update > 8000 and (force_rows == 0 or cmd_force_rows == 0) else 0
            row=dict(update=update,global_steps=env.global_steps,samples=runner.tot_timesteps,mean_reward=reward_sum/(24*4096),ended=ended,failed=failed,short_episodes=short,age_ge10_rows=old,min_age=min_age,max_age=max_age,moving_command_rows=move,nonzero_force_rows=force_rows,nonzero_force_command_rows=cmd_force_rows,max_force_N=force_max,short_loop_streak=loop_streak,missing_motion_streak=coverage_streak,missing_force_streak=force_streak,reward_terms={k:float(v/(24*4096)) for k,v in zip(env.reward_names,reward_terms_sum)},losses=losses,learning_rate=runner.alg.learning_rate,seconds=time.monotonic()-t,**auditrow)
            append(run/'training.jsonl',row);write(run/'progress.json',row)
            for k in ('mean_reward','failed','learning_rate','nonzero_force_rows'):writer.add_scalar(k,row[k],update)
            save(models/'last_complete.pt','rolling')
            if update%200==0 or max(loop_streak, coverage_streak, force_streak)>=32:
                save(models/('model_%d.pt'%update),'periodic_or_stop')
                np.savez_compressed(run/('trace-%05d.npz'%update),**{k:np.stack([r[k] for r in samples]) for k in samples[0]});samples=[]
            status['completed_updates']=update
            if update==START+1 or update%10==0:print(json.dumps(row),flush=True)
            if loop_streak>=32:raise RuntimeError('Persistent short-episode reset loop: required early handback')
            if coverage_streak>=32:raise RuntimeError('Lost motion command coverage: required early handback')
            if force_streak>=32:raise RuntimeError('Lost force task coverage: required early handback')
        status['passed']=True
    except BaseException:
        status['error']=traceback.format_exc()
        if runner is not None:
            torch.save({'non_resumable_failure':cpu_tree(snapshot(runner))},run/'failure-state.pt')
        raise
    finally:
        if writer is not None:writer.close()
        if samples:np.savez_compressed(run/'trace-final.npz',**{k:np.stack([r[k] for r in samples]) for k in samples[0]})
        status['wall_seconds']=time.monotonic()-started;write(run/'result.json',status)
        if env is not None:env.gym.destroy_sim(env.sim)
if __name__=='__main__':
    try:main()
    except BaseException:
        result=Path(os.environ['UNIFP_RUN'])/'result.json'
        if not result.exists():write(result,{'passed':False,'completed_updates':None,'stage':'startup','error':traceback.format_exc()})
        raise
