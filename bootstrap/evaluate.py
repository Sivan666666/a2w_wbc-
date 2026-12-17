#!/usr/bin/env python3
"""Fixed deterministic student policy evaluation; pre-reset outcome capture, no training/video."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
CODE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE))

def dump(path,data):path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    import isaacgym  # before Torch
    import numpy as np
    import torch
    from isaacgym.torch_utils import quat_apply
    from legged_gym.envs import task_registry
    from legged_gym.envs.b2.legged_robot_b2z1_pos_force import LeggedRobot_b2z1_pos_force
    from legged_gym.utils import class_to_dict,get_args
    from bootstrap.eval_metrics import summarize,load_chunks,validate_raw
    import swanlab
    run=Path(os.environ['UNIFP_RUN']);checkpoint=Path(os.environ['UNIFP_RESUME_CHECKPOINT'])
    condition=os.environ['UNIFP_EVAL_CONDITION']
    seconds=int(os.environ['UNIFP_EVAL_SECONDS']);warmup=int(os.environ['UNIFP_EVAL_WARMUP'])
    assert seconds==60 and warmup==5 and condition in ['noforce','force']
    args=get_args();assert args.task=='b2z1_pos_force' and args.num_envs==64 and args.headless
    cfg,train_cfg=task_registry.get_cfgs(args.task)
    cfg.seed=train_cfg.seed=args.seed;cfg.env.num_envs=64
    cfg.commands.zero_vel_cmd_prob=.3;cfg.domain_rand.push_robots=False
    train_cfg.runner.resume=False;train_cfg.runner.run_name=run.name
    expected={'8000':'8185461a254cfdbb51cf6991f27ff0ddad6cbbd53ea1e8d68e984a0cdc51cbc5',
              '10000':'cfd9acaec2f894b2b328e681610cf937d88e0b17a843361a901014ad628ab49a'}
    model=checkpoint.stem.split('_')[-1]
    if model=='20000':
        expected[model]=os.environ['UNIFP_EVAL_MODEL_SHA256']
        assert len(expected[model])==64
    checkpoint_sha=sha(checkpoint);assert checkpoint_sha==expected[model]
    effective={'env':class_to_dict(cfg),'train':class_to_dict(train_cfg),'condition':condition,
        'checkpoint':str(checkpoint),'checkpoint_sha256':checkpoint_sha,'model_completed_updates':int(model),
        'simulation_seconds':seconds,'warmup_seconds':warmup,'argv':sys.argv,
        'policy':'deterministic student action mean; eval mode; no optimizer updates',
        'overrides':{'num_envs':64,'seed':args.seed,'domain_rand.push_robots':False,
                     'commands.zero_vel_cmd_prob':.3,
                     'initial_global_steps':192001 if condition=='force' else 0},
        'unused_config_field':'zero_vel_cmd_prob_after_force=0.8 is not used by source',
        'paired_conditions':'same config/seed and initialization; policy-dependent resets can diverge subsequent RNG draws'}
    dump(run/'effective-config.json',effective)
    class EvaluationEnvironment(LeggedRobot_b2z1_pos_force):
        def __init__(self,*a,**kw):
            self.audit_active=False;self.capture=None
            super().__init__(*a,**kw)
        def check_termination(self):
            super().check_termination()
            if not self.audit_active:return
            contact=torch.zeros(self.num_envs,device=self.device)
            if len(self.termination_contact_indices):
                contact=torch.norm(self.contact_forces[:,self.termination_contact_indices,:],dim=-1).max(dim=1).values
            flags=torch.stack((contact>1.,torch.abs(self.base_euler_xyz[:,0])>.8,
                               torch.abs(self.base_euler_xyz[:,1])>1.,self.time_out_buf),dim=-1)
            force=self.forces[:,self.gripper_idx,:3]
            cmd=self.current_Fxyz_gripper_cmd
            target=self.curr_ee_goal_cart_world+(force+quat_apply(self.base_yaw_quat,cmd))/self.gripper_force_kps
            values={'base_lin_vel_body_m_s':self.base_lin_vel,'base_ang_vel_body_rad_s':self.base_ang_vel,
                'root_state_world':self.root_states,'base_euler_rad':self.base_euler_xyz,
                'ee_position_world_m':self.ee_pos,'ee_velocity_world_m_s':self.gripper_velocity,
                'ee_raw_target_world_m':self.curr_ee_goal_cart_world,'ee_offset_target_world_m':target,
                'force_applied_world_N':force,'force_cmd_yaw_N':cmd,
                'gripper_stiffness_N_per_m':self.gripper_force_kps,'base_yaw_quat_xyzw':self.base_yaw_quat,
                'command_after_callback':self.commands[:,:3],'termination_contact_norm_N':contact,
                'termination_flags':flags,'done':self.reset_buf,
                'episode_control_steps':self.episode_length_buf}
            self.capture={k:v.detach().cpu().numpy().copy() for k,v in values.items()}
            self.actual_reset=np.zeros(self.num_envs,dtype=bool)
        def reset_idx(self,ids):
            if self.audit_active and self.capture is not None:
                self.actual_reset[ids.detach().cpu().numpy()]=True
            return super().reset_idx(ids)
    task_registry.task_classes[args.task]=EvaluationEnvironment
    env=None;tracking=None;buffer=[];window=[];chunk=0;steps_done=0
    raw=run/'timeseries';raw.mkdir()
    def flush():
        nonlocal chunk
        if not buffer:return
        arrays={k:np.stack([row[k] for row in buffer]) for k in buffer[0]}
        np.savez_compressed(raw/('chunk-%05d.npz'%chunk),**arrays)
        chunk+=1;buffer.clear()
    def cpu(t):return t.detach().cpu().numpy().copy()
    try:
        env,_=task_registry.make_env(args.task,args=args,env_cfg=cfg)
        runner,_=task_registry.make_alg_runner(env=env,name=args.task,args=args,train_cfg=train_cfg,log_root=None)
        runner.load(str(checkpoint),load_optimizer=False)
        policy=runner.get_inference_policy(device=env.device)
        for p in runner.alg.actor_critic.parameters():p.requires_grad_(False)
        initial_model={k:cpu(v) for k,v in runner.alg.actor_critic.state_dict().items()}
        def hashes(values):
            return {k:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k,v in values.items()}
        dump(run/'model-initial-tensor-sha.json',hashes(initial_model))
        # Read-only initialization evidence, before condition changes and first test action.
        np.savez_compressed(run/'initial-environment.npz',root_state=cpu(env.root_states),dof_state=cpu(env.dof_state),
            command=cpu(env.commands),mass=cpu(env.mass_params_tensor),friction=cpu(env.friction_coeffs_tensor),
            motor=cpu(env.motor_strength),force_interval_cmd=cpu(env.push_interval_gripper_cmd),
            force_interval_ext=cpu(env.push_interval_gripper_ext),force_kp=cpu(env.gripper_force_kps),
            force_kd=cpu(env.gripper_force_kds),goal=cpu(env.curr_ee_goal_sphere),
            torch_cuda_rng=cpu(torch.cuda.get_rng_state()),torch_cpu_rng=cpu(torch.get_rng_state()))
        env.global_steps=192001 if condition=='force' else 0
        dt=float(env.dt);nsteps=round(seconds/dt);warm_steps=round(warmup/dt)
        assert nsteps==3000 and warm_steps==250 and np.isclose(dt,.02)
        assert env.num_envs==64
        scales={'gripper':float(env.obs_scales.ee_force),'base':float(env.obs_scales.base_force)}
        dump(run/'metric-contract.json',{'dt_s':dt,'steps':nsteps,'warmup_steps':warm_steps,
            'samples_main':(nsteps-warm_steps)*64,'force_scales':scales,'force_zero_threshold_N':1e-6,
            'velocity_frame':'full base body frame; xy m/s, z angular rad/s; command held at action start',
            'position_frame':'world frame, metres; post-physics/pre-reset upstream instantaneous reward targets',
            'force_frame':'base yaw frame, N; decoder channels 6:9 and 9:12 divided by source scales',
            'force_alignment':'estimate compared to obs_pred from the SAME input observation before action',
            'force_truth':'injected external body force, not contact/net force or commanded compliance force',
            'position_offset':'raw_world + (external_world + R_yaw*force_command_yaw)/gripper_kp',
            'statistics':'all control/env samples after first 250 steps; include terminal frame; conditional zero/nonzero buckets',
            'terminal_flags':['contact_norm>1N','abs(roll)>0.8rad','abs(pitch)>1rad','episode_length>max'],
            'automatic_resets':'original logic unchanged; overlapping causes retained',
            'initialization_control_steps_excluded':1,'source_episode_max_steps':int(env.max_episode_length)})
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            swanlab.login(api_key=Path('/data/zyf/unifp/.private/swanlab-api-key').read_text().strip(),save=False)
        tracking=swanlab.init(project='UniFP',experiment_name=run.name,group=os.environ.get('UNIFP_EVAL_GROUP','unifp-fixed-eval-20261115'),
            mode='cloud',public=False,config=effective,logdir=str(run/'swanlog'),
            settings=swanlab.Settings(disk_io_dir=run,security_mask=True,log_proxy_type='none'))
        assert tracking.mode=='cloud'
        dump(run/'swanlab.json',{'id':tracking.id,'url':tracking.public.cloud.experiment_url,'mode':tracking.mode})
        obs=env.get_observations();env.audit_active=True
        episode_id=np.zeros(64,dtype=np.int32);api_calls=0
        gym=env.gym
        class GymRecorder:
            def __getattr__(self,key):return getattr(gym,key)
            def apply_rigid_body_force_tensors(self,*a,**kw):
                nonlocal api_calls
                result=gym.apply_rigid_body_force_tensors(*a,**kw);api_calls+=1
                if result is False:raise RuntimeError('PhysX force submission rejected')
                return result
        env.gym=GymRecorder()
        start_sim=env.gym.get_sim_time(env.sim);wall=time.monotonic()
        for step in range(nsteps):
            command=cpu(env.commands[:,:3]);label=cpu(obs['obs_pred'])
            info={}
            with torch.inference_mode():actions=policy(obs,info)
            pred=np.asarray(info['latents']).copy()
            row={'step':np.int32(step),'global_steps_at_action':np.int64(env.global_steps),'time_start_s':np.float64(step*dt),'time_end_s':np.float64((step+1)*dt),
                 'command_used':command,'episode_id':episode_id.copy(),'actions':cpu(actions),
                 'force_world_at_observation_N':cpu(env.forces[:,env.gripper_idx,:3]),
                 'base_force_world_at_observation_N':cpu(env.forces[:,env.robot_base_idx,:3]),
                 'observation_base_quat_xyzw':cpu(env.base_quat),
                 'force_label_yaw_N':label[:,6:9]/scales['gripper'],
                 'force_pred_yaw_N':pred[:,6:9]/scales['gripper'],
                 'base_force_label_yaw_N':label[:,9:12]/scales['base'],
                 'base_force_pred_yaw_N':pred[:,9:12]/scales['base']}
            if not all(np.isfinite(x).all() for x in row.values()):
                np.savez(run/'nonfinite-action.npz',**row);raise FloatingPointError('Nonfinite policy input/output')
            obs,reward,done,extra=env.step(actions)
            row.update(env.capture)
            row['reward']=cpu(reward);row['actual_reset']=env.actual_reset.copy()
            assert np.array_equal(row['done'].astype(bool),cpu(done).astype(bool))
            assert np.array_equal(row['done'].astype(bool),row['actual_reset'])
            if not all(np.isfinite(x).all() for x in row.values()) or not all(torch.isfinite(v).all().item() for v in obs.values()):
                np.savez(run/'nonfinite-transition.npz',**row);raise FloatingPointError('Nonfinite simulator transition')
            buffer.append(row);window.append(row);steps_done=step+1;episode_id+=row['done'].astype(np.int32)
            if steps_done%100==0:flush()
            if steps_done%50==0:
                dump(run/'progress.json',{'steps_completed':steps_done,'simulation_seconds':steps_done*dt,
                    'resets':int(episode_id.sum()),'wall_seconds':time.monotonic()-wall})
                metrics={'eval/simulation_seconds':steps_done*dt,'eval/resets':int(episode_id.sum())}
                if step>=warm_steps:
                    # Online window uses the last 1 s; complete primary metrics are recomputed from raw chunks.
                    recent={k:np.stack([r[k] for r in window]) for k in window[0]}
                    report=summarize(recent,warm_steps)
                    for key,buckets in report['metrics'].items():
                        value=buckets['all']['vector_rmse']
                        if value is not None:metrics['eval/'+key+'_window_rmse']=value
                swanlab.log(metrics,step=steps_done);window.clear()
        flush()
        delta=float(env.gym.get_sim_time(env.sim)-start_sim)
        assert abs(delta-seconds)<1e-3,(delta,seconds)
        final_model={k:cpu(v) for k,v in runner.alg.actor_critic.state_dict().items()}
        for key in initial_model:assert np.array_equal(initial_model[key],final_model[key]),key
        assert not runner.alg.optimizer.state and not runner.alg.adaptation_module_optimizer.state
        assert sha(checkpoint)==checkpoint_sha
        dump(run/'model-unchanged.json',{'initial_tensor_sha256':hashes(initial_model),
            'final_tensor_sha256':hashes(final_model),'all_exact_equal':True,'optimizer_steps':0})
        data=load_chunks(raw);assert len(data['step'])==3000
        report=summarize(data,warm_steps)
        report['raw_validation']=validate_raw(data)
        report.update({'condition':condition,'model':int(model),'seed':args.seed,'checkpoint_sha256':checkpoint_sha,
            'simulation_seconds':delta,'physics_apply_calls':api_calls,'control_steps':steps_done,
            'wall_seconds':time.monotonic()-wall,'status':'completed'})
        assert report['exposure']['samples_main']==176000
        if condition=='noforce':assert report['exposure']['external_nonzero']==0 and report['exposure']['command_nonzero']==0
        else:assert report['exposure']['external_nonzero']>0 and report['exposure']['command_nonzero']>0
        dump(run/'metrics.json',report)
        swanlab.finish()
        print(json.dumps(report,allow_nan=False))
    except BaseException as exc:
        flush();dump(run/'evaluation-failure.json',{'type':type(exc).__name__,'message':str(exc),
            'steps_completed':steps_done,'raw_chunks':chunk})
        raise
    finally:
        if env is not None:env.gym.destroy_sim(env.sim)
if __name__=='__main__':main()
