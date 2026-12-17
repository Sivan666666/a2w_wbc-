#!/usr/bin/env python3
"""Six original-protocol groups and one fixed90s command/force sequence with video."""
import os,sys,json,time,traceback,hashlib,signal
from pathlib import Path
CODE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(CODE))
from bootstrap.full_task_train import build,write,sha
from bootstrap.support10k_contract import BASE_HEAD, CHECKPOINTS

def main():
    import isaacgym
    import legged_gym.envs  # Initialize registry before importing utils.
    from isaacgym import gymapi
    import torch,numpy as np
    from legged_gym.utils import class_to_dict
    from legged_gym.b2_gym_learn.ppo_cse_pf.on_policy_runner import OnPolicyRunner
    from bootstrap.full_task_utils import finite_tree,model_hash
    run=Path(os.environ['UNIFP_RUN']);mode=os.environ['UNIFP_MODE'];sequence=mode=='sequence';seed=int(os.environ['UNIFP_SEED']);condition=os.environ['UNIFP_EVAL_CONDITION']
    n=32 if sequence else 64;steps=4500 if sequence else 3000;warmup=0 if sequence else 250
    env=None;video=None;video_frames=0;video_force_frames=0;buffer=[];metrics=[];status={'passed':False,'steps':0};clock=time.monotonic()
    def interrupted(signum, frame):
        raise InterruptedError(f'Evaluation interrupted by signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    def flush():
        if buffer:
            np.savez_compressed(run/('raw-%05d.npz'%status['steps']),**{k:np.stack([r[k] for r in buffer]) for k in buffer[0]});buffer.clear()
    try:
        variant = os.environ['UNIFP_VARIANT']
        env,train=build(n,seed,evaluation=True,variant=variant)
        np.savez_compressed(run/'terrain.npz',heightfield=env.terrain.height_field_raw,vertices=env.terrain.vertices,triangles=env.terrain.triangles,origins=env.env_origins.cpu().numpy())
        runner=OnPolicyRunner(env,class_to_dict(train),log_dir=None,device=env.device)
        checkpoint=os.environ['UNIFP_RESUME_CHECKPOINT'];cp=torch.load(checkpoint,map_location='cpu');assert cp['iter'] in CHECKPOINTS
        assert cp['recipe']['baseline'] == BASE_HEAD and cp['recipe']['variant'] == variant
        runner.load(checkpoint,load_optimizer=False);policy=runner.get_inference_policy();before=model_hash(runner.alg.actor_critic)
        env.global_steps=192001 if condition=='force' else 0
        env.cfg.env.teleop_mode=sequence
        write(run/'randomization-samples.json',{'samples':env.randomization_samples})
        np.savez_compressed(run/'initialization.npz',dof_names=np.array(env.dof_names),wheel_indices=env.wi.cpu().numpy(),wheel_body_names=np.array([next(name for name,i in env.body_names_to_idx.items() if i==int(idx)) for idx in env.feet_indices]),motor_strength=env.motor_strength.cpu().numpy(),mass_parameters=env.mass_params_tensor.cpu().numpy(),friction=env.friction_coeffs_tensor.cpu().numpy(),root_state=env.root_states.cpu().numpy(),dof_state=env.dof_state.cpu().numpy(),commands=env.commands.cpu().numpy(),default_q=env.default_dof_pos.cpu().numpy(),kp=env.p_gains.cpu().numpy(),kd=env.d_gains.cpu().numpy(),initial_obs=env.get_observations()['obs'].cpu().numpy(),initial_privileged=env.get_observations()['privileged_obs'].cpu().numpy())
        write(run/'effective-config.json',{'env':class_to_dict(env.cfg),'variant':variant,'checkpoint':checkpoint,'checkpoint_sha256':sha(checkpoint),'seed':seed,'model_iteration':cp['iter'],'model_has_force_training':cp['iter']>8000,'condition':condition,'sequence':sequence,'steps':steps,'warmup':warmup,'dt':env.dt,'estimation_alignment':'input obs_pred, same time as input obs','force_truth':'injected external force in yaw frame; not contact or commanded force','position':'pre-reset world raw and compliance targets','loaded_properties':env.actor_properties})
        if sequence:
            import imageio.v2 as imageio
            from PIL import Image,ImageDraw,ImageFont
            import matplotlib
            font=ImageFont.truetype(str(Path(matplotlib.get_data_path())/"fonts/ttf/DejaVuSans.ttf"),20)
            camera_props=gymapi.CameraProperties();camera_props.width=1280;camera_props.height=720
            camera=env.gym.create_camera_sensor(env.envs[0],camera_props);assert camera>=0
            video=imageio.get_writer(str(run/'sequence90s.mp4'),fps=25,codec='libx264',quality=7)
            env.cfg.env.teleop_mode=True
            schedule=[(0,15,[.35,0,0]),(15,30,[.25,0,.35]),(30,45,[0,0,0]),(45,60,[-.25,0,0]),(60,75,[.2,0,-.35]),(75,90,[0,0,0])]
            write(run/'sequence.json',{'segments':schedule,'force':'off0:45s, original force sampler on45:90s','ee_sphere':'[.6+.08sin(2pi*t/15), .2sin(2pi*t/20), .3sin(2pi*t/30)]','gripper':'-.785 absolute radians','reset_policy':'original reset, keep continuous video/time; failures retained'})
        obs=env.get_observations();last_reset_t=-100.;reset_reason=''
        for step in range(steps):
            # Schedule boundaries use the nominal50Hz control clock; simulator dt is unchanged.
            t=step/50. if sequence else step*env.dt
            if sequence:
                velocity=next(v for start,end,v in schedule if start<=t<end)
                env.commands[:,:3]=torch.tensor(velocity,device=env.device)
                env.curr_ee_goal_sphere[:]=torch.tensor([.6+.08*np.sin(2*np.pi*t/15),.2*np.sin(2*np.pi*t/20),.3*np.sin(2*np.pi*t/30)],device=env.device)
                env.commands[:,3:6]=env.curr_ee_goal_sphere
                env.update_curr_ee_goal()
                # Replace the current observation timestamp; do not append a second
                # history frame per physical control step when changing fixed commands.
                env.obs_history.pop();env.critic_history.pop()
                env.compute_observations();obs=env.get_observations()
                if step==2250:env.global_steps=192001
            with torch.no_grad():
                command=env.commands[:,:3].clone();truth=obs['obs_pred'].clone()
                input_quat=env.base_quat.clone();input_force=env.forces[:,env.gripper_idx].clone();input_base_force=env.forces[:,env.robot_base_idx].clone()
                estimate=runner.alg.actor_critic.get_student_latent(obs['obs'])
                action=policy(obs)
                obs,reward,done,info=env.step(action)
                assert finite_tree((obs,reward,action,estimate,truth,env.capture,env.root_states,env.dof_state))
            row={k:v.cpu().numpy().copy() for k,v in env.capture.items()}
            row.update(input_base_quat=input_quat.cpu().numpy(),input_force_world=input_force.cpu().numpy(),input_base_force_world=input_base_force.cpu().numpy(),actual_reset=done.cpu().numpy().astype(bool),wheel_target_rad_s=env.wheel_targets.cpu().numpy().copy(),gripper_target_rad=env.gripper_target.cpu().numpy().copy(),input_command=command.cpu().numpy(),input_prediction_truth=truth.cpu().numpy(),input_prediction=estimate.cpu().numpy(),reward=reward.cpu().numpy(),step=np.array(step),time=np.array(t))
            if bool(row['done'][0]):
                last_reset_t=t;reset_reason='+'.join(name for name,flag in [('tilt',abs(row['roll_pitch'][0,0])>.8 or abs(row['roll_pitch'][0,1])>1.),('timeout',bool(row['timeout'][0]))] if flag)
            buffer.append(row);metrics.append({k:row[k] for k in ('base_lin_vel','base_ang_vel','input_command','ee','target','offset_target','ee_quat','target_quat','input_prediction','input_prediction_truth','done','timeout','roll_pitch','wheel_contact','episode_steps')})
            status['steps']=step+1
            if sequence and step%2==0:
                root=env.root_states[0,:3].cpu().numpy();env.gym.set_camera_location(camera,env.envs[0],gymapi.Vec3(float(root[0]+2.8),float(root[1]-2.8),float(root[2]+1.7)),gymapi.Vec3(float(root[0]),float(root[1]),float(root[2]+.2)))
                env.gym.fetch_results(env.sim,True);env.gym.step_graphics(env.sim);env.gym.render_all_camera_sensors(env.sim)
                frame=env.gym.get_camera_image(env.sim,env.envs[0],camera,gymapi.IMAGE_COLOR).reshape(720,1280,4)
                picture=Image.fromarray(frame[:,:,:3]);draw=ImageDraw.Draw(picture)
                force=row['force'][0];fcmd=row['force_cmd'][0]
                raw_error=float(np.linalg.norm(row['ee'][0]-row['target'][0]));offset_error=float(np.linalg.norm(row['ee'][0]-row['offset_target'][0]))
                phase='NO FORCE' if t<45 else 'FORCE SAMPLING ENABLED'
                text=('t=%.2fs | %s | env0'%(t,phase)+(' | RESET: '+reset_reason if t-last_reset_t<.5 else '')+'\n'+
                    'cmd vx/vy/yaw: '+', '.join('%.2f'%v for v in row['input_command'][0])+'\n'+
                    'external world N: '+', '.join('%.1f'%v for v in force)+' | cmd yaw N: '+', '.join('%.1f'%v for v in fcmd)+'\n'+
                    'EE raw / offset error: %.3f / %.3f m'%(raw_error,offset_error)+'\n'+
                    'ground-relative height: %.3f m | wheels >25mm: %d/4' % (
                        row['base_relative_height'][0], int((row['wheel_gap_lower'][0] > env.cfg.rewards.wheel_air_gap_m).sum())))
                draw.rectangle((8,8,1180,150),fill=(12,16,22));draw.multiline_text((18,14),text,font=font,fill=(240,240,240),spacing=5)
                video.append_data(np.asarray(picture));video_frames+=1
                video_force_frames+=int(np.linalg.norm(force)>1e-6)
            if (step+1)%100==0:flush();write(run/'progress.json',{'steps':step+1,'target_steps':steps})
        assert model_hash(runner.alg.actor_critic)==before
        raw={k:np.stack([r[k] for r in metrics])[warmup:] for k in metrics[0]}
        def rmse(x):return float(np.sqrt(np.mean(np.sum(x*x,axis=-1))))
        angle=2*np.arccos(np.clip(np.abs((raw['ee_quat']*raw['target_quat']).sum(-1)),0,1))
        end=raw['done'].astype(bool);fail=end&((np.abs(raw['roll_pitch'][...,0])>.8)|(np.abs(raw['roll_pitch'][...,1])>1.))
        summary={'xy_vector_RMSE':rmse(raw['base_lin_vel'][...,:2]-raw['input_command'][...,:2]),'yaw_RMSE':float(np.sqrt(np.mean((raw['base_ang_vel'][...,2]-raw['input_command'][...,2])**2))),'raw_position_vector_RMSE':rmse(raw['ee']-raw['target']),'offset_position_vector_RMSE':rmse(raw['ee']-raw['offset_target']),'orientation_angle_RMSE':float(np.sqrt(np.mean(angle**2))),'force_vector_RMSE_N':rmse((raw['input_prediction'][...,6:9]-raw['input_prediction_truth'][...,6:9])/.01),'failures':int(fail.sum()),'ended':int(end.sum()),'four_wheel_contact_fraction':float(np.mean((raw['wheel_contact'][...,2]>5).all(-1))),'ended_episode_seconds_mean':float(raw['episode_steps'][end].mean()*.02) if end.any() else None,'scored_rows':(steps-warmup)*n,'model_unchanged':True}
        for name,mask in [('zero',np.linalg.norm(raw['input_prediction_truth'][...,6:9],axis=-1)<=1e-8),('nonzero',np.linalg.norm(raw['input_prediction_truth'][...,6:9],axis=-1)>1e-8)]:
            error=(raw['input_prediction'][...,6:9]-raw['input_prediction_truth'][...,6:9])/.01
            summary[name+'_force_rows']=int(mask.sum());summary[name+'_force_RMSE_N']=rmse(error[mask]) if mask.any() else None
        summary.update(video_frames=video_frames,video_nonzero_external_force_frames=video_force_frames,video_duration_seconds=video_frames/25 if sequence else None)
        if sequence:assert video_frames==2250
        write(run/'summary.json',summary);status['passed']=True
    except BaseException:status['error']=traceback.format_exc();raise
    finally:
        flush()
        if video:video.close()
        if env is not None:env.gym.destroy_sim(env.sim)
        status['wall_seconds']=time.monotonic()-clock;write(run/'result.json',status)
if __name__=='__main__':main()
