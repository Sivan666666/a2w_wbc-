"""World-RPY goals, root-relative observation ABI, filtered gripper endpoints."""
import torch
from isaaclab.utils.math import quat_apply,quat_apply_inverse,quat_mul,quat_conjugate,quat_from_euler_xyz,quat_unique,quat_error_magnitude
from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.mdp.pose_command_wbc import UniformPoseWBCCommand
from .geometry import TerrainGoalFilter

MAX_SAMPLE_ATTEMPTS=16

def mixed_position_world(robot,link0_idx,command,ids):
    """Solve local Z to satisfy link0 X/Y AND world Z, including tilted bases."""
    q=robot.data.body_quat_w[ids,link0_idx];origin=robot.data.body_pos_w[ids,link0_idx]
    local=command[:,:3].clone();local[:,2]=0.
    plane=origin+quat_apply(q,local)
    axis=torch.zeros_like(local);axis[:,2]=1.;axis=quat_apply(q,axis)
    z=axis[:,2];stable=z.abs()>=.10
    denom=torch.where(z>=0,z.clamp_min(.10),z.clamp_max(-.10))
    position=plane+axis*((command[:,2]-plane[:,2])/denom)[:,None]
    return position,stable

class GroundPoseCommand(UniformPoseWBCCommand):
    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        self.height_relative=torch.zeros(self.num_envs,device=self.device)
        self.world_orientation=torch.zeros(self.num_envs,4,device=self.device);self.world_orientation[:,0]=1.
        self.valid_target=torch.zeros(self.num_envs,dtype=torch.bool,device=self.device)
        self.filter=TerrainGoalFilter(env)
        self.all_ids=torch.arange(self.num_envs,device=self.device)
        self.metrics.update(target_rejections=torch.zeros(self.num_envs,device=self.device),
            target_unavailable=torch.zeros(self.num_envs,device=self.device))

    @property
    def command(self):
        # Recompute at observation/reward/force access, not just at resampling.
        # Stored world orientation stays fixed even when root attitude changes.
        result=self.pose_command.clone()
        relative=quat_mul(quat_conjugate(self.robot.data.root_quat_w),self.world_orientation)
        result[:,3:]=quat_unique(relative) if self.cfg.make_quat_unique else relative
        return result

    def target_world(self,ids=None):
        ids=self.all_ids if ids is None else ids
        position,stable=mixed_position_world(self.robot,self.link0_idx,self.pose_command[ids],ids)
        return position,stable

    def _candidate_valid(self,ids,xyz,world_q):
        position,stable=mixed_position_world(self.robot,self.link0_idx,xyz,ids)
        return stable & self.filter.valid(position,world_q)

    def _resample_command(self,env_ids):
        from .config import ee_ground_height as ground_height
        ids=torch.as_tensor(env_ids,device=self.device,dtype=torch.long)
        if ids.numel()==0:return
        ranges=self.pose_command.new_tensor([self.cfg.ranges.pos_x,self.cfg.ranges.pos_y,self.cfg.ranges.pos_z])
        angles=self.pose_command.new_tensor([self.cfg.limit_ranges.roll,self.cfg.limit_ranges.pitch,self.cfg.limit_ranges.yaw])
        ground=ground_height(self._env)
        pending=ids;self.valid_target[ids]=False
        for _ in range(MAX_SAMPLE_ATTEMPTS):
            if pending.numel()==0:break
            xyz=ranges[:,0]+torch.rand(len(pending),3,device=self.device)*(ranges[:,1]-ranges[:,0])
            height=xyz[:,2].clone();xyz[:,2]+=ground[pending]
            rpy=angles[:,0]+torch.rand(len(pending),3,device=self.device)*(angles[:,1]-angles[:,0])
            world_q=quat_from_euler_xyz(*rpy.unbind(-1))
            accepted=self._candidate_valid(pending,xyz,world_q);good=pending[accepted]
            self.pose_command[good,:3]=xyz[accepted]
            self.height_relative[good]=height[accepted]
            self.world_orientation[good]=world_q[accepted]
            self.valid_target[good]=True
            self.metrics['target_rejections'][pending[~accepted]]+=1
            pending=pending[~accepted]
        if pending.numel():
            # Fail closed: no unverified target is accepted. Finite current-EE
            # placeholders keep the ABI sane until termination/reset next step.
            ee=self.robot.data.body_pos_w[pending,self.body_idx]
            q=self.robot.data.body_quat_w[pending,self.link0_idx]
            local=quat_apply_inverse(q,ee-self.robot.data.body_pos_w[pending,self.link0_idx])
            self.pose_command[pending,:2]=local[:,:2];self.pose_command[pending,2]=ee[:,2]
            self.height_relative[pending]=ee[:,2]-ground[pending]
            self.world_orientation[pending]=self.robot.data.body_quat_w[pending,self.body_idx]
            self.metrics['target_unavailable'][pending]+=1
        self.pose_command[:,3:]=self.command[:,3:]

    def _update_command(self):
        from .config import ee_ground_height as ground_height
        self.pose_command[:,2]=self.height_relative+ground_height(self._env)
        # Body movement moves this mixed-frame position goal. Recheck every50Hz
        # command update so a previously safe endpoint cannot silently enter stairs.
        safe=self._candidate_valid(self.all_ids,self.pose_command[:,:3],self.world_orientation)
        bad=self.all_ids[~safe | ~self.valid_target]
        if bad.numel():self._resample_command(bad)
        self.pose_command[:,3:]=self.command[:,3:]

    def _update_metrics(self):
        ee=self.robot.data.body_pos_w[:,self.body_idx]
        local=quat_apply_inverse(self.robot.data.body_quat_w[:,self.link0_idx],ee-self.robot.data.body_pos_w[:,self.link0_idx])
        error=torch.cat((local[:,:2]-self.pose_command[:,:2],ee[:,2:3]-self.pose_command[:,2:3]),-1)
        self.metrics['position_error']=error.norm(dim=-1)
        self.metrics['orientation_error']=quat_error_magnitude(self.robot.data.body_quat_w[:,self.body_idx],self.world_orientation)

    def _debug_vis_callback(self,event):
        if not self.robot.is_initialized:return
        position,_=self.target_world()
        self.goal_pose_visualizer.visualize(position,self.world_orientation)
        ee=self.robot.data.body_state_w[:,self.body_idx]
        self.current_pose_visualizer.visualize(ee[:,:3],ee[:,3:7])

def orientation_reward(env,command_name,asset_cfg):
    pose=env.command_manager.get_term(command_name);robot=env.scene[asset_cfg.name]
    return quat_error_magnitude(robot.data.body_quat_w[:,asset_cfg.body_ids[0]],pose.world_orientation)*pose.valid_target

def position_reward(env,command_name,std,asset_cfg,link0_name='link0'):
    from force_control.isaac import position_mode_reward
    return position_mode_reward(env,command_name,std,asset_cfg,link0_name)*env.command_manager.get_term(command_name).valid_target

def target_unavailable(env):return ~env.command_manager.get_term('ee_pose').valid_target
