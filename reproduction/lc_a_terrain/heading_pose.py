"""Heading-frame direction-correlated RPY; horizontal roll/pitch and base-following yaw."""
import torch
from isaaclab.utils.math import quat_apply,quat_apply_inverse,quat_mul,quat_conjugate,quat_from_euler_xyz,quat_unique,quat_error_magnitude,yaw_quat
from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.mdp.pose_command_wbc import UniformPoseWBCCommand
from .geometry import TerrainGoalFilter

MAX_SAMPLE_ATTEMPTS=16
ORIENTATION_PROFILE='heading_direction_rpy_v1'
ORIENTATION_SPEC=dict(profile=ORIENTATION_PROFILE, reference='base_yaw_only',
    direction_origin='link0', direction_target='mixed_xy_world_z',
    pitch='-atan2(dz,hypot(dx,dy)) + configured pitch noise',
    yaw='atan2(dy,dx) + configured yaw noise', roll='independent configured roll noise',
    training_angle_clip_rad=[-3.14/4,3.14/3], manual_command='final heading RPY; no offsets or clipping',
    world_target='yaw_quat(root_quat_w) * heading_quaternion; refreshed on access',
    anchor_orientation='legacy independent world RPY', reachability='heuristic; no IK guarantee')

def direction_rpy(delta_heading, noise):
    """Training-only sampler. A point direction leaves roll unconstrained."""
    rpy=noise.clone()
    rpy[:,1]+=-torch.atan2(delta_heading[:,2],torch.linalg.vector_norm(delta_heading[:,:2],dim=-1))
    rpy[:,2]+=torch.atan2(delta_heading[:,1],delta_heading[:,0])
    return rpy.clamp(-3.14/4,3.14/3)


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
        self.heading_orientation=torch.zeros(self.num_envs,4,device=self.device);self.heading_orientation[:,0]=1.
        self.valid_target=torch.zeros(self.num_envs,dtype=torch.bool,device=self.device)
        self.filter=TerrainGoalFilter(env)
        self.all_ids=torch.arange(self.num_envs,device=self.device)
        self.metrics.update(target_rejections=torch.zeros(self.num_envs,device=self.device),
            target_unavailable=torch.zeros(self.num_envs,device=self.device))

    @property
    def world_orientation(self):
        # Recompute on every observation/reward/geometry access, including after
        # physics motion and before the command manager's next update.
        return quat_mul(yaw_quat(self.robot.data.root_quat_w),self.heading_orientation)

    def set_heading_rpy(self,ids,rpy):
        """Set FINAL command in radians, without direction offsets or random noise.

        An external caller should reapply its command at each control step to
        override the autonomous training resampler. Validity remains checked by
        the same terrain filter; this is not an IK solver.
        """
        ids=torch.as_tensor(ids,device=self.device,dtype=torch.long)
        rpy=torch.as_tensor(rpy,device=self.device,dtype=self.pose_command.dtype)
        if rpy.ndim==1:rpy=rpy.expand(len(ids),-1)
        assert rpy.shape==(len(ids),3) and torch.isfinite(rpy).all()
        self.heading_orientation[ids]=quat_from_euler_xyz(*rpy.unbind(-1))
        self.pose_command[ids,3:]=self.command[ids,3:]

    @property
    def command(self):
        # Recompute at observation/reward/force access, not just at resampling.
        # Heading RPY stays fixed; only base yaw changes the world target.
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
        from .radius import select_band,xy
        bands=select_band(torch.rand(len(ids),device=self.device))
        pending=ids;self.valid_target[ids]=False
        for _ in range(MAX_SAMPLE_ATTEMPTS):
            if pending.numel()==0:break
            u=torch.rand(len(pending),3,device=self.device)
            px,py=xy(bands,u[:,0],u[:,1])
            xyz=torch.stack((px,py,ranges[2,0]+u[:,2]*(ranges[2,1]-ranges[2,0])),dim=-1)
            height=xyz[:,2].clone();xyz[:,2]+=ground[pending]
            rpy=angles[:,0]+torch.rand(len(pending),3,device=self.device)*(angles[:,1]-angles[:,0])
            target,_=mixed_position_world(self.robot,self.link0_idx,xyz,pending)
            heading=yaw_quat(self.robot.data.root_quat_w[pending])
            delta=quat_apply_inverse(heading,target-self.robot.data.body_pos_w[pending,self.link0_idx])
            rpy=direction_rpy(delta,rpy)
            if hasattr(self,'difficulty'):
                # Uniform/weighted sampling over reachable proposal bins. The same terrain checks follow.
                count=len(pending);rep=48
                inds=pending.repeat_interleave(rep)
                pts=ranges[:,0]+torch.rand(count*rep,3,device=self.device)*(ranges[:,1]-ranges[:,0])
                ht=pts[:,2].clone();pts[:,2]+=ground[inds]
                noise=angles[:,0]+torch.rand(count*rep,3,device=self.device)*(angles[:,1]-angles[:,0])
                tgt,_=mixed_position_world(self.robot,self.link0_idx,pts,inds)
                dr=quat_apply_inverse(heading.repeat_interleave(rep,0),tgt-self.robot.data.body_pos_w[inds,self.link0_idx])
                rot=direction_rpy(dr,noise)
                reach=pts[:,:2].norm(dim=-1)
                bins=((ht>.30).long()+(ht>.65).long())*9+((reach>.4).long()+(reach>.6).long())*3+(rot[:,1]>-.26).long()+(rot[:,1]>.26).long()
                idx=bins.view(count,rep)
                freq=pts.new_zeros(count,27).scatter_add_(1,idx,torch.ones_like(idx,dtype=pts.dtype))
                known=(freq>0).float()
                uniform=known/known.sum(1,keepdim=True)
                hard=known*self.difficulty
                hard=hard/hard.sum(1,keepdim=True).clamp_min(1.e-8)
                prob=.5*(uniform+hard)
                cap=uniform.clamp_min(.15)
                for _cap in range(5):
                    extra=(prob-cap).clamp_min(0).sum(1,keepdim=True)
                    space=(cap-prob).clamp_min(0)
                    prob=torch.minimum(prob,cap)+extra*space/space.sum(1,keepdim=True).clamp_min(1.e-8)
                weight=(prob/freq.clamp_min(1)).gather(1,idx)
                pick=(weight.cumsum(1)<torch.rand(count,1,device=self.device)).sum(1).clamp_max(rep-1)+torch.arange(count,device=self.device)*rep
                xyz,height,rpy=pts[pick],ht[pick],rot[pick]
                self.bin_id[pending]=bins[pick]
            heading_q=quat_from_euler_xyz(*rpy.unbind(-1))
            world_q=quat_mul(heading,heading_q)
            accepted=self._candidate_valid(pending,xyz,world_q);good=pending[accepted]
            self.pose_command[good,:3]=xyz[accepted]
            self.height_relative[good]=height[accepted]
            self.heading_orientation[good]=heading_q[accepted]
            self.valid_target[good]=True
            self.metrics['target_rejections'][pending[~accepted]]+=1
            bands=bands[~accepted]
            pending=pending[~accepted]
        if pending.numel():
            # Fail closed: no unverified target is accepted. Finite current-EE
            # placeholders keep the ABI sane until termination/reset next step.
            ee=self.robot.data.body_pos_w[pending,self.body_idx]
            q=self.robot.data.body_quat_w[pending,self.link0_idx]
            local=quat_apply_inverse(q,ee-self.robot.data.body_pos_w[pending,self.link0_idx])
            self.pose_command[pending,:2]=local[:,:2];self.pose_command[pending,2]=ee[:,2]
            self.height_relative[pending]=ee[:,2]-ground[pending]
            self.heading_orientation[pending]=quat_mul(quat_conjugate(yaw_quat(self.robot.data.root_quat_w[pending])),self.robot.data.body_quat_w[pending,self.body_idx])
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
        if hasattr(self,'difficulty'):
            tgt,stable=self.target_world()
            err=(ee-tgt).norm(dim=-1)/.03+self.metrics['orientation_error']/.087
            valid=self.valid_target & stable & (self.bin_id>=0) & torch.isfinite(err)
            i=self.bin_id.clamp_min(0)
            self.cost.scatter_add_(0,i,torch.where(valid,err,0.))
            self.samples.scatter_add_(0,i,valid.float())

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
