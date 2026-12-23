"""Post-control 50Hz sampling, pre-action LC actor input; no shared env edits."""
import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils.math import matrix_from_quat
from force_control.isaac import term
from force_control.core import yaw_angle
from .physics import NominalArm,mv,cross
from .sensors import Frontend
from .benchopts import cache_com


class APNEnv(ManagerBasedRLEnv):
    def attach(self,nominal_urdf,config):
        assert abs(self.step_dt-config.sample_dt)<1e-9
        self.apn_cfg=config;self.wbc_only=config.variant=='mlp';self.apn_robot=self.scene['robot'];r=self.apn_robot
        self.armids=r.find_joints([f'joint{i}' for i in range(1,8)],preserve_order=True)[0]
        self.link0=r.find_bodies('link0')[0][0]
        self.frontend=Frontend(self.num_envs,NominalArm(nominal_urdf,device=self.device,armature=config.armature),config)
        from .gmo import Frontend as Momentum
        from types import SimpleNamespace
        self.shadow=Momentum(self.num_envs,self.frontend.physics,SimpleNamespace(**dict(vars(config),history=24)))
        self.closed=True
        self.empty_history=torch.empty(self.num_envs,0,device=self.device)
        self.prev_v=torch.zeros(self.num_envs,3,device=self.device);self.sample_count=0;self.physics_sample_count=0;self.in_control_step=False;self.control_substeps=0
        self.apn_truth=torch.zeros_like(self.prev_v);self.apn_rotation=torch.eye(3,device=self.device).expand(self.num_envs,3,3).clone()
        assert self.cfg.decimation==4
        self.torque_sum=torch.zeros(self.num_envs,7,device=self.device)
        self.last_packed=0
        original_update=self.scene.update
        def update(dt):
            original_update(dt)
            if self.in_control_step:
                self.physics_sample_count+=1;self.control_substeps+=1
                tau=r.data.applied_torque[:,self.armids]
                if self.control_substeps==1:self.torque_sum.copy_(tau)
                else:self.torque_sum.add_(tau)
                if self.control_substeps==self.cfg.decimation:self._sample_apn()
        self.scene.update=update
    def _reset_idx(self,env_ids):
        super()._reset_idx(env_ids)
        if hasattr(self,'frontend'):
            self.shadow.reset(env_ids);self.frontend.reset(env_ids);self.prev_v[env_ids]=0;self.apn_truth[env_ids]=0;self.apn_rotation[env_ids]=torch.eye(3,device=self.device)
    @torch.no_grad()
    def _sample_apn(self):
        if self.wbc_only:
            self.frontend.age+=1;self.sample_count+=1
            return
        r=self.apn_robot;d=r.data;i=self.link0
        if cache_com():
            # This frozen task changes COM only at startup; preserve the exact randomized poses.
            if not hasattr(self, '_bench_com_pose'):
                self._bench_com_pose=d.body_com_pose_b.clone()
            d._body_com_pose_b.data=self._bench_com_pose
            d._body_com_pose_b.timestamp=d._sim_timestamp
        R=matrix_from_quat(d.body_link_quat_w[:,i]);omega=d.body_com_ang_vel_w[:,i]
        # COM -> link origin velocity: includes sensor lever-arm transport.
        v=d.body_com_lin_vel_w[:,i]+cross(omega,d.body_link_pos_w[:,i]-d.body_com_pos_w[:,i])
        acc_w=(v-self.prev_v)/self.step_dt;acc_w[self.frontend.age==0]=0;self.prev_v.copy_(v)
        acc_b=mv(R.transpose(-1,-2),acc_w)
        g=torch.tensor(self.cfg.sim.gravity,device=self.device).expand(self.num_envs,3);gb=mv(R.transpose(-1,-2),g)
        # applied_torque is explicit actuator effort after clipping from the interval
        # that just finished, not the upcoming action and not total joint reaction.
        tau=self.torque_sum*.25
        pos=self.action_manager.get_term('joint_pos');action_ids=r.find_joints(pos.cfg.joint_names,preserve_order=True)[0]
        cols=[action_ids.index(k) for k in self.armids];previous_action=pos.processed_actions[:,cols]
        self.frontend.push(d.joint_pos[:,self.armids],d.joint_vel[:,self.armids],d.applied_torque[:,self.armids],previous_action,omega,acc_b,gb,R)
        self.shadow.push(d.joint_pos[:,self.armids],d.joint_vel[:,self.armids],tau,previous_action,omega,acc_b,gb,R)
        yaw=yaw_angle(d.root_quat_w);c=yaw.cos();s=yaw.sin();o=torch.zeros_like(c);u=torch.ones_like(c)
        Y=torch.stack((c,s,o,-s,c,o,o,o,u),-1).reshape(-1,3,3)
        self.apn_rotation=Y@R
        # Label-only channel; external_w was applied during the completed substep.
        self.apn_truth=mv(R.transpose(-1,-2),term(self).state.external_w)
        self.sample_count+=1
    def pack(self,obs):
        if not hasattr(self,'frontend'):return obs
        f=self.frontend
        obs=dict(obs)
        if 'actor_scan' in obs and obs['policy'].shape[-1]==850:
            obs['policy']=torch.cat((obs['policy'],obs['actor_scan']),-1)
        if self.wbc_only:
            # LC labels already use base-yaw axes and the completed force interval.
            # Reuse the exact WBC buffer; no extra force/IMU measurement enters actor.
            self.apn_truth=obs['estimator'][:,3:6].clone()
            return dict(obs,apn_history=self.empty_history,apn_phy=f.phy,apn_gate=f.gate,apn_rotation=self.apn_rotation,apn_force_truth=self.apn_truth,apn_valid=(f.age>=self.apn_cfg.history).float())
        if 'estimator' in obs:
            obs['estimator']=obs['estimator'].clone()
            obs['estimator'][:,3:6]=mv(self.apn_rotation,self.apn_truth)
        f=self.shadow
        if self.sample_count!=self.last_packed:
            from force_control.inference import PolicyHistory
            obs71=PolicyHistory.latest_frame(obs['policy'])[:,:71]
            frame=torch.cat((obs71,f.extra),1)
            f.history=torch.cat((f.history[:,1:],frame[:,None]),1)
            f.history[self.episode_length_buf==0]=0.
            self.last_packed=self.sample_count
        f=self.shadow if self.closed else self.frontend
        history=f.history
        return dict(obs,apn_history=history,apn_phy=f.phy,apn_gate=f.gate,apn_rotation=self.apn_rotation,apn_force_truth=self.apn_truth,apn_valid=(f.age>=24).float())
    def reset(self,**kwargs):
        obs,info=super().reset(**kwargs);return self.pack(obs),info
    def step(self,action):
        if hasattr(self,'mixed_loads'):
            self.mixed_loads.advance(self)
        self.in_control_step=True;self.control_substeps=0
        try:obs,r,d,t,i=super().step(action)
        finally:self.in_control_step=False
        return self.pack(obs),r,d,t,i
