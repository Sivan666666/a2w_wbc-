"""Stage 3A Task: strictly inherits A2WStage2Clean60nTask physics, actuators, rewards, and 252D Actor obs,
and appends zero-privileged-leakage moving-base Z1 analytical physics features [F_phys_yaw(3), tau_arm(6),
delta_tau_arm(6)] to each proprioceptive frame (71D -> 86D, 24x86D = 2064D).

STRICT ZERO-PRIVILEGED-LEAKAGE GUARANTEE:
- Reads q_arm, dq_arm, q_g, dq_g, projected_gravity, and base_ang_vel EXCLUSIVELY from the noisy
  proprioceptive slice proprio_71 = self.proprio_obs_history[:, -1, :] (never noiseless state,
  never applied_f_ext_world, never DR masses/inertias, never ground-truth base_lin_vel).
- Uses nominal a2wz1_stage2_force.urdf parameters inside Z1MovingBaseDynamics.
- Zeroes motor torque, finite-diff kinematics history, F_phys, and delta_tau on _just_reset_mask steps.
"""
import torch

from legged_gym.envs.a2w.stage2_clean60n_task import A2WStage2Clean60nTask
from legged_gym.envs.a2w.z1_dynamics import Z1MovingBaseDynamics

__all__ = ['A2WStage3aFphysTask']


class A2WStage3aFphysTask(A2WStage2Clean60nTask):
    def _init_buffers(self):
        super()._init_buffers()
        self.z1_dyn = Z1MovingBaseDynamics(device=self.device, dtype=torch.float32)

        self.stage3_proprio_single_dim = int(self.cfg.env.stage3_proprio_single_dim)
        self.stage3_proprio_frame_stack = int(self.cfg.env.stage3_proprio_frame_stack)
        self.stage3_num_proprio_history = int(self.cfg.env.stage3_num_proprio_history)
        assert self.stage3_proprio_single_dim == 86
        assert self.stage3_num_proprio_history == self.stage3_proprio_frame_stack * self.stage3_proprio_single_dim

        self.stage3_proprio_obs_history = torch.zeros(
            self.num_envs, self.stage3_proprio_frame_stack, self.stage3_proprio_single_dim,
            device=self.device, dtype=torch.float,
        )
        self.stage3_proprio_history_buf = torch.zeros(
            self.num_envs, self.stage3_num_proprio_history,
            device=self.device, dtype=torch.float,
        )
        self.f_phys_yaw_buf = torch.zeros(self.num_envs, 3, device=self.device, dtype=torch.float)
        self.f_phys_obs_buf = torch.zeros(self.num_envs, 3, device=self.device, dtype=torch.float)
        self.tau_model_arm_buf = torch.zeros(self.num_envs, 6, device=self.device, dtype=torch.float)
        self.delta_tau_arm_buf = torch.zeros(self.num_envs, 6, device=self.device, dtype=torch.float)

        # Causal finite-diff / EMA buffers built STRICTLY from noisy proprioception
        self._prev_q_arm_obs = torch.zeros(self.num_envs, 6, device=self.device, dtype=torch.float)
        self._prev_dq_arm_filt = torch.zeros(self.num_envs, 6, device=self.device, dtype=torch.float)
        self._prev_ddq_arm_filt = torch.zeros(self.num_envs, 6, device=self.device, dtype=torch.float)
        self._prev_q_g_obs = torch.zeros(self.num_envs, 1, device=self.device, dtype=torch.float)
        self._prev_dq_g_filt = torch.zeros(self.num_envs, 1, device=self.device, dtype=torch.float)
        self._prev_ddq_g_filt = torch.zeros(self.num_envs, 1, device=self.device, dtype=torch.float)
        self._prev_base_omega_obs = torch.zeros(self.num_envs, 3, device=self.device, dtype=torch.float)
        self._prev_base_domega_filt = torch.zeros(self.num_envs, 3, device=self.device, dtype=torch.float)
        # Track 4-substep mean arm motor torque (real-robot measurable average current/torque over 20ms tick)
        self._arm_torque_step_sum = torch.zeros(self.num_envs, 6, device=self.device, dtype=torch.float)
        self._arm_torque_step_count = 0

    def _compute_torques(self, desired_targets):
        tau = super()._compute_torques(desired_targets)
        self._arm_torque_step_sum += tau[:, self.ari].detach()
        self._arm_torque_step_count += 1
        return tau

    def step(self, actions):
        self._arm_torque_step_sum.zero_()
        self._arm_torque_step_count = 0
        return super().step(actions)

    def reset_idx(self, env_ids):
        if len(env_ids) == 0:
            return
        super().reset_idx(env_ids)
        self._arm_torque_step_sum[env_ids] = 0.0

    def compute_observations(self):
        # Capture reset_mask BEFORE super().compute_observations() clears self._just_reset_mask
        reset_mask = self._just_reset_mask.clone()
        init_zero_mask = reset_mask | (self.episode_length_buf == 0)
        super().compute_observations()

        # STRICT ZERO-LEAKAGE: read all proprioceptive signals ONLY from noisy proprio_71
        # proprio_71 layout (from stage2_force_task.py:705-719):
        #   [0:3]   base_ang_vel * obs_scales.ang_vel
        #   [3:6]   projected_gravity
        #   [6:18]  leg q_rel (12)
        #   [18:24] arm q_rel (6: joint1..joint6)
        #   [24:36] leg dq * obs_scales.dof_vel (12)
        #   [36:42] arm dq * obs_scales.dof_vel (6)
        #   [42:46] wheel dq * obs_scales.dof_vel (4)
        #   [46:68] last_act (22)
        #   [68:69] q_g (1)
        #   [69:70] dq_g * obs_scales.dof_vel (1)
        #   [70:71] q_g_cmd (1)
        proprio_71 = self.proprio_obs_history[:, -1, :]  # (N, 71), already includes sensor noise when add_noise=True

        ang_vel_scale = float(self.obs_scales.ang_vel)
        dof_vel_scale = float(self.obs_scales.dof_vel)
        base_omega_obs = proprio_71[:, 0:3] / ang_vel_scale
        proj_grav_obs = proprio_71[:, 3:6]
        q_arm_obs = proprio_71[:, 18:24] + self.default_dof_pos[:, self.ari]
        q_g_obs = proprio_71[:, 68:69]

        # Motor arm torque telemetry (average across the 4 substeps of this 20 ms tick, zeroed on reset)
        if self._arm_torque_step_count > 0:
            tau_arm = self._arm_torque_step_sum / float(self._arm_torque_step_count)
        else:
            tau_arm = self.torques[:, self.ari].detach().clone()
        if bool(init_zero_mask.any()):
            tau_arm = tau_arm.clone()
            tau_arm[init_zero_mask] = 0.0

        # Causal finite-difference kinematics from noisy q_arm_obs / base_omega_obs (cleanly zeroed on reset)
        dt = float(self.dt)
        a_dq = float(self.cfg.env.fphys_dq_ema_alpha)
        a_ddq = float(self.cfg.env.fphys_ddq_ema_alpha)
        a_dw = float(self.cfg.env.fphys_domega_ema_alpha)

        dq_arm_raw = (q_arm_obs - self._prev_q_arm_obs) / dt
        dq_arm_filt = a_dq * dq_arm_raw + (1.0 - a_dq) * self._prev_dq_arm_filt
        ddq_arm_raw = (dq_arm_filt - self._prev_dq_arm_filt) / dt
        ddq_arm_filt = a_ddq * ddq_arm_raw + (1.0 - a_ddq) * self._prev_ddq_arm_filt

        dq_g_raw = (q_g_obs - self._prev_q_g_obs) / dt
        dq_g_filt = a_dq * dq_g_raw + (1.0 - a_dq) * self._prev_dq_g_filt
        ddq_g_raw = (dq_g_filt - self._prev_dq_g_filt) / dt
        ddq_g_filt = a_ddq * ddq_g_raw + (1.0 - a_ddq) * self._prev_ddq_g_filt

        domega_raw = (base_omega_obs - self._prev_base_omega_obs) / dt
        domega_filt = a_dw * domega_raw + (1.0 - a_dw) * self._prev_base_domega_filt

        if bool(init_zero_mask.any()):
            dq_arm_filt[init_zero_mask] = 0.0
            ddq_arm_filt[init_zero_mask] = 0.0
            dq_g_filt[init_zero_mask] = 0.0
            ddq_g_filt[init_zero_mask] = 0.0
            domega_filt[init_zero_mask] = 0.0

        self._prev_q_arm_obs = q_arm_obs.detach().clone()
        self._prev_dq_arm_filt = dq_arm_filt.detach().clone()
        self._prev_ddq_arm_filt = ddq_arm_filt.detach().clone()
        self._prev_q_g_obs = q_g_obs.detach().clone()
        self._prev_dq_g_filt = dq_g_filt.detach().clone()
        self._prev_ddq_g_filt = ddq_g_filt.detach().clone()
        self._prev_base_omega_obs = base_omega_obs.detach().clone()
        self._prev_base_domega_filt = domega_filt.detach().clone()

        dyn = self.z1_dyn.compute_f_phys(
            q_arm=q_arm_obs,
            tau_arm=tau_arm,
            projected_gravity=proj_grav_obs,
            dq_arm=dq_arm_filt,
            ddq_arm=ddq_arm_filt,
            q_g=q_g_obs,
            dq_g=dq_g_filt,
            ddq_g=ddq_g_filt,
            base_ang_vel=base_omega_obs,
            base_ang_acc=domega_filt,
            damping_lambda=float(self.cfg.env.fphys_damping_lambda),
            f_clip_n=float(self.cfg.env.fphys_clip_n),
            use_coriolis=bool(self.cfg.env.fphys_use_coriolis),
            use_inertia=bool(self.cfg.env.fphys_use_inertia),
        )

        f_phys_yaw = dyn['f_phys_yaw'].detach()
        tau_model = dyn['tau_model'].detach()
        delta_tau = dyn['delta_tau'].detach()
        if bool(init_zero_mask.any()):
            f_phys_yaw[init_zero_mask] = 0.0
            delta_tau[init_zero_mask] = 0.0

        self.f_phys_yaw_buf = f_phys_yaw
        self.f_phys_obs_buf = (f_phys_yaw * float(self.cfg.env.fphys_force_scale)).clamp(
            -float(self.cfg.env.fphys_feat_clip_force), float(self.cfg.env.fphys_feat_clip_force)
        )
        self.tau_model_arm_buf = tau_model
        self.delta_tau_arm_buf = delta_tau

        tau_arm_feat = (tau_arm * float(self.cfg.env.fphys_tau_scale)).clamp(
            -float(self.cfg.env.fphys_feat_clip_tau), float(self.cfg.env.fphys_feat_clip_tau)
        )
        delta_tau_feat = (delta_tau * float(self.cfg.env.fphys_tau_scale)).clamp(
            -float(self.cfg.env.fphys_feat_clip_tau), float(self.cfg.env.fphys_feat_clip_tau)
        )

        # 86D per-frame feature: [proprio_71 (71), F_phys_yaw*0.02 (3), tau_arm*0.05 (6), delta_tau*0.05 (6)]
        frame_86 = torch.cat((proprio_71, self.f_phys_obs_buf, tau_arm_feat, delta_tau_feat), dim=1)
        assert frame_86.shape[1] == 86

        if bool((~reset_mask).any()):
            keep = ~reset_mask
            self.stage3_proprio_obs_history[keep, :-1, :] = self.stage3_proprio_obs_history[keep, 1:, :].clone()
            self.stage3_proprio_obs_history[keep, -1, :] = frame_86[keep]
        if bool(reset_mask.any()):
            self.stage3_proprio_obs_history[reset_mask] = frame_86[reset_mask].unsqueeze(1).expand(
                -1, self.stage3_proprio_frame_stack, -1
            )

        self.stage3_proprio_history_buf = self.stage3_proprio_obs_history.reshape(
            self.num_envs, self.stage3_num_proprio_history
        ).clone()

    def get_observations(self):
        return {
            'actor_obs': self.actor_obs_buf,
            'proprio_history': self.stage3_proprio_history_buf,
            'proprio_history_71': self.proprio_history_buf,
            'critic_obs': self.privileged_obs_buf,
            'estimator_target': self.estimator_target_buf,
            'f_phys_obs': self.f_phys_obs_buf,
            'f_phys_yaw_N': self.f_phys_yaw_buf,
        }
