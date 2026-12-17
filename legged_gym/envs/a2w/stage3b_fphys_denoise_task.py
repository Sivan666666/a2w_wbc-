"""Stage 3B Task: strictly inherits A2WStage2Clean60nTask physics, actuators, rewards, and 252D Actor obs,
leaving A2WStage3aFphysTask 100% untouched.

STRICT ZERO-PRIVILEGED-LEAKAGE GUARANTEE:
- Reads q_arm, dq_arm, q_g, dq_g, projected_gravity, and base_ang_vel EXCLUSIVELY from the noisy
  proprioceptive slice proprio_71 = self.proprio_obs_history[:, -1, :].
- Uses direct proprio_71[:, 36:42] / dof_vel_scale (and [:, 69:70]) instead of double-differentiating noisy q_arm_obs.
- Applies unity-DC-gain causal LPF to the F_phys entering the residual skip connection while preserving
  instantaneous fast raw tau_arm and delta_tau in the 86D per-frame MLP input.
- Zeroes all causal kinematics/LPF/torque/F_phys states on reset and episode_length_buf == 0.
"""
import torch

from legged_gym.envs.a2w.stage2_clean60n_task import A2WStage2Clean60nTask
from legged_gym.envs.a2w.z1_dynamics import Z1MovingBaseDynamics

__all__ = ['A2WStage3bFphysDenoiseTask']


class A2WStage3bFphysDenoiseTask(A2WStage2Clean60nTask):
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
        self.f_phys_raw_yaw_buf = torch.zeros(self.num_envs, 3, device=self.device, dtype=torch.float)
        self.f_phys_yaw_buf = torch.zeros(self.num_envs, 3, device=self.device, dtype=torch.float)
        self.f_phys_obs_buf = torch.zeros(self.num_envs, 3, device=self.device, dtype=torch.float)
        self.tau_model_arm_buf = torch.zeros(self.num_envs, 6, device=self.device, dtype=torch.float)
        self.delta_tau_arm_buf = torch.zeros(self.num_envs, 6, device=self.device, dtype=torch.float)
        self.valid_est_mask_buf = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)

        # Causal EMA / LPF buffers built STRICTLY from noisy proprioception & motor torque telemetry
        self._prev_q_arm_obs = torch.zeros(self.num_envs, 6, device=self.device, dtype=torch.float)
        self._prev_dq_arm_filt = torch.zeros(self.num_envs, 6, device=self.device, dtype=torch.float)
        self._prev_ddq_arm_filt = torch.zeros(self.num_envs, 6, device=self.device, dtype=torch.float)
        self._prev_q_g_obs = torch.zeros(self.num_envs, 1, device=self.device, dtype=torch.float)
        self._prev_dq_g_filt = torch.zeros(self.num_envs, 1, device=self.device, dtype=torch.float)
        self._prev_ddq_g_filt = torch.zeros(self.num_envs, 1, device=self.device, dtype=torch.float)
        self._prev_base_omega_obs = torch.zeros(self.num_envs, 3, device=self.device, dtype=torch.float)
        self._prev_base_domega_filt = torch.zeros(self.num_envs, 3, device=self.device, dtype=torch.float)
        self._prev_tau_arm_filt = torch.zeros(self.num_envs, 6, device=self.device, dtype=torch.float)
        self._prev_f_phys_skip_yaw = torch.zeros(self.num_envs, 3, device=self.device, dtype=torch.float)

        # 4-substep mean arm motor torque accumulator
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
        proprio_71 = self.proprio_obs_history[:, -1, :]  # (N, 71)
        ang_vel_scale = float(self.obs_scales.ang_vel)
        dof_vel_scale = float(self.obs_scales.dof_vel)

        base_omega_obs = proprio_71[:, 0:3] / ang_vel_scale
        proj_grav_obs = proprio_71[:, 3:6]
        q_arm_obs = proprio_71[:, 18:24] + self.default_dof_pos[:, self.ari]
        dq_arm_direct = proprio_71[:, 36:42] / dof_vel_scale
        q_g_obs = proprio_71[:, 68:69]
        dq_g_direct = proprio_71[:, 69:70] / dof_vel_scale

        # Motor arm torque telemetry (average across the 4 substeps of this 20 ms tick, zeroed on init/reset)
        if self._arm_torque_step_count > 0:
            tau_arm_raw = self._arm_torque_step_sum / float(self._arm_torque_step_count)
        else:
            tau_arm_raw = self.torques[:, self.ari].detach().clone()
        if bool(init_zero_mask.any()):
            tau_arm_raw = tau_arm_raw.clone()
            tau_arm_raw[init_zero_mask] = 0.0

        dt = float(self.dt)
        use_direct_dq = bool(self.cfg.env.fphys_use_direct_dq)
        a_dq = float(self.cfg.env.fphys_dq_ema_alpha)
        a_ddq = float(self.cfg.env.fphys_ddq_ema_alpha)
        a_dw = float(self.cfg.env.fphys_domega_ema_alpha)
        a_tau = float(self.cfg.env.fphys_tau_lpf_alpha)
        a_skip = float(self.cfg.env.fphys_skip_lpf_alpha)

        if use_direct_dq:
            dq_arm_in = dq_arm_direct
            dq_g_in = dq_g_direct
        else:
            dq_arm_in = (q_arm_obs - self._prev_q_arm_obs) / dt
            dq_g_in = (q_g_obs - self._prev_q_g_obs) / dt

        dq_arm_filt = a_dq * dq_arm_in + (1.0 - a_dq) * self._prev_dq_arm_filt
        ddq_arm_raw = (dq_arm_filt - self._prev_dq_arm_filt) / dt
        ddq_arm_filt = a_ddq * ddq_arm_raw + (1.0 - a_ddq) * self._prev_ddq_arm_filt

        dq_g_filt = a_dq * dq_g_in + (1.0 - a_dq) * self._prev_dq_g_filt
        ddq_g_raw = (dq_g_filt - self._prev_dq_g_filt) / dt
        ddq_g_filt = a_ddq * ddq_g_raw + (1.0 - a_ddq) * self._prev_ddq_g_filt

        domega_raw = (base_omega_obs - self._prev_base_omega_obs) / dt
        domega_filt = a_dw * domega_raw + (1.0 - a_dw) * self._prev_base_domega_filt

        if a_tau < 1.0:
            tau_arm_dyn = a_tau * tau_arm_raw + (1.0 - a_tau) * self._prev_tau_arm_filt
        else:
            tau_arm_dyn = tau_arm_raw

        if bool(init_zero_mask.any()):
            dq_arm_filt[init_zero_mask] = 0.0
            ddq_arm_filt[init_zero_mask] = 0.0
            dq_g_filt[init_zero_mask] = 0.0
            ddq_g_filt[init_zero_mask] = 0.0
            domega_filt[init_zero_mask] = 0.0
            tau_arm_dyn = tau_arm_dyn.clone()
            tau_arm_dyn[init_zero_mask] = 0.0

        self._prev_q_arm_obs = q_arm_obs.detach().clone()
        self._prev_dq_arm_filt = dq_arm_filt.detach().clone()
        self._prev_ddq_arm_filt = ddq_arm_filt.detach().clone()
        self._prev_q_g_obs = q_g_obs.detach().clone()
        self._prev_dq_g_filt = dq_g_filt.detach().clone()
        self._prev_ddq_g_filt = ddq_g_filt.detach().clone()
        self._prev_base_omega_obs = base_omega_obs.detach().clone()
        self._prev_base_domega_filt = domega_filt.detach().clone()
        self._prev_tau_arm_filt = tau_arm_dyn.detach().clone()

        dyn = self.z1_dyn.compute_f_phys(
            q_arm=q_arm_obs,
            tau_arm=tau_arm_dyn,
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

        f_phys_raw_yaw = dyn['f_phys_yaw'].detach()
        tau_model = dyn['tau_model'].detach()
        # Keep fast raw delta_tau = tau_arm_raw - tau_model for MLP transient responsiveness
        delta_tau_fast = (tau_arm_raw - tau_model).detach()

        if a_skip < 1.0:
            f_phys_skip_yaw = a_skip * f_phys_raw_yaw + (1.0 - a_skip) * self._prev_f_phys_skip_yaw
            # Re-initialize LPF cleanly on step 1 (first non-zero torque tick after reset) so there is zero cold-start sag
            first_step_mask = (self.episode_length_buf == 1)
            if bool(first_step_mask.any()):
                f_phys_skip_yaw[first_step_mask] = f_phys_raw_yaw[first_step_mask]
        else:
            f_phys_skip_yaw = f_phys_raw_yaw

        if bool(init_zero_mask.any()):
            f_phys_raw_yaw[init_zero_mask] = 0.0
            f_phys_skip_yaw[init_zero_mask] = 0.0
            delta_tau_fast[init_zero_mask] = 0.0

        self._prev_f_phys_skip_yaw = f_phys_skip_yaw.detach().clone()
        self.f_phys_raw_yaw_buf = f_phys_raw_yaw
        self.f_phys_yaw_buf = f_phys_skip_yaw
        self.f_phys_obs_buf = (f_phys_skip_yaw * float(self.cfg.env.fphys_force_scale)).clamp(
            -float(self.cfg.env.fphys_feat_clip_force), float(self.cfg.env.fphys_feat_clip_force)
        )
        self.tau_model_arm_buf = tau_model
        self.delta_tau_arm_buf = delta_tau_fast

        ignore_steps = int(getattr(self.cfg.env, 'stage3b_reset_ignore_steps', 2))
        self.valid_est_mask_buf = (self.episode_length_buf >= ignore_steps)

        tau_arm_feat = (tau_arm_raw * float(self.cfg.env.fphys_tau_scale)).clamp(
            -float(self.cfg.env.fphys_feat_clip_tau), float(self.cfg.env.fphys_feat_clip_tau)
        )
        delta_tau_feat = (delta_tau_fast * float(self.cfg.env.fphys_tau_scale)).clamp(
            -float(self.cfg.env.fphys_feat_clip_tau), float(self.cfg.env.fphys_feat_clip_tau)
        )

        # 86D per-frame feature: [proprio_71 (71), F_phys_skip*0.02 (3), raw tau_arm*0.05 (6), fast delta_tau*0.05 (6)]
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
            'f_phys_raw_yaw_N': self.f_phys_raw_yaw_buf,
            'valid_est_mask': self.valid_est_mask_buf,
        }
