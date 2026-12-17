"""Anti-kneeling Hip-A flat-plane task for standard log_std RSL-RL PPO + detached 24x71D estimator bypass."""
import os
from pathlib import Path

from legged_gym.envs.a2w.full_task import *  # noqa: F401,F403
from legged_gym.envs.a2w.full_task import A2WFullTask
from legged_gym.robots.a2wz1_support import air_steps, base_ground_height, wheel_gap_lower


def _canonical_posw_quat(q):
    """Ensure xyzw quaternion has qw >= 0."""
    return q * torch.where(q[:, 3:4] < 0.0, -1.0, 1.0)


class A2WHipARSLRLTask(A2WFullTask):
    def __init__(self, cfg, sim_params, physics_engine, sim_device, headless):
        super().__init__(cfg, sim_params, physics_engine, sim_device, headless)
        self.reset_all_and_fill_obs()

    def create_sim(self):
        if os.environ.get('UNIFP_MODE') in ('sequence', 'collage', 'closeup'):
            self.graphics_device_id = int(os.environ.get('UNIFP_GRAPHICS_DEVICE_ID', '0'))
        self.up_axis_idx = 2
        self.sim = self.gym.create_sim(self.sim_device_id, self.graphics_device_id, self.physics_engine, self.sim_params)
        self.terrain = None
        self.height_samples = None
        self._create_ground_plane()
        self._create_envs()

    def _process_rigid_body_props(self, props, env_id):
        n_bodies = len(props)
        mass_scale_deltas = np.zeros(n_bodies, dtype=np.float32)
        if getattr(self.cfg.domain_rand, 'randomize_all_body_mass', True):
            lo, hi = self.cfg.domain_rand.mass_scale_range
            for idx in range(n_bodies):
                nominal = float(props[idx].mass)
                if nominal > 0.0:
                    scale = float(np.random.uniform(lo, hi))
                    props[idx].mass = nominal * scale
                    mass_scale_deltas[idx] = scale - 1.0
        if getattr(self.cfg.domain_rand, 'randomize_base_com', True):
            rx = self.cfg.domain_rand.added_com_range_x
            ry = self.cfg.domain_rand.added_com_range_y
            rz = self.cfg.domain_rand.added_com_range_z
            rand_com = np.random.uniform([rx[0], ry[0], rz[0]], [rx[1], ry[1], rz[1]]).astype(np.float32)
            props[self.robot_base_idx].com += gymapi.Vec3(float(rand_com[0]), float(rand_com[1]), float(rand_com[2]))
        else:
            rand_com = np.zeros(3, dtype=np.float32)
        return props, mass_scale_deltas, rand_com

    def _create_envs(self):
        asset_path = self.cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR)
        asset_root = os.path.dirname(asset_path)
        asset_file = os.path.basename(asset_path)

        asset_options = gymapi.AssetOptions()
        asset_options.default_dof_drive_mode = self.cfg.asset.default_dof_drive_mode
        asset_options.collapse_fixed_joints = self.cfg.asset.collapse_fixed_joints
        asset_options.replace_cylinder_with_capsule = self.cfg.asset.replace_cylinder_with_capsule
        asset_options.flip_visual_attachments = self.cfg.asset.flip_visual_attachments
        asset_options.fix_base_link = self.cfg.asset.fix_base_link
        asset_options.density = self.cfg.asset.density
        asset_options.angular_damping = self.cfg.asset.angular_damping
        asset_options.linear_damping = self.cfg.asset.linear_damping
        asset_options.max_angular_velocity = self.cfg.asset.max_angular_velocity
        asset_options.max_linear_velocity = self.cfg.asset.max_linear_velocity
        asset_options.armature = self.cfg.asset.armature
        asset_options.thickness = self.cfg.asset.thickness
        asset_options.disable_gravity = self.cfg.asset.disable_gravity
        asset_options.use_mesh_materials = True
        asset_options.use_physx_armature = True

        robot_asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)
        self.num_dof = self.gym.get_asset_dof_count(robot_asset)
        self.num_bodies = self.gym.get_asset_rigid_body_count(robot_asset)
        dof_props_asset = self.gym.get_asset_dof_properties(robot_asset)
        rigid_shape_props_asset = self.gym.get_asset_rigid_shape_properties(robot_asset)

        body_names = self.gym.get_asset_rigid_body_names(robot_asset)
        self.body_names = list(body_names)
        self.body_names_to_idx = self.gym.get_asset_rigid_body_dict(robot_asset)
        self.dof_names = self.gym.get_asset_dof_names(robot_asset)
        self._map_joints()
        self.dof_wo_gripper_names = self.dof_names[:-self.cfg.env.num_gripper_joints]
        self.gripper_idx = self.body_names_to_idx[self.cfg.asset.gripper_name]
        self.robot_base_idx = self.body_names_to_idx['base_link']
        self.link0_idx = self.body_names_to_idx.get('link00', None)
        assert self.link0_idx is not None, 'link00 must not be collapsed (dont_collapse="true")'
        assert 'front_bumper' in self.body_names_to_idx and 'rear_bumper' in self.body_names_to_idx
        assert 'wrist_up_mount' not in self.body_names_to_idx and 'wrist_down_mount' not in self.body_names_to_idx
        self.num_bodies = len(body_names)
        self.num_dofs = len(self.dof_names)

        feet_names = [s for s in body_names if self.cfg.asset.foot_name in s]
        assert len(feet_names) == 4, f'Expected 4 wheel bodies, got {feet_names}'
        non_wheel_names = [s for s in body_names if self.cfg.asset.foot_name not in s]
        assert len(non_wheel_names) == self.num_bodies - 4
        self.non_wheel_body_names = list(non_wheel_names)

        thigh_names = [s for s in body_names if self.cfg.asset.thigh_name in s]
        termination_contact_names = []
        for name in self.cfg.asset.terminate_after_contacts_on:
            matched = [s for s in body_names if s == name]
            assert len(matched) == 1, f'Expected exact termination body {name}, got {matched}'
            termination_contact_names.extend(matched)
        assert set(termination_contact_names) == {'base_link', 'front_bumper', 'rear_bumper'}

        base_init_state_list = self.cfg.init_state.pos + self.cfg.init_state.rot + self.cfg.init_state.lin_vel + self.cfg.init_state.ang_vel
        self.base_init_state = to_torch(base_init_state_list, device=self.device, requires_grad=False)
        start_pose = gymapi.Transform()
        start_pose.p = gymapi.Vec3(*self.base_init_state[:3])

        self._get_env_origins()
        env_lower = gymapi.Vec3(0.0, 0.0, 0.0)
        env_upper = gymapi.Vec3(0.0, 0.0, 0.0)
        self.actor_handles = []
        self.envs = []
        self.env_frictions = torch.zeros(self.num_envs, 1, dtype=torch.float32, device=self.device)
        self.randomization_samples = []
        self.body_mass_scale_delta = torch.zeros(self.num_envs, self.num_bodies, dtype=torch.float32, device=self.device)
        self.base_com_offset = torch.zeros(self.num_envs, 3, dtype=torch.float32, device=self.device)
        self.mass_params_tensor = self.body_mass_scale_delta
        self.collision_filter_audit = {
            'self_collisions': int(self.cfg.asset.self_collisions),
            'termination_bodies': list(termination_contact_names),
            'non_wheel_collision_bodies': list(non_wheel_names),
        }

        for i in range(self.num_envs):
            env_handle = self.gym.create_env(self.sim, env_lower, env_upper, int(np.sqrt(self.num_envs)))
            pos = self.env_origins[i].clone()
            perturb = float(self.cfg.init_state.origin_perturb_range)
            if perturb > 0.0:
                pos[:2] += torch_rand_float(-perturb, perturb, (2, 1), device=self.device).squeeze(1)
            start_pose.p = gymapi.Vec3(*pos)

            rigid_shape_props = self._process_rigid_shape_props(rigid_shape_props_asset, i)
            self.gym.set_asset_rigid_shape_properties(robot_asset, rigid_shape_props)
            actor_handle = self.gym.create_actor(
                env_handle, robot_asset, start_pose, self.cfg.asset.name, i, self.cfg.asset.self_collisions, 0
            )
            dof_props = self._process_dof_props(dof_props_asset, i)
            self.gym.set_actor_dof_properties(env_handle, actor_handle, dof_props)

            body_props = self.gym.get_actor_rigid_body_properties(env_handle, actor_handle)
            nominal_mass = [float(v.mass) for v in body_props]
            nominal_com = [float(getattr(body_props[self.robot_base_idx].com, k)) for k in ('x', 'y', 'z')]
            body_props, mass_deltas, rand_com = self._process_rigid_body_props(body_props, i)
            self.gym.set_actor_rigid_body_properties(env_handle, actor_handle, body_props, recomputeInertia=True)

            if i < 16:
                actual = self.gym.get_actor_rigid_body_properties(env_handle, actor_handle)
                shapes = self.gym.get_actor_rigid_shape_properties(env_handle, actor_handle)
                actual_com = [float(getattr(actual[self.robot_base_idx].com, k)) for k in ('x', 'y', 'z')]
                self.randomization_samples.append(dict(
                    env_id=i,
                    body_names=list(body_names),
                    nominal_mass=nominal_mass,
                    actual_mass=[float(v.mass) for v in actual],
                    mass_scale_deltas=mass_deltas.tolist(),
                    nominal_base_com=nominal_com,
                    actual_base_com=actual_com,
                    requested_base_com_delta=rand_com.tolist(),
                    requested_friction=float(self.friction_coeffs[i].reshape(-1)[0]),
                    actual_shape_frictions=[float(v.friction) for v in shapes],
                ))
            self.body_mass_scale_delta[i] = torch.from_numpy(mass_deltas).to(self.device)
            self.base_com_offset[i] = torch.from_numpy(rand_com).to(self.device)
            self.envs.append(env_handle)
            self.actor_handles.append(actor_handle)

        self.feet_indices = torch.zeros(len(feet_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i, name in enumerate(feet_names):
            self.feet_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], name)
        self.thigh_indices = torch.zeros(len(thigh_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i, name in enumerate(thigh_names):
            self.thigh_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], name)
        self.non_wheel_contact_indices = torch.zeros(len(non_wheel_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i, name in enumerate(non_wheel_names):
            self.non_wheel_contact_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], name)
        self.penalised_contact_indices = self.non_wheel_contact_indices
        self.termination_contact_indices = torch.zeros(len(termination_contact_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i, name in enumerate(termination_contact_names):
            self.termination_contact_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], name)

        self.friction_coeffs_tensor = self.friction_coeffs.to(self.device).squeeze(-1)
        self.motor_strength = torch.ones(self.num_envs, self.num_actions, device=self.device)

        # Explicit FR, FL, RR, RL hip indices for Hip-A rewards
        hip_names = ['FR_hip_joint', 'FL_hip_joint', 'RR_hip_joint', 'RL_hip_joint']
        self.hip_indices = torch.tensor([self.dof_names.index(n) for n in hip_names], dtype=torch.long, device=self.device)

        # Exact privileged critic observation dimension: 175 + num_bodies
        self.num_privileged_obs = 175 + self.num_bodies
        self.cfg.env.single_num_privileged_obs = self.num_privileged_obs
        self.cfg.env.num_privileged_obs = self.num_privileged_obs
        self.privileged_obs_buf = torch.zeros(self.num_envs, self.num_privileged_obs, device=self.device, dtype=torch.float)

    def _get_noise_scale_vec(self, cfg):
        # Uniform Unoise half-widths over 84D scaled policy_obs
        noise_vec = torch.zeros(self.cfg.env.num_single_obs, device=self.device)
        self.add_noise = bool(self.cfg.noise.add_noise)
        lv = float(self.cfg.noise.noise_level)
        noise_vec[0:3] = float(self.cfg.noise.unoise_ang_vel) * lv
        noise_vec[3:6] = float(self.cfg.noise.unoise_gravity) * lv
        noise_vec[6:24] = float(self.cfg.noise.unoise_dof_pos) * lv
        noise_vec[24:46] = float(self.cfg.noise.unoise_dof_vel) * lv
        # [46:84]: last_action (22), cmd (3), ee_pose_cmd (7), F_cmd (3), grip (3) -> noiseless
        return noise_vec

    def _init_buffers(self):
        super()._init_buffers()
        # Closed aligned gripper default target = 0.0 rad
        self.gripper_target = torch.zeros((self.num_envs, 1), device=self.device)
        self.kp_scale = torch.ones((self.num_envs, self.num_dofs), device=self.device)
        self.kd_scale = torch.ones((self.num_envs, self.num_dofs), device=self.device)
        self.action_delay_substeps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.prev_actions = torch.zeros_like(self.actions)

        # Observation / history tensor dimensions
        self.num_single_policy_obs = int(self.cfg.env.num_single_obs)  # 84
        self.actor_frame_stack = int(self.cfg.env.frame_stack)         # 3
        self.num_actor_obs = self.num_single_policy_obs * self.actor_frame_stack  # 252
        self.num_single_proprio_obs = int(self.cfg.env.num_single_proprio)  # 71
        self.estimator_frame_stack = int(self.cfg.env.estimator_frame_stack)  # 24
        self.num_proprio_history = self.num_single_proprio_obs * self.estimator_frame_stack  # 1704
        self.num_estimator_out = int(self.cfg.env.num_estimator_out)  # 6

        self.actor_obs_history = torch.zeros(
            (self.num_envs, self.actor_frame_stack, self.num_single_policy_obs), device=self.device
        )
        self.proprio_history = torch.zeros(
            (self.num_envs, self.estimator_frame_stack, self.num_single_proprio_obs), device=self.device
        )
        self.actor_obs_buf = torch.zeros((self.num_envs, self.num_actor_obs), device=self.device)
        self.proprio_history_buf = torch.zeros((self.num_envs, self.num_proprio_history), device=self.device)
        self.estimator_target_buf = torch.zeros((self.num_envs, self.num_estimator_out), device=self.device)
        self.privileged_obs_buf = torch.zeros((self.num_envs, self.num_privileged_obs), device=self.device)
        self._just_reset_mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

        # Deterministic eval override hook (invoked inside post_physics_step BEFORE compute_observations)
        self.command_override_fn = None
        self.eval_step_index = 0

        # Hybrid EE goal buffers (x_link0, y_link0, z_world + link0-local quat xyzw with qw >= 0)
        self.ee_goal_hybrid = torch.zeros((self.num_envs, 3), device=self.device)
        self.ee_goal_hybrid[:, 0] = 0.50
        self.ee_goal_hybrid[:, 2] = 0.55
        self.ee_goal_orn_local_quat = torch.zeros((self.num_envs, 4), device=self.device)
        self.ee_goal_orn_local_quat[:, 3] = 1.0
        self.ee_resample_timer = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.ee_resample_interval = torch.full((self.num_envs,), float(round(9.0 / self.dt)), dtype=torch.float, device=self.device)
        self.link0_offset = torch.tensor(self.cfg.goal_ee.link0_offset_in_base, dtype=torch.float, device=self.device)

        self.low_speed_wheel_ramp = 1.0
        self.ee_pos_hybrid = torch.zeros((self.num_envs, 3), device=self.device)
        self.ee_rel_link0_pose = torch.zeros((self.num_envs, 7), device=self.device)
        self.ee_rel_link0_pose[:, 6] = 1.0
        self.ee_offset_hybrid = torch.zeros((self.num_envs, 3), device=self.device)
        self.ee_raw_world = torch.zeros((self.num_envs, 3), device=self.device)
        self.ee_offset_world = torch.zeros((self.num_envs, 3), device=self.device)
        self.wheel_targets = torch.zeros((self.num_envs, 4), device=self.device)
        self.non_wheel_contact_count = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._randomize_pd_and_delay(torch.arange(self.num_envs, device=self.device))

    def set_command_override_fn(self, fn):
        """Register callback fn(env, step_idx) called right before compute_observations()."""
        self.command_override_fn = fn
        self.eval_step_index = 0

    def reset_all_and_fill_obs(self):
        """Reset all envs and replicate the valid post-reset observation across all Actor & Estimator frames."""
        all_ids = torch.arange(self.num_envs, device=self.device)
        self.reset_idx(all_ids)
        self.eval_step_index = 0
        if self.command_override_fn is not None:
            self.command_override_fn(self, 0)
        self.update_curr_ee_goal(allow_resample=False)
        self.compute_observations()
        return self.get_observations()

    def reset(self):
        return self.reset_all_and_fill_obs()

    def get_observations(self):
        return {
            'actor_obs': self.actor_obs_buf,
            'proprio_history': self.proprio_history_buf,
            'critic_obs': self.privileged_obs_buf,
            'estimator_target': self.estimator_target_buf,
        }

    def _randomize_pd_and_delay(self, env_ids):
        if len(env_ids) == 0:
            return
        if getattr(self.cfg.domain_rand, 'randomize_pd_gains', False):
            lo, hi = self.cfg.domain_rand.pd_gain_scale_range
            self.kp_scale[env_ids] = torch_rand_float(lo, hi, (len(env_ids), self.num_dofs), device=self.device)
            self.kd_scale[env_ids] = torch_rand_float(lo, hi, (len(env_ids), self.num_dofs), device=self.device)
            self.kp_scale[env_ids, self.gi] = 1.0
            self.kd_scale[env_ids, self.gi] = 1.0
            self.motor_strength[env_ids] = self.kp_scale[env_ids][:, self.ai]
        else:
            self.kp_scale[env_ids] = 1.0
            self.kd_scale[env_ids] = 1.0
            self.motor_strength[env_ids] = 1.0
        if getattr(self.cfg.domain_rand, 'randomize_action_delay', False):
            max_d = int(getattr(self.cfg.env, 'action_delay_substeps_max', 4))
            self.action_delay_substeps[env_ids] = torch.randint(0, max_d + 1, (len(env_ids),), device=self.device)
        else:
            self.action_delay_substeps[env_ids] = 0

    def _reset_dofs(self, env_ids):
        # Aligned with a2w_wbc-: default_dof_pos * Uniform(0.5, 1.5), vel = 0
        self.dof_pos[env_ids] = self.default_dof_pos * torch_rand_float(0.5, 1.5, (len(env_ids), self.num_dofs), device=self.device)
        self.dof_pos[env_ids, self.gi] = self.default_dof_pos[0, self.gi]
        self.dof_pos[env_ids] = torch.max(torch.min(self.dof_pos[env_ids], self.hard_upper), self.hard_lower)
        self.dof_vel[env_ids] = 0.0
        idx = env_ids.to(torch.int32)
        self.gym.set_dof_state_tensor_indexed(self.sim, gymtorch.unwrap_tensor(self.dof_state), gymtorch.unwrap_tensor(idx), len(idx))

    def _compute_torques(self, actions):
        self.pre_substep_dof_vel = self.dof_vel.clone()
        qtarget = self.default_dof_pos.repeat(self.num_envs, 1)
        pos_lim = float(self.cfg.control.pos_target_limit)
        pos_offset = (self.cfg.control.action_scale * torch.cat((actions[:, :12], actions[:, 16:]), dim=1)).clamp(-pos_lim, pos_lim)
        qtarget[:, self.pi] = (qtarget[:, self.pi] + pos_offset).clamp(-pos_lim, pos_lim)
        qtarget[:, self.gi] = self.gripper_target[:, 0]
        kp = self.p_gains * self.kp_scale
        kd = self.d_gains * self.kd_scale
        tau = kp * (qtarget - self.dof_pos) - kd * self.dof_vel
        wlim = float(self.cfg.control.wheel_target_limit)
        self.wheel_targets = (actions[:, 12:16] * self.cfg.control.wheel_scale).clamp(-wlim, wlim)
        tau[:, self.wi] = kd[:, self.wi] * (self.wheel_targets - self.dof_vel[:, self.wi])
        return torch.clip(tau, -self.torque_limits, self.torque_limits)

    def step(self, actions):
        self.raw_actions = actions.detach().clone()
        clip_actions = float(self.cfg.normalization.clip_actions)
        self.actions = torch.clip(actions, -clip_actions, clip_actions).to(self.device)

        if not self.headless:
            self.render()

        for substep in range(self.cfg.control.decimation):
            use_prev = (substep < self.action_delay_substeps).unsqueeze(1)
            eff_actions = torch.where(use_prev, self.prev_actions, self.actions)
            self.torques = self._compute_torques(eff_actions)
            self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(self.torques))
            if self.device == 'cpu':
                self.gym.fetch_results(self.sim, True)
            if self.global_steps > self.cfg.commands.force_start_step * 24:
                self._push_gripper(torch.arange(self.num_envs, device=self.device))
            self.gym.apply_rigid_body_force_tensors(self.sim, gymtorch.unwrap_tensor(self.forces), None, gymapi.GLOBAL_SPACE)
            self.gym.simulate(self.sim)
            self.gym.refresh_dof_state_tensor(self.sim)

        self.prev_actions[:] = self.actions
        self.post_physics_step()

        clip_obs = float(self.cfg.normalization.clip_observations)
        self.actor_obs_buf = torch.clip(self.actor_obs_buf, -clip_obs, clip_obs)
        self.proprio_history_buf = torch.clip(self.proprio_history_buf, -clip_obs, clip_obs)
        self.privileged_obs_buf = torch.clip(self.privileged_obs_buf, -clip_obs, clip_obs)
        self.obs_buf = self.actor_obs_buf
        self.global_steps += 1
        return (
            self.get_observations(),
            self.rew_buf.clone(),
            self.reset_buf.clone(),
            dict(self.extras),
        )

    def post_physics_step(self):
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)

        self.episode_length_buf += 1
        self.common_step_counter += 1

        self.base_quat[:] = self.root_states[:, 3:7]
        self.base_lin_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        self.base_ang_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
        base_yaw = euler_from_quat(self.base_quat)[2]
        self.base_yaw_euler[:] = torch.cat([torch.zeros(self.num_envs, 2, device=self.device), base_yaw.view(-1, 1)], dim=1)
        self.base_yaw_quat[:] = quat_from_euler_xyz(torch.zeros_like(base_yaw), torch.zeros_like(base_yaw), base_yaw)
        self.projected_gravity[:] = quat_rotate_inverse(self.base_quat, self.gravity_vec)
        self.base_euler_xyz = get_euler_xyz_tensor(self.base_quat)

        self.gripper_position = self.rigid_state.view(self.num_envs, self.num_bodies, 13)[:, self.gripper_idx, 0:3]
        self.gripper_velocity = self.rigid_state.view(self.num_envs, self.num_bodies, 13)[:, self.gripper_idx, 7:10]
        self.ee_pos = self.rigid_state[:, self.gripper_idx, :3]
        self.ee_orn = self.rigid_state[:, self.gripper_idx, 3:7]
        self.ee_vel = self.rigid_state[:, self.gripper_idx, 7:]

        self._post_physics_step_callback()
        self.update_curr_ee_goal(allow_resample=True)

        self.check_termination()
        # Always publish fresh time_outs every step (fixes base class stale timeout reference)
        if self.cfg.env.send_timeouts:
            self.extras['time_outs'] = self.time_out_buf.clone()
        self.compute_reward()

        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        self.reset_idx(env_ids)

        # Deterministic eval command injection strictly BEFORE compute_observations()
        if self.command_override_fn is not None:
            self.eval_step_index += 1
            self.command_override_fn(self, self.eval_step_index)
            self.update_curr_ee_goal(allow_resample=False)
        elif len(env_ids) > 0:
            self.update_curr_ee_goal(allow_resample=False)

        self.compute_observations()

        self.last_last_actions[:] = self.last_actions.clone()
        self.last_actions[:] = self.actions[:]
        self.last_dof_vel[:] = self.dof_vel[:]
        self.last_root_vel[:] = self.root_states[:, 7:13]
        self.last_rigid_state[:] = self.rigid_state[:]
        self.last_torques[:] = self.torques[:]

    def _get_link0_pose(self):
        state = self.rigid_state.view(self.num_envs, self.num_bodies, 13)
        pos = state[:, self.link0_idx, 0:3]
        quat = state[:, self.link0_idx, 3:7]
        # For envs that just reset (before next PhysX step), derive link0 pose analytically from reset root_states
        if bool(self._just_reset_mask.any()):
            ana_pos = self.root_states[:, :3] + quat_apply(self.base_quat, self.link0_offset.unsqueeze(0).expand(self.num_envs, 3))
            m = self._just_reset_mask.unsqueeze(1)
            pos = torch.where(m, ana_pos, pos)
            quat = torch.where(m, self.base_quat, quat)
        return pos, quat

    def _resample_ee_goal(self, env_ids, is_init=False):
        if self.cfg.env.teleop_mode or len(env_ids) == 0:
            return
        n = len(env_ids)
        cfg_ee = self.cfg.goal_ee
        px = torch_rand_float(cfg_ee.pos_x_range[0], cfg_ee.pos_x_range[1], (n, 1), device=self.device).squeeze(1)
        py = torch_rand_float(cfg_ee.pos_y_range[0], cfg_ee.pos_y_range[1], (n, 1), device=self.device).squeeze(1)
        pz = torch_rand_float(cfg_ee.pos_z_range[0], cfg_ee.pos_z_range[1], (n, 1), device=self.device).squeeze(1)

        nominal_link0_z = float(self.cfg.rewards.base_height_target + cfg_ee.link0_offset_in_base[2])  # 0.622 m
        if is_init:
            link0_z = torch.full((n,), nominal_link0_z, device=self.device)
        else:
            link0_pos_w, _ = self._get_link0_pose()
            link0_z = torch.where(
                torch.isfinite(link0_pos_w[env_ids, 2]) & (link0_pos_w[env_ids, 2] > 0.05),
                link0_pos_w[env_ids, 2],
                torch.full((n,), nominal_link0_z, device=self.device),
            )

        # Shoulder-centered sphere clamp r_shoulder in [0.25, 0.78] m, then re-clamp to box bounds
        z_shoulder = link0_z + float(cfg_ee.shoulder_z_offset_from_link0)
        dz_sh = pz - z_shoulder
        r_sh = torch.sqrt(px * px + py * py + dz_sh * dz_sh).clamp(min=1e-6)
        r_lo, r_hi = cfg_ee.shoulder_radius_range
        r_clamped = r_sh.clamp(min=float(r_lo), max=float(r_hi))
        scale = r_clamped / r_sh
        px = (px * scale).clamp(float(cfg_ee.pos_x_range[0]), float(cfg_ee.pos_x_range[1]))
        py = (py * scale).clamp(float(cfg_ee.pos_y_range[0]), float(cfg_ee.pos_y_range[1]))
        pz = (z_shoulder + dz_sh * scale).clamp(float(cfg_ee.pos_z_range[0]), float(cfg_ee.pos_z_range[1]))

        self.ee_goal_hybrid[env_ids, 0] = px
        self.ee_goal_hybrid[env_ids, 1] = py
        self.ee_goal_hybrid[env_ids, 2] = pz

        dz = pz - link0_z
        horiz = torch.sqrt(px * px + py * py).clamp(min=1e-6)
        pitch_dir = -torch.atan2(dz, horiz)
        yaw_dir = torch.atan2(py, px)

        r_off = torch_rand_float(cfg_ee.roll_offset_range[0], cfg_ee.roll_offset_range[1], (n, 1), device=self.device).squeeze(1)
        p_off = torch_rand_float(cfg_ee.pitch_offset_range[0], cfg_ee.pitch_offset_range[1], (n, 1), device=self.device).squeeze(1)
        y_off = torch_rand_float(cfg_ee.yaw_offset_range[0], cfg_ee.yaw_offset_range[1], (n, 1), device=self.device).squeeze(1)

        lo, hi = cfg_ee.euler_clamp_range
        roll = r_off.clamp(lo, hi)
        pitch = (pitch_dir + p_off).clamp(lo, hi)
        yaw = (yaw_dir + y_off).clamp(lo, hi)
        q_local = quat_from_euler_xyz(roll, pitch, yaw)
        self.ee_goal_orn_local_quat[env_ids] = _canonical_posw_quat(q_local)

        t_lo, t_hi = cfg_ee.resampling_time_range
        self.ee_resample_interval[env_ids] = torch_rand_float(t_lo / self.dt, t_hi / self.dt, (n, 1), device=self.device).squeeze(1)
        self.ee_resample_timer[env_ids] = 0.0

    def update_curr_ee_goal(self, allow_resample=True):
        if allow_resample and not self.cfg.env.teleop_mode:
            self.ee_resample_timer += 1.0
            resample_ids = (self.ee_resample_timer >= self.ee_resample_interval).nonzero(as_tuple=False).flatten()
            if len(resample_ids) > 0:
                self._resample_ee_goal(resample_ids, is_init=False)

        link0_pos_w, link0_quat_w = self._get_link0_pose()
        self.commands[:, INDEX_EE_POS_RADIUS_CMD:(INDEX_EE_POS_YAW_CMD + 1)] = self.ee_goal_hybrid
        local_approx = torch.stack(
            (self.ee_goal_hybrid[:, 0], self.ee_goal_hybrid[:, 1], self.ee_goal_hybrid[:, 2] - link0_pos_w[:, 2]),
            dim=1,
        )
        p_raw_w = link0_pos_w + quat_apply(link0_quat_w, local_approx)
        p_raw_w[:, 2] = self.ee_goal_hybrid[:, 2]
        self.ee_raw_world = p_raw_w
        self.curr_ee_goal_cart_world = p_raw_w

        # Stage 2 compliance offset hook (identically zero in Stage 1) with soft reachability safety guard
        delta_w = (self.forces[:, self.gripper_idx] + quat_apply(self.base_yaw_quat, self.current_Fxyz_gripper_cmd)) / self.gripper_force_kps
        has_force_offset = (delta_w.abs().sum(dim=-1) > 1e-9)
        if bool(has_force_offset.any()):
            delta_l0 = quat_rotate_inverse(link0_quat_w, delta_w)
            ox = self.ee_goal_hybrid[:, 0] + delta_l0[:, 0]
            oy = self.ee_goal_hybrid[:, 1] + delta_l0[:, 1]
            oz = (self.ee_goal_hybrid[:, 2] + delta_w[:, 2]).clamp(min=float(self.cfg.goal_ee.compliance_min_z_world))
            z_sh = link0_pos_w[:, 2] + float(self.cfg.goal_ee.shoulder_z_offset_from_link0)
            dz_s = oz - z_sh
            r_off = torch.sqrt(ox * ox + oy * oy + dz_s * dz_s).clamp(min=1e-6)
            r_max = float(self.cfg.goal_ee.compliance_max_shoulder_radius)
            scale = torch.clamp(r_max / r_off, max=1.0)
            ox = ox * scale
            oy = oy * scale
            oz = (z_sh + dz_s * scale).clamp(min=float(self.cfg.goal_ee.compliance_min_z_world))
            off_h = torch.stack((ox, oy, oz), dim=1)
            self.ee_offset_hybrid = torch.where(has_force_offset.unsqueeze(1), off_h, self.ee_goal_hybrid)
            local_off = torch.stack((self.ee_offset_hybrid[:, 0], self.ee_offset_hybrid[:, 1], self.ee_offset_hybrid[:, 2] - link0_pos_w[:, 2]), dim=1)
            p_off_w = link0_pos_w + quat_apply(link0_quat_w, local_off)
            p_off_w[:, 2] = self.ee_offset_hybrid[:, 2]
            self.ee_offset_world = p_off_w
        else:
            self.ee_offset_hybrid = self.ee_goal_hybrid.clone()
            self.ee_offset_world = p_raw_w.clone()

        self.ee_goal_orn_local_quat = _canonical_posw_quat(self.ee_goal_orn_local_quat)
        self.ee_goal_orn_quat = quat_mul(link0_quat_w, self.ee_goal_orn_local_quat)

        ee_l0 = quat_rotate_inverse(link0_quat_w, self.ee_pos - link0_pos_w)
        ee_q_l0 = _canonical_posw_quat(quat_mul(quat_conjugate(link0_quat_w), self.ee_orn))
        self.ee_pos_hybrid = torch.stack((ee_l0[:, 0], ee_l0[:, 1], self.ee_pos[:, 2]), dim=1)
        self.ee_rel_link0_pose = torch.cat((ee_l0, ee_q_l0), dim=1)

    def reset_idx(self, env_ids):
        if len(env_ids) == 0:
            return
        self._randomize_pd_and_delay(env_ids)
        super().reset_idx(env_ids)
        self.prev_actions[env_ids] = 0.0
        self.wheel_air_steps[env_ids] = 0
        self.torques[env_ids] = 0.0
        self.contact_forces[env_ids] = 0.0

        # Refresh post-reset base kinematics immediately so post-reset obs is exact
        self.base_quat[env_ids] = self.root_states[env_ids, 3:7]
        self.base_lin_vel[env_ids] = quat_rotate_inverse(self.base_quat[env_ids], self.root_states[env_ids, 7:10])
        self.base_ang_vel[env_ids] = quat_rotate_inverse(self.base_quat[env_ids], self.root_states[env_ids, 10:13])
        self.projected_gravity[env_ids] = quat_rotate_inverse(self.base_quat[env_ids], self.gravity_vec[env_ids])
        base_yaw = euler_from_quat(self.base_quat[env_ids])[2]
        self.base_yaw_euler[env_ids] = torch.cat([torch.zeros(len(env_ids), 2, device=self.device), base_yaw.view(-1, 1)], dim=1)
        self.base_yaw_quat[env_ids] = quat_from_euler_xyz(torch.zeros_like(base_yaw), torch.zeros_like(base_yaw), base_yaw)
        self.base_euler_xyz[env_ids] = get_euler_xyz_tensor(self.base_quat[env_ids])

        # Mark reset envs so compute_observations() replicates their initial post-reset frame across ALL frames
        self._just_reset_mask[env_ids] = True

    def check_termination(self):
        # Termination: base_link / front_bumper / rear_bumper contact (>0.5 N), tilt > 1.0 rad, or timeout
        term_forces = torch.norm(self.contact_forces[:, self.termination_contact_indices, :], dim=-1)
        base_contact = torch.any(term_forces > 0.5, dim=1)
        tilt_rad = torch.acos((-self.projected_gravity[:, 2]).clamp(-1.0, 1.0))
        bad_ori = tilt_rad > 1.0
        self.time_out_buf = self.episode_length_buf > self.max_episode_length
        self.reset_buf = base_contact | bad_ori | self.time_out_buf
        self.base_contact_buf = base_contact
        self.bad_orientation_buf = bad_ori

        # Full non-wheel rigid-body contact diagnostic
        nw_norms = torch.norm(self.contact_forces[:, self.non_wheel_contact_indices, :], dim=-1)
        self.non_wheel_contact_count = (nw_norms > float(self.cfg.rewards.collision_force_threshold)).float().sum(dim=1)

        self.physical_episode_steps += 1
        wheel_state = self.rigid_state[:, self.feet_indices]
        ordered = wheel_state[:, self.wheel_pose_order]
        robot_xy = torch.cat((self.root_states[:, None, :2], ordered[..., :2]), dim=1)
        local_ground = base_ground_height(None, robot_xy, self.cfg.terrain)
        ground = local_ground[:, 0]
        self.base_relative_height = self.root_states[:, 2] - ground
        self.wheel_gap = wheel_gap_lower(None, wheel_state, self.wheel_collision_vertices, self.cfg.terrain)
        self.wheel_air_steps = air_steps(
            self.wheel_air_steps, self.wheel_gap, self.physical_episode_steps, self.cfg.rewards.wheel_air_gap_m
        )
        link0_pos_w, link0_quat_w = self._get_link0_pose()
        vals = dict(
            root=self.root_states,
            ee=self.ee_pos,
            ee_quat=self.ee_orn,
            ee_hybrid=self.ee_pos_hybrid,
            target=self.ee_raw_world,
            offset_target=self.ee_offset_world,
            target_hybrid=self.ee_goal_hybrid,
            offset_target_hybrid=self.ee_offset_hybrid,
            target_quat=self.ee_goal_orn_quat,
            link0_pos=link0_pos_w,
            link0_quat=link0_quat_w,
            force=self.forces[:, self.gripper_idx],
            force_cmd=self.current_Fxyz_gripper_cmd,
            base_force=self.forces[:, self.robot_base_idx],
            yaw_quat=self.base_yaw_quat,
            kp=self.gripper_force_kps,
            commands=self.commands,
            base_lin_vel=self.base_lin_vel,
            base_ang_vel=self.base_ang_vel,
            q=self.dof_pos,
            dq=self.dof_vel,
            torques=self.torques,
            actions=self.actions,
            raw_actions=self.raw_actions,
            projected_gravity=self.projected_gravity,
            wheel_state=wheel_state,
            wheel_position=wheel_state[:, :, :3],
            wheel_contact=self.contact_forces[:, self.feet_indices],
            non_wheel_contact_count=self.non_wheel_contact_count,
            non_wheel_contact_any=(self.non_wheel_contact_count > 0.5),
            non_wheel_contact_max_N=nw_norms.max(dim=-1).values,
            base_ground_height=ground,
            base_relative_height=self.base_relative_height,
            wheel_gap_lower=self.wheel_gap,
            wheel_air_steps=self.wheel_air_steps,
            physical_episode_steps=self.physical_episode_steps,
            episode_steps=self.episode_length_buf,
            done=self.reset_buf,
            timeout=self.time_out_buf,
            base_contact=self.base_contact_buf,
            bad_orientation=self.bad_orientation_buf,
            roll_pitch=self.base_euler_xyz[:, :2],
        )
        self.capture = {k: v.detach().clone() for k, v in vals.items()}

    def compute_observations(self):
        # Local horizontal-yaw frame external force on gripper
        self.forces_local[:, self.gripper_idx] = quat_rotate_inverse(self.base_yaw_quat, self.forces[:, self.gripper_idx])
        self.forces_local[:, self.robot_base_idx] = quat_rotate_inverse(self.base_yaw_quat, self.forces[:, self.robot_base_idx])

        # 6D normalized estimator target: [base_lin_vel * 2.0 (3), F_ee_local * 0.02 (3)]
        v_base_scaled = self.base_lin_vel * self.obs_scales.lin_vel
        f_ee_local_scaled = self.forces_local[:, self.gripper_idx] * self.obs_scales.ee_force
        self.estimator_target_buf = torch.cat((v_base_scaled, f_ee_local_scaled), dim=1).clone()
        self.obs_pred = self.estimator_target_buf

        # 84D clean single-step policy observation
        ang_vel_obs = self.base_ang_vel * self.obs_scales.ang_vel  # 3
        grav_obs = self.projected_gravity                          # 3
        q_rel = (self.dof_pos - self.default_dof_pos)[:, self.pi]  # 18 (12 leg + 6 arm in ACTION_NAMES pos order)
        dq_obs = self.dof_vel[:, self.ai] * self.obs_scales.dof_vel  # 22
        last_act = self.actions                                    # 22
        vel_cmd = self.commands[:, :3]                             # 3 (raw [vx, vy, yaw_rate])
        ee_quat_cmd = _canonical_posw_quat(self.ee_goal_orn_local_quat)  # 4 (xyzw, qw >= 0)
        ee_cmd = torch.cat((self.ee_goal_hybrid, ee_quat_cmd), dim=1)    # 7
        f_cmd = self.current_Fxyz_gripper_cmd * self.obs_scales.ee_force  # 3 (Stage 1 = 0)
        grip_obs = torch.cat((
            self.dof_pos[:, self.gi:self.gi + 1],
            self.dof_vel[:, self.gi:self.gi + 1] * self.obs_scales.dof_vel,
            self.gripper_target,
        ), dim=1)  # 3

        policy_clean = torch.cat((
            ang_vel_obs, grav_obs, q_rel, dq_obs, last_act, vel_cmd, ee_cmd, f_cmd, grip_obs
        ), dim=1)
        assert policy_clean.shape[1] == 84

        # Apply uniform Unoise during training only; Estimator slices the exact same noisy proprioceptive obs
        if self.add_noise:
            unoise = (torch.rand_like(policy_clean) * 2.0 - 1.0) * self.noise_scale_vec
            policy_obs = policy_clean + unoise
        else:
            policy_obs = policy_clean

        # 71D pure proprioceptive slice (strictly excluding 13D commands [68:81])
        proprio_obs = torch.cat((policy_obs[:, :68], policy_obs[:, 81:84]), dim=1)
        assert proprio_obs.shape[1] == 71

        # Roll history buffers and full-frame replicate for reset envs
        reset_mask = self._just_reset_mask
        if bool((~reset_mask).any()):
            keep = ~reset_mask
            self.actor_obs_history[keep, :-1, :] = self.actor_obs_history[keep, 1:, :].clone()
            self.actor_obs_history[keep, -1, :] = policy_obs[keep]
            self.proprio_history[keep, :-1, :] = self.proprio_history[keep, 1:, :].clone()
            self.proprio_history[keep, -1, :] = proprio_obs[keep]
        if bool(reset_mask.any()):
            self.actor_obs_history[reset_mask] = policy_obs[reset_mask].unsqueeze(1).expand(-1, self.actor_frame_stack, -1)
            self.proprio_history[reset_mask] = proprio_obs[reset_mask].unsqueeze(1).expand(-1, self.estimator_frame_stack, -1)
            self._just_reset_mask.zero_()

        self.actor_obs_buf = self.actor_obs_history.reshape(self.num_envs, self.num_actor_obs)
        self.proprio_history_buf = self.proprio_history.reshape(self.num_envs, self.num_proprio_history)
        self.obs_buf = self.actor_obs_buf

        # Noiseless privileged Critic observation
        torques_obs = (self.torques[:, self.ai] * self.obs_scales.torque).clamp(-10.0, 10.0)  # 22
        wheel_load = (self.contact_forces[:, self.feet_indices, 2] > 5.0).float()             # 4
        kp_delta = self.kp_scale[:, self.ai] - 1.0                                            # 22
        kd_delta = self.kd_scale[:, self.ai] - 1.0                                            # 22
        delay_norm = self.action_delay_substeps.float().unsqueeze(1) / max(float(self.cfg.env.action_delay_substeps_max), 1.0)  # 1

        critic_obs = torch.cat((
            v_base_scaled,                  # 3
            f_ee_local_scaled,              # 3
            self.ee_offset_hybrid,          # 3
            self.ee_rel_link0_pose,         # 7
            policy_clean,                   # 84
            torques_obs,                    # 22
            wheel_load,                     # 4
            self.body_mass_scale_delta,     # num_bodies
            self.base_com_offset,           # 3
            self.friction_coeffs_tensor,    # 1
            kp_delta,                       # 22
            kd_delta,                       # 22
            delay_norm,                     # 1
        ), dim=1)
        assert critic_obs.shape[1] == self.num_privileged_obs, (critic_obs.shape[1], self.num_privileged_obs)
        self.privileged_obs_buf = critic_obs

    # ---- 30 active Stage 1 reward functions ----
    def _ee_pos_sq_err(self):
        return (self.ee_pos_hybrid - self.ee_offset_hybrid).square().sum(dim=1)

    def _reward_ee_pos_coarse(self):
        return torch.exp(-self._ee_pos_sq_err() / 0.1)

    def _reward_ee_pos_medium(self):
        return torch.exp(-self._ee_pos_sq_err() / 0.01)

    def _reward_ee_pos_fine(self):
        return torch.exp(-self._ee_pos_sq_err() / 0.0025)

    def _reward_ee_orn(self):
        dot = (self.ee_orn * self.ee_goal_orn_quat).sum(1).abs().clamp(0.0, 1.0)
        return 2.0 * torch.acos(dot)

    def _reward_base_height(self):
        return torch.exp(-(self.base_relative_height - self.cfg.rewards.base_height_target).abs() / self.cfg.rewards.base_height_sigma)

    def _reward_base_height_floor(self):
        # One-sided anti-kneeling floor: zero for z >= 0.42m, strong quadratic recovery below 0.42m
        return torch.clamp(float(self.cfg.rewards.base_height_floor_threshold) - self.base_relative_height, min=0.0).square()

    def _reward_collision(self):
        # Count of all non-wheel rigid bodies with net contact force norm > 1.0 N
        return (
            torch.norm(self.contact_forces[:, self.non_wheel_contact_indices, :], dim=-1)
            > float(self.cfg.rewards.collision_force_threshold)
        ).float().sum(dim=1)

    def _reward_hip_deviation(self):
        return (self.dof_pos[:, self.hip_indices] - self.default_dof_pos[:, self.hip_indices]).abs().sum(dim=1)

    def _reward_hip_comfort(self):
        excess = (self.dof_pos[:, self.hip_indices].abs() - self.cfg.rewards.hip_comfort_limit_rad).clamp(min=0.0)
        return excess.square().sum(dim=1)

    def _reward_hip_mirror(self):
        q_hip = self.dof_pos[:, self.hip_indices]  # [FR, FL, RR, RL]
        return (q_hip[:, 0] + q_hip[:, 1]).square() + (q_hip[:, 2] + q_hip[:, 3]).square()

    def _reward_arm_deviation(self):
        return (self.dof_pos[:, self.ari] - self.default_dof_pos[:, self.ari]).abs().sum(dim=1) * (-self.projected_gravity[:, 2] > 0.7)

    def _low_speed_wheel_gate(self):
        max_cmd = self.commands[:, :3].abs().amax(dim=1)
        u = ((self.cfg.rewards.low_speed_wheel_upper - max_cmd) / self.cfg.rewards.low_speed_wheel_width).clamp(0.0, 1.0)
        return self.low_speed_wheel_ramp * (u * u * (3.0 - 2.0 * u))

    def _reward_low_speed_wheel_actual(self):
        return self._low_speed_wheel_gate() * self.dof_vel[:, self.wi].square().sum(dim=1)

    def _reward_low_speed_wheel_target(self):
        # Stage 2 force-braking exemption using actual horizontal external force ||F_ext_xy|| (1.0 in Stage 1)
        f_ext_xy_norm = torch.norm(self.forces[:, self.gripper_idx, :2], dim=1)
        exemption = torch.exp(-f_ext_xy_norm / float(self.cfg.rewards.low_speed_wheel_force_exemption_scale))
        return self._low_speed_wheel_gate() * exemption * self.wheel_targets.square().sum(dim=1)

    def _reward_action_rate(self):
        return (self.actions - self.last_actions).square().sum(dim=1)

    def _reward_torques_arm(self):
        return self.torques[:, self.ari].square().sum(dim=1)

    def _reward_dof_acc_arm(self):
        return ((self.pre_substep_dof_vel[:, self.ari] - self.dof_vel[:, self.ari]) / self.sim_params.dt).square().sum(dim=1)

    def _reward_dof_pos_limits(self):
        q = self.dof_pos[:, self.pi]
        mid = 0.5 * (self.hard_lower[self.pi] + self.hard_upper[self.pi])
        half = 0.5 * (self.hard_upper[self.pi] - self.hard_lower[self.pi]) * self.cfg.rewards.soft_dof_pos_limit
        return ((mid - half - q).clamp(min=0.0) + (q - (mid + half)).clamp(min=0.0)).sum(dim=1)
