"""a2w_wbc- Hip-A flat-plane environment with Stage-B-ready UniFP 95x32 / 176x3 / 12D interface."""
import os
from pathlib import Path

from legged_gym.envs.a2w.full_task import *  # noqa: F401,F403
from legged_gym.envs.a2w.full_task import A2WFullTask
from legged_gym.robots.a2wz1_support import air_steps, base_ground_height, wheel_gap_lower


class A2WHipATask(A2WFullTask):
    def create_sim(self):
        if os.environ.get('UNIFP_MODE') in ('sequence', 'closeup'):
            self.graphics_device_id = int(os.environ.get('UNIFP_GRAPHICS_DEVICE_ID', '0'))
        self.up_axis_idx = 2
        self.sim = self.gym.create_sim(self.sim_device_id, self.graphics_device_id, self.physics_engine, self.sim_params)
        self.terrain = None
        self.height_samples = None
        self._create_ground_plane()
        self._create_envs()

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
        self.body_names_to_idx = self.gym.get_asset_rigid_body_dict(robot_asset)
        self.dof_names = self.gym.get_asset_dof_names(robot_asset)
        self._map_joints()
        self.dof_wo_gripper_names = self.dof_names[:-self.cfg.env.num_gripper_joints]
        self.gripper_idx = self.body_names_to_idx[self.cfg.asset.gripper_name]
        self.robot_base_idx = self.body_names_to_idx['base_link']
        self.link0_idx = self.body_names_to_idx.get('link00', None)
        assert self.link0_idx is not None, 'link00 must not be collapsed (dont_collapse="true")'
        assert 'wrist_up_mount' not in self.body_names_to_idx and 'wrist_down_mount' not in self.body_names_to_idx
        self.num_bodies = len(body_names)
        self.num_dofs = len(self.dof_names)

        feet_names = [s for s in body_names if self.cfg.asset.foot_name in s]
        thigh_names = [s for s in body_names if self.cfg.asset.thigh_name in s]
        penalized_contact_names = []
        for name in self.cfg.asset.penalize_contacts_on:
            penalized_contact_names.extend([s for s in body_names if name in s])
        termination_contact_names = []
        for name in self.cfg.asset.terminate_after_contacts_on:
            termination_contact_names.extend([s for s in body_names if name in s])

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
        self.mass_params_tensor = torch.zeros(self.num_envs, 22, dtype=torch.float, device=self.device, requires_grad=False)
        self.collision_filter_audit = {'self_collisions': int(self.cfg.asset.self_collisions), 'note': 'self-collision disabled (aligned with a2w_wbc-)'}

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
            body_props, mass_params = self._process_rigid_body_props(body_props, i)
            self.gym.set_actor_rigid_body_properties(env_handle, actor_handle, body_props, recomputeInertia=True)

            if i < 16:
                actual = self.gym.get_actor_rigid_body_properties(env_handle, actor_handle)
                shapes = self.gym.get_actor_rigid_shape_properties(env_handle, actor_handle)
                actual_com = [float(getattr(actual[self.robot_base_idx].com, k)) for k in ('x', 'y', 'z')]
                self.randomization_samples.append(dict(
                    env_id=i, nominal_mass=nominal_mass, actual_mass=[float(v.mass) for v in actual],
                    base_index=self.robot_base_idx, gripper_index=self.gripper_idx,
                    nominal_base_com=nominal_com, actual_base_com=actual_com,
                    requested_mass_delta_and_com=mass_params[:5].tolist(),
                    requested_friction=float(self.friction_coeffs[i].reshape(-1)[0]),
                    actual_shape_frictions=[float(v.friction) for v in shapes],
                ))
            self.mass_params_tensor[i, :] = torch.from_numpy(mass_params).to(self.device)
            self.envs.append(env_handle)
            self.actor_handles.append(actor_handle)

        self.feet_indices = torch.zeros(len(feet_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i, name in enumerate(feet_names):
            self.feet_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], name)
        self.thigh_indices = torch.zeros(len(thigh_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i, name in enumerate(thigh_names):
            self.thigh_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], name)
        self.penalised_contact_indices = torch.zeros(len(penalized_contact_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i, name in enumerate(penalized_contact_names):
            self.penalised_contact_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], name)
        self.termination_contact_indices = torch.zeros(len(termination_contact_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i, name in enumerate(termination_contact_names):
            self.termination_contact_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], name)

        self.friction_coeffs_tensor = self.friction_coeffs.to(self.device).squeeze(-1)
        self.motor_strength = torch.ones(self.num_envs, self.num_actions, device=self.device)

        # Explicit FR, FL, RR, RL hip indices for Hip-A rewards
        hip_names = ['FR_hip_joint', 'FL_hip_joint', 'RR_hip_joint', 'RL_hip_joint']
        self.hip_indices = torch.tensor([self.dof_names.index(n) for n in hip_names], dtype=torch.long, device=self.device)

    def _init_buffers(self):
        super()._init_buffers()
        # Override gripper default target to 0.0 rad (closed aligned pose)
        self.gripper_target = torch.zeros((self.num_envs, 1), device=self.device)
        # PD gain randomization buffers (per env, per DOF)
        self.kp_scale = torch.ones((self.num_envs, self.num_dofs), device=self.device)
        self.kd_scale = torch.ones((self.num_envs, self.num_dofs), device=self.device)
        # 0-4 physics substep action delay buffers
        self.action_delay_substeps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.prev_actions = torch.zeros_like(self.actions)
        # WBC box EE goal buffers (hybrid frame: x_link0, y_link0, z_world + link0-local quat xyzw)
        self.ee_goal_hybrid = torch.zeros((self.num_envs, 3), device=self.device)
        self.ee_goal_hybrid[:, 0] = 0.50
        self.ee_goal_hybrid[:, 2] = 0.55
        self.ee_goal_orn_local_quat = torch.zeros((self.num_envs, 4), device=self.device)
        self.ee_goal_orn_local_quat[:, 3] = 1.0
        self.ee_resample_timer = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.ee_resample_interval = torch.full((self.num_envs,), float(round(9.0 / self.dt)), dtype=torch.float, device=self.device)
        self.link0_offset = torch.tensor(self.cfg.goal_ee.link0_offset_in_base, dtype=torch.float, device=self.device)
        # Ramp progress for low-speed wheel suppression (updated by trainer, 1.0 in eval)
        self.low_speed_wheel_ramp = 1.0
        # Cached hybrid EE state and offset target
        self.ee_pos_hybrid = torch.zeros((self.num_envs, 3), device=self.device)
        self.ee_offset_hybrid = torch.zeros((self.num_envs, 3), device=self.device)
        self.ee_raw_world = torch.zeros((self.num_envs, 3), device=self.device)
        self.ee_offset_world = torch.zeros((self.num_envs, 3), device=self.device)
        self.wheel_targets = torch.zeros((self.num_envs, 4), device=self.device)
        self._randomize_pd_and_delay(torch.arange(self.num_envs, device=self.device))

    def _randomize_pd_and_delay(self, env_ids):
        if len(env_ids) == 0:
            return
        if getattr(self.cfg.domain_rand, 'randomize_pd_gains', False):
            lo, hi = self.cfg.domain_rand.pd_gain_scale_range
            self.kp_scale[env_ids] = torch_rand_float(lo, hi, (len(env_ids), self.num_dofs), device=self.device)
            self.kd_scale[env_ids] = torch_rand_float(lo, hi, (len(env_ids), self.num_dofs), device=self.device)
            self.kp_scale[env_ids, self.gi] = 1.0
            self.kd_scale[env_ids, self.gi] = 1.0
            # Expose active-DOF kp scale in motor_strength for privileged critic consistency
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
        qtarget[:, self.pi] += self.cfg.control.action_scale * torch.cat((actions[:, :12], actions[:, 16:]), dim=1)
        qtarget[:, self.gi] = self.gripper_target[:, 0]
        kp = self.p_gains * self.kp_scale
        kd = self.d_gains * self.kd_scale
        tau = kp * (qtarget - self.dof_pos) - kd * self.dof_vel
        self.wheel_targets = (actions[:, 12:16] * self.cfg.control.wheel_scale).clamp(
            -self.cfg.control.wheel_target_limit, self.cfg.control.wheel_target_limit
        )
        tau[:, self.wi] = kd[:, self.wi] * (self.wheel_targets - self.dof_vel[:, self.wi])
        return torch.clip(tau, -self.torque_limits, self.torque_limits)

    def step(self, actions):
        self.raw_actions = actions.detach().clone()
        clip_actions = self.cfg.normalization.clip_actions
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

        clip_obs = self.cfg.normalization.clip_observations
        self.obs_buf = torch.clip(self.obs_buf, -clip_obs, clip_obs)
        self.obs_pred = torch.clip(self.obs_pred, -clip_obs, clip_obs)
        if self.privileged_obs_buf is not None:
            self.privileged_obs_buf = torch.clip(self.privileged_obs_buf, -clip_obs, clip_obs)
        self.global_steps += 1
        return (
            {'obs': self.obs_buf, 'privileged_obs': self.privileged_obs_buf, 'obs_pred': self.obs_pred},
            self.rew_buf.clone(),
            self.reset_buf.clone(),
            dict(self.extras),
        )

    def _get_link0_pose(self):
        state = self.rigid_state.view(self.num_envs, self.num_bodies, 13)
        return state[:, self.link0_idx, 0:3], state[:, self.link0_idx, 3:7]

    def _resample_ee_goal(self, env_ids, is_init=False):
        if self.cfg.env.teleop_mode or len(env_ids) == 0:
            return
        n = len(env_ids)
        cfg_ee = self.cfg.goal_ee
        px = torch_rand_float(cfg_ee.pos_x_range[0], cfg_ee.pos_x_range[1], (n, 1), device=self.device).squeeze(1)
        py = torch_rand_float(cfg_ee.pos_y_range[0], cfg_ee.pos_y_range[1], (n, 1), device=self.device).squeeze(1)
        pz = torch_rand_float(cfg_ee.pos_z_range[0], cfg_ee.pos_z_range[1], (n, 1), device=self.device).squeeze(1)
        self.ee_goal_hybrid[env_ids, 0] = px
        self.ee_goal_hybrid[env_ids, 1] = py
        self.ee_goal_hybrid[env_ids, 2] = pz

        link0_pos_w, _ = self._get_link0_pose()
        link0_z = torch.where(
            torch.isfinite(link0_pos_w[env_ids, 2]) & (link0_pos_w[env_ids, 2] > 0.05),
            link0_pos_w[env_ids, 2],
            torch.full((n,), 0.622, device=self.device),
        )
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
        self.ee_goal_orn_local_quat[env_ids] = quat_from_euler_xyz(roll, pitch, yaw)

        t_lo, t_hi = cfg_ee.resampling_time_range
        self.ee_resample_interval[env_ids] = torch_rand_float(t_lo / self.dt, t_hi / self.dt, (n, 1), device=self.device).squeeze(1)
        self.ee_resample_timer[env_ids] = 0.0

    def update_curr_ee_goal(self):
        if not self.cfg.env.teleop_mode:
            self.ee_resample_timer += 1.0
            resample_ids = (self.ee_resample_timer >= self.ee_resample_interval).nonzero(as_tuple=False).flatten()
            if len(resample_ids) > 0:
                self._resample_ee_goal(resample_ids)

        link0_pos_w, link0_quat_w = self._get_link0_pose()
        self.commands[:, INDEX_EE_POS_RADIUS_CMD:(INDEX_EE_POS_YAW_CMD + 1)] = self.ee_goal_hybrid
        # Convert hybrid target (x_l0, y_l0, z_w) to world raw target and apply Stage-B compliance offset
        local_approx = torch.stack(
            (self.ee_goal_hybrid[:, 0], self.ee_goal_hybrid[:, 1], self.ee_goal_hybrid[:, 2] - link0_pos_w[:, 2]),
            dim=1,
        )
        p_raw_w = link0_pos_w + quat_apply(link0_quat_w, local_approx)
        p_raw_w[:, 2] = self.ee_goal_hybrid[:, 2]
        self.ee_raw_world = p_raw_w
        self.curr_ee_goal_cart_world = p_raw_w

        delta_w = (self.forces[:, self.gripper_idx] + quat_apply(self.base_yaw_quat, self.current_Fxyz_gripper_cmd)) / self.gripper_force_kps
        self.ee_offset_world = p_raw_w + delta_w
        delta_l0 = quat_rotate_inverse(link0_quat_w, delta_w)
        self.ee_offset_hybrid = torch.stack(
            (self.ee_goal_hybrid[:, 0] + delta_l0[:, 0],
             self.ee_goal_hybrid[:, 1] + delta_l0[:, 1],
             self.ee_goal_hybrid[:, 2] + delta_w[:, 2]),
            dim=1,
        )
        self.ee_goal_orn_quat = quat_mul(link0_quat_w, self.ee_goal_orn_local_quat)

        ee_l0 = quat_rotate_inverse(link0_quat_w, self.ee_pos - link0_pos_w)
        self.ee_pos_hybrid = torch.stack((ee_l0[:, 0], ee_l0[:, 1], self.ee_pos[:, 2]), dim=1)

    def reset_idx(self, env_ids):
        if len(env_ids) == 0:
            return
        self._randomize_pd_and_delay(env_ids)
        super().reset_idx(env_ids)
        self.prev_actions[env_ids] = 0.0

    def check_termination(self):
        # Aligned with a2w_wbc- Hip-A: base_contact (>0.5 N), bad_orientation (>1.0 rad), timeout
        base_contact = torch.norm(self.contact_forces[:, self.robot_base_idx, :], dim=-1) > 0.5
        tilt_rad = torch.acos((-self.projected_gravity[:, 2]).clamp(-1.0, 1.0))
        bad_ori = tilt_rad > 1.0
        self.time_out_buf = self.episode_length_buf > self.max_episode_length
        self.reset_buf = base_contact | bad_ori | self.time_out_buf
        self.base_contact_buf = base_contact
        self.bad_orientation_buf = bad_ori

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
        self.compute_ref_state()
        phase = self._get_phase()
        phase_obs = torch.stack((torch.sin(2 * torch.pi * phase), torch.cos(2 * torch.pi * phase)), dim=1)
        self.forces_local[:, self.gripper_idx] = quat_rotate_inverse(self.base_yaw_quat, self.forces[:, self.gripper_idx])
        self.forces_local[:, self.robot_base_idx] = quat_rotate_inverse(self.base_yaw_quat, self.forces[:, self.robot_base_idx])
        # 12D obs_pred: base_lin_vel(3) + ee_pos_hybrid(3) + gripper_force_local(3) + base_force_local(3)
        self.obs_pred = torch.cat((
            self.base_lin_vel * self.obs_scales.lin_vel,
            self.ee_pos_hybrid,
            self.forces_local[:, self.gripper_idx] * self.obs_scales.ee_force,
            self.forces_local[:, self.robot_base_idx] * self.obs_scales.base_force,
        ), dim=1).clone()

        q = (self.dof_pos - self.default_dof_pos)[:, self.ai] * self.obs_scales.dof_pos
        q[:, 12:16] = 0.0
        dq = self.dof_vel[:, self.ai] * self.obs_scales.dof_vel
        grip = torch.cat((
            self.dof_pos[:, self.gi:self.gi + 1],
            self.dof_vel[:, self.gi:self.gi + 1] * self.obs_scales.dof_vel,
            self.gripper_target,
        ), dim=1)
        orientation = self.ee_goal_orn_local_quat * torch.where(self.ee_goal_orn_local_quat[:, 3:] < 0, -1.0, 1.0)
        cmd_scaled = self.commands.clone()
        cmd_scaled[:, :2] *= self.obs_scales.lin_vel
        cmd_scaled[:, 2] *= self.obs_scales.ang_vel
        # commands[:, 3:6] already hybrid meters ~O(1); commands[:, 6:9] force cmd * ee_force scale
        cmd_scaled[:, 6:9] *= self.obs_scales.ee_force

        common = (q, dq, self.actions, phase_obs, cmd_scaled)
        obs = torch.cat((
            self.get_body_orientation(),
            self.base_ang_vel * self.obs_scales.ang_vel,
            *common, grip, orientation,
        ), dim=1)
        critic = torch.cat((
            self.obs_pred,
            self.dof_pos[:, self.li] - self.ref_dof_pos,
            self.mass_params_tensor,
            self.friction_coeffs_tensor,
            self.motor_strength - 1.0,
            self._get_gait_phase(),
            (self.contact_forces[:, self.feet_indices, 2] > 5.0).float(),
            self.projected_gravity,
            self.base_ang_vel * self.obs_scales.ang_vel,
            *common,
            self.ee_offset_hybrid,
            grip,
            orientation,
        ), dim=1)
        assert obs.shape[1] == 95 and critic.shape[1] == 176
        if self.add_noise:
            obs = obs + torch.randn_like(obs) * self.noise_scale_vec * self.cfg.noise.noise_level
        self.obs_history.append(obs.clone())
        self.critic_history.append(critic.clone())
        self.obs_buf = torch.stack(list(self.obs_history), dim=1).reshape(self.num_envs, -1)
        self.privileged_obs_buf = torch.cat(list(self.critic_history), dim=1)

    # ---- 28 active Hip-A reward functions ----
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

    def _reward_hip_deviation(self):
        # Un-gated Hip-A L1 deviation on 4 hips (FR, FL, RR, RL)
        return (self.dof_pos[:, self.hip_indices] - self.default_dof_pos[:, self.hip_indices]).abs().sum(dim=1)

    def _reward_hip_comfort(self):
        # Un-gated Hip-A excess over 0.25 rad squared sum
        excess = (self.dof_pos[:, self.hip_indices].abs() - self.cfg.rewards.hip_comfort_limit_rad).clamp(min=0.0)
        return excess.square().sum(dim=1)

    def _reward_hip_mirror(self):
        # Un-gated Hip-A left-right hip mirror: (q_FR + q_FL)^2 + (q_RR + q_RL)^2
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
        return self._low_speed_wheel_gate() * self.wheel_targets.square().sum(dim=1)

    def _reward_action_rate(self):
        # Uniform across all 22 policy action dims
        return (self.actions - self.last_actions).square().sum(dim=1)

    def _reward_torques_arm(self):
        return self.torques[:, self.ari].square().sum(dim=1)

    def _reward_dof_acc_arm(self):
        # 5ms physics substep acceleration squared sum on 6 arm joints
        return ((self.pre_substep_dof_vel[:, self.ari] - self.dof_vel[:, self.ari]) / self.sim_params.dt).square().sum(dim=1)

    def _reward_dof_pos_limits(self):
        # Uniform 0.9 soft position limits across all 18 position joints (12 leg + 6 arm)
        q = self.dof_pos[:, self.pi]
        mid = 0.5 * (self.hard_lower[self.pi] + self.hard_upper[self.pi])
        half = 0.5 * (self.hard_upper[self.pi] - self.hard_lower[self.pi]) * self.cfg.rewards.soft_dof_pos_limit
        return ((mid - half - q).clamp(min=0.0) + (q - (mid + half)).clamp(min=0.0)).sum(dim=1)
