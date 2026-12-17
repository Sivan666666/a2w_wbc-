"""Isaac Gym engineering/contact fixes + minimal thigh_calf_mirror & non-wheel collision task.

Inherits 100% of the 28-term pure Hip-A source-parity task (A2WHipASourceTask) and applies:
1. Primitive cylinder wheel colliders + z1_mount ('base') inertial + PhysX num_velocity_iterations=2.
2. Exact 6-DOF analytical Z1 forward kinematics for reset-frame Critic ee_rel_link0_pose (zero stale rigid_state).
3. Command resampling moved strictly AFTER compute_reward() and BEFORE compute_observations().
4. base_contact termination aligned to ['base_link'] while non-wheel collision covers all non-wheel bodies.
5. Minimal 2-term reward addition: ungated thigh_calf_mirror (-0.2) + non-wheel collision (-0.5).
"""
import os

from legged_gym.envs.a2w.hipa_source_task import *  # noqa: F401,F403
from legged_gym.envs.a2w.hipa_source_task import A2WHipASourceTask, _canonical_posw_quat


def _quat_axis_angle(axis_idx: int, angle: torch.Tensor) -> torch.Tensor:
    """Return xyzw quaternion for pure rotation around x(0), y(1), or z(2)."""
    half = 0.5 * angle
    q = torch.zeros((angle.shape[0], 4), dtype=angle.dtype, device=angle.device)
    q[:, axis_idx] = torch.sin(half)
    q[:, 3] = torch.cos(half)
    return q


def z1_fk_in_link0(q_arm: torch.Tensor):
    """Exact 6-DOF analytical FK from link00 to ee_gripper_link matching a2wz1_hipa_sym.urdf.

    Args:
        q_arm: (N, 6) joint angles [joint1, joint2, joint3, joint4, joint5, joint6].
    Returns:
        p_l0: (N, 3) ee_gripper_link position in link00 frame.
        q_l0: (N, 4) ee_gripper_link quaternion (xyzw, qw >= 0) in link00 frame.
    """
    n = q_arm.shape[0]
    dtype = q_arm.dtype
    device = q_arm.device

    p = torch.zeros((n, 3), dtype=dtype, device=device)
    q = torch.zeros((n, 4), dtype=dtype, device=device)
    q[:, 3] = 1.0

    # Joint chain: (offset_xyz, axis_idx, joint_col)
    chain = (
        ((0.0, 0.0, 0.0585), 2, 0),     # joint1: +Z
        ((0.0, 0.0, 0.045), 1, 1),      # joint2: +Y
        ((-0.35, 0.0, 0.0), 1, 2),      # joint3: +Y
        ((0.218, 0.0, 0.057), 1, 3),    # joint4: +Y
        ((0.07, 0.0, 0.0), 2, 4),       # joint5: +Z
        ((0.0492, 0.0, 0.0), 0, 5),     # joint6: +X
    )
    for offset, axis_idx, col in chain:
        off_t = torch.tensor(offset, dtype=dtype, device=device).unsqueeze(0).expand(n, 3)
        p = p + quat_apply(q, off_t)
        q = quat_mul(q, _quat_axis_angle(axis_idx, q_arm[:, col]))

    # Fixed gripperStator (0.051) + ee_gripper (0.135) along +X of link06
    ee_off = torch.tensor((0.186, 0.0, 0.0), dtype=dtype, device=device).unsqueeze(0).expand(n, 3)
    p = p + quat_apply(q, ee_off)
    q = _canonical_posw_quat(q)
    return p, q


class A2WHipASymTask(A2WHipASourceTask):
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
        assert asset_options.replace_cylinder_with_capsule is False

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
        self.dof_wo_gripper_names = list(self.dof_names)
        self.gripper_idx = self.body_names_to_idx[self.cfg.asset.gripper_name]
        self.robot_base_idx = self.body_names_to_idx['base_link']
        self.link0_idx = self.body_names_to_idx.get('link00', None)
        assert self.link0_idx is not None, 'link00 must not be collapsed (dont_collapse="true")'
        assert 'front_bumper' in self.body_names_to_idx and 'rear_bumper' in self.body_names_to_idx
        assert 'wrist_up_mount' not in self.body_names_to_idx and 'wrist_down_mount' not in self.body_names_to_idx
        self.num_bodies = len(body_names)
        self.num_dofs = len(self.dof_names)
        assert self.num_dofs == 22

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
        assert set(termination_contact_names) == set(self.cfg.asset.terminate_after_contacts_on)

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
        self.body_inertia_scale = torch.ones(self.num_envs, self.num_bodies, dtype=torch.float32, device=self.device)
        self.base_com_offset = torch.zeros(self.num_envs, 3, dtype=torch.float32, device=self.device)
        self.mass_params_tensor = self.body_mass_scale_delta
        self.collision_filter_audit = {
            'self_collisions': int(self.cfg.asset.self_collisions),
            'replace_cylinder_with_capsule': bool(self.cfg.asset.replace_cylinder_with_capsule),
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
            post_mass_props = self.gym.get_actor_rigid_body_properties(env_handle, actor_handle)
            pre_inertia_diag = [[float(v.inertia.x.x), float(v.inertia.y.y), float(v.inertia.z.z)] for v in post_mass_props]
            post_mass_props, inertia_scales = self._scale_body_inertia_props(post_mass_props)
            self.gym.set_actor_rigid_body_properties(env_handle, actor_handle, post_mass_props, recomputeInertia=False)

            if i < 16:
                actual = self.gym.get_actor_rigid_body_properties(env_handle, actor_handle)
                shapes = self.gym.get_actor_rigid_shape_properties(env_handle, actor_handle)
                actual_com = [float(getattr(actual[self.robot_base_idx].com, k)) for k in ('x', 'y', 'z')]
                actual_inertia_diag = [[float(v.inertia.x.x), float(v.inertia.y.y), float(v.inertia.z.z)] for v in actual]
                self.randomization_samples.append(dict(
                    env_id=i,
                    body_names=list(body_names),
                    nominal_mass=nominal_mass,
                    actual_mass=[float(v.mass) for v in actual],
                    mass_scale_deltas=mass_deltas.tolist(),
                    inertia_scales=inertia_scales.tolist(),
                    pre_inertia_diag=pre_inertia_diag,
                    actual_inertia_diag=actual_inertia_diag,
                    nominal_base_com=nominal_com,
                    actual_base_com=actual_com,
                    requested_base_com_delta=rand_com.tolist(),
                    requested_friction=float(self.friction_coeffs[i].reshape(-1)[0]),
                    requested_restitution=float(self.restitution_coeffs[i].reshape(-1)[0]),
                    actual_shape_frictions=[float(v.friction) for v in shapes],
                    actual_shape_restitutions=[float(v.restitution) for v in shapes],
                ))
            self.body_mass_scale_delta[i] = torch.from_numpy(mass_deltas).to(self.device)
            self.body_inertia_scale[i] = torch.from_numpy(inertia_scales).to(self.device)
            self.base_com_offset[i] = torch.from_numpy(rand_com).to(self.device)
            self.envs.append(env_handle)
            self.actor_handles.append(actor_handle)

        self.feet_indices = torch.zeros(len(feet_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i, name in enumerate(feet_names):
            self.feet_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], name)
        self.wheel_body_fr_fl_rr_rl_indices = torch.tensor(
            [self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], f'{leg}_wheel') for leg in ('FR', 'FL', 'RR', 'RL')],
            dtype=torch.long, device=self.device,
        )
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

        self.num_privileged_obs = int(self.cfg.env.num_privileged_obs)
        assert self.num_privileged_obs == 114
        self.privileged_obs_buf = torch.zeros(self.num_envs, self.num_privileged_obs, device=self.device, dtype=torch.float)

    def update_curr_ee_goal(self, allow_resample=True, resample_mask=None):
        """Update world/hybrid EE targets & link0-relative EE pose (using exact analytical FK on reset frames)."""
        if allow_resample and not self.cfg.env.teleop_mode:
            if resample_mask is None:
                self.ee_resample_timer += 1.0
                resample_ids = (self.ee_resample_timer >= self.ee_resample_interval).nonzero(as_tuple=False).flatten()
            else:
                self.ee_resample_timer[resample_mask] += 1.0
                resample_ids = (resample_mask & (self.ee_resample_timer >= self.ee_resample_interval)).nonzero(as_tuple=False).flatten()
            if len(resample_ids) > 0:
                self._resample_ee_goal(resample_ids, is_init=False)

        link0_pos_w, link0_quat_w = self._get_link0_pose()
        self.commands[:, INDEX_EE_POS_RADIUS_CMD:(INDEX_EE_POS_YAW_CMD + 1)] = self.ee_goal_hybrid
        pos_b = torch.zeros((self.num_envs, 3), device=self.device)
        pos_b[:, 0] = self.ee_goal_hybrid[:, 0]
        pos_b[:, 1] = self.ee_goal_hybrid[:, 1]
        p_raw_w = link0_pos_w + quat_apply(link0_quat_w, pos_b)
        p_raw_w[:, 2] = self.ee_goal_hybrid[:, 2]
        self.ee_raw_world = p_raw_w
        self.curr_ee_goal_cart_world = p_raw_w

        self.ee_goal_orn_local_quat = _canonical_posw_quat(self.ee_goal_orn_local_quat)
        self.ee_goal_orn_quat = quat_mul(self.base_quat, self.ee_goal_orn_local_quat)

        # Fix 3: On reset frames (before next PhysX step updates rigid_state), compute exact analytical Z1 FK
        # so Critic's ee_rel_link0_pose and world ee_pos/ee_orn are 100% consistent with post-reset dof_pos/root_states.
        ee_pos_eff = self.ee_pos
        ee_orn_eff = self.ee_orn
        if bool(self._just_reset_mask.any()):
            p_fk_l0, q_fk_l0 = z1_fk_in_link0(self.dof_pos[:, self.ari])
            p_fk_w = link0_pos_w + quat_apply(link0_quat_w, p_fk_l0)
            q_fk_w = quat_mul(link0_quat_w, q_fk_l0)
            m = self._just_reset_mask.unsqueeze(1)
            ee_pos_eff = torch.where(m, p_fk_w, ee_pos_eff)
            ee_orn_eff = torch.where(m, q_fk_w, ee_orn_eff)
            self.ee_pos = ee_pos_eff
            self.ee_orn = ee_orn_eff

        ee_l0 = quat_rotate_inverse(link0_quat_w, ee_pos_eff - link0_pos_w)
        ee_q_l0 = _canonical_posw_quat(quat_mul(quat_conjugate(link0_quat_w), ee_orn_eff))
        self.ee_pos_hybrid = torch.stack((ee_l0[:, 0], ee_l0[:, 1], ee_pos_eff[:, 2]), dim=1)
        self.ee_rel_link0_pose = torch.cat((ee_l0, ee_q_l0), dim=1)

    def post_physics_step(self):
        """Aligned with Isaac Lab ManagerBasedRLEnv.step() order:
        1. Refresh state & compute hybrid EE pose against CURRENT command (no resampling yet).
        2. Check termination & publish fresh time_outs.
        3. Compute reward strictly against the command observed by the policy on this step.
        4. Reset terminated envs (which resamples their commands + sets _just_reset_mask).
        5. Periodically resample base velocity & EE goal for surviving envs AFTER reward.
        6. Refresh targets & analytical reset FK, then compute observations.
        """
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

        # Step 1: Update EE pose & world targets against the CURRENT command (strictly NO resampling yet)
        self.update_curr_ee_goal(allow_resample=False)

        # Step 2-3: Termination & reward strictly BEFORE periodic command resampling
        self.check_termination()
        if self.cfg.env.send_timeouts:
            self.extras['time_outs'] = self.time_out_buf.clone()
        self.compute_reward()

        # Step 4: Reset terminated envs (resamples commands/EE for reset envs & sets _just_reset_mask)
        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        self.reset_idx(env_ids)

        # Step 5: Periodic command resampling strictly AFTER compute_reward() for surviving envs
        survive_mask = ~self._just_reset_mask
        if not self.cfg.env.teleop_mode:
            period = int(self.cfg.commands.resampling_time / self.dt)
            resamp_vel_ids = (survive_mask & (self.episode_length_buf % period == 0)).nonzero(as_tuple=False).flatten()
            if len(resamp_vel_ids) > 0:
                self._resample_commands(resamp_vel_ids)
                self._randomize_dof_props(resamp_vel_ids)
        self._step_contact_targets()

        # Step 6: Deterministic eval override OR periodic EE resampling, then exact FK refresh before obs
        if self.command_override_fn is not None:
            self.eval_step_index += 1
            self.command_override_fn(self, self.eval_step_index)
            self.update_curr_ee_goal(allow_resample=False)
        else:
            self.update_curr_ee_goal(allow_resample=True, resample_mask=survive_mask)

        # Step 7: Compute observations (exact reset FK + zero last_action on reset envs)
        self.compute_observations()

        self.last_last_actions[:] = self.last_actions.clone()
        self.last_actions[:] = self.raw_actions[:]
        self.last_dof_vel[:] = self.dof_vel[:]
        self.last_root_vel[:] = self.root_states[:, 7:13]
        self.last_rigid_state[:] = self.rigid_state[:]
        self.last_torques[:] = self.torques[:]

    # ---- Minimal 2 added reward terms (total = 30 active terms) ----
    def _reward_thigh_calf_mirror(self):
        # Ungated left-right thigh and calf symmetry penalty matching hip_mirror style
        # self.li order: FR(0,1,2), FL(3,4,5), RR(6,7,8), RL(9,10,11)
        fr_t, fl_t = self.dof_pos[:, self.li[1]], self.dof_pos[:, self.li[4]]
        rr_t, rl_t = self.dof_pos[:, self.li[7]], self.dof_pos[:, self.li[10]]
        fr_c, fl_c = self.dof_pos[:, self.li[2]], self.dof_pos[:, self.li[5]]
        rr_c, rl_c = self.dof_pos[:, self.li[8]], self.dof_pos[:, self.li[11]]
        return (fl_t - fr_t).square() + (rl_t - rr_t).square() + (fl_c - fr_c).square() + (rl_c - rr_c).square()

    def _reward_collision(self):
        # Count of all non-wheel rigid bodies with net contact force norm > 1.0 N
        return (
            torch.norm(self.contact_forces[:, self.non_wheel_contact_indices, :], dim=-1)
            > float(self.cfg.rewards.collision_force_threshold)
        ).float().sum(dim=1)
