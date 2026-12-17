"""Full Isaac Gym physics/asset alignment + restored wrist mounts + turning smoothness task.

Inherits A2WHipASymTask (exact 30-term rewards, reset analytical Z1 FK, reward-before-resample order, base_link termination)
and applies all remaining parity fixes from independent review a2wz1-hipa-gym-sym-contact-10k-independent-20261203:
1. Restored wrist_up_mount & wrist_down_mount + upstream training wide Z1 limits (32 links, 54.61697 kg).
2. collapse_fixed_joints=False (matching merge_fixed_joints=False), asset.thickness=0.0, asset.density=0.0.
3. Exact effective material alignment under Isaac Gym eAVERAGE: plane 0.5 + robot [0.5, 1.9] (No-DR 1.2 -> eff 0.85),
   restitution plane 0.0 + robot [0.0, 0.2] (No-DR 0.0 -> eff 0.00), explicit torsion_friction & rolling_friction audit.
4. Removed unused parent _randomize_dof_props(resamp_vel_ids) call in periodic command resampling.
"""
import os

from legged_gym.envs.a2w.hipa_sym_task import *  # noqa: F401,F403
from legged_gym.envs.a2w.hipa_sym_task import A2WHipASymTask, z1_fk_in_link0


class A2WHipATurnTask(A2WHipASymTask):
    def create_sim(self):
        if os.environ.get('UNIFP_MODE') in ('sequence', 'collage', 'closeup', 'contact_probe'):
            self.graphics_device_id = int(os.environ.get('UNIFP_GRAPHICS_DEVICE_ID', '0'))
        self.up_axis_idx = 2
        self.sim = self.gym.create_sim(self.sim_device_id, self.graphics_device_id, self.physics_engine, self.sim_params)
        self.terrain = None
        self.height_samples = None
        self._create_ground_plane()
        self._create_envs()

    def _process_rigid_shape_props(self, props, env_id):
        if env_id == 0:
            num_buckets = int(getattr(self.cfg.domain_rand, 'material_num_buckets', 64))
            if self.cfg.domain_rand.randomize_friction:
                fr = self.cfg.domain_rand.friction_range
                fb = torch_rand_float(fr[0], fr[1], (num_buckets, 1), device='cpu')
                f_ids = torch.randint(0, num_buckets, (self.num_envs, 1))
                self.friction_coeffs = fb[f_ids]
            else:
                nom_f = float(getattr(self.cfg.domain_rand, 'nominal_robot_friction', 1.2))
                self.friction_coeffs = torch.full([self.num_envs, 1, 1], nom_f)
            if getattr(self.cfg.domain_rand, 'randomize_restitution', True):
                rr = self.cfg.domain_rand.restitution_range
                rb = torch_rand_float(rr[0], rr[1], (num_buckets, 1), device='cpu')
                r_ids = torch.randint(0, num_buckets, (self.num_envs, 1))
                self.restitution_coeffs = rb[r_ids]
            else:
                nom_r = float(getattr(self.cfg.domain_rand, 'nominal_robot_restitution', 0.0))
                self.restitution_coeffs = torch.full([self.num_envs, 1, 1], nom_r)

        f_val = float(self.friction_coeffs[env_id].reshape(-1)[0])
        r_val = float(self.restitution_coeffs[env_id].reshape(-1)[0])
        tf_val = float(getattr(self.cfg.domain_rand, 'shape_torsion_friction', 0.0))
        rf_val = float(getattr(self.cfg.domain_rand, 'shape_rolling_friction', 0.0))
        for s in range(len(props)):
            props[s].friction = f_val
            props[s].restitution = r_val
            if hasattr(props[s], 'torsion_friction'):
                props[s].torsion_friction = tf_val
            if hasattr(props[s], 'rolling_friction'):
                props[s].rolling_friction = rf_val
        self.env_frictions[env_id] = f_val
        return props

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
        assert asset_options.collapse_fixed_joints is False
        if not getattr(self.cfg.asset, 'allow_probe_thickness', False):
            assert float(asset_options.thickness) == 0.0
        assert float(asset_options.density) == 0.0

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
        assert self.link0_idx is not None, 'link00 must be present'
        for req_body in ('base_link', 'front_bumper', 'rear_bumper', 'base', 'link00', 'link06', 'wrist_up_mount', 'wrist_down_mount', 'gripperStator', 'gripperMover', 'ee_gripper_link'):
            assert req_body in self.body_names_to_idx, f'Missing expected body {req_body} in {self.body_names}'
        self.num_bodies = len(body_names)
        self.num_dofs = len(self.dof_names)
        assert self.num_dofs == 22
        assert self.num_bodies == 32, f'Expected 32 uncollapsed bodies matching a2wz1_wbc.training.urdf, got {self.num_bodies}'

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
        self.nominal_total_mass_kg = None
        self.collision_filter_audit = {
            'self_collisions': int(self.cfg.asset.self_collisions),
            'collapse_fixed_joints': bool(self.cfg.asset.collapse_fixed_joints),
            'replace_cylinder_with_capsule': bool(self.cfg.asset.replace_cylinder_with_capsule),
            'thickness': float(self.cfg.asset.thickness),
            'density': float(self.cfg.asset.density),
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
            if i == 0:
                self.nominal_total_mass_kg = float(sum(nominal_mass))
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
                plane_f = float(self.cfg.terrain.static_friction)
                plane_r = float(self.cfg.terrain.restitution)
                req_f = float(self.friction_coeffs[i].reshape(-1)[0])
                req_r = float(self.restitution_coeffs[i].reshape(-1)[0])
                self.randomization_samples.append(dict(
                    env_id=i,
                    body_names=list(body_names),
                    nominal_mass=nominal_mass,
                    nominal_total_mass_kg=float(sum(nominal_mass)),
                    actual_mass=[float(v.mass) for v in actual],
                    mass_scale_deltas=mass_deltas.tolist(),
                    inertia_scales=inertia_scales.tolist(),
                    pre_inertia_diag=pre_inertia_diag,
                    actual_inertia_diag=actual_inertia_diag,
                    nominal_base_com=nominal_com,
                    actual_base_com=actual_com,
                    requested_base_com_delta=rand_com.tolist(),
                    requested_friction=req_f,
                    effective_combined_friction=0.5 * (plane_f + req_f),
                    requested_restitution=req_r,
                    effective_combined_restitution=0.5 * (plane_r + req_r),
                    actual_shape_frictions=[float(v.friction) for v in shapes],
                    actual_shape_restitutions=[float(v.restitution) for v in shapes],
                    actual_shape_torsion_frictions=[float(getattr(v, 'torsion_friction', 0.0)) for v in shapes],
                    actual_shape_rolling_frictions=[float(getattr(v, 'rolling_friction', 0.0)) for v in shapes],
                ))
            self.body_mass_scale_delta[i] = torch.from_numpy(mass_deltas).to(self.device)
            self.body_inertia_scale[i] = torch.from_numpy(inertia_scales).to(self.device)
            self.base_com_offset[i] = torch.from_numpy(rand_com).to(self.device)
            self.envs.append(env_handle)
            self.actor_handles.append(actor_handle)

        # Record full PhysX & material audit dictionary
        px = self.sim_params.physx
        self.physx_audit = {
            'solver_type': int(px.solver_type),
            'num_position_iterations': int(px.num_position_iterations),
            'num_velocity_iterations': int(px.num_velocity_iterations),
            'contact_offset': float(px.contact_offset),
            'rest_offset': float(px.rest_offset),
            'bounce_threshold_velocity': float(px.bounce_threshold_velocity),
            'max_depenetration_velocity': float(px.max_depenetration_velocity),
            'default_buffer_size_multiplier': float(px.default_buffer_size_multiplier),
            'max_gpu_contact_pairs': int(px.max_gpu_contact_pairs),
            'contact_collection': int(px.contact_collection),
            'shape_torsion_friction': float(getattr(self.cfg.domain_rand, 'shape_torsion_friction', 0.0)),
            'shape_rolling_friction': float(getattr(self.cfg.domain_rand, 'shape_rolling_friction', 0.0)),
        }
        self.physics_material_audit.update({
            'robot_friction_range': list(self.cfg.domain_rand.friction_range),
            'nominal_robot_friction': float(getattr(self.cfg.domain_rand, 'nominal_robot_friction', 1.2)),
            'effective_combined_friction_range': [
                0.5 * (float(self.cfg.terrain.static_friction) + float(self.cfg.domain_rand.friction_range[0])),
                0.5 * (float(self.cfg.terrain.static_friction) + float(self.cfg.domain_rand.friction_range[1])),
            ],
            'effective_nominal_friction': 0.5 * (
                float(self.cfg.terrain.static_friction) + float(getattr(self.cfg.domain_rand, 'nominal_robot_friction', 1.2))
            ),
            'robot_restitution_range': list(self.cfg.domain_rand.restitution_range),
            'effective_combined_restitution_range': [
                0.5 * (float(self.cfg.terrain.restitution) + float(self.cfg.domain_rand.restitution_range[0])),
                0.5 * (float(self.cfg.terrain.restitution) + float(self.cfg.domain_rand.restitution_range[1])),
            ],
            'shape_torsion_friction': float(getattr(self.cfg.domain_rand, 'shape_torsion_friction', 0.0)),
            'shape_rolling_friction': float(getattr(self.cfg.domain_rand, 'shape_rolling_friction', 0.0)),
            'nominal_total_mass_kg': self.nominal_total_mass_kg,
            'physx_audit': self.physx_audit,
        })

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

    def post_physics_step(self):
        """Identical reward-before-resample order as A2WHipASymTask, with unused parent _randomize_dof_props removed."""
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

        self.update_curr_ee_goal(allow_resample=False)

        self.check_termination()
        if self.cfg.env.send_timeouts:
            self.extras['time_outs'] = self.time_out_buf.clone()
        self.compute_reward()

        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        self.reset_idx(env_ids)

        survive_mask = ~self._just_reset_mask
        if not self.cfg.env.teleop_mode:
            period = int(self.cfg.commands.resampling_time / self.dt)
            resamp_vel_ids = (survive_mask & (self.episode_length_buf % period == 0)).nonzero(as_tuple=False).flatten()
            if len(resamp_vel_ids) > 0:
                self._resample_commands(resamp_vel_ids)
                # Cleaned: removed unused parent _randomize_dof_props(resamp_vel_ids) call
        self._step_contact_targets()

        if self.command_override_fn is not None:
            self.eval_step_index += 1
            self.command_override_fn(self, self.eval_step_index)
            self.update_curr_ee_goal(allow_resample=False)
        else:
            self.update_curr_ee_goal(allow_resample=True, resample_mask=survive_mask)

        self.compute_observations()

        self.last_last_actions[:] = self.last_actions.clone()
        self.last_actions[:] = self.raw_actions[:]
        self.last_dof_vel[:] = self.dof_vel[:]
        self.last_root_vel[:] = self.root_states[:, 7:13]
        self.last_rigid_state[:] = self.rigid_state[:]
        self.last_torques[:] = self.torques[:]
