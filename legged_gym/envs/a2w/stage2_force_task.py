"""Stage 2 Force-Compliance Task inside Isaac Gym 1.0rc3.

Inherits all verified Stage 1 TurnParity physics, 32-body URDF geometry, eAVERAGE material parity,
4-group DelayedPD, and 30 active reward terms, and adds:
1. Movable revolute jointGripper (23rd DOF, upper-layer pass-through PD Kp=64, Kd=1.5, default 0.0 rad closed).
2. 3D end-effector external force F_ext (world frame on ee_gripper_link) and desired force F_cmd (horizontal yaw frame),
   with 3-stage curriculum (0..999 zero, 1000..3000 linear ramp to +-30 N / <=40 N norm, 3000..10000 full range).
3. Workspace-bounded admittance target shift (Kp = 200.0 N/m) and parked-wheel horizontal-force exemption exp(-||F_ext_xy||/10).
4. 252D (3x84D) Actor obs + 24x71D noisy pure-proprioception Estimator history + 6D causal estimator target + 131D Critic obs.
"""
import os

from legged_gym.envs.a2w.hipa_turn_task import *  # noqa: F401,F403
from legged_gym.envs.a2w.hipa_source_task import _canonical_posw_quat
from legged_gym.envs.a2w.hipa_turn_task import A2WHipATurnTask, z1_fk_in_link0
from legged_gym.envs.a2w.stage2_force_config import (
    SOURCE_ACTIVE_JOINTS,
    SOURCE_ACTUATOR_GROUPS,
    SOURCE_ARMS,
    SOURCE_LEGS,
    SOURCE_WHEELS,
    STAGE2_ALL_DOFS,
    STAGE2_GRIPPER_JOINT,
)


def _sample_bounded_3d_force(n, max_axis, max_norm, device):
    f = torch_rand_float(-max_axis, max_axis, (n, 3), device=device)
    norm = torch.norm(f, dim=1, keepdim=True).clamp(min=1e-6)
    scale = (max_norm / norm).clamp(max=1.0)
    return f * scale


class A2WStage2ForceTask(A2WHipATurnTask):
    def create_sim(self):
        if os.environ.get('UNIFP_MODE') in ('sequence', 'collage', 'closeup', 'contact_probe', 'force_video'):
            self.graphics_device_id = int(os.environ.get('UNIFP_GRAPHICS_DEVICE_ID', '0'))
        self.up_axis_idx = 2
        self.sim = self.gym.create_sim(self.sim_device_id, self.graphics_device_id, self.physics_engine, self.sim_params)
        self.terrain = None
        self.height_samples = None
        self._create_ground_plane()
        self._create_envs()

    def _map_joints(self):
        assert len(self.dof_names) == 23, 'Expected 23 DOFs (22 policy + jointGripper), got %d: %s' % (len(self.dof_names), self.dof_names)
        assert set(self.dof_names) == set(STAGE2_ALL_DOFS), 'DOF mismatch: %s' % (set(self.dof_names) ^ set(STAGE2_ALL_DOFS))
        self.ai = torch.tensor([self.dof_names.index(n) for n in SOURCE_ACTIVE_JOINTS], dtype=torch.long, device=self.device)
        self.li = self.ai[:12]       # FR, FL, RR, RL x (hip, thigh, calf)
        self.ari = self.ai[12:18]    # joint1..joint6
        self.wi = self.ai[18:22]     # FR, FL, RR, RL wheels
        self.pi = self.ai[:18]       # 12 legs + 6 arm
        self.gi = int(self.dof_names.index(STAGE2_GRIPPER_JOINT))
        self.hip_indices = self.li[::3]  # [FR_hip, FL_hip, RR_hip, RL_hip]
        self.delay_group_indices = {
            gname: torch.tensor([self.dof_names.index(n) for n in jnames], dtype=torch.long, device=self.device)
            for gname, jnames in SOURCE_ACTUATOR_GROUPS.items()
        }
        covered = set()
        for idx_t in self.delay_group_indices.values():
            s = set(idx_t.tolist())
            assert covered.isdisjoint(s)
            covered |= s
        assert covered == set(self.ai.tolist())
        assert self.gi not in covered

    def _process_dof_props(self, props, env_id):
        props = props.copy()
        for i, n in enumerate(self.dof_names):
            props['driveMode'][i] = gymapi.DOF_MODE_EFFORT
            props['stiffness'][i] = 0.0
            props['damping'][i] = 0.0
            props['armature'][i] = 0.01
            if n in SOURCE_WHEELS:
                effort, vel = 20.0, 50.0
            elif n in SOURCE_LEGS:
                effort, vel = (180.0, 14.6667) if 'calf' in n else (120.0, 22.0)
            elif n in SOURCE_ARMS:
                effort, vel = (60.0 if n == 'joint2' else 30.0), 10.0
            elif n == STAGE2_GRIPPER_JOINT:
                effort, vel = 30.0, 10.0
            else:
                raise ValueError('Unexpected DOF: ' + n)
            props['effort'][i] = effort
            props['velocity'][i] = vel
        if env_id == 0:
            self.hard_lower = torch.tensor(props['lower'].copy(), device=self.device)
            self.hard_upper = torch.tensor(props['upper'].copy(), device=self.device)
        return super(A2WFullTask, self)._process_dof_props(props, env_id)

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
        self.dof_wo_gripper_names = [n for n in self.dof_names if n != STAGE2_GRIPPER_JOINT]
        self.gripper_idx = self.body_names_to_idx[self.cfg.asset.gripper_name]
        self.robot_base_idx = self.body_names_to_idx['base_link']
        self.link0_idx = self.body_names_to_idx.get('link00', None)
        assert self.link0_idx is not None
        for req_body in (
            'base_link', 'front_bumper', 'rear_bumper', 'base', 'link00', 'link06',
            'wrist_up_mount', 'wrist_down_mount', 'gripperStator', 'gripperMover', 'ee_gripper_link',
        ):
            assert req_body in self.body_names_to_idx, 'Missing body ' + req_body
        self.num_bodies = len(body_names)
        self.num_dofs = len(self.dof_names)
        assert self.num_dofs == 23
        assert self.num_bodies == 32

        feet_names = [s for s in body_names if self.cfg.asset.foot_name in s]
        assert len(feet_names) == 4
        non_wheel_names = [s for s in body_names if self.cfg.asset.foot_name not in s]
        self.non_wheel_body_names = list(non_wheel_names)

        thigh_names = [s for s in body_names if self.cfg.asset.thigh_name in s]
        termination_contact_names = []
        for name in self.cfg.asset.terminate_after_contacts_on:
            matched = [s for s in body_names if s == name]
            assert len(matched) == 1
            termination_contact_names.extend(matched)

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
                plane_f = float(self.cfg.terrain.static_friction)
                plane_r = float(self.cfg.terrain.restitution)
                req_f = float(self.friction_coeffs[i].reshape(-1)[0])
                req_r = float(self.restitution_coeffs[i].reshape(-1)[0])
                self.randomization_samples.append(dict(
                    env_id=i,
                    nominal_total_mass_kg=float(sum(nominal_mass)),
                    actual_total_mass_kg=float(sum(float(v.mass) for v in actual)),
                    nominal_base_com=nominal_com,
                    actual_base_com=actual_com,
                    requested_friction=req_f,
                    effective_combined_friction=0.5 * (plane_f + req_f),
                    requested_restitution=req_r,
                    effective_combined_restitution=0.5 * (plane_r + req_r),
                    actual_shape_frictions=[float(v.friction) for v in shapes],
                    actual_shape_restitutions=[float(v.restitution) for v in shapes],
                ))
            self.body_mass_scale_delta[i] = torch.from_numpy(mass_deltas).to(self.device)
            self.body_inertia_scale[i] = torch.from_numpy(inertia_scales).to(self.device)
            self.base_com_offset[i] = torch.from_numpy(rand_com).to(self.device)
            self.envs.append(env_handle)
            self.actor_handles.append(actor_handle)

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
        assert self.num_privileged_obs == 131
        self.privileged_obs_buf = torch.zeros(self.num_envs, self.num_privileged_obs, device=self.device, dtype=torch.float)

    def _get_noise_scale_vec(self, cfg):
        # 84D policy frame noise: identical Stage 1 sensor noise on [0:46], plus gripper pos/vel on [81:83]
        noise_vec = torch.zeros(self.cfg.env.num_single_obs, device=self.device)
        self.add_noise = bool(self.cfg.noise.add_noise)
        lv = float(self.cfg.noise.noise_level)
        noise_vec[0:3] = float(self.cfg.noise.unoise_ang_vel) * lv
        noise_vec[3:6] = float(self.cfg.noise.unoise_gravity) * lv
        noise_vec[6:24] = float(self.cfg.noise.unoise_dof_pos) * lv
        noise_vec[24:46] = float(self.cfg.noise.unoise_dof_vel) * lv
        # [46:81]: last_action (22), vel_cmd (3), ee_cmd (7), F_cmd*0.02 (3) -> noiseless
        noise_vec[81] = float(self.cfg.noise.unoise_dof_pos) * lv   # q_g
        noise_vec[82] = float(self.cfg.noise.unoise_dof_vel) * lv   # dq_g * 0.05
        # [83]: q_g_cmd -> noiseless
        return noise_vec

    def _init_buffers(self):
        super()._init_buffers()
        self.default_dof_pos[:, self.gi] = float(self.cfg.control.gripper_closed_rad)
        self.p_gains[self.gi] = float(self.cfg.control.stiffness['jointGripper'])
        self.d_gains[self.gi] = float(self.cfg.control.damping['jointGripper'])

        # Stage 2 Actor (252D = 3x84D), Estimator (24x71D -> 6D), Privileged Critic (131D)
        self.num_single_policy_obs = int(self.cfg.env.num_single_obs)  # 84
        self.actor_frame_stack = int(self.cfg.env.frame_stack)         # 3
        self.num_actor_obs = self.num_single_policy_obs * self.actor_frame_stack  # 252
        self.actor_obs_history = torch.zeros(
            (self.num_envs, self.actor_frame_stack, self.num_single_policy_obs), device=self.device
        )
        self.actor_obs_buf = torch.zeros((self.num_envs, self.num_actor_obs), device=self.device)

        self.num_single_proprio_obs = int(self.cfg.env.num_single_proprio_obs)  # 71
        self.proprio_frame_stack = int(self.cfg.env.proprio_frame_stack)        # 24
        self.num_proprio_history = self.num_single_proprio_obs * self.proprio_frame_stack  # 1704
        self.num_estimator_output = int(self.cfg.env.num_estimator_output)      # 6
        self.proprio_obs_history = torch.zeros(
            (self.num_envs, self.proprio_frame_stack, self.num_single_proprio_obs), device=self.device
        )
        self.proprio_history_buf = torch.zeros((self.num_envs, self.num_proprio_history), device=self.device)
        self.estimator_target_buf = torch.zeros((self.num_envs, self.num_estimator_output), device=self.device)

        # Gripper upper-layer pass-through PD targets
        self.gripper_target = torch.full(
            (self.num_envs, 1), float(self.cfg.control.gripper_closed_rad), device=self.device
        )
        self.gripper_resample_timer = torch.zeros(self.num_envs, device=self.device)
        self.gripper_resample_interval = torch.full((self.num_envs,), 300.0, device=self.device)

        # 3D EE external force & command force + admittance buffers
        self.forces = torch.zeros((self.num_envs, self.num_bodies, 3), device=self.device)
        self.current_f_ext_world = torch.zeros((self.num_envs, 3), device=self.device)
        self.applied_f_ext_world = torch.zeros((self.num_envs, 3), device=self.device)
        self.current_f_ext_local = torch.zeros((self.num_envs, 3), device=self.device)
        self.applied_f_ext_local = torch.zeros((self.num_envs, 3), device=self.device)
        self.current_f_cmd_local = torch.zeros((self.num_envs, 3), device=self.device)

        self.target_f_ext_world = torch.zeros((self.num_envs, 3), device=self.device)
        self.target_f_cmd_local = torch.zeros((self.num_envs, 3), device=self.device)
        self.force_timer = torch.zeros(self.num_envs, device=self.device)
        self.force_duration = torch.full((self.num_envs,), 150.0, device=self.device)
        self.force_ramp_steps = max(float(self.cfg.commands.force_ramp_s) / self.dt, 1.0)
        self.force_curriculum_scale = 0.0
        self.admittance_kp = float(self.cfg.commands.admittance_kp)

        self.ee_target_hybrid = self.ee_goal_hybrid.clone()
        self.ee_target_world = self.ee_raw_world.clone()
        self.admittance_delta_hybrid = torch.zeros((self.num_envs, 3), device=self.device)
        self._randomize_pd_and_delay(torch.arange(self.num_envs, device=self.device))

    def set_force_curriculum_for_update(self, update_idx):
        u = int(update_idx)
        w_end = int(self.cfg.commands.force_warmup_end_update)
        r_end = int(self.cfg.commands.force_ramp_end_update)
        if u < w_end:
            self.force_curriculum_scale = 0.0
        elif u < r_end:
            self.force_curriculum_scale = float(u - w_end) / float(max(r_end - w_end, 1))
        else:
            self.force_curriculum_scale = 1.0
        return self.force_curriculum_scale

    def get_observations(self):
        return {
            'actor_obs': self.actor_obs_buf.clone(),
            'proprio_history': self.proprio_history_buf.clone(),
            'critic_obs': self.privileged_obs_buf.clone(),
            'estimator_target': self.estimator_target_buf.clone(),
        }

    def _randomize_pd_and_delay(self, env_ids):
        super()._randomize_pd_and_delay(env_ids)
        if len(env_ids) > 0:
            # Deterministic un-delayed upper-layer pass-through PD for jointGripper
            self.kp_scale[env_ids, self.gi] = 1.0
            self.kd_scale[env_ids, self.gi] = 1.0
            self.dof_delay_substeps[env_ids, self.gi] = 0

    def _reset_dofs(self, env_ids):
        self.dof_pos[env_ids] = self.default_dof_pos * torch_rand_float(0.5, 1.5, (len(env_ids), self.num_dofs), device=self.device)
        self.dof_pos[env_ids, self.gi] = float(self.cfg.control.gripper_closed_rad)
        self.dof_pos[env_ids] = torch.max(torch.min(self.dof_pos[env_ids], self.hard_upper), self.hard_lower)
        self.dof_vel[env_ids] = 0.0
        idx = env_ids.to(torch.int32)
        self.gym.set_dof_state_tensor_indexed(self.sim, gymtorch.unwrap_tensor(self.dof_state), gymtorch.unwrap_tensor(idx), len(idx))

    def _resample_gripper_targets(self, env_ids, force_closed=False):
        if len(env_ids) == 0:
            return
        n = len(env_ids)
        closed = float(self.cfg.control.gripper_closed_rad)
        if force_closed or self.cfg.env.teleop_mode:
            self.gripper_target[env_ids, 0] = closed
        else:
            lo = float(self.cfg.control.gripper_lower_rad)
            hi = float(self.cfg.control.gripper_upper_rad)
            p_closed = float(self.cfg.control.gripper_closed_prob)
            u = torch.rand(n, device=self.device)
            rand_q = torch_rand_float(lo, hi, (n, 1), device=self.device).squeeze(1)
            self.gripper_target[env_ids, 0] = torch.where(u < p_closed, torch.full_like(rand_q, closed), rand_q)
        t_lo, t_hi = self.cfg.control.gripper_resample_time_range
        self.gripper_resample_interval[env_ids] = torch_rand_float(t_lo / self.dt, t_hi / self.dt, (n, 1), device=self.device).squeeze(1)
        self.gripper_resample_timer[env_ids] = 0.0

    def _resample_force_targets(self, env_ids):
        if len(env_ids) == 0:
            return
        n = len(env_ids)
        s = float(self.force_curriculum_scale)
        t_lo, t_hi = self.cfg.commands.force_duration_range_s
        self.force_duration[env_ids] = torch_rand_float(t_lo / self.dt, t_hi / self.dt, (n, 1), device=self.device).squeeze(1)
        self.force_timer[env_ids] = 0.0

        if s <= 1e-6 or self.cfg.env.teleop_mode:
            self.target_f_ext_world[env_ids] = 0.0
            self.target_f_cmd_local[env_ids] = 0.0
            return

        max_axis = float(self.cfg.commands.force_per_axis_max_n) * s
        max_norm = float(self.cfg.commands.force_norm_max_n) * s
        f_ext_cand = _sample_bounded_3d_force(n, max_axis, max_norm, self.device)
        f_cmd_cand = _sample_bounded_3d_force(n, max_axis, max_norm, self.device)

        # 4 balanced regimes:
        # [0.00, 0.25): zero force (25% zero-force envs at all times)
        # [0.25, 0.50): passive F_ext only
        # [0.50, 0.75): active F_cmd only
        # [0.75, 0.875): independent combined F_ext + F_cmd
        # [0.875, 1.00]: equilibrium/cancellation F_ext = -R_yaw @ F_cmd (+ small residual)
        mode_u = torch.rand(n, device=self.device)
        f_ext = torch.zeros((n, 3), device=self.device)
        f_cmd = torch.zeros((n, 3), device=self.device)

        m_pass = (mode_u >= 0.25) & (mode_u < 0.50)
        m_act = (mode_u >= 0.50) & (mode_u < 0.75)
        m_comb = (mode_u >= 0.75) & (mode_u < 0.875)
        m_bal = (mode_u >= 0.875)

        f_ext[m_pass] = f_ext_cand[m_pass]
        f_cmd[m_act] = f_cmd_cand[m_act]
        f_ext[m_comb] = f_ext_cand[m_comb]
        f_cmd[m_comb] = f_cmd_cand[m_comb]
        if bool(m_bal.any()):
            bal_ids = env_ids[m_bal]
            f_cmd_b = f_cmd_cand[m_bal]
            f_cmd[m_bal] = f_cmd_b
            f_ext[m_bal] = -quat_apply(self.base_yaw_quat[bal_ids], f_cmd_b)

        self.target_f_ext_world[env_ids] = f_ext
        self.target_f_cmd_local[env_ids] = f_cmd

    def _step_force_schedule(self, survive_mask):
        if self.cfg.env.teleop_mode:
            return
        if float(self.force_curriculum_scale) <= 1e-6:
            self.current_f_ext_world[:] = 0.0
            self.current_f_cmd_local[:] = 0.0
            self.target_f_ext_world[:] = 0.0
            self.target_f_cmd_local[:] = 0.0
            return
        self.force_timer[survive_mask] += 1.0
        expired = (survive_mask & (self.force_timer >= self.force_duration)).nonzero(as_tuple=False).flatten()
        if len(expired) > 0:
            self._resample_force_targets(expired)

        # Smooth trapezoidal envelope (0.25s up, plateau, 0.25s down)
        r = self.force_ramp_steps
        up = (self.force_timer / r).clamp(0.0, 1.0)
        down = ((self.force_duration - self.force_timer) / r).clamp(0.0, 1.0)
        env_gain = torch.minimum(up, down).unsqueeze(1)
        self.current_f_ext_world[:] = self.target_f_ext_world * env_gain
        self.current_f_cmd_local[:] = self.target_f_cmd_local * env_gain

    def _compute_desired_targets(self, raw_actions):
        desired, v_target = super()._compute_desired_targets(raw_actions)
        desired[:, self.gi] = self.gripper_target[:, 0].clamp(
            float(self.cfg.control.gripper_lower_rad), float(self.cfg.control.gripper_upper_rad)
        )
        return desired, v_target

    def _compute_torques(self, desired_targets):
        self.pre_substep_dof_vel = self.dof_vel.clone()
        self.delay_buf[1:] = self.delay_buf[:-1].clone()
        self.delay_buf[0] = desired_targets
        eff_target = self.delay_buf.gather(0, self.dof_delay_substeps.unsqueeze(0)).squeeze(0)

        kp = self.p_gains * self.kp_scale
        kd = self.d_gains * self.kd_scale
        tau = torch.zeros_like(self.dof_pos)
        tau[:, self.pi] = kp[:, self.pi] * (eff_target[:, self.pi] - self.dof_pos[:, self.pi]) - kd[:, self.pi] * self.dof_vel[:, self.pi]
        tau[:, self.wi] = kd[:, self.wi] * (eff_target[:, self.wi] - self.dof_vel[:, self.wi])
        tau[:, self.gi] = kp[:, self.gi] * (eff_target[:, self.gi] - self.dof_pos[:, self.gi]) - kd[:, self.gi] * self.dof_vel[:, self.gi]
        return torch.clip(tau, -self.torque_limits, self.torque_limits)

    def step(self, actions):
        raw = actions.detach().to(self.device)
        self.raw_actions = raw.clone()
        self.actions = raw.clone()

        if not self.headless:
            self.render()

        desired_targets, wheel_targets = self._compute_desired_targets(self.raw_actions)
        self.wheel_targets = wheel_targets

        # Latch exact force applied during this control step for causal estimator supervision
        self.applied_f_ext_world[:] = self.current_f_ext_world
        self.forces.zero_()
        self.forces[:, self.gripper_idx, :] = self.applied_f_ext_world

        for _ in range(self.cfg.control.decimation):
            self.torques = self._compute_torques(desired_targets)
            self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(self.torques))
            self.gym.apply_rigid_body_force_tensors(self.sim, gymtorch.unwrap_tensor(self.forces), None, gymapi.GLOBAL_SPACE)
            if self.device == 'cpu':
                self.gym.fetch_results(self.sim, True)
            self.gym.simulate(self.sim)
            self.gym.refresh_dof_state_tensor(self.sim)

        self.post_physics_step()
        self.obs_buf = self.actor_obs_buf
        self.global_steps += 1
        return (
            self.get_observations(),
            self.rew_buf.clone(),
            self.reset_buf.clone(),
            dict(self.extras),
        )

    def _compute_admittance_target(self, link0_pos_w, link0_quat_w):
        """Workspace-bounded admittance target: p_target = clamp_ws(p_raw + (F_ext + R_yaw @ F_cmd) / Kp)."""
        f_net_w = self.current_f_ext_world + quat_apply(self.base_yaw_quat, self.current_f_cmd_local)
        has_force = torch.norm(f_net_w, dim=1) > 1e-6
        if not bool(has_force.any()):
            self.ee_target_hybrid = self.ee_goal_hybrid.clone()
            self.ee_target_world = self.ee_raw_world.clone()
            self.admittance_delta_hybrid.zero_()
            return

        delta_w = f_net_w / self.admittance_kp
        delta_l0 = quat_rotate_inverse(link0_quat_w, delta_w)
        tx = self.ee_goal_hybrid[:, 0] + delta_l0[:, 0]
        ty = self.ee_goal_hybrid[:, 1] + delta_l0[:, 1]
        tz = self.ee_goal_hybrid[:, 2] + delta_w[:, 2]

        # Workspace clamp: floor clearance + box + shoulder reach upper radius
        x_lo, x_hi = self.cfg.commands.ws_x_range
        y_lo, y_hi = self.cfg.commands.ws_y_range
        z_lo, z_hi = self.cfg.commands.ws_z_range
        tx = tx.clamp(float(x_lo), float(x_hi))
        ty = ty.clamp(float(y_lo), float(y_hi))
        tz = tz.clamp(float(z_lo), float(z_hi))

        z_sh = link0_pos_w[:, 2] + float(self.cfg.commands.ws_shoulder_z_offset)
        dz_sh = tz - z_sh
        r_sh = torch.sqrt(tx * tx + ty * ty + dz_sh * dz_sh).clamp(min=1e-6)
        r_max = float(self.cfg.commands.ws_shoulder_max_radius)
        r_scale = (r_max / r_sh).clamp(max=1.0)
        tx = tx * r_scale
        ty = ty * r_scale
        tz = (z_sh + dz_sh * r_scale).clamp(float(z_lo), float(z_hi))

        shifted_h = torch.stack((tx, ty, tz), dim=1)
        self.ee_target_hybrid = torch.where(has_force.unsqueeze(1), shifted_h, self.ee_goal_hybrid)
        self.admittance_delta_hybrid = self.ee_target_hybrid - self.ee_goal_hybrid

        pos_b = torch.zeros((self.num_envs, 3), device=self.device)
        pos_b[:, 0] = self.ee_target_hybrid[:, 0]
        pos_b[:, 1] = self.ee_target_hybrid[:, 1]
        p_tgt_w = link0_pos_w + quat_apply(link0_quat_w, pos_b)
        p_tgt_w[:, 2] = self.ee_target_hybrid[:, 2]
        self.ee_target_world = p_tgt_w

    def update_curr_ee_goal(self, allow_resample=True, resample_mask=None):
        super().update_curr_ee_goal(allow_resample=allow_resample, resample_mask=resample_mask)
        link0_pos_w, link0_quat_w = self._get_link0_pose()
        self._compute_admittance_target(link0_pos_w, link0_quat_w)

    def reset_idx(self, env_ids):
        if len(env_ids) == 0:
            return
        super().reset_idx(env_ids)
        self.current_f_ext_world[env_ids] = 0.0
        self.applied_f_ext_world[env_ids] = 0.0
        self.current_f_ext_local[env_ids] = 0.0
        self.applied_f_ext_local[env_ids] = 0.0
        self.current_f_cmd_local[env_ids] = 0.0
        self.target_f_ext_world[env_ids] = 0.0
        self.target_f_cmd_local[env_ids] = 0.0
        self.forces[env_ids] = 0.0
        self.force_timer[env_ids] = 0.0
        self._resample_force_targets(env_ids)
        self._resample_gripper_targets(env_ids, force_closed=self.cfg.env.teleop_mode)
        self.delay_buf[:, env_ids, self.gi] = float(self.cfg.control.gripper_closed_rad)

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

        # Express forces in current post-physics horizontal yaw frame
        self.current_f_ext_local[:] = quat_rotate_inverse(self.base_yaw_quat, self.current_f_ext_world)
        self.applied_f_ext_local[:] = quat_rotate_inverse(self.base_yaw_quat, self.applied_f_ext_world)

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
            self._step_force_schedule(survive_mask)
            self.gripper_resample_timer[survive_mask] += 1.0
            resamp_g_ids = (survive_mask & (self.gripper_resample_timer >= self.gripper_resample_interval)).nonzero(as_tuple=False).flatten()
            if len(resamp_g_ids) > 0:
                self._resample_gripper_targets(resamp_g_ids)
        self._step_contact_targets()

        if self.command_override_fn is not None:
            self.eval_step_index += 1
            self.command_override_fn(self, self.eval_step_index)
            self.current_f_ext_local[:] = quat_rotate_inverse(self.base_yaw_quat, self.current_f_ext_world)
            self.update_curr_ee_goal(allow_resample=False)
        else:
            self.current_f_ext_local[:] = quat_rotate_inverse(self.base_yaw_quat, self.current_f_ext_world)
            self.update_curr_ee_goal(allow_resample=True, resample_mask=survive_mask)

        # Zero causal applied force on just-reset envs before building estimator target
        if bool(self._just_reset_mask.any()):
            self.applied_f_ext_world[self._just_reset_mask] = 0.0
            self.applied_f_ext_local[self._just_reset_mask] = 0.0

        self.compute_observations()

        self.last_last_actions[:] = self.last_actions.clone()
        self.last_actions[:] = self.raw_actions[:]
        self.last_dof_vel[:] = self.dof_vel[:]
        self.last_root_vel[:] = self.root_states[:, 7:13]
        self.last_rigid_state[:] = self.rigid_state[:]
        self.last_torques[:] = self.torques[:]

    def check_termination(self):
        super().check_termination()
        # Attach Stage 2 force, admittance, and gripper diagnostics to capture
        self.capture['f_ext_world'] = self.current_f_ext_world.detach().clone()
        self.capture['f_ext_local'] = self.current_f_ext_local.detach().clone()
        self.capture['applied_f_ext_local'] = self.applied_f_ext_local.detach().clone()
        self.capture['f_cmd_local'] = self.current_f_cmd_local.detach().clone()
        self.capture['ee_target_hybrid'] = self.ee_target_hybrid.detach().clone()
        self.capture['ee_target_world'] = self.ee_target_world.detach().clone()
        self.capture['admittance_delta_hybrid'] = self.admittance_delta_hybrid.detach().clone()
        self.capture['gripper_q'] = self.dof_pos[:, self.gi:self.gi + 1].detach().clone()
        self.capture['gripper_dq'] = self.dof_vel[:, self.gi:self.gi + 1].detach().clone()
        self.capture['gripper_target'] = self.gripper_target.detach().clone()

    def compute_observations(self):
        ang_vel_obs = self.base_ang_vel * self.obs_scales.ang_vel                  # 3
        grav_obs = self.projected_gravity                                          # 3
        q_rel = (self.dof_pos - self.default_dof_pos)[:, self.pi]                  # 18
        dq_obs = self.dof_vel[:, self.ai] * self.obs_scales.dof_vel                # 22
        last_act = self.raw_actions                                                # 22
        vel_cmd = self.commands[:, :3]                                             # 3
        ee_quat_cmd = _canonical_posw_quat(self.ee_goal_orn_local_quat)            # 4 (xyzw, qw>=0)
        ee_cmd = torch.cat((self.ee_goal_hybrid, ee_quat_cmd), dim=1)              # 7
        f_cmd_obs = self.current_f_cmd_local * self.obs_scales.ee_force            # 3
        q_g = self.dof_pos[:, self.gi:self.gi + 1]                                 # 1
        dq_g = self.dof_vel[:, self.gi:self.gi + 1] * self.obs_scales.dof_vel      # 1
        q_g_cmd = self.gripper_target                                              # 1
        grip_clean = torch.cat((q_g, dq_g, q_g_cmd), dim=1)                        # 3

        policy_clean = torch.cat((
            ang_vel_obs, grav_obs, q_rel, dq_obs, last_act, vel_cmd, ee_cmd, f_cmd_obs, grip_clean
        ), dim=1)
        assert policy_clean.shape[1] == 84

        if self.add_noise:
            unoise = (torch.rand_like(policy_clean) * 2.0 - 1.0) * self.noise_scale_vec
            policy_obs = policy_clean + unoise
        else:
            policy_obs = policy_clean

        # Pure proprioception 71D for Estimator (STRICTLY zero velocity/pose/force commands!)
        # [0:68] = ang_vel(3), grav(3), q_rel(18), dq(22), last_act(22); [81:84] = grip(3)
        proprio_obs = torch.cat((policy_obs[:, :68], policy_obs[:, 81:84]), dim=1)
        assert proprio_obs.shape[1] == 71

        reset_mask = self._just_reset_mask
        if bool((~reset_mask).any()):
            keep = ~reset_mask
            self.actor_obs_history[keep, :-1, :] = self.actor_obs_history[keep, 1:, :].clone()
            self.actor_obs_history[keep, -1, :] = policy_obs[keep]
            self.proprio_obs_history[keep, :-1, :] = self.proprio_obs_history[keep, 1:, :].clone()
            self.proprio_obs_history[keep, -1, :] = proprio_obs[keep]
        if bool(reset_mask.any()):
            self.actor_obs_history[reset_mask] = policy_obs[reset_mask].unsqueeze(1).expand(-1, self.actor_frame_stack, -1)
            self.proprio_obs_history[reset_mask] = proprio_obs[reset_mask].unsqueeze(1).expand(-1, self.proprio_frame_stack, -1)
            self._just_reset_mask.zero_()

        self.actor_obs_buf = self.actor_obs_history.reshape(self.num_envs, self.num_actor_obs).clone()
        self.proprio_history_buf = self.proprio_obs_history.reshape(self.num_envs, self.num_proprio_history).clone()
        self.obs_buf = self.actor_obs_buf

        # Causal 6D estimator supervision target: [base_lin_vel * 2.0, applied_F_ee_local * 0.02]
        lin_vel_obs = self.base_lin_vel * self.obs_scales.lin_vel
        f_ext_applied_obs = self.applied_f_ext_local * self.obs_scales.ee_force
        self.estimator_target_buf = torch.cat((lin_vel_obs, f_ext_applied_obs), dim=1)

        # 131D noiseless Privileged Critic observation
        torques_obs = self.torques[:, self.ai].clamp(-100.0, 100.0) * self.obs_scales.torque  # 22
        feet_contact = (
            torch.norm(self.contact_forces[:, self.wheel_body_fr_fl_rr_rl_indices, :], dim=-1) > 1.0
        ).float().clamp(0.0, 1.0) * 0.1                                                        # 4
        f_ext_curr_obs = self.current_f_ext_local * self.obs_scales.ee_force                   # 3
        mean_mass_delta = self.body_mass_scale_delta.mean(dim=1, keepdim=True)                 # 1

        critic_obs = torch.cat((
            lin_vel_obs,                  # 3
            ang_vel_obs,                  # 3
            grav_obs,                     # 3
            vel_cmd,                      # 3
            ee_cmd,                       # 7
            q_rel,                        # 18
            dq_obs,                       # 22
            last_act,                     # 22
            torques_obs,                  # 22
            feet_contact,                 # 4
            self.ee_rel_link0_pose,       # 7   (= 114D Stage 1 base)
            f_ext_curr_obs,               # 3
            f_cmd_obs,                    # 3
            self.admittance_delta_hybrid, # 3
            grip_clean,                   # 3
            self.env_frictions,           # 1
            self.base_com_offset,         # 3
            mean_mass_delta,              # 1   (= +17D -> 131D)
        ), dim=1)
        assert critic_obs.shape[1] == 131, (critic_obs.shape[1], 131)
        self.privileged_obs_buf = critic_obs

    # ---- Stage 2 reward overrides (preserving all 30 verified Stage 1 terms & weights) ----
    def _ee_pos_sq_err(self):
        return (self.ee_pos_hybrid - self.ee_target_hybrid).square().sum(dim=1)

    def _reward_low_speed_wheel_target(self):
        # Horizontal external force exemption: strictly 1.0 at F_ext=0, smoothly relaxes under horizontal push/pull
        f_xy = torch.norm(self.current_f_ext_world[:, :2], dim=1)
        scale_n = float(self.cfg.commands.parked_wheel_force_exempt_scale_n)
        exempt = torch.exp(-f_xy / scale_n)
        return self._low_speed_wheel_gate() * exempt * self.wheel_targets.square().sum(dim=1)
