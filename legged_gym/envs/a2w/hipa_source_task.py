"""100% 1:1 source-parity Hip-A task (a2w_wbc- 5d1555f) inside Isaac Gym 1.0rc3.

Strictly removes all extra Stage 1 additions (base_height_floor, collision, estimator bypass,
spherical EE clamp, outer clip_actions, log_std clamp, force/gripper obs) and fixes all
implementation discrepancies (link0-frame delta_b rotation in _resample_ee_goal, 4-group
independent DelayedPD ring buffer, rigid-body inertia randomization, replace_cylinder_with_capsule=False,
reset last_action zeroing without post-step overwrite).
"""
import os
from pathlib import Path

from legged_gym.envs.a2w.full_task import *  # noqa: F401,F403
from legged_gym.envs.a2w.full_task import A2WFullTask
from legged_gym.envs.a2w.hipa_source_config import (
    SOURCE_ACTIVE_JOINTS,
    SOURCE_ACTUATOR_GROUPS,
    SOURCE_ARMS,
    SOURCE_LEGS,
    SOURCE_POSITION_JOINTS,
    SOURCE_WHEELS,
)
from legged_gym.robots.a2wz1_support import air_steps, base_ground_height, wheel_gap_lower


def _canonical_posw_quat(q):
    """Ensure xyzw quaternion has qw >= 0."""
    return q * torch.where(q[:, 3:4] < 0.0, -1.0, 1.0)


def compute_pointing_euler_in_link0(link0_pos_w, link0_quat_w, px, py, pz):
    """Exact port of a2w_wbc- pose-command-wbc.py:158-174 (rotates delta_w into tilted link0 frame)."""
    n = px.shape[0]
    pos_b = torch.zeros((n, 3), dtype=px.dtype, device=px.device)
    pos_b[:, 0] = px
    pos_b[:, 1] = py
    target_pos_w = link0_pos_w + quat_apply(link0_quat_w, pos_b)
    target_pos_w[:, 2] = pz
    delta_w = target_pos_w - link0_pos_w
    delta_b = quat_rotate_inverse(link0_quat_w, delta_w)
    dist_xy = torch.sqrt(delta_b[:, 0] ** 2 + delta_b[:, 1] ** 2).clamp(min=1e-6)
    pitch_dir = -torch.atan2(delta_b[:, 2], dist_xy)
    yaw_dir = torch.atan2(delta_b[:, 1], delta_b[:, 0])
    return pitch_dir, yaw_dir, target_pos_w, delta_b


class A2WHipASourceTask(A2WFullTask):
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

    def _create_ground_plane(self):
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        plane_params.static_friction = float(self.cfg.terrain.static_friction)
        plane_params.dynamic_friction = float(self.cfg.terrain.dynamic_friction)
        plane_params.restitution = float(self.cfg.terrain.restitution)
        shape_probe = gymapi.RigidShapeProperties()
        self.physics_material_audit = {
            'plane_static_friction': plane_params.static_friction,
            'plane_dynamic_friction': plane_params.dynamic_friction,
            'plane_restitution': plane_params.restitution,
            'shape_has_friction_mode': hasattr(shape_probe, 'friction_mode'),
            'shape_has_restitution_mode': hasattr(shape_probe, 'restitution_mode'),
            'plane_has_friction_mode': hasattr(plane_params, 'friction_mode'),
            'shape_attrs': [a for a in dir(shape_probe) if not a.startswith('_')],
        }
        self.gym.add_ground(self.sim, plane_params)

    def _map_joints(self):
        assert len(self.dof_names) == 22, f'Expected 22 active DOFs (fixed gripper), got {len(self.dof_names)}: {self.dof_names}'
        assert set(self.dof_names) == set(SOURCE_ACTIVE_JOINTS), f'DOF mismatch: {set(self.dof_names) ^ set(SOURCE_ACTIVE_JOINTS)}'
        self.ai = torch.tensor([self.dof_names.index(n) for n in SOURCE_ACTIVE_JOINTS], dtype=torch.long, device=self.device)
        self.li = self.ai[:12]       # FR, FL, RR, RL x (hip, thigh, calf)
        self.ari = self.ai[12:18]    # joint1..joint6
        self.wi = self.ai[18:22]     # FR, FL, RR, RL wheels
        self.pi = self.ai[:18]       # 12 legs + 6 arm (POSITION_JOINTS)
        self.gi = None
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
        assert covered == set(range(22))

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
            else:
                raise ValueError(f'Unexpected DOF: {n}')
            props['effort'][i] = effort
            props['velocity'][i] = vel
        if env_id == 0:
            self.hard_lower = torch.tensor(props['lower'].copy(), device=self.device)
            self.hard_upper = torch.tensor(props['upper'].copy(), device=self.device)
        return super(A2WFullTask, self)._process_dof_props(props, env_id)

    def _process_rigid_shape_props(self, props, env_id):
        if env_id == 0:
            num_buckets = int(getattr(self.cfg.domain_rand, 'material_num_buckets', 64))
            if self.cfg.domain_rand.randomize_friction:
                fr = self.cfg.domain_rand.friction_range
                fb = torch_rand_float(fr[0], fr[1], (num_buckets, 1), device='cpu')
                f_ids = torch.randint(0, num_buckets, (self.num_envs, 1))
                self.friction_coeffs = fb[f_ids]
            else:
                self.friction_coeffs = torch.ones([self.num_envs, 1, 1])
            if getattr(self.cfg.domain_rand, 'randomize_restitution', True):
                rr = self.cfg.domain_rand.restitution_range
                rb = torch_rand_float(rr[0], rr[1], (num_buckets, 1), device='cpu')
                r_ids = torch.randint(0, num_buckets, (self.num_envs, 1))
                self.restitution_coeffs = rb[r_ids]
            else:
                self.restitution_coeffs = torch.zeros([self.num_envs, 1, 1])

        f_val = float(self.friction_coeffs[env_id].reshape(-1)[0])
        r_val = float(self.restitution_coeffs[env_id].reshape(-1)[0])
        for s in range(len(props)):
            props[s].friction = f_val
            props[s].restitution = r_val
        self.env_frictions[env_id] = f_val
        return props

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

    def _scale_body_inertia_props(self, props):
        n_bodies = len(props)
        inertia_scales = np.ones(n_bodies, dtype=np.float32)
        if getattr(self.cfg.domain_rand, 'randomize_all_body_inertia', True):
            lo, hi = self.cfg.domain_rand.inertia_scale_range
            for idx in range(n_bodies):
                if float(props[idx].mass) > 0.0:
                    sc = float(np.random.uniform(lo, hi))
                    inertia_scales[idx] = sc
                    inert = props[idx].inertia
                    for row_attr in ('x', 'y', 'z'):
                        vec = getattr(inert, row_attr)
                        vec.x = float(vec.x) * sc
                        vec.y = float(vec.y) * sc
                        vec.z = float(vec.z) * sc
        return props, inertia_scales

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
            # First recompute inertia from scaled masses, then apply independent [0.8, 1.2] inertia scale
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
        # Explicit FR, FL, RR, RL wheel body handles matching SOURCE_WHEELS order for Critic contact obs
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

    def _get_noise_scale_vec(self, cfg):
        # Uniform Unoise half-widths over 78D scaled policy_obs
        noise_vec = torch.zeros(self.cfg.env.num_single_obs, device=self.device)
        self.add_noise = bool(self.cfg.noise.add_noise)
        lv = float(self.cfg.noise.noise_level)
        noise_vec[0:3] = float(self.cfg.noise.unoise_ang_vel) * lv
        noise_vec[3:6] = float(self.cfg.noise.unoise_gravity) * lv
        noise_vec[6:24] = float(self.cfg.noise.unoise_dof_pos) * lv
        noise_vec[24:46] = float(self.cfg.noise.unoise_dof_vel) * lv
        # [46:78]: last_action (22), vel_cmd (3), ee_pose_cmd (7) -> noiseless
        return noise_vec

    def _init_buffers(self):
        super()._init_buffers()
        # Clean 22-DOF slices (avoid base class [:-0] empty slice when num_gripper_joints == 0)
        self.dof_pos_wo_gripper = self.dof_pos
        self.dof_vel_wo_gripper = self.dof_vel
        self.default_dof_pos_wo_gripper = self.default_dof_pos
        self.dof_wo_gripper_names = list(self.dof_names)

        self.kp_scale = torch.ones((self.num_envs, self.num_dofs), device=self.device)
        self.kd_scale = torch.ones((self.num_envs, self.num_dofs), device=self.device)

        # 4-group independent DelayedPD physics-substep ring buffer (length max_delay + 1 = 5)
        self.max_delay_substeps = int(getattr(self.cfg.env, 'action_delay_substeps_max', 4))
        self.dof_delay_substeps = torch.zeros((self.num_envs, self.num_dofs), dtype=torch.long, device=self.device)
        self.delay_buf = self.default_dof_pos.unsqueeze(0).repeat(self.max_delay_substeps + 1, self.num_envs, 1).clone()
        self.raw_actions = torch.zeros((self.num_envs, self.num_actions), device=self.device)
        self.actions = torch.zeros((self.num_envs, self.num_actions), device=self.device)
        self.last_actions = torch.zeros((self.num_envs, self.num_actions), device=self.device)
        self.last_last_actions = torch.zeros((self.num_envs, self.num_actions), device=self.device)

        # Actor (234D = 3 x 78D) & Critic (114D) buffers
        self.num_single_policy_obs = int(self.cfg.env.num_single_obs)  # 78
        self.actor_frame_stack = int(self.cfg.env.frame_stack)         # 3
        self.num_actor_obs = self.num_single_policy_obs * self.actor_frame_stack  # 234
        self.actor_obs_history = torch.zeros(
            (self.num_envs, self.actor_frame_stack, self.num_single_policy_obs), device=self.device
        )
        self.actor_obs_buf = torch.zeros((self.num_envs, self.num_actor_obs), device=self.device)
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
        self.ee_raw_world = torch.zeros((self.num_envs, 3), device=self.device)
        self.wheel_targets = torch.zeros((self.num_envs, 4), device=self.device)
        self.non_wheel_contact_count = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._randomize_pd_and_delay(torch.arange(self.num_envs, device=self.device))

    def set_command_override_fn(self, fn):
        self.command_override_fn = fn
        self.eval_step_index = 0

    def reset_all_and_fill_obs(self):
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
            'actor_obs': self.actor_obs_buf.clone(),
            'critic_obs': self.privileged_obs_buf.clone(),
        }

    def _randomize_pd_and_delay(self, env_ids):
        if len(env_ids) == 0:
            return
        if getattr(self.cfg.domain_rand, 'randomize_pd_gains', False):
            lo, hi = self.cfg.domain_rand.pd_gain_scale_range
            self.kp_scale[env_ids] = torch_rand_float(lo, hi, (len(env_ids), self.num_dofs), device=self.device)
            self.kd_scale[env_ids] = torch_rand_float(lo, hi, (len(env_ids), self.num_dofs), device=self.device)
        else:
            self.kp_scale[env_ids] = 1.0
            self.kd_scale[env_ids] = 1.0

        if getattr(self.cfg.domain_rand, 'randomize_action_delay', False):
            hi_excl = self.max_delay_substeps + 1
            for g_idx in self.delay_group_indices.values():
                d_g = torch.randint(0, hi_excl, (len(env_ids), 1), device=self.device)
                self.dof_delay_substeps[env_ids[:, None], g_idx[None, :]] = d_g
        else:
            self.dof_delay_substeps[env_ids] = 0

    def _reset_dofs(self, env_ids):
        # Aligned with a2w_wbc-: default_dof_pos * Uniform(0.5, 1.5), vel = 0
        self.dof_pos[env_ids] = self.default_dof_pos * torch_rand_float(0.5, 1.5, (len(env_ids), self.num_dofs), device=self.device)
        self.dof_pos[env_ids] = torch.max(torch.min(self.dof_pos[env_ids], self.hard_upper), self.hard_lower)
        self.dof_vel[env_ids] = 0.0
        idx = env_ids.to(torch.int32)
        self.gym.set_dof_state_tensor_indexed(self.sim, gymtorch.unwrap_tensor(self.dof_state), gymtorch.unwrap_tensor(idx), len(idx))

    def _compute_desired_targets(self, raw_actions):
        """Compute un-delayed desired DOF targets from 22D raw_actions [12 LEGS, 6 ARM, 4 WHEELS]."""
        desired = torch.zeros((self.num_envs, self.num_dofs), dtype=torch.float32, device=self.device)
        pos_lim = float(self.cfg.control.pos_target_limit)
        w_lim = float(self.cfg.control.wheel_target_limit)
        q_target = (self.default_dof_pos[:, self.pi] + float(self.cfg.control.action_scale) * raw_actions[:, :18]).clamp(-pos_lim, pos_lim)
        v_target = (float(self.cfg.control.wheel_scale) * raw_actions[:, 18:22]).clamp(-w_lim, w_lim)
        desired[:, self.pi] = q_target
        desired[:, self.wi] = v_target
        return desired, v_target

    def _compute_torques(self, desired_targets):
        """Apply 4-group independent substep delay ring buffer and compute PD actuator torques."""
        self.pre_substep_dof_vel = self.dof_vel.clone()
        # Shift length-5 substep ring buffer and insert newest target at slot 0
        self.delay_buf[1:] = self.delay_buf[:-1].clone()
        self.delay_buf[0] = desired_targets
        eff_target = self.delay_buf.gather(0, self.dof_delay_substeps.unsqueeze(0)).squeeze(0)

        kp = self.p_gains * self.kp_scale
        kd = self.d_gains * self.kd_scale
        tau = torch.zeros_like(self.dof_pos)
        tau[:, self.pi] = kp[:, self.pi] * (eff_target[:, self.pi] - self.dof_pos[:, self.pi]) - kd[:, self.pi] * self.dof_vel[:, self.pi]
        tau[:, self.wi] = kd[:, self.wi] * (eff_target[:, self.wi] - self.dof_vel[:, self.wi])
        return torch.clip(tau, -self.torque_limits, self.torque_limits)

    def step(self, actions):
        # Strictly NO outer clip_actions (raw_actions == actions)
        raw = actions.detach().to(self.device)
        self.raw_actions = raw.clone()
        self.actions = raw.clone()

        if not self.headless:
            self.render()

        desired_targets, wheel_targets = self._compute_desired_targets(self.raw_actions)
        self.wheel_targets = wheel_targets

        for _ in range(self.cfg.control.decimation):
            self.torques = self._compute_torques(desired_targets)
            self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(self.torques))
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
        if self.cfg.env.send_timeouts:
            self.extras['time_outs'] = self.time_out_buf.clone()
        self.compute_reward()

        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        self.reset_idx(env_ids)

        if self.command_override_fn is not None:
            self.eval_step_index += 1
            self.command_override_fn(self, self.eval_step_index)
            self.update_curr_ee_goal(allow_resample=False)
        elif len(env_ids) > 0:
            self.update_curr_ee_goal(allow_resample=False)

        # Note: reset_idx(env_ids) ALREADY zeroed self.raw_actions[env_ids], self.actions[env_ids],
        # and self.last_actions[env_ids]. Therefore compute_observations() observes last_action==0 for reset envs,
        # and copying raw_actions -> last_actions below preserves 0.0 for reset envs (zero leakage!).
        self.compute_observations()

        self.last_last_actions[:] = self.last_actions.clone()
        self.last_actions[:] = self.raw_actions[:]
        self.last_dof_vel[:] = self.dof_vel[:]
        self.last_root_vel[:] = self.root_states[:, 7:13]
        self.last_rigid_state[:] = self.rigid_state[:]
        self.last_torques[:] = self.torques[:]

    def _get_link0_pose(self):
        state = self.rigid_state.view(self.num_envs, self.num_bodies, 13)
        pos = state[:, self.link0_idx, 0:3]
        quat = state[:, self.link0_idx, 3:7]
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
        # Original a2w_wbc- box [0.10, 0.85] x [-0.35, 0.35] x [0.10, 1.00], NO spherical clamp
        px = torch_rand_float(cfg_ee.pos_x_range[0], cfg_ee.pos_x_range[1], (n, 1), device=self.device).squeeze(1)
        py = torch_rand_float(cfg_ee.pos_y_range[0], cfg_ee.pos_y_range[1], (n, 1), device=self.device).squeeze(1)
        pz = torch_rand_float(cfg_ee.pos_z_range[0], cfg_ee.pos_z_range[1], (n, 1), device=self.device).squeeze(1)

        self.ee_goal_hybrid[env_ids, 0] = px
        self.ee_goal_hybrid[env_ids, 1] = py
        self.ee_goal_hybrid[env_ids, 2] = pz

        if is_init:
            # Analytical post-reset link0 pose from reset root_states (upright yaw-only quat)
            l0_quat = self.root_states[env_ids, 3:7]
            l0_pos = self.root_states[env_ids, :3] + quat_apply(l0_quat, self.link0_offset.unsqueeze(0).expand(n, 3))
        else:
            all_pos, all_quat = self._get_link0_pose()
            l0_pos = all_pos[env_ids]
            l0_quat = all_quat[env_ids]

        # Exact pose-command-wbc.py:158-186 pointing orientation in tilted link0 frame
        pitch_dir, yaw_dir, _, _ = compute_pointing_euler_in_link0(l0_pos, l0_quat, px, py, pz)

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
        pos_b = torch.zeros((self.num_envs, 3), device=self.device)
        pos_b[:, 0] = self.ee_goal_hybrid[:, 0]
        pos_b[:, 1] = self.ee_goal_hybrid[:, 1]
        p_raw_w = link0_pos_w + quat_apply(link0_quat_w, pos_b)
        p_raw_w[:, 2] = self.ee_goal_hybrid[:, 2]
        self.ee_raw_world = p_raw_w
        self.curr_ee_goal_cart_world = p_raw_w

        self.ee_goal_orn_local_quat = _canonical_posw_quat(self.ee_goal_orn_local_quat)
        # Aligned with rewards.py:108: des_quat_w = quat_mul(root_quat_w, des_quat_b)
        self.ee_goal_orn_quat = quat_mul(self.base_quat, self.ee_goal_orn_local_quat)

        ee_l0 = quat_rotate_inverse(link0_quat_w, self.ee_pos - link0_pos_w)
        ee_q_l0 = _canonical_posw_quat(quat_mul(quat_conjugate(link0_quat_w), self.ee_orn))
        self.ee_pos_hybrid = torch.stack((ee_l0[:, 0], ee_l0[:, 1], self.ee_pos[:, 2]), dim=1)
        self.ee_rel_link0_pose = torch.cat((ee_l0, ee_q_l0), dim=1)

    def reset_idx(self, env_ids):
        if len(env_ids) == 0:
            return
        self._randomize_pd_and_delay(env_ids)
        super().reset_idx(env_ids)
        # Reset delay buffer to post-reset targets (default_q for pos DOFs, 0.0 for wheels)
        self.delay_buf[:, env_ids, :] = self.default_dof_pos.unsqueeze(0)
        # Zero ALL action history buffers for reset envs (fixes Stage 1 reset leakage bug)
        self.raw_actions[env_ids] = 0.0
        self.actions[env_ids] = 0.0
        self.last_actions[env_ids] = 0.0
        self.last_last_actions[env_ids] = 0.0
        self.wheel_targets[env_ids] = 0.0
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

        self._just_reset_mask[env_ids] = True

    def check_termination(self):
        term_forces = torch.norm(self.contact_forces[:, self.termination_contact_indices, :], dim=-1)
        base_contact = torch.any(term_forces > 0.5, dim=1)
        tilt_rad = torch.acos((-self.projected_gravity[:, 2]).clamp(-1.0, 1.0))
        bad_ori = tilt_rad > 1.0
        self.time_out_buf = self.episode_length_buf > self.max_episode_length
        self.reset_buf = base_contact | bad_ori | self.time_out_buf
        self.base_contact_buf = base_contact
        self.bad_orientation_buf = bad_ori

        # Pure diagnostic (NOT used in rewards)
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
            target_hybrid=self.ee_goal_hybrid,
            target_quat=self.ee_goal_orn_quat,
            link0_pos=link0_pos_w,
            link0_quat=link0_quat_w,
            commands=self.commands,
            base_lin_vel=self.base_lin_vel,
            base_ang_vel=self.base_ang_vel,
            q=self.dof_pos,
            dq=self.dof_vel,
            torques=self.torques,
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
        # 78D clean single-step Actor observation (exact a2w_wbc- order)
        ang_vel_obs = self.base_ang_vel * self.obs_scales.ang_vel          # 3
        grav_obs = self.projected_gravity                                  # 3
        q_rel = (self.dof_pos - self.default_dof_pos)[:, self.pi]          # 18 (12 LEGS + 6 ARM)
        dq_obs = self.dof_vel[:, self.ai] * self.obs_scales.dof_vel        # 22 (12 LEGS + 6 ARM + 4 WHEELS)
        last_act = self.raw_actions                                        # 22 (unclipped raw_actions)
        vel_cmd = self.commands[:, :3]                                     # 3
        ee_quat_cmd = _canonical_posw_quat(self.ee_goal_orn_local_quat)    # 4 (xyzw, qw >= 0)
        ee_cmd = torch.cat((self.ee_goal_hybrid, ee_quat_cmd), dim=1)      # 7

        policy_clean = torch.cat((
            ang_vel_obs, grav_obs, q_rel, dq_obs, last_act, vel_cmd, ee_cmd
        ), dim=1)
        assert policy_clean.shape[1] == 78

        if self.add_noise:
            unoise = (torch.rand_like(policy_clean) * 2.0 - 1.0) * self.noise_scale_vec
            policy_obs = policy_clean + unoise
        else:
            policy_obs = policy_clean

        reset_mask = self._just_reset_mask
        if bool((~reset_mask).any()):
            keep = ~reset_mask
            self.actor_obs_history[keep, :-1, :] = self.actor_obs_history[keep, 1:, :].clone()
            self.actor_obs_history[keep, -1, :] = policy_obs[keep]
        if bool(reset_mask.any()):
            self.actor_obs_history[reset_mask] = policy_obs[reset_mask].unsqueeze(1).expand(-1, self.actor_frame_stack, -1)
            self._just_reset_mask.zero_()

        self.actor_obs_buf = self.actor_obs_history.reshape(self.num_envs, self.num_actor_obs).clone()
        self.obs_buf = self.actor_obs_buf

        # 114D single-frame noiseless Critic observation (exact a2w_wbc- order, no DR params)
        lin_vel_obs = self.base_lin_vel * self.obs_scales.lin_vel          # 3
        torques_obs = self.torques[:, self.ai].clamp(-100.0, 100.0) * self.obs_scales.torque  # 22
        feet_contact = (
            torch.norm(self.contact_forces[:, self.wheel_body_fr_fl_rr_rl_indices, :], dim=-1) > 1.0
        ).float().clamp(0.0, 1.0) * 0.1                                    # 4 (FR, FL, RR, RL)

        critic_obs = torch.cat((
            lin_vel_obs,             # 3
            ang_vel_obs,             # 3
            grav_obs,                # 3
            vel_cmd,                 # 3
            ee_cmd,                  # 7
            q_rel,                   # 18
            dq_obs,                  # 22
            last_act,                # 22
            torques_obs,             # 22
            feet_contact,            # 4
            self.ee_rel_link0_pose,  # 7
        ), dim=1)
        assert critic_obs.shape[1] == 114, (critic_obs.shape[1], 114)
        self.privileged_obs_buf = critic_obs

    # ---- Exact 28 active source-repo Hip-A reward functions ----
    def _ee_pos_sq_err(self):
        return (self.ee_pos_hybrid - self.ee_goal_hybrid).square().sum(dim=1)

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
        return torch.exp(-(self.root_states[:, 2] - self.cfg.rewards.base_height_target).abs() / self.cfg.rewards.base_height_sigma)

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
        # Strictly NO force exemption (1:1 source parity)
        return self._low_speed_wheel_gate() * self.wheel_targets.square().sum(dim=1)

    def _reward_action_rate(self):
        # Based on unclipped raw_actions diff
        return (self.raw_actions - self.last_actions).square().sum(dim=1)

    def _reward_torques_arm(self):
        return self.torques[:, self.ari].square().sum(dim=1)

    def _reward_dof_acc_arm(self):
        return ((self.pre_substep_dof_vel[:, self.ari] - self.dof_vel[:, self.ari]) / self.sim_params.dt).square().sum(dim=1)

    def _reward_dof_pos_limits(self):
        q = self.dof_pos[:, self.pi]
        mid = 0.5 * (self.hard_lower[self.pi] + self.hard_upper[self.pi])
        half = 0.5 * (self.hard_upper[self.pi] - self.hard_lower[self.pi]) * self.cfg.rewards.soft_dof_pos_limit
        return ((mid - half - q).clamp(min=0.0) + (q - (mid + half)).clamp(min=0.0)).sum(dim=1)
