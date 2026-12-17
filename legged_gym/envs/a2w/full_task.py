"""Full original task via inheritance; explicit robot-specific overrides only."""
from pathlib import Path
from legged_gym.envs.b2.legged_robot_b2z1_pos_force import *
from .full_task_config import LEGS,WHEELS,ARMS,ACTION_NAMES
from types import SimpleNamespace
import xml.etree.ElementTree as ET
from legged_gym.robots.a2wz1_wheel_pose import AXLE_PAIRS, WHEEL_NAMES, pose_components, pose_gate
from legged_gym.robots.a2wz1_support import (
    air_steps, base_ground_height, height_score, sustained_air_cost,
    wheel_gap_lower, wheel_vertex_table,
)

class A2WFullTask(LeggedRobot_b2z1_pos_force):
    def create_sim(self):
        if os.environ.get("UNIFP_MODE")=="sequence":
            self.graphics_device_id=int(os.environ.get("UNIFP_GRAPHICS_DEVICE_ID","0"))
        if self.cfg.terrain.mesh_type == "plane":
            self.up_axis_idx = 2
            self.sim = self.gym.create_sim(self.sim_device_id, self.graphics_device_id, self.physics_engine, self.sim_params)
            self.terrain = None
            self.height_samples = None
            self._create_ground_plane()
            self._create_envs()
        else:
            super().create_sim()

    def _get_env_origins(self):
        if self.cfg.terrain.mesh_type == "plane":
            self.custom_origins = False
            self.env_origins = torch.zeros(self.num_envs, 3, device=self.device, requires_grad=False)
            num_cols = int(np.floor(np.sqrt(self.num_envs)))
            num_rows = int(np.ceil(self.num_envs / num_cols))
            xx, yy = torch.meshgrid(torch.arange(num_rows), torch.arange(num_cols))
            spacing = self.cfg.env.env_spacing
            self.env_origins[:, 0] = spacing * xx.flatten()[:self.num_envs].to(self.device)
            self.env_origins[:, 1] = spacing * yy.flatten()[:self.num_envs].to(self.device)
            self.env_origins[:, 2] = 0.0
        else:
            super()._get_env_origins()

    def _reset_root_states(self, env_ids):
        if self.cfg.terrain.mesh_type != "plane" and not getattr(self.cfg.init_state, "zero_init_vel", False):
            return super()._reset_root_states(env_ids)
        self.root_states[env_ids] = self.base_init_state
        self.root_states[env_ids, :3] += self.env_origins[env_ids]
        perturb = float(getattr(self.cfg.init_state, "origin_perturb_range", 0.5))
        if perturb > 0.0:
            self.root_states[env_ids, :2] += torch_rand_float(-perturb, perturb, (len(env_ids), 2), device=self.device)
        rand_yaw = self.cfg.init_state.rand_yaw_range * torch_rand_float(-1.0, 1.0, (len(env_ids), 1), device=self.device).squeeze(1)
        quat = quat_from_euler_xyz(0 * rand_yaw, 0 * rand_yaw, rand_yaw)
        self.root_states[env_ids, 3:7] = quat[:, :]
        self.root_states[env_ids, 7:13] = 0.0
        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.root_states),
            gymtorch.unwrap_tensor(env_ids_int32),
            len(env_ids_int32),
        )

    def _post_physics_step_callback(self):
        env_ids = (self.episode_length_buf % int(self.cfg.commands.resampling_time / self.dt) == 0).nonzero(as_tuple=False).flatten()
        self._resample_commands(env_ids)
        self._randomize_dof_props(env_ids)
        self._step_contact_targets()
        if (
            self.cfg.domain_rand.push_robots
            and float(self.cfg.domain_rand.max_push_vel_xy) > 0.0
            and (self.common_step_counter % self.cfg.domain_rand.push_interval == 0)
        ):
            self._push_robots()

    def _resample_commands(self, env_ids):
        if not getattr(self.cfg.commands, "wheel_legged_mixture", False):
            return super()._resample_commands(env_ids)
        if self.cfg.env.teleop_mode or len(env_ids) == 0:
            return
        n = len(env_ids)
        mode_u = torch.rand(n, dtype=torch.float, device=self.device)
        cmds = torch.zeros((n, 3), dtype=torch.float, device=self.device)
        # 20% exact zero stop: mode_u < 0.20 (already zero)
        # 20% low-speed straight rolling: 0.20 <= mode_u < 0.40
        low_mask = (mode_u >= 0.20) & (mode_u < 0.40)
        n_low = int(low_mask.sum().item())
        if n_low > 0:
            cmds[low_mask, 0] = torch_rand_float(-0.10, 0.10, (n_low, 1), device=self.device).squeeze(1)
        # 60% normal rolling: mode_u >= 0.40, resample outside |vx|,|vy|,|yaw| < 0.10 box
        norm_mask = mode_u >= 0.40
        n_norm = int(norm_mask.sum().item())
        if n_norm > 0:
            vx_lo, vx_hi = self.command_ranges["lin_vel_x"]
            vy_lo, vy_hi = self.command_ranges["lin_vel_y"]
            yaw_lo, yaw_hi = self.command_ranges["ang_vel_yaw"]
            norm_cmds = torch.zeros((n_norm, 3), dtype=torch.float, device=self.device)
            need = torch.ones(n_norm, dtype=torch.bool, device=self.device)
            for _ in range(20):
                k = int(need.sum().item())
                if k == 0:
                    break
                vx = torch_rand_float(vx_lo, vx_hi, (k, 1), device=self.device).squeeze(1)
                vy = torch_rand_float(vy_lo, vy_hi, (k, 1), device=self.device).squeeze(1)
                yaw = torch_rand_float(yaw_lo, yaw_hi, (k, 1), device=self.device).squeeze(1)
                norm_cmds[need, 0] = vx
                norm_cmds[need, 1] = vy
                norm_cmds[need, 2] = yaw
                inside_box = (norm_cmds[:, 0].abs() < 0.10) & (norm_cmds[:, 1].abs() < 0.10) & (norm_cmds[:, 2].abs() < 0.10)
                need = inside_box
            if bool(need.any()):
                k = int(need.sum().item())
                sign = torch.where(torch.rand(k, device=self.device) < 0.5, -1.0, 1.0)
                norm_cmds[need, 0] = sign * min(0.10, max(abs(vx_lo), abs(vx_hi)))
            cmds[norm_mask] = norm_cmds
        self.commands[env_ids, :3] = cmds

    def apply_curriculum_state(self, state):
        for axis, bounds in state["command_ranges"].items():
            self.command_ranges[axis] = [float(bounds[0]), float(bounds[1])]
        for key, bounds in state["goal_ee_ranges"].items():
            self.goal_ee_ranges[key] = [float(bounds[0]), float(bounds[1])]
        self.cfg.domain_rand.push_robots = bool(state["push_robots"])
        self.cfg.domain_rand.max_push_vel_xy = float(state["max_push_vel_xy"])
        t0, t1 = state["ee_traj_time"]
        h0, h1 = state["ee_hold_time"]
        self.traj_timesteps = (t0 + self._ee_traj_u * (t1 - t0)) / self.dt
        self.traj_total_timesteps = self.traj_timesteps + (h0 + self._ee_hold_u * (h1 - h0)) / self.dt

    def _map_joints(self):
        assert len(self.dof_names)==23 and set(self.dof_names)==set(ACTION_NAMES+('jointGripper',))
        self.ai=torch.tensor([self.dof_names.index(n) for n in ACTION_NAMES],device=self.device)
        self.li=self.ai[:12];self.wi=self.ai[12:16];self.ari=self.ai[16:]
        self.pi=torch.cat((self.li,self.ari));self.gi=self.dof_names.index('jointGripper')

    def _process_dof_props(self,props,env_id):
        props=props.copy()
        for i,n in enumerate(self.dof_names):
            props['driveMode'][i]=gymapi.DOF_MODE_EFFORT
            props['stiffness'][i]=props['damping'][i]=0.
            props['armature'][i]=.01
            if n in WHEELS: effort,vel=20.,50.
            elif n in LEGS: effort,vel=(180.,14.6667) if 'calf' in n else (120.,22.)
            elif n in ARMS: effort,vel=(60. if n=='joint2' else 30.),10.
            else: continue
            props['effort'][i]=effort;props['velocity'][i]=vel
        if env_id==0:
            self.hard_lower=torch.tensor(props['lower'].copy(),device=self.device)
            self.hard_upper=torch.tensor(props['upper'].copy(),device=self.device)
        return super()._process_dof_props(props,env_id)

    def _create_envs(self):
        """ Creates environments:
             1. loads the robot URDF/MJCF asset,
             2. For each environment
                2.1 creates the environment, 
                2.2 calls DOF and Rigid shape properties callbacks,
                2.3 create actor with these properties and add them to the env
             3. Store indices of different bodies of the robot
        """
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

        # save body names from the asset
        body_names = self.gym.get_asset_rigid_body_names(robot_asset)
        self.body_names_to_idx = self.gym.get_asset_rigid_body_dict(robot_asset)
        self.dof_names = self.gym.get_asset_dof_names(robot_asset)
        self._map_joints()
        self.dof_wo_gripper_names = self.dof_names[:-self.cfg.env.num_gripper_joints]
        self.gripper_idx = self.body_names_to_idx[self.cfg.asset.gripper_name]
        self.robot_base_idx = [index for index, body_name in enumerate(body_names) if body_name == "base_link"][0]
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
        env_lower = gymapi.Vec3(0., 0., 0.)
        env_upper = gymapi.Vec3(0., 0., 0.)
        self.actor_handles = []
        self.envs = []
        self.env_frictions = torch.zeros(self.num_envs, 1, dtype=torch.float32, device=self.device)

        self.randomization_samples = []
        self.mass_params_tensor = torch.zeros(self.num_envs, 22, dtype=torch.float, device=self.device, requires_grad=False)
        
        for i in range(self.num_envs):

            # create env instance
            env_handle = self.gym.create_env(self.sim, env_lower, env_upper, int(np.sqrt(self.num_envs)))
            pos = self.env_origins[i].clone()
            init_perturb = float(getattr(self.cfg.init_state, "origin_perturb_range", 0.5)) if self.cfg.terrain.mesh_type == "plane" else 1.0
            pos[:2] += torch_rand_float(-init_perturb, init_perturb, (2,1), device=self.device).squeeze(1)
            start_pose.p = gymapi.Vec3(*pos)
                
            rigid_shape_props = self._process_rigid_shape_props(rigid_shape_props_asset, i)
            self.gym.set_asset_rigid_shape_properties(robot_asset, rigid_shape_props)
            actor_handle = self.gym.create_actor(env_handle, robot_asset, start_pose, self.cfg.asset.name, i, self.cfg.asset.self_collisions, 0)
            dof_props = self._process_dof_props(dof_props_asset, i)
            self.gym.set_actor_dof_properties(env_handle, actor_handle, dof_props)
            from legged_gym.robots.a2wz1_collision import apply_fixed_filters
            self.collision_filter_audit = apply_fixed_filters(self.gym,env_handle,actor_handle,asset_path,body_names)
            body_props = self.gym.get_actor_rigid_body_properties(env_handle, actor_handle)
            nominal_mass = [float(v.mass) for v in body_props]
            nominal_com = [float(getattr(body_props[self.robot_base_idx].com,k)) for k in ('x','y','z')]
            body_props, mass_params = self._process_rigid_body_props(body_props, i)
            self.gym.set_actor_rigid_body_properties(env_handle, actor_handle, body_props, recomputeInertia=True)

            actual = self.gym.get_actor_rigid_body_properties(env_handle, actor_handle)
            shapes = self.gym.get_actor_rigid_shape_properties(env_handle, actor_handle)
            actual_com = [float(getattr(actual[self.robot_base_idx].com,k)) for k in ('x','y','z')]
            record = dict(env_id=i, nominal_mass=nominal_mass, actual_mass=[float(v.mass) for v in actual],
                base_index=self.robot_base_idx, gripper_index=self.gripper_idx,
                nominal_base_com=nominal_com, actual_base_com=actual_com,
                requested_mass_delta_and_com=mass_params[:5].tolist(),
                requested_friction=float(self.friction_coeffs[i].reshape(-1)[0]),
                actual_shape_frictions=[float(v.friction) for v in shapes])
            for idx,delta in ((self.robot_base_idx,mass_params[0]),(self.gripper_idx,mass_params[4])):
                assert abs(actual[idx].mass-(nominal_mass[idx]+delta))<1e-4
                assert .9-1e-6<=actual[idx].mass/nominal_mass[idx]<=1.1+1e-6
            assert np.max(np.abs(np.array(actual_com)-np.array(nominal_com)-mass_params[1:4]))<1e-6
            assert all(.5-1e-6<=v.friction<=1.2+1e-6 for v in shapes)
            assert all(abs(v.friction-record['requested_friction'])<1e-6 for v in shapes)
            for idx,value in enumerate(actual):
                if idx not in (self.robot_base_idx,self.gripper_idx):assert abs(value.mass-nominal_mass[idx])<1e-6
            self.randomization_samples.append(record)
            self.mass_params_tensor[i, :] = torch.from_numpy(mass_params).to(self.device)

            self.envs.append(env_handle)
            self.actor_handles.append(actor_handle)

        self.feet_indices = torch.zeros(len(feet_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(feet_names)):
            self.feet_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], feet_names[i])

        self.thigh_indices = torch.zeros(len(thigh_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(thigh_names)):
            self.thigh_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], thigh_names[i])

        self.penalised_contact_indices = torch.zeros(len(penalized_contact_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(penalized_contact_names)):
            self.penalised_contact_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], penalized_contact_names[i])

        self.termination_contact_indices = torch.zeros(len(termination_contact_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i in range(len(termination_contact_names)):
            self.termination_contact_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], termination_contact_names[i])


        self.friction_coeffs_tensor = self.friction_coeffs.to(self.device).squeeze(-1)

        if self.cfg.domain_rand.randomize_motor:
            self.motor_strength = torch.cat([
                    torch_rand_float(self.cfg.domain_rand.leg_motor_strength_range[0], self.cfg.domain_rand.leg_motor_strength_range[1], (self.num_envs, 16), device=self.device),
                    torch_rand_float(self.cfg.domain_rand.arm_motor_strength_range[0], self.cfg.domain_rand.arm_motor_strength_range[1], (self.num_envs, 6), device=self.device)
                ], dim=1)
        else:
            self.motor_strength = torch.ones(self.num_envs, self.num_actions, device=self.device)
        
        hip_names = ["FR_hip_joint", "FL_hip_joint", "RR_hip_joint", "RL_hip_joint"]
        self.hip_indices = torch.zeros(len(hip_names), dtype=torch.long, device=self.device, requires_grad=False)
        for i, name in enumerate(hip_names):
            self.hip_indices[i] = self.dof_names.index(name)

    def _init_buffers(self):
        super()._init_buffers()
        self._ee_traj_u = torch.rand(self.num_envs, device=self.device)
        self._ee_hold_u = torch.rand(self.num_envs, device=self.device)
        self.gripper_target=torch.full((self.num_envs,1),-.785,device=self.device)
        self.raw_actions=self.actions.clone()
        body_by_index = {index: name for name, index in self.body_names_to_idx.items()}
        wheel_names = [body_by_index[index] for index in self.feet_indices.tolist()]
        urdf = Path(self.cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR))
        self.wheel_collision_vertices = wheel_vertex_table(urdf, wheel_names, self.device)
        self.wheel_pose_order = torch.tensor([wheel_names.index(name) for name in WHEEL_NAMES], device=self.device)
        robot = ET.parse(urdf).getroot()
        for name in WHEEL_NAMES:
            joint = robot.find(f"joint[@name='{name}_joint']")
            assert joint.find('origin').get('rpy') == '0 0 0'
            assert tuple(float(x) for x in joint.find('axis').get('xyz').split()) == (0., 1., 0.)
        self.wheel_pose_pairs = torch.tensor(AXLE_PAIRS, device=self.device).T
        self.wheel_pose_config = SimpleNamespace(**self.cfg.rewards.wheel_pose)
        self.wheel_pose_weights = torch.tensor(self.wheel_pose_config.component_weights, device=self.device)
        self.physical_episode_steps = torch.zeros_like(self.episode_length_buf)
        self.wheel_air_steps = torch.zeros((self.num_envs, 4), device=self.device, dtype=torch.int32)
        self.capture=None
        self._randomize_dof_props(torch.arange(self.num_envs,device=self.device))
        self.actor_properties=[]
        from legged_gym.robots.inertia_audit import actor_properties
        for i in (0,self.num_envs-1):
            self.actor_properties.append(actor_properties(self.gym,self.envs[i],self.actor_handles[i]))
        self.compute_ref_state()

    def set_gripper_target(self,target):
        target=torch.as_tensor(target,device=self.device).reshape(-1,1)
        assert target.shape[0] in (1,self.num_envs) and torch.isfinite(target).all()
        self.gripper_target[:]=target.clamp(self.hard_lower[self.gi],self.hard_upper[self.gi])

    def _compute_torques(self,actions):
        # Last 5ms velocity is captured before each physics step. External joint_acc
        # is a physics-step derivative, unlike original arm control-step regularization.
        self.pre_substep_dof_vel=self.dof_vel.clone()
        qtarget=self.default_dof_pos.repeat(self.num_envs,1)
        scaled=actions*self.motor_strength
        qtarget[:,self.pi]+=self.cfg.control.action_scale*torch.cat((scaled[:,:12],scaled[:,16:]),dim=1)
        # Position targets retain original UniFP PD convention; physical hard limits remain active.
        qtarget[:,self.gi]=self.gripper_target[:,0]
        tau=self.p_gains*(qtarget-self.dof_pos)-self.d_gains*self.dof_vel
        self.wheel_targets=(scaled[:,12:16]*self.cfg.control.wheel_scale).clamp(-self.cfg.control.wheel_target_limit,self.cfg.control.wheel_target_limit)
        tau[:,self.wi]=self.d_gains[self.wi]*(self.wheel_targets-self.dof_vel[:,self.wi])
        return torch.clip(tau,-self.torque_limits,self.torque_limits)

    def _reset_dofs(self,ids):
        self.dof_pos[ids]=self.default_dof_pos
        self.dof_pos[ids[:,None],self.li]=self.default_dof_pos[:,self.li]*torch_rand_float(.5,1.5,(len(ids),12),device=self.device)
        self.dof_pos[ids[:,None],self.ari]+=torch_rand_float(-.5,.5,(len(ids),6),device=self.device)
        self.dof_pos[ids]=torch.max(torch.min(self.dof_pos[ids],self.hard_upper),self.hard_lower)
        self.dof_vel[ids]=0.
        idx=ids.to(torch.int32)
        self.gym.set_dof_state_tensor_indexed(self.sim,gymtorch.unwrap_tensor(self.dof_state),gymtorch.unwrap_tensor(idx),len(idx))

    def compute_ref_state(self):
        self.ref_dof_pos=self.default_dof_pos[:,self.li].repeat(self.num_envs,1)

    def _get_gait_phase(self):
        return torch.ones(self.num_envs,4,device=self.device)

    def compute_observations(self):
        self.compute_ref_state()
        phase=self._get_phase()
        phase_obs=torch.stack((torch.sin(2*torch.pi*phase),torch.cos(2*torch.pi*phase)),dim=1)
        local=quat_rotate_inverse(self.base_yaw_quat,self.ee_pos-self.get_ee_goal_spherical_center())
        self.ee_pos_sphe_arm=cart2sphere(local)
        self.forces_local[:,self.gripper_idx]=quat_rotate_inverse(self.base_yaw_quat,self.forces[:,self.gripper_idx])
        self.forces_local[:,self.robot_base_idx]=quat_rotate_inverse(self.base_yaw_quat,self.forces[:,self.robot_base_idx])
        sphere_scale=self.commands_scale[3:6]
        self.obs_pred=torch.cat((self.base_lin_vel*self.obs_scales.lin_vel,self.ee_pos_sphe_arm*sphere_scale,
            self.forces_local[:,self.gripper_idx]*self.obs_scales.ee_force,self.forces_local[:,self.robot_base_idx]*self.obs_scales.base_force),dim=1).clone()
        q=(self.dof_pos-self.default_dof_pos)[:,self.ai]*self.obs_scales.dof_pos
        q[:,12:16]=0. # continuous wheel angle has no position target/error
        dq=self.dof_vel[:,self.ai]*self.obs_scales.dof_vel
        grip=torch.cat((self.dof_pos[:,self.gi:self.gi+1],self.dof_vel[:,self.gi:self.gi+1]*self.obs_scales.dof_vel,self.gripper_target),dim=1)
        orientation=quat_mul(quat_conjugate(self.base_yaw_quat),self.ee_goal_orn_quat)
        orientation=orientation*torch.where(orientation[:,3:]<0,-1.,1.)
        common=(q,dq,self.actions,phase_obs,self.commands*self.commands_scale)
        obs=torch.cat((self.get_body_orientation(),self.base_ang_vel*self.obs_scales.ang_vel,*common,grip,orientation),dim=1)
        target=self.curr_ee_goal_cart_world+(self.forces[:,self.gripper_idx]+quat_apply(self.base_yaw_quat,self.current_Fxyz_gripper_cmd))/self.gripper_force_kps
        offset=cart2sphere(quat_rotate_inverse(self.base_yaw_quat,target-self.get_ee_goal_spherical_center()))*sphere_scale
        critic=torch.cat((self.obs_pred,self.dof_pos[:,self.li]-self.ref_dof_pos,self.mass_params_tensor,self.friction_coeffs_tensor,
            self.motor_strength-1,self._get_gait_phase(),(self.contact_forces[:,self.feet_indices,2]>5).float(),self.projected_gravity,
            self.base_ang_vel*self.obs_scales.ang_vel,*common,offset,grip,orientation),dim=1)
        assert obs.shape[1]==95 and critic.shape[1]==176
        if self.add_noise:obs=obs+torch.randn_like(obs)*self.noise_scale_vec*self.cfg.noise.noise_level
        self.obs_history.append(obs.clone());self.critic_history.append(critic.clone())
        self.obs_buf=torch.stack(list(self.obs_history),dim=1).reshape(self.num_envs,-1)
        self.privileged_obs_buf=torch.cat(list(self.critic_history),dim=1)

    def step(self,actions):
        self.raw_actions=actions.detach().clone()
        result=super().step(actions)
        # Original rew_buf is mutated on next step; callers receive stable transition values.
        obs,reward,done,info=result
        return obs,reward.clone(),done.clone(),dict(info)

    def reset_idx(self, env_ids):
        super().reset_idx(env_ids)
        self.physical_episode_steps[env_ids] = 0

    def check_termination(self):
        super().check_termination()
        self.physical_episode_steps += 1
        wheel_state = self.rigid_state[:, self.feet_indices]
        ordered = wheel_state[:, self.wheel_pose_order]
        robot_xy = torch.cat((self.root_states[:, None, :2], ordered[..., :2]), dim=1)
        local_ground = base_ground_height(self.height_samples, robot_xy, self.cfg.terrain)
        ground = local_ground[:, 0]
        centers = ordered[..., :3] - self.root_states[:, None, :3]
        base = self.base_quat[:, None].expand(-1, 4, -1).reshape(-1, 4)
        centers = quat_rotate_inverse(base, centers.reshape(-1, 3)).reshape(-1, 4, 3)
        self.wheel_pose_terms = pose_components(
            centers, ordered[..., 3:7], self.wheel_pose_pairs, self.wheel_pose_config)
        self.wheel_pose_factor = pose_gate(
            self.commands, local_ground[:, 1:], self.forces[:, self.gripper_idx],
            self.current_Fxyz_gripper_cmd, self.curr_ee_goal_sphere, self.wheel_pose_config)
        self.base_relative_height = self.root_states[:, 2] - ground
        self.wheel_gap = wheel_gap_lower(
            self.height_samples, wheel_state, self.wheel_collision_vertices, self.cfg.terrain)
        self.wheel_air_steps = air_steps(self.wheel_air_steps, self.wheel_gap,
                                        self.physical_episode_steps, self.cfg.rewards.wheel_air_gap_m)
        target=self.curr_ee_goal_cart_world+(self.forces[:,self.gripper_idx]+quat_apply(self.base_yaw_quat,self.current_Fxyz_gripper_cmd))/self.gripper_force_kps
        vals=dict(root=self.root_states,ee=self.ee_pos,ee_quat=self.ee_orn,target=self.curr_ee_goal_cart_world,offset_target=target,
            target_quat=self.ee_goal_orn_quat,force=self.forces[:,self.gripper_idx],force_cmd=self.current_Fxyz_gripper_cmd,
            base_force=self.forces[:,self.robot_base_idx],yaw_quat=self.base_yaw_quat,kp=self.gripper_force_kps,
            commands=self.commands,base_lin_vel=self.base_lin_vel,base_ang_vel=self.base_ang_vel,
            q=self.dof_pos,dq=self.dof_vel,torques=self.torques,actions=self.actions,raw_actions=self.raw_actions,
            pre_substep_dq=self.pre_substep_dof_vel,last_control_dq=self.last_dof_vel,last_actions=self.last_actions,
            projected_gravity=self.projected_gravity,
            wheel_state=wheel_state,wheel_position=wheel_state[:,:,:3],wheel_contact=self.contact_forces[:,self.feet_indices],
            base_ground_height=ground,base_relative_height=self.base_relative_height,
            wheel_gap_lower=self.wheel_gap,wheel_air_steps=self.wheel_air_steps,
            wheel_pose_components=self.wheel_pose_terms,wheel_pose_gate=self.wheel_pose_factor,
            wheel_pose_ground_height=local_ground[:,1:],wheel_pose_target_sphere=self.curr_ee_goal_sphere,
            wheel_contact_number_diagnostic=(self.contact_forces[:,self.feet_indices,2]>5.).float().mean(1),
            physical_episode_steps=self.physical_episode_steps,
            body_contact=self.contact_forces,episode_steps=self.episode_length_buf,done=self.reset_buf,timeout=self.time_out_buf,
            roll_pitch=self.base_euler_xyz[:,:2])
        self.capture={k:v.detach().clone() for k,v in vals.items()}

    def _reward_tracking_ee_orientation(self):
        dot=(self.ee_orn*self.ee_goal_orn_quat).sum(1).abs().clamp(0,1)
        angle=2*torch.acos(dot)
        return torch.exp(-angle.square()/.25)
    def _reward_wheel_pose(self):
        return self.wheel_pose_factor * (self.wheel_pose_terms*self.wheel_pose_weights).sum(1)

    def _reward_feet_contact_number(self):
        return (self.contact_forces[:,self.feet_indices,2]>5.).float().mean(1)
    def _reward_ref_dof_leg(self):
        return torch.exp(-(self.dof_pos[:,self.li]-self.default_dof_pos[:,self.li]).abs().sum(1)*.1)
    def _reward_stand_still(self):
        rew=torch.exp(-(self.dof_pos[:,self.li]-self.default_dof_pos[:,self.li]).abs().sum(1)*.05)
        return rew*(~self.get_walking_cmd_mask())
    def _reward_torques(self):return self.torques[:,self.li].square().sum(1)
    def _reward_dof_vel(self):return self.dof_vel[:,self.li].square().sum(1)
    def _reward_dof_vel_arm(self):return self.dof_vel[:,self.ari].square().sum(1)
    def _reward_dof_acc(self):return ((self.pre_substep_dof_vel[:,self.li]-self.dof_vel[:,self.li])/self.sim_params.dt).square().sum(1)
    def _reward_dof_acc_arm(self):return ((self.last_dof_vel[:,self.ari]-self.dof_vel[:,self.ari])/self.dt).square().sum(1)
    def _reward_wheel_acc(self):return ((self.pre_substep_dof_vel[:,self.wi]-self.dof_vel[:,self.wi])/self.sim_params.dt).square().sum(1)
    def _reward_action_rate_arm(self):return (self.actions[:,16:]-self.last_actions[:,16:]).square().sum(1)
    def _reward_action_rate_wheel(self):return (self.actions[:,12:16]-self.last_actions[:,12:16]).square().sum(1)
    def _reward_dof_pos_limits(self):
        q=self.dof_pos[:,self.li]
        mid=(self.hard_lower[self.li]+self.hard_upper[self.li])/2
        half=(self.hard_upper[self.li]-self.hard_lower[self.li])*.5*self.cfg.rewards.leg_soft_dof_pos_limit
        return ((mid-half-q).clamp(min=0)+(q-mid-half).clamp(min=0)).sum(1)
    def _reward_dof_pos_limits_arm(self):
        q=self.dof_pos[:,self.ari];lim=self.dof_pos_limits[self.ari]
        return ((lim[:,0]-q).clamp(min=0)+(q-lim[:,1]).clamp(min=0)).sum(1)
    def _reward_torque_limits_arm(self):
        return (self.torques[:,self.ari].abs()-self.torque_limits[self.ari]*self.cfg.rewards.soft_torque_limit).clamp(min=0.).sum(1)
    def _reward_tracking_lin_vel(self):
        return torch.exp(-(self.commands[:,:2]-self.base_lin_vel[:,:2]).square().sum(1)/.25)
    def _reward_tracking_ang_vel(self):
        return torch.exp(-(self.commands[:,2]-self.base_ang_vel[:,2]).square()/.25)
    def _reward_base_height(self):
        return height_score(self.base_relative_height, self.cfg.rewards)

    def _reward_sustained_wheel_air(self):
        return sustained_air_cost(self.wheel_air_steps, self.dt, self.cfg.rewards)
    def _leg_deviation(self,indices):
        return (self.dof_pos[:,indices]-self.default_dof_pos[:,indices]).abs().sum(1)*(-self.projected_gravity[:,2]>.7)
    def _reward_hip_deviation(self):return self._leg_deviation(self.li[::3])
    def _reward_thigh_calf_deviation(self):return self._leg_deviation(self.li[[1,2,4,5,7,8,10,11]])
    def _reward_hip_torques_max(self):return self.torques[:,self.li[::3]].abs().max(1).values.square()
    def _reward_thigh_torques_max(self):return self.torques[:,self.li[1::3]].abs().max(1).values.square()
    def _reward_calf_torques_max(self):return self.torques[:,self.li[2::3]].abs().max(1).values.square()
    def _reward_leg_power(self):return (self.torques[:,self.li]*self.dof_vel[:,self.li]).abs().sum(1)

    def _push_robots(self):
        before=self.root_states[:8,7:9].detach().cpu().tolist()
        super()._push_robots()
        # Audit only: preserve original sampler and setter, add no RNG calls.
        from bootstrap.full_task_utils import append
        if os.environ.get('UNIFP_RUN'):
            append(Path(os.environ['UNIFP_RUN'])/'base-push-events.jsonl',dict(common_step_counter=int(self.common_step_counter),before_xy=before,after_xy=self.root_states[:8,7:9].detach().cpu().tolist()))

    def _process_rigid_body_props(self, props, env_id):
        if self.cfg.domain_rand.randomize_base_mass:
            rng = self.cfg.domain_rand.mass_scale_range
            nominal = float(props[self.robot_base_idx].mass)
            scale = np.random.uniform(rng[0], rng[1], size=(1, ))
            rand_mass = nominal * (scale - 1.)
            props[self.robot_base_idx].mass = float(nominal * scale[0])
        else:
            rand_mass = np.zeros(1)

        if self.cfg.domain_rand.randomize_leg_mass:
            rng_link = self.cfg.domain_rand.leg_mass_scale_range
            rand_leg_masses = []
            for idx in range(17):
                rand_link_mass = np.random.uniform(rng_link[0], rng_link[1], size=(1, )) * props[idx].mass
                props[idx].mass += rand_link_mass
                rand_leg_masses.append(rand_link_mass)
            rand_leg_masses = np.concatenate(rand_leg_masses)
        else:
            rand_leg_masses = np.zeros(17)

        if self.cfg.domain_rand.randomize_gripper_mass:
            gripper_rng_mass = self.cfg.domain_rand.mass_scale_range
            nominal = float(props[self.gripper_idx].mass)
            scale = np.random.uniform(gripper_rng_mass[0], gripper_rng_mass[1], size=(1, ))
            gripper_rand_mass = nominal * (scale - 1.)
            props[self.gripper_idx].mass = float(nominal * scale[0])
        else:
            gripper_rand_mass = np.zeros(1)

        if self.cfg.domain_rand.randomize_base_com:
            rng_com_x = self.cfg.domain_rand.added_com_range_x
            rng_com_y = self.cfg.domain_rand.added_com_range_y
            rng_com_z = self.cfg.domain_rand.added_com_range_z
            rand_com = np.random.uniform([rng_com_x[0], rng_com_y[0], rng_com_z[0]], [rng_com_x[1], rng_com_y[1], rng_com_z[1]], size=(3, ))
            props[self.robot_base_idx].com += gymapi.Vec3(*rand_com)
        else:
            rand_com = np.zeros(3)
        
        mass_params = np.concatenate([rand_mass, rand_com, gripper_rand_mass, rand_leg_masses])
        return props, mass_params
    

    def compute_reward(self):
        self.rew_buf[:]=0.
        self.last_reward_terms={}
        for name,fn in zip(self.reward_names,self.reward_functions):
            value=fn()*self.reward_scales[name]
            self.rew_buf+=value;self.episode_sums[name]+=value
            self.last_reward_terms[name]=torch.as_tensor(value,device=self.device).expand_as(self.rew_buf).detach().clone()
        if self.cfg.rewards.only_positive_rewards:self.rew_buf[:]=self.rew_buf.clamp(min=0.)
        if 'termination' in self.reward_scales:
            value=self._reward_termination()*self.reward_scales['termination']
            self.rew_buf+=value;self.episode_sums['termination']+=value

    def _reward_torque_limits(self):
        # Group regularization: wheels have actuator saturation, no torque magnitude cost.
        return (self.torques[:,self.pi].abs()-self.torque_limits[self.pi]*self.cfg.rewards.soft_torque_limit).clamp(min=0.).sum(1)
