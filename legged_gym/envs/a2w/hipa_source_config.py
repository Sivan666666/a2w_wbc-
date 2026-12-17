"""100% 1:1 source-parity configuration for a2w_wbc- (Hip-A, 5d1555f) inside Isaac Gym 1.0rc3."""
from legged_gym.envs.a2w.full_task_config import A2WFullCfg

# Exact upstream a2w_wbc- (asset.py) joint and action ordering
SOURCE_LEGS = tuple(
    f'{leg}_{part}_joint'
    for leg in ('FR', 'FL', 'RR', 'RL')
    for part in ('hip', 'thigh', 'calf')
)
SOURCE_ARMS = tuple(f'joint{i}' for i in range(1, 7))
SOURCE_WHEELS = tuple(f'{leg}_wheel_joint' for leg in ('FR', 'FL', 'RR', 'RL'))
SOURCE_POSITION_JOINTS = SOURCE_LEGS + SOURCE_ARMS            # 18D: 12 legs + 6 arm
SOURCE_ACTIVE_JOINTS = SOURCE_POSITION_JOINTS + SOURCE_WHEELS  # 22D: 12 legs + 6 arm + 4 wheels

# 4 independent DelayedPD actuator groups (min_delay=0, max_delay=4 physics substeps)
SOURCE_ACTUATOR_GROUPS = {
    'hips_thighs': tuple(f'{leg}_{part}_joint' for leg in ('FR', 'FL', 'RR', 'RL') for part in ('hip', 'thigh')),
    'calves': tuple(f'{leg}_calf_joint' for leg in ('FR', 'FL', 'RR', 'RL')),
    'wheels': SOURCE_WHEELS,
    'arm': SOURCE_ARMS,
}

SOURCE_DEFAULTS = dict(zip(SOURCE_LEGS, [0.0, 0.8, -1.5] * 4))
SOURCE_DEFAULTS.update({k: 0.0 for k in SOURCE_ARMS})
SOURCE_DEFAULTS.update({k: 0.0 for k in SOURCE_WHEELS})


class A2WHipASourceCfg(A2WFullCfg):
    class env(A2WFullCfg.env):
        num_envs = 4096
        episode_length_s = 20.0
        num_actions = 22
        num_torques = 22
        num_gripper_joints = 0
        # Pure source Actor: 3 frames * 78D = 234D (no estimator, no force cmd, no gripper)
        num_single_obs = 78
        frame_stack = 3
        num_observations = 78 * 3
        # Pure source Critic: single-frame noiseless 114D (no DR params)
        c_frame_stack = 1
        single_num_privileged_obs = 114
        num_privileged_obs = 114
        action_delay_substeps_max = 4
        teleop_mode = False
        send_timeouts = True

    class terrain(A2WFullCfg.terrain):
        mesh_type = 'plane'
        curriculum = False
        measure_heights = False
        origin_zero_z = True
        static_friction = 1.0
        dynamic_friction = 1.0
        restitution = 0.0

    class init_state(A2WFullCfg.init_state):
        pos = [0.0, 0.0, 0.55]
        default_joint_angles = SOURCE_DEFAULTS
        origin_perturb_range = 0.5
        rand_yaw_range = 3.141592653589793
        zero_init_vel = True

    class asset(A2WFullCfg.asset):
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/a2wz1/urdf/a2wz1_hipa_source.urdf'
        name = 'a2wz1_hipa_source'
        foot_name = '_wheel'
        gripper_name = 'ee_gripper_link'
        collapse_fixed_joints = True
        replace_cylinder_with_capsule = False
        flip_visual_attachments = False
        armature = 0.0
        self_collisions = 1  # disabled internal self-collision (aligned with a2w_wbc-)
        penalize_contacts_on = []
        terminate_after_contacts_on = ['base_link', 'front_bumper', 'rear_bumper']

    class control(A2WFullCfg.control):
        action_scale = 0.25
        pos_target_limit = 10.0
        wheel_scale = 5.0
        wheel_target_limit = 100.0
        decimation = 4
        stiffness = {
            'hip': 120.0, 'thigh': 120.0, 'calf': 120.0, 'wheel': 0.0,
            'joint1': 50.0, 'joint2': 50.0, 'joint3': 80.0,
            'joint4': 30.0, 'joint5': 30.0, 'joint6': 20.0,
        }
        damping = {
            'hip': 3.0, 'thigh': 3.0, 'calf': 3.0, 'wheel': 0.6,
            'joint1': 3.0, 'joint2': 2.0, 'joint3': 3.0,
            'joint4': 3.0, 'joint5': 2.5, 'joint6': 1.0,
        }

    class domain_rand(A2WFullCfg.domain_rand):
        friction_range = [0.5, 1.2]
        restitution_range = [0.0, 0.1]
        material_num_buckets = 64
        mass_scale_range = [0.9, 1.1]
        inertia_scale_range = [0.8, 1.2]
        added_com_range_x = [-0.05, 0.05]
        added_com_range_y = [-0.05, 0.05]
        added_com_range_z = [-0.01, 0.01]
        randomize_all_body_mass = True
        randomize_all_body_inertia = True
        randomize_base_mass = True
        randomize_gripper_mass = True
        randomize_base_com = True
        randomize_friction = True
        randomize_restitution = True
        randomize_motor = False
        randomize_pd_gains = True
        pd_gain_scale_range = [0.8, 1.2]
        randomize_action_delay = True
        push_robots = False
        max_push_vel_xy = 0.0

    class normalization(A2WFullCfg.normalization):
        clip_actions = None  # Strictly no outer clipping on raw_actions
        clip_observations = None

        class obs_scales:
            lin_vel = 2.0
            ang_vel = 0.2
            dof_pos = 1.0
            dof_vel = 0.05
            ee_force = 0.02
            torque = 0.1
            base_force = 0.02
            ee_sphe_radius_cmd = 1.0
            ee_sphe_pitch_cmd = 1.0
            ee_sphe_yaw_cmd = 1.0
            end_effector_roll_cmd = 1.0
            end_effector_pitch_cmd = 1.0
            end_effector_yaw_cmd = 1.0
            height_measurements = 5.0

    class noise(A2WFullCfg.noise):
        add_noise = True
        noise_level = 1.0
        unoise_ang_vel = 0.04
        unoise_gravity = 0.05
        unoise_dof_pos = 0.01
        unoise_dof_vel = 0.075

    class commands(A2WFullCfg.commands):
        curriculum = False
        resampling_time = 10.0
        wheel_legged_mixture = True
        force_start_step = 100000000  # Zero external force throughout
        gripper_force_kp_range = [200.0, 200.0]

        class ranges:
            lin_vel_x = [-1.0, 1.0]
            lin_vel_y = [-0.2, 0.2]
            ang_vel_yaw = [-1.0, 1.0]

    class goal_ee(A2WFullCfg.goal_ee):
        command_mode = 'cart'
        wbc_box_mode = True
        resampling_time_range = [8.0, 10.0]
        link0_offset_in_base = [0.174, 0.0, 0.142]
        # Original full a2w_wbc- box with NO spherical clamp
        pos_x_range = [0.10, 0.85]
        pos_y_range = [-0.35, 0.35]
        pos_z_range = [0.10, 1.00]
        shoulder_spherical_clamp = False
        roll_offset_range = [-3.14 / 3.0, 3.14 / 3.0]
        pitch_offset_range = [-3.14 / 4.0, 3.14 / 4.0]
        yaw_offset_range = [-3.14 / 6.0, 3.14 / 6.0]
        euler_clamp_range = [-3.14 / 4.0, 3.14 / 3.0]

    class rewards(A2WFullCfg.rewards):
        only_positive_rewards = False
        base_height_target = 0.48
        base_height_sigma = 0.02
        collision_force_threshold = 1.0
        soft_dof_pos_limit = 0.9
        leg_soft_dof_pos_limit = 0.9
        hip_comfort_limit_rad = 0.25
        low_speed_wheel_ramp_updates = 500
        low_speed_wheel_upper = 0.10
        low_speed_wheel_width = 0.02
        wheel_air_gap_m = 0.025
        wheel_air_grace_s = 0.25
        wheel_air_ramp_s = 0.50

        class scales(A2WFullCfg.rewards.scales):
            # Explicitly zero all legacy & non-source terms (NO base_height_floor, NO collision)
            alive = 0.0
            feet_contact_forces = 0.0
            feet_air_time = 0.0
            feet_height = 0.0
            feet_height_high = 0.0
            feet_drag = 0.0
            feet_pos_xy = 0.0
            feet_contact_number = 0.0
            wheel_pose = 0.0
            sustained_wheel_air = 0.0
            dof_vel = 0.0
            dof_vel_arm = 0.0
            action_rate_arm = 0.0
            action_rate_wheel = 0.0
            dof_pos_limits_arm = 0.0
            torque_limits = 0.0
            torque_limits_arm = 0.0
            tracking_ee_force_world = 0.0
            tracking_ee_orientation = 0.0
            tracking_ee_cart = 0.0
            tracking_ee_orn = 0.0
            tracking_ee_orn_ry = 0.0
            tracking_ee_sphere = 0.0
            tracking_ee_sphere_standing = 0.0
            tracking_ee_sphere_walking = 0.0
            tracking_lin_vel_force_world = 0.0
            ref_dof_leg = 0.0
            stand_still = 0.0
            hip_pos = 0.0
            arm_energy_abs_sum = 0.0
            arm_orientation = 0.0
            arm_termination = 0.0
            collision = 0.0
            base_height_floor = 0.0

            # Exact 28 active source-repo Hip-A reward terms (pre-dt weights)
            # 1-7: Task tracking
            ee_pos_coarse = 4.5
            ee_pos_medium = 1.0
            ee_pos_fine = 1.5
            ee_orn = -4.0
            tracking_lin_vel = 3.5
            tracking_ang_vel = 2.5
            base_height = 0.35
            # 8-10: Base posture & velocity
            orientation = -0.5
            lin_vel_z = -2.0
            ang_vel_xy = -0.05
            # 11-15: Hip-A un-gated trio + upright-gated thigh/calf & arm deviation
            hip_deviation = -0.3
            hip_comfort = -1.0
            hip_mirror = -0.2
            thigh_calf_deviation = -0.02
            arm_deviation = -0.1
            # 16-17: Ramped smooth-gated low-speed wheel suppression (no force exemption)
            low_speed_wheel_actual = -0.05
            low_speed_wheel_target = -0.01
            # 18-28: Smoothness, torques, power, 5ms substep acc, soft pos limits
            action_rate = -0.01
            torques = -2.0e-5
            torques_arm = -2.0e-5
            hip_torques_max = -8.0e-5
            thigh_torques_max = -8.0e-5
            calf_torques_max = -5.0e-5
            leg_power = -2.0e-5
            dof_acc = -2.5e-7
            wheel_acc = -2.5e-9
            dof_acc_arm = -2.5e-7
            dof_pos_limits = -1.0


class A2WHipASourceTrainCfg:
    seed = 42

    class policy:
        actor_hidden_dims = [512, 256, 128]
        critic_hidden_dims = [512, 256, 128]
        init_log_std = 0.0

    class algorithm:
        value_loss_coef = 1.0
        use_clipped_value_loss = True
        clip_param = 0.2
        entropy_coef = 0.005
        num_learning_epochs = 5
        num_mini_batches = 4
        learning_rate = 1.0e-3
        schedule = 'adaptive'
        desired_kl = 0.01
        lr_min = 1.0e-5
        lr_max = 1.0e-2
        gamma = 0.99
        lam = 0.95
        max_grad_norm = 1.0

    class runner:
        experiment_name = 'a2wz1-hipa-source-parity-10k-20261202'
        num_steps_per_env = 24
        max_iterations = 10000
        save_interval = 500
