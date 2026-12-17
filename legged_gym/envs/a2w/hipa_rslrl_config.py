"""Configuration for a2w_wbc- Hip-A + standard log_std RSL-RL PPO + detached proprioceptive estimator (Stage 1)."""
from legged_gym.envs.a2w.full_task_config import ACTION_NAMES, ARMS, LEGS, WHEELS, A2WFullCfg

HIPA_DEFAULTS = dict(zip(LEGS, [0.0, 0.8, -1.5] * 4))
HIPA_DEFAULTS.update({k: 0.0 for k in WHEELS})
HIPA_DEFAULTS.update({k: 0.0 for k in ARMS})
HIPA_DEFAULTS['jointGripper'] = 0.0


class A2WHipARSLRLCfg(A2WFullCfg):
    class env(A2WFullCfg.env):
        num_envs = 4096
        episode_length_s = 20.0
        num_actions = 22
        num_torques = 23
        num_gripper_joints = 1
        # Actor 3-frame policy_obs (84D * 3 = 252D) + detached estimator output (6D) = 258D
        num_single_obs = 84
        frame_stack = 3
        num_observations = 84 * 3
        # Estimator 24-frame proprioceptive history (71D * 24 = 1704D) -> 6D
        num_single_proprio = 71
        estimator_frame_stack = 24
        num_proprio_history = 71 * 24
        num_estimator_out = 6
        # Privileged critic single-step noiseless observation (175 + num_bodies; 204 for 29 bodies)
        c_frame_stack = 1
        single_num_privileged_obs = 204
        num_privileged_obs = 204
        num_pred_obs = 6
        action_delay_substeps_max = 4
        teleop_mode = False
        send_timeouts = True

    class terrain(A2WFullCfg.terrain):
        mesh_type = 'plane'
        curriculum = False
        measure_heights = False
        origin_zero_z = True

    class init_state(A2WFullCfg.init_state):
        pos = [0.0, 0.0, 0.55]
        default_joint_angles = HIPA_DEFAULTS
        origin_perturb_range = 0.5
        rand_yaw_range = 3.141592653589793
        zero_init_vel = True

    class asset(A2WFullCfg.asset):
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/a2wz1/urdf/a2wz1_hipa.urdf'
        name = 'a2wz1_hipa'
        foot_name = '_wheel'
        gripper_name = 'ee_gripper_link'
        collapse_fixed_joints = True
        flip_visual_attachments = False
        armature = 0.0
        self_collisions = 1  # disabled internal self-collision (aligned with a2w_wbc-)
        penalize_contacts_on = []  # computed dynamically as all non-wheel rigid bodies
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
            'jointGripper': 64.0,
        }
        damping = {
            'hip': 3.0, 'thigh': 3.0, 'calf': 3.0, 'wheel': 0.6,
            'joint1': 3.0, 'joint2': 2.0, 'joint3': 3.0,
            'joint4': 3.0, 'joint5': 2.5, 'joint6': 1.0,
            'jointGripper': 1.5,
        }

    class domain_rand(A2WFullCfg.domain_rand):
        friction_range = [0.5, 1.2]
        mass_scale_range = [0.9, 1.1]
        added_com_range_x = [-0.05, 0.05]
        added_com_range_y = [-0.05, 0.05]
        added_com_range_z = [-0.01, 0.01]
        randomize_all_body_mass = True
        randomize_base_mass = True
        randomize_gripper_mass = True
        randomize_base_com = True
        randomize_friction = True
        randomize_motor = False
        randomize_pd_gains = True
        pd_gain_scale_range = [0.8, 1.2]
        randomize_action_delay = True
        push_robots = False
        max_push_vel_xy = 0.0

    class normalization(A2WFullCfg.normalization):
        clip_actions = 20.0
        clip_observations = 100.0

        class obs_scales:
            lin_vel = 2.0
            ang_vel = 0.2
            dof_pos = 1.0
            dof_vel = 0.05
            ee_force = 0.02
            torque = 0.1
            # Kept for BaseTask/_init_buffers compatibility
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
        # Uniform Unoise half-widths applied to scaled policy_obs
        unoise_ang_vel = 0.04
        unoise_gravity = 0.05
        unoise_dof_pos = 0.01
        unoise_dof_vel = 0.075

    class commands(A2WFullCfg.commands):
        curriculum = False
        resampling_time = 10.0
        wheel_legged_mixture = True
        force_start_step = 1000000  # Stage 1: zero external & command force throughout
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
        shoulder_z_offset_from_link0 = 0.1035
        pos_x_range = [0.25, 0.80]
        pos_y_range = [-0.35, 0.35]
        pos_z_range = [0.22, 0.95]
        shoulder_radius_range = [0.25, 0.78]
        compliance_max_shoulder_radius = 0.82
        compliance_min_z_world = 0.18
        roll_offset_range = [-3.14 / 3.0, 3.14 / 3.0]
        pitch_offset_range = [-3.14 / 4.0, 3.14 / 4.0]
        yaw_offset_range = [-3.14 / 6.0, 3.14 / 6.0]
        euler_clamp_range = [-3.14 / 4.0, 3.14 / 3.0]

    class rewards(A2WFullCfg.rewards):
        only_positive_rewards = False
        base_height_target = 0.48
        base_height_sigma = 0.02
        base_height_floor_threshold = 0.42
        collision_force_threshold = 1.0
        soft_dof_pos_limit = 0.9
        leg_soft_dof_pos_limit = 0.9
        hip_comfort_limit_rad = 0.25
        low_speed_wheel_ramp_updates = 500
        low_speed_wheel_upper = 0.10
        low_speed_wheel_width = 0.02
        low_speed_wheel_force_exemption_scale = 10.0
        wheel_air_gap_m = 0.025
        wheel_air_grace_s = 0.25
        wheel_air_ramp_s = 0.50

        class scales(A2WFullCfg.rewards.scales):
            # Explicitly zero all legacy B2/I terms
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

            # 30 active Stage 1 reward terms (pre-dt weights)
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
            # 16-17: Ramped smooth-gated low-speed wheel suppression (+ Stage 2 force exemption)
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
            # 29-30: Anti-kneeling closed-loop terms
            collision = -5.0
            base_height_floor = -50.0


class A2WHipARSLRLTrainCfg:
    seed = 42

    class policy:
        actor_hidden_dims = [512, 256, 128]
        critic_hidden_dims = [512, 256, 128]
        init_log_std = 0.0

    class estimator:
        hidden_dims = [512, 256, 128]
        learning_rate = 1.0e-3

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
        log_std_min = -3.0
        log_std_max = 0.5

    class runner:
        experiment_name = 'a2wz1-hipa-rslrl-stage1-10k-20261201'
        num_steps_per_env = 24
        max_iterations = 10000
        save_interval = 500
