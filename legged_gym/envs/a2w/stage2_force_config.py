"""Stage 2 configuration: TurnParity 30-term wheel-posture base + .detach() 24x71D estimator + 3D EE force/compliance + WC4 movable jointGripper."""
from legged_gym.envs.a2w.hipa_turn_config import (
    A2WHipATurnCfg,
    A2WHipATurnTrainCfg,
    SOURCE_ACTIVE_JOINTS,
    SOURCE_ACTUATOR_GROUPS,
    SOURCE_ARMS,
    SOURCE_DEFAULTS,
    SOURCE_LEGS,
    SOURCE_POSITION_JOINTS,
    SOURCE_WHEELS,
)

STAGE2_GRIPPER_JOINT = 'jointGripper'
STAGE2_ALL_DOFS = SOURCE_ACTIVE_JOINTS + (STAGE2_GRIPPER_JOINT,)  # 23 DOFs (22 policy + 1 upper-layer pass-through PD)
STAGE2_DEFAULTS = dict(SOURCE_DEFAULTS)
STAGE2_DEFAULTS[STAGE2_GRIPPER_JOINT] = 0.0  # default closed 0.0 rad (WC4 aligned)

__all__ = [
    'A2WStage2ForceCfg',
    'A2WStage2ForceTrainCfg',
    'STAGE2_GRIPPER_JOINT',
    'STAGE2_ALL_DOFS',
    'STAGE2_DEFAULTS',
    'SOURCE_ACTIVE_JOINTS',
    'SOURCE_ACTUATOR_GROUPS',
    'SOURCE_ARMS',
    'SOURCE_LEGS',
    'SOURCE_POSITION_JOINTS',
    'SOURCE_WHEELS',
]


class A2WStage2ForceCfg(A2WHipATurnCfg):
    class env(A2WHipATurnCfg.env):
        num_envs = 4096
        episode_length_s = 20.0
        # Policy outputs remain strictly 22D; jointGripper is driven by upper-layer pass-through PD
        num_actions = 22
        num_torques = 23
        num_gripper_joints = 1
        # Actor obs: 3 frames * 84D = 252D (+ 6D .detach() estimator output -> 258D Actor MLP input)
        num_single_obs = 84
        frame_stack = 3
        num_observations = 84 * 3
        # Estimator pure-proprioception history: 24 frames * 71D = 1704D -> 6D [v_base*2.0, F_ee_local*0.02]
        num_single_proprio_obs = 71
        proprio_frame_stack = 24
        num_estimator_output = 6
        # Privileged noiseless Critic: Stage 1 114D + 17D Stage 2 privileged features = 131D
        c_frame_stack = 1
        single_num_privileged_obs = 131
        num_privileged_obs = 131
        action_delay_substeps_max = 4
        teleop_mode = False
        send_timeouts = True

    class init_state(A2WHipATurnCfg.init_state):
        default_joint_angles = STAGE2_DEFAULTS

    class asset(A2WHipATurnCfg.asset):
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/a2wz1/urdf/a2wz1_stage2_force.urdf'
        name = 'a2wz1_stage2_force'
        collapse_fixed_joints = False
        replace_cylinder_with_capsule = False
        thickness = 0.0
        density = 0.0
        self_collisions = 1
        terminate_after_contacts_on = ['base_link']

    class control(A2WHipATurnCfg.control):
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
        gripper_closed_rad = 0.0
        gripper_lower_rad = -1.57
        gripper_upper_rad = 0.0
        gripper_closed_prob = 0.55
        gripper_resample_time_range = [4.0, 8.0]

    class domain_rand(A2WHipATurnCfg.domain_rand):
        push_robots = False
        max_push_vel_xy = 0.0

    class commands(A2WHipATurnCfg.commands):
        # Stage 2 3-stage force curriculum (controlled by update index in training loop)
        force_warmup_end_update = 1000   # updates 0..999 strictly zero force
        force_ramp_end_update = 3000     # updates 1000..3000 linear ramp 0 -> 1
        force_per_axis_max_n = 30.0
        force_norm_max_n = 40.0
        force_zero_prob = 0.25           # 25% zero-force envs at all times
        force_duration_range_s = [1.5, 4.5]
        force_ramp_s = 0.25
        admittance_kp = 200.0            # fixed Kp = 200.0 N/m
        parked_wheel_force_exempt_scale_n = 10.0  # exp(-||F_ext_xy|| / 10.0)
        # Workspace clamp bounds for admittance-shifted EE target (only active when ||F_net|| > 0)
        ws_x_range = [0.10, 0.90]
        ws_y_range = [-0.45, 0.45]
        ws_z_range = [0.12, 1.05]
        ws_shoulder_max_radius = 0.85
        ws_shoulder_z_offset = 0.065


class A2WStage2ForceTrainCfg(A2WHipATurnTrainCfg):
    class policy(A2WHipATurnTrainCfg.policy):
        actor_hidden_dims = [512, 256, 128]
        critic_hidden_dims = [512, 256, 128]
        estimator_hidden_dims = [512, 256, 128]
        init_log_std = 0.0

    class algorithm(A2WHipATurnTrainCfg.algorithm):
        estimator_learning_rate = 1.0e-3

    class runner(A2WHipATurnTrainCfg.runner):
        experiment_name = 'a2wz1-stage2-force-compliance-10k-20261204'
        num_steps_per_env = 24
        max_iterations = 10000
        save_interval = 500
        actor_freeze_updates = 500
        unfreeze_min_std = 0.25
