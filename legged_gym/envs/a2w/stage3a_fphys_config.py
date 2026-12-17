"""Stage 3A configuration: 100% frozen Polish4K posture/actuator/reward base + moving-base Z1 F_phys
+ frame-stacked [71D proprio, F_phys_yaw(3D), tau_arm(6D), delta_tau_arm(6D)] = 86D residual MLP estimator.

Inherits 100% verbatim actuators (Kd_leg=3.0, kd_wheel=1.5), rewards, URDF, DR, noise, and [60,30,40]N
force envelope from A2WStage2Clean60nH043Kd15PolishCfg (zero modifications to any historical config).
"""
from legged_gym.envs.a2w.stage2_clean60n_h043_kd15_polish_config import (
    A2WStage2Clean60nH043Kd15PolishCfg,
    A2WStage2Clean60nH043Kd15PolishTrainCfg,
    SOURCE_ACTIVE_JOINTS,
    SOURCE_ACTUATOR_GROUPS,
    SOURCE_ARMS,
    SOURCE_DEFAULTS,
    SOURCE_LEGS,
    SOURCE_POSITION_JOINTS,
    SOURCE_WHEELS,
    STAGE2_ALL_DOFS,
    STAGE2_DEFAULTS,
    STAGE2_GRIPPER_JOINT,
)

__all__ = [
    'A2WStage3aFphysCfg',
    'A2WStage3aFphysTrainCfg',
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


class A2WStage3aFphysCfg(A2WStage2Clean60nH043Kd15PolishCfg):
    class env(A2WStage2Clean60nH043Kd15PolishCfg.env):
        # Frame-stacked proprioception expanded 71D -> 86D by concatenating
        # [F_phys_yaw*0.02 (3D), tau_arm*0.05 (6D), delta_tau_arm*0.05 (6D)] per frame.
        stage3_proprio_single_dim = 86
        stage3_proprio_frame_stack = 24
        stage3_num_proprio_history = 24 * 86  # 2064
        # Analytical moving-base Z1 F_phys hyperparams (zero privileged inputs)
        fphys_damping_lambda = 0.02
        fphys_clip_n = 150.0
        fphys_force_scale = 0.02
        fphys_tau_scale = 0.05
        fphys_feat_clip_force = 3.0   # +-150 N at scale 0.02
        fphys_feat_clip_tau = 4.0     # +-80 N*m at scale 0.05
        fphys_use_coriolis = True
        fphys_use_inertia = True
        # Causal EMA filter alphas for finite-diff velocities/accelerations (noise-safe at 50 Hz)
        fphys_dq_ema_alpha = 0.30
        fphys_ddq_ema_alpha = 0.20
        fphys_domega_ema_alpha = 0.25


class A2WStage3aFphysTrainCfg(A2WStage2Clean60nH043Kd15PolishTrainCfg):
    class policy(A2WStage2Clean60nH043Kd15PolishTrainCfg.policy):
        estimator_hidden_dims = [512, 256, 128]

    class algorithm(A2WStage2Clean60nH043Kd15PolishTrainCfg.algorithm):
        estimator_learning_rate = 1.0e-3
        estimator_lr_min = 2.0e-4
        estimator_num_epochs = 5
        estimator_num_mini_batches = 4
        estimator_max_grad_norm = 1.0

    class runner(A2WStage2Clean60nH043Kd15PolishTrainCfg.runner):
        experiment_name = 'a2wz1_stage3a_fphys_resmlp_frozen_3k'
        max_iterations = 3000
        num_steps_per_env = 24
        actor_critic_frozen = True
