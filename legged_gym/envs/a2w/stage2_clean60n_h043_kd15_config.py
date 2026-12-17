"""Stage 2 Clean 60N H043 KD15 configuration: strict 3-parameter pre-existing tuning on top of H043.

Reuses A2WStage2Clean60nTask 100% verbatim (ZERO new _reward_* method, ZERO new Task subclass).
Changes ONLY 3 pre-existing configuration parameters relative to A2WStage2Clean60nH043Cfg:
1. control.damping['wheel']:            0.6     -> 1.5     (N*m*s/rad; 2.5x differential wheel torque & speed stiffness,
                                                            URDF airborne damping ratio at 1.2x DR = 0.617 < 1.0)
2. rewards.scales.wheel_acc:           -2.5e-9  -> -5.0e-6 (existing full_task.py:459 5ms substep wheel acceleration)
3. rewards.scales.feet_contact_number:  0.0     -> 1.0     (existing full_task.py:447 immediate 4-wheel Fz>5N contact)

Strictly preserves ALL other H043 parameters:
- action_rate_wheel = 0.0 (ARW012 -0.12 fully reverted)
- base_height_target = 0.43, base_height_sigma = 0.04, scales.base_height = 0.50, base_height_floor = 0.0
- cond_ori [0.40, 0.65] (-0.5 <-> -3.0), thigh_calf_mirror = -0.8, hip_mirror = -0.2, ang_vel_xy = -0.05
- init_state.default_joint_angles = STAGE2_DEFAULTS, init_state.pos = [0.0, 0.0, 0.55]
- [60, 30, 40] N / ||F||_2 <= 60 N curriculum (u=200..2200), PPO entropy anneal 0.0020->0.0004 (u=200..6000) + max_log_std=-0.70
- Comfortable EE workspace pos_x [0.10, 0.72], ws_x [0.10, 0.76], ws_shoulder_max_radius = 0.76 m.
"""
from legged_gym.envs.a2w.stage2_clean60n_h043_config import (
    A2WStage2Clean60nH043Cfg,
    A2WStage2Clean60nH043TrainCfg,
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
    'A2WStage2Clean60nH043Kd15Cfg',
    'A2WStage2Clean60nH043Kd15TrainCfg',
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


class A2WStage2Clean60nH043Kd15Cfg(A2WStage2Clean60nH043Cfg):
    class control(A2WStage2Clean60nH043Cfg.control):
        damping = dict(A2WStage2Clean60nH043Cfg.control.damping, wheel=1.5)

    class rewards(A2WStage2Clean60nH043Cfg.rewards):
        class scales(A2WStage2Clean60nH043Cfg.rewards.scales):
            wheel_acc = -5.0e-6
            feet_contact_number = 1.0


class A2WStage2Clean60nH043Kd15TrainCfg(A2WStage2Clean60nH043TrainCfg):
    class runner(A2WStage2Clean60nH043TrainCfg.runner):
        experiment_name = 'a2wz1_stage2_clean60n_h043_kd15'
