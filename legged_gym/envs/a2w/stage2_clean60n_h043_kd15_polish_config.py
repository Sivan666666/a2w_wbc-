"""Stage 2 Clean 60N H043 KD15 Polish configuration: zero-new-reward short 4K polish on top of H043_KD15 M8K.

Reuses A2WStage2Clean60nTask 100% verbatim (ZERO new _reward_* method, ZERO new Task subclass).
Changes strictly 6 pre-existing reward parameters + full-envelope short polish schedule vs H043_KD15:
1. Hip alignment (existing Hip-A trio; strictly 0.0 comfort penalty inside |hip| <= 4.6 deg):
   - rewards.hip_comfort_limit_rad:  0.25   -> 0.08  (14.32 deg -> 4.58 deg)
   - rewards.scales.hip_comfort:    -1.0    -> -8.0
   - rewards.scales.hip_mirror:     -0.2    -> -1.0
   - rewards.scales.hip_deviation:  -0.3    -> -0.6
2. Grounded turning smoothness (existing smoothness terms; 0.0 on static pitch or steady diff torque):
   - rewards.scales.ang_vel_xy:     -0.05   -> -0.25
   - rewards.scales.wheel_acc:      -5.0e-6 -> -1.5e-5
3. Short 4K polish schedule (direct isomorphic warm-start from H043_KD15 model_8000.pt):
   - Full [60, 30, 40] N / 60 N norm envelope from u=0 (no re-ramp)
   - max_iterations=4000, actor_freeze_updates=200, unfreeze_min_std=0.22
   - entropy_coef: 0.0015 -> 0.0003 over u=200..3500, max_log_std=-0.70

Strictly preserves:
- control.damping['wheel'] = 1.5 (zero actuator discontinuity; train/eval/video parity)
- rewards.scales.feet_contact_number = 1.0, rewards.scales.action_rate_wheel = 0.0
- base_height (0.43, 0.04, 0.50), base_height_floor = 0.0, cond_ori [0.40, 0.65], thigh_calf_mirror = -0.8
- init_state.default_joint_angles = STAGE2_DEFAULTS, init_state.pos = [0.0, 0.0, 0.55], workspace 0.72/0.76 m.
"""
from legged_gym.envs.a2w.stage2_clean60n_h043_kd15_config import (
    A2WStage2Clean60nH043Kd15Cfg,
    A2WStage2Clean60nH043Kd15TrainCfg,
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
    'A2WStage2Clean60nH043Kd15PolishCfg',
    'A2WStage2Clean60nH043Kd15PolishTrainCfg',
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


class A2WStage2Clean60nH043Kd15PolishCfg(A2WStage2Clean60nH043Kd15Cfg):
    class commands(A2WStage2Clean60nH043Kd15Cfg.commands):
        # Full [60, 30, 40] N / 60 N norm from u=0 (warm-starting directly from H043_KD15 model_8000.pt)
        force_warmup_end_update = 0
        force_ramp_end_update = 0
        force_start_per_axis_max_xyz_n = [60.0, 30.0, 40.0]
        force_start_per_axis_max_n = 60.0
        force_start_norm_max_n = 60.0

    class rewards(A2WStage2Clean60nH043Kd15Cfg.rewards):
        hip_comfort_limit_rad = 0.08  # 14.32 deg -> 4.58 deg (strictly 0.0 penalty inside +-4.58 deg)

        class scales(A2WStage2Clean60nH043Kd15Cfg.rewards.scales):
            hip_comfort = -8.0
            hip_mirror = -1.0
            hip_deviation = -0.6
            ang_vel_xy = -0.25
            wheel_acc = -1.5e-5


class A2WStage2Clean60nH043Kd15PolishTrainCfg(A2WStage2Clean60nH043Kd15TrainCfg):
    class algorithm(A2WStage2Clean60nH043Kd15TrainCfg.algorithm):
        entropy_coef = 0.0015
        entropy_coef_start = 0.0015
        entropy_coef_end = 0.0003
        entropy_anneal_start_update = 200
        entropy_anneal_end_update = 3500
        max_log_std = -0.70

    class runner(A2WStage2Clean60nH043Kd15TrainCfg.runner):
        experiment_name = 'a2wz1_stage2_clean60n_h043_kd15_polish'
        max_iterations = 4000
        actor_freeze_updates = 200
        unfreeze_min_std = 0.22
