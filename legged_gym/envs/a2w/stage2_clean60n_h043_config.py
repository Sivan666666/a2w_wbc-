"""Stage 2 Clean 60N H043 configuration: strict single-variable height lowering on top of Stage 2 Clean 60N.

Changes ONLY 3 smooth, bounded base_height parameters (inheriting A2WStage2Clean60nCfg):
1. rewards.base_height_target: 0.48 -> 0.43 m
2. rewards.base_height_sigma:  0.02 -> 0.04 m
3. rewards.scales.base_height: 0.35 -> 0.50

Strictly preserves:
- init_state.default_joint_angles = SOURCE_DEFAULTS and init_state.pos = [0.0, 0.0, 0.55] (warm-start parity)
- ZERO reward walls (base_height_floor=0.0, NO ee_pos_subcm/front_thigh_fold/rear_wheel_x/roll split)
- All other 29 reward scales, [60, 30, 40] N force curriculum, PPO entropy annealing 0.0020->0.0004 + max_log_std=-0.70,
  and comfortable EE workspace (pos_x [0.10, 0.72], ws_x [0.10, 0.76], r_sh <= 0.76 m).
"""
from legged_gym.envs.a2w.stage2_clean60n_config import (
    A2WStage2Clean60nCfg,
    A2WStage2Clean60nTrainCfg,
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
    'A2WStage2Clean60nH043Cfg',
    'A2WStage2Clean60nH043TrainCfg',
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


class A2WStage2Clean60nH043Cfg(A2WStage2Clean60nCfg):
    class rewards(A2WStage2Clean60nCfg.rewards):
        base_height_target = 0.43
        base_height_sigma = 0.04

        class scales(A2WStage2Clean60nCfg.rewards.scales):
            base_height = 0.50


class A2WStage2Clean60nH043TrainCfg(A2WStage2Clean60nTrainCfg):
    class runner(A2WStage2Clean60nTrainCfg.runner):
        experiment_name = 'a2wz1_stage2_clean60n_h043'
