"""Stage 2.1 configuration: preserves forward-leaning posture while fixing pitch-line termination,
aligning EE/admittance to orthogonal horizontal base_yaw frame, and adding stratified small-force sampling."""
from legged_gym.envs.a2w.stage2_force_config import (
    A2WStage2ForceCfg,
    A2WStage2ForceTrainCfg,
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
    'A2WStage2p1ForceCfg',
    'A2WStage2p1ForceTrainCfg',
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


class A2WStage2p1ForceCfg(A2WStage2ForceCfg):
    class commands(A2WStage2ForceCfg.commands):
        # Isomorphic warm-start from Stage 2 M10K: full force range from update 0
        force_warmup_end_update = 0
        force_ramp_end_update = 0
        # Fix 3: Stratified magnitude + single-axis mixture (keeps force_zero_prob=0.25, +-30N / <=40N bounds)
        force_small_band_prob = 0.35
        force_small_band_range_n = [3.0, 15.0]
        force_high_band_range_n = [15.0, 40.0]
        force_single_axis_prob = 0.30

    class rewards(A2WStage2ForceCfg.rewards):
        # Guardrails kept strictly identical to Stage 2 / TurnParity:
        # base_height_target = 0.48, base_height_sigma = 0.02, orientation = -0.5
        # Fix 1b: High-angle soft fence (>35 deg = 0.61 rad) while 0 penalty inside natural bow <= 35 deg
        tilt_comfort_limit_rad = 0.61

        class scales(A2WStage2ForceCfg.rewards.scales):
            tilt_comfort = -8.0


class A2WStage2p1ForceTrainCfg(A2WStage2ForceTrainCfg):
    class runner(A2WStage2ForceTrainCfg.runner):
        experiment_name = 'a2wz1_stage2p1_force_polish'
        max_iterations = 5000
        actor_freeze_updates = 200
        unfreeze_min_std = 0.15
