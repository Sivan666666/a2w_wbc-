"""Stage 2.2 configuration: task-conditioned orientation (level when high-Z unloaded, forward-lean when low/heavy-force)
and smooth 3D EE force expansion from 40 N to 100 N with 3-band stratified sampling and reinforced equilibrium."""
from legged_gym.envs.a2w.stage2p1_force_config import (
    A2WStage2p1ForceCfg,
    A2WStage2p1ForceTrainCfg,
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
    'A2WStage2p2ForceCfg',
    'A2WStage2p2ForceTrainCfg',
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


class A2WStage2p2ForceCfg(A2WStage2p1ForceCfg):
    class commands(A2WStage2p1ForceCfg.commands):
        # Smooth curriculum continuing from Stage 2.1's mastered 40 N up to 100 N:
        # u=0..199 (frozen actor): hold 30 N per-axis / 40 N norm
        # u=200..3200: linear expand to 100 N per-axis / 100 N norm
        # u=3200..10000: full 100 N
        force_warmup_end_update = 200
        force_ramp_end_update = 3200
        force_start_per_axis_max_n = 30.0
        force_start_norm_max_n = 40.0
        force_per_axis_max_n = 100.0
        force_norm_max_n = 100.0
        force_zero_prob = 0.25
        force_duration_range_s = [2.0, 5.0]
        force_ramp_s = 0.40
        admittance_kp = 200.0  # unchanged for strict Stage 2 / UniFP eval_metrics.py parity

        # Nonzero 3-band magnitude strata at full 100 N (proportionally scaled during 40->100N ramp)
        force_band_probs = [0.25, 0.35, 0.40]
        force_band_ranges_n = [[3.0, 15.0], [15.0, 45.0], [45.0, 100.0]]
        force_single_axis_prob = 0.30

        # Regime mixture: 25% zero, 22.5% passive, 20% active, 12.5% combined, 20% equilibrium
        force_regime_passive_prob = 0.225
        force_regime_active_prob = 0.200
        force_regime_combined_prob = 0.125
        force_regime_equilibrium_prob = 0.200

    class rewards(A2WStage2p1ForceCfg.rewards):
        # Guardrails strictly preserved:
        # base_height_target = 0.48, base_height_sigma = 0.02, tilt_comfort_limit_rad = 0.61,
        # scales.tilt_comfort = -8.0, scales.orientation = -0.5 (base scale)
        # Upgrade 1: Task-conditioned orientation weight:
        # w_ori(z_tgt, F) = -(0.5 + 2.5 * smoothstep(z_tgt, 0.40, 0.65) * exp(-(max(||F_ext||, ||F_cmd||) / 15.0)^2))
        cond_ori_extra_scale = 2.5
        cond_ori_z_low = 0.40
        cond_ori_z_high = 0.65
        cond_ori_force_sigma_n = 15.0


class A2WStage2p2ForceTrainCfg(A2WStage2p1ForceTrainCfg):
    class runner(A2WStage2p1ForceTrainCfg.runner):
        experiment_name = 'a2wz1_stage2p2_condpose_force100n'
        max_iterations = 10000
        actor_freeze_updates = 200
        unfreeze_min_std = 0.15
