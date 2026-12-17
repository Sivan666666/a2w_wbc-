"""Stage 2 Clean 60N configuration: clean minimalist evolution directly on top of main / Stage 2.2.

Strictly excludes all Stage 2.3/2.4/2.5 reward walls (NO ee_pos_subcm, NO front_thigh_fold,
NO rear_wheel_x, NO base_height_floor, NO roll split, NO collision=-1.5 or -5.0 mirror).
Applies exactly 4 minimalist changes on top of Stage 2.2:
1. Physically aligned anisotropic [60, 30, 40] N (||F||_2 <= 60 N) force envelope (u=200..2200 ramp);
2. Linear PPO entropy_coef annealing (0.0020 -> 0.0004 over u=200..6000) + max_log_std = -0.70 cap;
3. Gentle symmetry nudge: thigh_calf_mirror = -0.8 (from -0.2; all other 29 Stage 2.2 scales untouched);
4. Comfortable non-singular EE workspace: pos_x [0.10, 0.72], ws_x [0.10, 0.76], ws_shoulder_max_radius = 0.76 m.
"""
from legged_gym.envs.a2w.stage2p2_force_config import (
    A2WStage2p2ForceCfg,
    A2WStage2p2ForceTrainCfg,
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
    'A2WStage2Clean60nCfg',
    'A2WStage2Clean60nTrainCfg',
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


class A2WStage2Clean60nCfg(A2WStage2p2ForceCfg):
    class goal_ee(A2WStage2p2ForceCfg.goal_ee):
        # Change 4a: Comfortable non-singular Z1 raw EE sampling box
        pos_x_range = [0.10, 0.72]
        pos_y_range = [-0.35, 0.35]
        pos_z_range = [0.10, 1.00]

    class commands(A2WStage2p2ForceCfg.commands):
        # Change 1: Physically aligned anisotropic [60, 30, 40] N / ||F||_2 <= 60 N curriculum
        # u=0..199 (frozen actor): hold [30, 30, 30] N / 40 N norm (warmstart parity with Stage 2.1 M5K)
        # u=200..2200 (2000 updates): linear expand to [60, 30, 40] N / 60 N norm
        # u=2200..8000 (5800 updates): full [60, 30, 40] N / 60 N steady refinement
        force_warmup_end_update = 200
        force_ramp_end_update = 2200
        force_start_per_axis_max_xyz_n = [30.0, 30.0, 30.0]
        force_start_per_axis_max_n = 30.0
        force_start_norm_max_n = 40.0
        force_per_axis_max_xyz_n = [60.0, 30.0, 40.0]
        force_per_axis_max_n = 60.0
        force_norm_max_n = 60.0
        force_zero_prob = 0.25
        force_duration_range_s = [2.0, 5.0]
        force_ramp_s = 0.40
        admittance_kp = 200.0  # strictly unchanged for UniFP eval_metrics.py parity

        # Nonzero 3-band stratified magnitude: 35% [3,15], 35% [15,35], 30% [35,60] N
        force_band_probs = [0.35, 0.35, 0.30]
        force_band_ranges_n = [[3.0, 15.0], [15.0, 35.0], [35.0, 60.0]]
        force_single_axis_prob = 0.30

        # Regime mixture: 25% zero, 22.5% passive, 20% active, 12.5% combined (net-bounded), 20% equilibrium
        force_regime_passive_prob = 0.225
        force_regime_active_prob = 0.200
        force_regime_combined_prob = 0.125
        force_regime_equilibrium_prob = 0.200

        # Change 4b: Admittance workspace clamp matched to Z1 comfortable reach (60 N / 200 N/m = 0.30 m)
        ws_x_range = [0.10, 0.76]
        ws_y_range = [-0.45, 0.45]
        ws_z_range = [0.12, 1.05]
        ws_shoulder_max_radius = 0.76

    class rewards(A2WStage2p2ForceCfg.rewards):
        # Strictly preserves ALL Stage 2.2 posture & tracking terms:
        # cond_ori z in [0.40, 0.65], -0.5 <-> -3.0; base_height = 0.35 (base_height_floor = 0.0);
        # collision = -0.5; hip_mirror = -0.2; arm_deviation = -0.1; tilt_comfort = -8.0;
        # ee_pos_coarse = 4.5, ee_pos_medium = 1.0, ee_pos_fine = 1.5.
        class scales(A2WStage2p2ForceCfg.rewards.scales):
            # Change 3: Gentle symmetry nudge (-0.2 -> -0.8); ALL other 29 Stage 2.2 scales strictly unchanged
            thigh_calf_mirror = -0.8


class A2WStage2Clean60nTrainCfg(A2WStage2p2ForceTrainCfg):
    class algorithm(A2WStage2p2ForceTrainCfg.algorithm):
        # Change 2: Linear entropy annealing (0.0020 -> 0.0004 over u=200..6000) + max_log_std = -0.70 hard cap
        entropy_coef = 0.0020
        entropy_coef_start = 0.0020
        entropy_coef_end = 0.0004
        entropy_anneal_start_update = 200
        entropy_anneal_end_update = 6000
        max_log_std = -0.70

    class runner(A2WStage2p2ForceTrainCfg.runner):
        experiment_name = 'a2wz1_stage2_clean60n'
        max_iterations = 8000
        actor_freeze_updates = 200
        unfreeze_min_std = 0.15
