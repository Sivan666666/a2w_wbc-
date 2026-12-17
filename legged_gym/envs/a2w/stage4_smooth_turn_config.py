"""Stage 4 Smooth-Turn Reward Tuning Configurations (Arm A & Arm B).

ZERO new _reward_* methods, ZERO new Task subclass (reuses A2WStage3bFphysDenoiseTask verbatim).
Strictly preserves ALL accepted Polish4K & Stage 3B invariants:
- action_rate = -0.01, action_rate_wheel = 0.0, dof_vel = 0.0, Kd_leg = 3.0
- thigh_calf_mirror = -0.8, feet_contact_number = 1.0
- Hip-A trio (hip_comfort_limit_rad = 0.08, hip_comfort = -8.0, hip_mirror = -1.0, hip_deviation = -0.6)
- tilt_comfort = -8.0, cond_ori [0.40, 0.65], [60, 30, 40] N full envelope from u=0
- Stage 3B C7 denoised F_phys (direct dq, lambda=0.05, coriolis=True, inertia=False, skip_lpf=0.35)

Shared 5 pre-existing reward scale overrides (Arm A & Arm B):
1. ang_vel_xy:        -0.25   -> -1.5
2. dof_acc (12 legs): -2.5e-7 -> -5.0e-6
3. leg_power (12 legs):-2.0e-5 -> -8.0e-5
4. wheel_acc:         -1.5e-5 -> -5.0e-6
5. tracking_ang_vel:   2.5    ->  3.5

Controlled single-arm difference:
- Arm A (arm_a_rew_h043_kd15): base_height_target = 0.43 m, control.damping['wheel'] = 1.5
- Arm B (arm_b_s22geo_h046_kd10): base_height_target = 0.46 m, control.damping['wheel'] = 1.0
"""
from legged_gym.envs.a2w.stage3b_fphys_denoise_config import (
    A2WStage3bFphysDenoiseCfg,
    A2WStage3bFphysDenoiseTrainCfg,
    SOURCE_ACTIVE_JOINTS,
    STAGE2_ALL_DOFS,
)

__all__ = [
    'A2WStage4ArmACfg',
    'A2WStage4ArmATrainCfg',
    'A2WStage4ArmBCfg',
    'A2WStage4ArmBTrainCfg',
    'STAGE4_ARMS',
    'SOURCE_ACTIVE_JOINTS',
    'STAGE2_ALL_DOFS',
]


class A2WStage4ArmACfg(A2WStage3bFphysDenoiseCfg):
    """Arm A (arm_a_rew_h043_kd15): 5 pre-existing reward overrides; preserves h=0.43, kd_wheel=1.5."""

    class rewards(A2WStage3bFphysDenoiseCfg.rewards):
        base_height_target = 0.43

        class scales(A2WStage3bFphysDenoiseCfg.rewards.scales):
            ang_vel_xy = -1.5
            dof_acc = -5.0e-6
            leg_power = -8.0e-5
            wheel_acc = -5.0e-6
            tracking_ang_vel = 3.5


class A2WStage4ArmBCfg(A2WStage4ArmACfg):
    """Arm B (arm_b_s22geo_h046_kd10): same 5 reward overrides + S2.2-inspired h=0.46 m & kd_wheel=1.0."""

    class control(A2WStage4ArmACfg.control):
        damping = dict(A2WStage4ArmACfg.control.damping, wheel=1.0)

    class rewards(A2WStage4ArmACfg.rewards):
        base_height_target = 0.46


class A2WStage4ArmATrainCfg(A2WStage3bFphysDenoiseTrainCfg):
    class algorithm(A2WStage3bFphysDenoiseTrainCfg.algorithm):
        # Stage 1 PPO schedule (identical to Polish4K)
        entropy_coef = 0.0015
        entropy_coef_start = 0.0015
        entropy_coef_end = 0.0003
        entropy_anneal_start_update = 200
        entropy_anneal_end_update = 3500
        max_log_std = -0.70
        # Stage 3 Estimator co-adaptation schedule (frozen new Actor-Critic, 1,000 updates)
        coadapt_lr_start = 2.0e-4
        coadapt_lr_min = 3.0e-5
        coadapt_updates = 1000

    class runner(A2WStage3bFphysDenoiseTrainCfg.runner):
        experiment_name = 'a2wz1_stage4_arm_a_rew_h043_kd15'
        max_iterations = 4000
        num_steps_per_env = 24
        actor_freeze_updates = 200
        unfreeze_min_std = 0.22
        estimator_frozen = True


class A2WStage4ArmBTrainCfg(A2WStage4ArmATrainCfg):
    class runner(A2WStage4ArmATrainCfg.runner):
        experiment_name = 'a2wz1_stage4_arm_b_s22geo_h046_kd10'


STAGE4_ARMS = {
    'arm_a': {
        'arm_id': 'arm_a_rew_h043_kd15',
        'cfg_cls': A2WStage4ArmACfg,
        'train_cls': A2WStage4ArmATrainCfg,
        'expected_height_target': 0.43,
        'expected_kd_wheel': 1.5,
        'hud_prefix_m4k': 'Stage4-ArmA-H043-KD15 M4K',
        'hud_prefix_final': 'Stage4-ArmA-H043-KD15 M4K+E1K',
    },
    'arm_b': {
        'arm_id': 'arm_b_s22geo_h046_kd10',
        'cfg_cls': A2WStage4ArmBCfg,
        'train_cls': A2WStage4ArmBTrainCfg,
        'expected_height_target': 0.46,
        'expected_kd_wheel': 1.0,
        'hud_prefix_m4k': 'Stage4-ArmB-H046-KD10 M4K',
        'hud_prefix_final': 'Stage4-ArmB-H046-KD10 M4K+E1K',
    },
}
