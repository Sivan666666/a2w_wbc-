"""Stage 4.1 Wheel-Chatter Polish Configuration.

Inherits A2WStage4ArmACfg & A2WStage4ArmATrainCfg (the accepted Stage 4 winner) and overrides ONLY
4 pre-existing reward scales (ZERO new reward names; _reward_action_rate_wheel slice fixed in
A2WStage4p1WheelPolishTask to true 4-wheel [18:22]):
1. wheel_acc:         -5.0e-6 -> -2.0e-5
2. action_rate_wheel:  0.0    -> -0.015  (true 4-wheel slice [18:22])
3. ang_vel_xy:        -1.5    -> -2.5
4. base_height:        0.50   ->  0.80   (target=0.43 m, sigma=0.04 unchanged)

Strictly preserves:
- base_height_target=0.43, control.damping['wheel']=1.5, Kd_leg=3.0, dof_vel=0.0, action_rate=-0.01
- thigh_calf_mirror=-0.8, feet_contact_number=1.0, Hip-A trio, tilt_comfort=-8.0
- dof_acc=-5.0e-6, leg_power=-8.0e-5, tracking_ang_vel=3.5, mu=0.85, [60,30,40] N, Stage 3B C7 F_phys.
"""
from legged_gym.envs.a2w.stage4_smooth_turn_config import (
    A2WStage4ArmACfg,
    A2WStage4ArmATrainCfg,
    SOURCE_ACTIVE_JOINTS,
    STAGE2_ALL_DOFS,
)

__all__ = [
    'A2WStage4p1WheelPolishCfg',
    'A2WStage4p1WheelPolishTrainCfg',
    'SOURCE_ACTIVE_JOINTS',
    'STAGE2_ALL_DOFS',
]


class A2WStage4p1WheelPolishCfg(A2WStage4ArmACfg):
    """Stage 4.1: 4 pre-existing reward scale overrides on top of Stage 4 Arm A."""

    class rewards(A2WStage4ArmACfg.rewards):
        base_height_target = 0.43

        class scales(A2WStage4ArmACfg.rewards.scales):
            wheel_acc = -2.0e-5
            action_rate_wheel = -0.015
            ang_vel_xy = -2.5
            base_height = 0.80


class A2WStage4p1WheelPolishTrainCfg(A2WStage4ArmATrainCfg):
    class algorithm(A2WStage4ArmATrainCfg.algorithm):
        # Stage 1 gentle 3K polish exploration schedule (protects converged Stage 4 stance)
        entropy_coef = 0.0010
        entropy_coef_start = 0.0010
        entropy_coef_end = 0.0002
        entropy_anneal_start_update = 150
        entropy_anneal_end_update = 2600
        max_log_std = -0.80
        # Stage 3 Estimator co-adaptation schedule (frozen new Actor-Critic, 1,000 updates)
        coadapt_lr_start = 1.5e-4
        coadapt_lr_min = 2.0e-5
        coadapt_updates = 1000

    class runner(A2WStage4ArmATrainCfg.runner):
        experiment_name = 'a2wz1_stage4p1_wheel_chatter_polish'
        max_iterations = 3000
        num_steps_per_env = 24
        save_interval = 1000
        actor_freeze_updates = 150
        unfreeze_min_std = 0.18
        estimator_frozen = True
