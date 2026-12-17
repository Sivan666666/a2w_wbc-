"""Stage 4.2 Parked & Light-Load 6 Hz Arm-Buzz Polish Configuration.

Inherits A2WStage4p1WheelPolishCfg & A2WStage4p1WheelPolishTrainCfg and overrides ONLY
4 pre-existing reward scales (ZERO new reward names; _reward_action_rate_arm slice fixed in
A2WStage4p2ArmBuzzPolishTask to true 6-arm [12:18], inheriting [18:22] wheel fix from Stage 4.1):
1. low_speed_wheel_target: -0.01   -> -0.10   (10x stronger zero-speed wheel hold; preserves exp(-f_xy/10N) heavy-force exemption)
2. low_speed_wheel_actual: -0.05   -> -0.10
3. dof_acc_arm:            -2.5e-7 -> -3.0e-6 (6-arm joint acceleration damping, aligned with leg -5.0e-6)
4. action_rate_arm:         0.0    -> -0.005  (true 6-arm slice [12:18])

Strictly preserves all Stage 4.1 invariants:
- wheel_acc=-2.0e-5, action_rate_wheel=-0.015 ([18:22]), ang_vel_xy=-2.5, base_height=0.80 (target=0.43 m)
- control.damping['wheel']=1.5, Kd_leg=3.0, dof_vel=0.0, action_rate=-0.01, thigh_calf_mirror=-0.8
- feet_contact_number=1.0, Hip-A trio, tilt_comfort=-8.0, dof_acc=-5.0e-6, leg_power=-8.0e-5
- tracking_ang_vel=3.5, mu=0.85, [60,30,40] N, Stage 3B C7 denoised F_phys.
"""
from legged_gym.envs.a2w.stage4p1_wheel_polish_config import (
    A2WStage4p1WheelPolishCfg,
    A2WStage4p1WheelPolishTrainCfg,
    SOURCE_ACTIVE_JOINTS,
    STAGE2_ALL_DOFS,
)

__all__ = [
    'A2WStage4p2ArmBuzzPolishCfg',
    'A2WStage4p2ArmBuzzPolishTrainCfg',
    'SOURCE_ACTIVE_JOINTS',
    'STAGE2_ALL_DOFS',
]


class A2WStage4p2ArmBuzzPolishCfg(A2WStage4p1WheelPolishCfg):
    """Stage 4.2: 4 pre-existing reward scale overrides on top of Stage 4.1."""

    class rewards(A2WStage4p1WheelPolishCfg.rewards):
        base_height_target = 0.43

        class scales(A2WStage4p1WheelPolishCfg.rewards.scales):
            low_speed_wheel_target = -0.10
            low_speed_wheel_actual = -0.10
            dof_acc_arm = -3.0e-6
            action_rate_arm = -0.005


class A2WStage4p2ArmBuzzPolishTrainCfg(A2WStage4p1WheelPolishTrainCfg):
    class algorithm(A2WStage4p1WheelPolishTrainCfg.algorithm):
        # Stage 1 gentle 2.5K polish exploration schedule
        entropy_coef = 0.0008
        entropy_coef_start = 0.0008
        entropy_coef_end = 0.0002
        entropy_anneal_start_update = 150
        entropy_anneal_end_update = 2100
        max_log_std = -0.80
        # Stage 3 Estimator co-adaptation schedule (frozen new Actor-Critic, 1,000 updates)
        coadapt_lr_start = 1.5e-4
        coadapt_lr_min = 2.0e-5
        coadapt_updates = 1000

    class runner(A2WStage4p1WheelPolishTrainCfg.runner):
        experiment_name = 'a2wz1_stage4p2_parked_arm_buzz_polish'
        max_iterations = 2500
        num_steps_per_env = 24
        save_interval = 1000
        actor_freeze_updates = 150
        unfreeze_min_std = 0.18
        estimator_frozen = True
