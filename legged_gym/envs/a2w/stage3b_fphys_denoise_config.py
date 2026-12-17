"""Stage 3B Config: strictly inherits Polish4K actuators/rewards/DR/noise (via A2WStage3aFphysCfg)
and adds denoised F_phys parameters (direct proprio_71 dq_arm/dq_g, cleaner singularity damping lambda,
unity-DC-gain causal LPF on skip F_phys, post-reset transient mask, outlier-robust Huber+MSE loss,
zero/small-force balanced sample weighting, and 4K cosine LR schedule).
"""
from legged_gym.envs.a2w.stage3a_fphys_config import (
    A2WStage3aFphysCfg,
    A2WStage3aFphysTrainCfg,
    SOURCE_ACTIVE_JOINTS,
    STAGE2_ALL_DOFS,
)

__all__ = [
    'A2WStage3bFphysDenoiseCfg',
    'A2WStage3bFphysDenoiseTrainCfg',
    'SOURCE_ACTIVE_JOINTS',
    'STAGE2_ALL_DOFS',
]


class A2WStage3bFphysDenoiseCfg(A2WStage3aFphysCfg):
    class env(A2WStage3aFphysCfg.env):
        # Denoised F_phys locked by pre-train GPU ablation probe (C7_dirDQ_lam05_lpf035):
        # nodr=2.43N (best), gainMin=0.946 (incl. 80N X), corr=[0.9983,0.9971,0.9966],
        # Full-DR clip=0.00000, noforce |F_phys|>20N cut 3.1x (13.2% -> 4.3%).
        fphys_use_direct_dq = True       # Use proprio_71[:, 36:42] & [:, 69:70] instead of differentiating q_arm_obs
        fphys_use_coriolis = True
        fphys_use_inertia = False        # Avoid amplifying noisy finite-diff ddq_arm into 50-150 N skip spikes
        fphys_damping_lambda = 0.05      # Selected by probe: >=94.6% DC gain at 80 N while slashing singular spikes
        fphys_clip_n = 150.0             # Same safety bound as Stage 3A (0.0000% clip in probe)
        fphys_dq_ema_alpha = 0.35        # Causal EMA on direct dq_arm_obs
        fphys_ddq_ema_alpha = 0.20       # Used only if fphys_use_inertia=True
        fphys_domega_ema_alpha = 0.25
        fphys_tau_lpf_alpha = 1.0        # Unity-DC-gain LPF on tau_arm entering RNEA (1.0 = off)
        fphys_skip_lpf_alpha = 0.35      # Selected by probe: unity-DC-gain causal LPF on skip F_phys (keeps raw tau in 86D MLP)
        stage3b_reset_ignore_steps = 2   # Ignore post-reset transient ticks (episode_length_buf < 2) in estimator loss


class A2WStage3bFphysDenoiseTrainCfg(A2WStage3aFphysTrainCfg):
    class policy(A2WStage3aFphysTrainCfg.policy):
        estimator_hidden_dims = [512, 256, 128]

    class algorithm(A2WStage3aFphysTrainCfg.algorithm):
        estimator_learning_rate = 1.0e-3
        estimator_lr_min = 5.0e-5
        estimator_lr_schedule = 'cosine'
        estimator_num_epochs = 5
        estimator_num_mini_batches = 4
        estimator_max_grad_norm = 1.0
        # Outlier-robust Huber+MSE blend & smooth zero/small-force balance (strictly NO artificial deadzone!)
        force_loss_mse_weight = 0.5
        force_loss_huber_weight = 0.5
        force_loss_huber_beta_n = 5.0    # Smooth quadratic inside 5 N, linear above 5 N (obs units = 5.0 * 0.02 = 0.10)
        force_zero_boost_weight = 1.0    # Smooth weight w = 1.0 + boost * exp(-||F_gt|| / decay_n)
        force_zero_boost_decay_n = 10.0  # 2.0x at 0 N, 1.61x at 5 N, 1.37x at 10 N, ~1.0x at 40-60 N

    class runner(A2WStage3aFphysTrainCfg.runner):
        experiment_name = 'a2wz1_stage3b_fphys_denoise_frozen_4k'
        max_iterations = 4000
        num_steps_per_env = 24
        actor_critic_frozen = True
