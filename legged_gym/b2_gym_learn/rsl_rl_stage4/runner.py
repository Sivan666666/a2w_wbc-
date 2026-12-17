"""Stage 4 Dual-Mode Runner:
1. mode='ppo_frozen_estimator' (Stage 1): PPO updates Actor-Critic (Critic warmup 0..199 -> full PPO 200..3999)
   while keeping Stage 3B ResidualForceEstimator 100% bit-exact frozen.
2. mode='coadapt_frozen_actor' (Stage 3): 100% freezes the winning arm's 17/17 Actor-Critic tensors
   (ppo_policy_updates = 0) and runs 1,000-update supervised estimator co-adaptation using Stage 3B's
   exact C7 denoised F_phys + Huber+MSE + smooth zero/small-force weighting (zero deadzone).
3. mode='eval': inference-only unified loader for rsl_rl_stage4_v1 checkpoints.
"""
import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from legged_gym.b2_gym_learn.rsl_rl_stage2.actor_critic import ActorCriticStage2LogStd
from legged_gym.b2_gym_learn.rsl_rl_stage3a.estimator import ResidualForceEstimatorStage3A
from legged_gym.b2_gym_learn.rsl_rl_stage3a.runner import Stage3AAlgorithmProxy, state_dict_tensor_hashes
from .ppo_frozen_est import PPOStage4FrozenEstimator


class Stage4DualModeRunner:
    def __init__(self, env, train_cfg, mode='eval', device='cpu'):
        assert mode in ('ppo_frozen_estimator', 'coadapt_frozen_actor', 'eval')
        self.env = env
        self.mode = mode
        self.device = torch.device(device)
        self.cfg = train_cfg['runner']
        self.alg_cfg = train_cfg['algorithm']
        self.policy_cfg = train_cfg['policy']

        assert env.num_actor_obs == 252
        assert env.stage3_num_proprio_history == 24 * 86
        assert env.num_estimator_output == 6
        assert env.num_privileged_obs == 131
        assert env.num_actions == 22

        self.actor_input_dim = env.num_actor_obs + env.num_estimator_output  # 258
        self.actor_critic = ActorCriticStage2LogStd(
            num_actor_input=self.actor_input_dim,
            num_critic_obs=env.num_privileged_obs,
            num_actions=env.num_actions,
            actor_hidden_dims=tuple(self.policy_cfg['actor_hidden_dims']),
            critic_hidden_dims=tuple(self.policy_cfg['critic_hidden_dims']),
            init_log_std=float(self.policy_cfg.get('init_log_std', 0.0)),
        ).to(self.device)
        self.estimator = ResidualForceEstimatorStage3A(
            num_proprio_input=env.stage3_num_proprio_history,
            frame_dim=env.stage3_proprio_single_dim,
            num_output=env.num_estimator_output,
            hidden_dims=tuple(self.policy_cfg.get('estimator_hidden_dims', (512, 256, 128))),
            zero_init_delta_f=True,
        ).to(self.device)

        self.num_steps_per_env = int(self.cfg['num_steps_per_env'])
        self.tot_timesteps = 0
        self.tot_time = 0.0
        self.current_learning_iteration = 0
        self.completed_updates = 0
        self.unfroze_actor = False

        if mode == 'ppo_frozen_estimator':
            self.alg = PPOStage4FrozenEstimator(
                actor_critic=self.actor_critic,
                estimator=self.estimator,
                num_learning_epochs=self.alg_cfg['num_learning_epochs'],
                num_mini_batches=self.alg_cfg['num_mini_batches'],
                clip_param=self.alg_cfg['clip_param'],
                gamma=self.alg_cfg['gamma'],
                lam=self.alg_cfg['lam'],
                value_loss_coef=self.alg_cfg['value_loss_coef'],
                entropy_coef=self.alg_cfg['entropy_coef'],
                learning_rate=self.alg_cfg['learning_rate'],
                max_grad_norm=self.alg_cfg['max_grad_norm'],
                use_clipped_value_loss=self.alg_cfg['use_clipped_value_loss'],
                schedule=self.alg_cfg['schedule'],
                desired_kl=self.alg_cfg['desired_kl'],
                lr_min=self.alg_cfg.get('lr_min', 1.0e-5),
                lr_max=self.alg_cfg.get('lr_max', 1.0e-2),
                max_log_std=self.alg_cfg.get('max_log_std', -0.70),
                device=device,
            )
            self.alg.init_storage(
                num_envs=env.num_envs,
                num_transitions_per_env=self.num_steps_per_env,
                actor_input_dim=self.actor_input_dim,
                proprio_history_dim=env.stage3_num_proprio_history,
                critic_obs_dim=env.num_privileged_obs,
                estimator_target_dim=env.num_estimator_output,
                actions_dim=env.num_actions,
            )
            self.estimator_optimizer = None
        elif mode == 'coadapt_frozen_actor':
            self._freeze_actor_critic()
            self.estimator_lr = float(self.alg_cfg.get('coadapt_lr_start', 2.0e-4))
            self.estimator_lr_min = float(self.alg_cfg.get('coadapt_lr_min', 3.0e-5))
            self.estimator_num_epochs = int(self.alg_cfg.get('estimator_num_epochs', 5))
            self.estimator_num_mini_batches = int(self.alg_cfg.get('estimator_num_mini_batches', 4))
            self.max_grad_norm = float(self.alg_cfg.get('estimator_max_grad_norm', 1.0))

            self.force_loss_mse_weight = float(self.alg_cfg.get('force_loss_mse_weight', 0.5))
            self.force_loss_huber_weight = float(self.alg_cfg.get('force_loss_huber_weight', 0.5))
            self.force_loss_huber_beta_obs = float(self.alg_cfg.get('force_loss_huber_beta_n', 5.0)) * 0.02
            self.force_zero_boost_weight = float(self.alg_cfg.get('force_zero_boost_weight', 1.0))
            self.force_zero_boost_decay_n = float(self.alg_cfg.get('force_zero_boost_decay_n', 10.0))

            self.estimator_optimizer = optim.Adam(self.estimator.parameters(), lr=self.estimator_lr)
            ac_ids = {id(p) for p in self.actor_critic.parameters()}
            est_ids = {id(p) for g in self.estimator_optimizer.param_groups for p in g['params']}
            assert ac_ids.isdisjoint(est_ids), 'Frozen Actor-Critic and Estimator must be strictly disjoint!'
            self.alg = Stage3AAlgorithmProxy(self.actor_critic, self.estimator)

            self.buf_proprio = torch.zeros(
                self.num_steps_per_env, env.num_envs, env.stage3_num_proprio_history,
                device=self.device, dtype=torch.float,
            )
            self.buf_target = torch.zeros(
                self.num_steps_per_env, env.num_envs, 6,
                device=self.device, dtype=torch.float,
            )
            self.buf_fphys = torch.zeros(
                self.num_steps_per_env, env.num_envs, 3,
                device=self.device, dtype=torch.float,
            )
            self.buf_valid = torch.ones(
                self.num_steps_per_env, env.num_envs,
                device=self.device, dtype=torch.bool,
            )
            self._step_ptr = 0
        else:
            self._freeze_actor_critic()
            self._freeze_estimator()
            self.estimator_optimizer = None
            self.alg = Stage3AAlgorithmProxy(self.actor_critic, self.estimator)

    def _freeze_actor_critic(self):
        self.actor_critic.eval()
        for p in self.actor_critic.parameters():
            p.requires_grad_(False)

    def _freeze_estimator(self):
        self.estimator.eval()
        for p in self.estimator.parameters():
            p.requires_grad_(False)

    def actor_critic_hashes(self):
        return state_dict_tensor_hashes(self.actor_critic.state_dict())

    def estimator_hashes(self):
        return state_dict_tensor_hashes(self.estimator.state_dict())

    def warm_start_from_stage3b(self, stage3b_ckpt_path):
        loaded = torch.load(str(stage3b_ckpt_path), map_location=self.device)
        assert loaded.get('format') == 'rsl_rl_stage3b_v1', 'Expected rsl_rl_stage3b_v1, got %s' % loaded.get('format')
        self.actor_critic.load_state_dict(loaded['model_state_dict'])
        self.estimator.load_state_dict(loaded['estimator_state_dict'])
        if self.mode == 'ppo_frozen_estimator':
            self.alg.freeze_estimator()
        elif self.mode == 'coadapt_frozen_actor':
            self._freeze_actor_critic()
        return loaded

    def warm_start_from_stage4(self, stage4_ckpt_path):
        loaded = torch.load(str(stage4_ckpt_path), map_location=self.device)
        assert loaded.get('format') == 'rsl_rl_stage4_v1', 'Expected rsl_rl_stage4_v1, got %s' % loaded.get('format')
        self.actor_critic.load_state_dict(loaded['model_state_dict'])
        self.estimator.load_state_dict(loaded['estimator_state_dict'])
        if self.mode == 'ppo_frozen_estimator':
            self.alg.freeze_estimator()
        elif self.mode == 'coadapt_frozen_actor':
            self._freeze_actor_critic()
        return loaded

    def set_estimator_lr(self, lr):
        self.estimator_lr = float(lr)
        for pg in self.estimator_optimizer.param_groups:
            pg['lr'] = self.estimator_lr

    def reset_coadapt_buffer(self):
        self._step_ptr = 0

    @torch.no_grad()
    def act_frozen_and_record(self, obs_dict):
        assert self.mode == 'coadapt_frozen_actor'
        self.actor_critic.eval()
        self.estimator.eval()
        proprio = obs_dict['proprio_history']
        target = obs_dict['estimator_target']
        f_phys_obs = obs_dict['f_phys_obs']
        valid_mask = obs_dict.get('valid_est_mask', None)

        est_pred = self.estimator(proprio, f_phys_obs=f_phys_obs).detach()
        actor_input = torch.cat((obs_dict['actor_obs'], est_pred), dim=-1)
        actions = self.actor_critic.act_inference(actor_input).detach()

        self.buf_proprio[self._step_ptr].copy_(proprio)
        self.buf_target[self._step_ptr].copy_(target)
        self.buf_fphys[self._step_ptr].copy_(f_phys_obs)
        if valid_mask is not None:
            self.buf_valid[self._step_ptr].copy_(valid_mask)
        else:
            self.buf_valid[self._step_ptr].fill_(True)
        self._step_ptr += 1
        return actions, est_pred

    def update_estimator_coadapt(self):
        """Stage 3: exact Stage 3B Huber+MSE + smooth zero/small-force balanced update (Actor-Critic 100% frozen)."""
        assert self.mode == 'coadapt_frozen_actor'
        assert self._step_ptr == self.num_steps_per_env
        assert all(not p.requires_grad for p in self.actor_critic.parameters())

        self.estimator.train()
        total_n = self.num_steps_per_env * self.env.num_envs
        flat_proprio = self.buf_proprio.reshape(total_n, -1)
        flat_target = self.buf_target.reshape(total_n, 6)
        flat_fphys = self.buf_fphys.reshape(total_n, 3)
        flat_valid = self.buf_valid.reshape(total_n)

        valid_idx = flat_valid.nonzero(as_tuple=False).flatten()
        if valid_idx.numel() < self.estimator_num_mini_batches:
            valid_idx = torch.arange(total_n, device=self.device)
        n_valid = int(valid_idx.numel())
        valid_frac = float(n_valid) / float(max(total_n, 1))
        mb_size = n_valid // self.estimator_num_mini_batches

        mean_est_loss = 0.0
        mean_v_loss = 0.0
        mean_f_loss = 0.0
        est_v_sq_sum = 0.0
        est_f_sq_sum = 0.0
        est_f_zero_sq_sum = 0.0
        est_f_zero_cnt = 0
        fphys_sq_sum = 0.0
        delta_f_sq_sum = 0.0
        est_count = 0
        num_steps = 0

        for _ in range(self.estimator_num_epochs):
            perm = valid_idx[torch.randperm(n_valid, device=self.device)]
            for bi in range(self.estimator_num_mini_batches):
                idx = perm[bi * mb_size:(bi + 1) * mb_size]
                ph_b = flat_proprio[idx]
                tg_b = flat_target[idx]
                fp_b = flat_fphys[idx]

                v_hat, fp_ext, df_hat, f_hat = self.estimator.predict_components(ph_b, f_phys_obs=fp_b)
                v_loss = F.mse_loss(v_hat, tg_b[:, :3])

                f_gt_n = torch.norm(tg_b[:, 3:6] / 0.02, dim=-1)
                sample_w = 1.0 + self.force_zero_boost_weight * torch.exp(-f_gt_n / self.force_zero_boost_decay_n)
                sample_w = sample_w / sample_w.mean().clamp_min(1e-6)

                f_res_target = tg_b[:, 3:6] - fp_ext
                per_sample_mse = (df_hat - f_res_target).square().mean(dim=-1)
                per_sample_huber = F.smooth_l1_loss(
                    df_hat, f_res_target, reduction='none', beta=self.force_loss_huber_beta_obs
                ).mean(dim=-1)
                per_sample_f = self.force_loss_mse_weight * per_sample_mse + self.force_loss_huber_weight * per_sample_huber
                f_loss = (sample_w * per_sample_f).mean()

                est_loss = 0.5 * (v_loss + f_loss)
                self.estimator_optimizer.zero_grad()
                est_loss.backward()
                nn.utils.clip_grad_norm_(self.estimator.parameters(), self.max_grad_norm)
                self.estimator_optimizer.step()

                mean_est_loss += float(est_loss.item())
                mean_v_loss += float(v_loss.item())
                mean_f_loss += float(f_loss.item())
                num_steps += 1
                with torch.no_grad():
                    dv = (v_hat - tg_b[:, :3]) / 2.0
                    df_err = (f_hat - tg_b[:, 3:6]) / 0.02
                    fp_err = (fp_ext - tg_b[:, 3:6]) / 0.02
                    df_mag = df_hat / 0.02
                    est_v_sq_sum += float(dv.square().sum(dim=-1).sum().item())
                    est_f_sq_sum += float(df_err.square().sum(dim=-1).sum().item())
                    fphys_sq_sum += float(fp_err.square().sum(dim=-1).sum().item())
                    delta_f_sq_sum += float(df_mag.square().sum(dim=-1).sum().item())
                    z_m = f_gt_n <= 1e-6
                    if bool(z_m.any()):
                        est_f_zero_sq_sum += float(df_err[z_m].square().sum(dim=-1).sum().item())
                        est_f_zero_cnt += int(z_m.sum().item())
                    est_count += int(tg_b.shape[0])

        self._step_ptr = 0
        self.estimator.eval()
        return {
            'mean_estimator_loss': mean_est_loss / max(num_steps, 1),
            'mean_v_loss': mean_v_loss / max(num_steps, 1),
            'mean_f_res_loss': mean_f_loss / max(num_steps, 1),
            'est_v_base_rmse_m_s': float(math.sqrt(est_v_sq_sum / max(est_count, 1))),
            'est_f_ee_rmse_N': float(math.sqrt(est_f_sq_sum / max(est_count, 1))),
            'est_f_zero_rmse_N': float(math.sqrt(est_f_zero_sq_sum / max(est_f_zero_cnt, 1))) if est_f_zero_cnt > 0 else 0.0,
            'f_phys_rmse_N': float(math.sqrt(fphys_sq_sum / max(est_count, 1))),
            'delta_f_rms_N': float(math.sqrt(delta_f_sq_sum / max(est_count, 1))),
            'valid_sample_frac': valid_frac,
            'estimator_learning_rate': float(self.estimator_lr),
        }

    def save(self, path, extra=None):
        rng_state = {
            'python': random.getstate(),
            'numpy': np.random.get_state(),
            'torch_cpu': torch.get_rng_state(),
            'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
        payload = {
            'format': 'rsl_rl_stage4_v1',
            'mode': self.mode,
            'model_state_dict': self.actor_critic.state_dict(),
            'estimator_state_dict': self.estimator.state_dict(),
            'iter': int(self.current_learning_iteration),
            'tot_timesteps': int(self.tot_timesteps),
            'tot_time': float(self.tot_time),
            'global_steps': int(self.env.global_steps),
            'low_speed_wheel_ramp': float(self.env.low_speed_wheel_ramp),
            'force_curriculum_scale': float(self.env.force_curriculum_scale),
            'unfroze_actor': bool(self.unfroze_actor),
            'dims': {
                'actor_obs': self.env.num_actor_obs,
                'actor_input': self.actor_input_dim,
                'proprio_single': self.env.stage3_proprio_single_dim,
                'proprio_frame_stack': self.env.stage3_proprio_frame_stack,
                'proprio_history': self.env.stage3_num_proprio_history,
                'estimator_output': self.env.num_estimator_output,
                'critic_obs': self.env.num_privileged_obs,
                'actions': self.env.num_actions,
            },
            'rng_state': rng_state,
        }
        if self.mode == 'ppo_frozen_estimator':
            payload['optimizer_state_dict'] = self.alg.optimizer.state_dict()
            payload['learning_rate'] = float(self.alg.learning_rate)
            payload['estimator_frozen'] = True
        elif self.mode == 'coadapt_frozen_actor':
            payload['estimator_optimizer_state_dict'] = self.estimator_optimizer.state_dict()
            payload['estimator_learning_rate'] = float(self.estimator_lr)
            payload['actor_critic_frozen'] = True
        if extra:
            payload.update(extra)
        torch.save(payload, path)

    def load(self, path, load_optimizer=False, restore_rng=False):
        loaded = torch.load(str(path), map_location=self.device)
        assert loaded.get('format') == 'rsl_rl_stage4_v1', 'Expected rsl_rl_stage4_v1, got %s' % loaded.get('format')
        self.actor_critic.load_state_dict(loaded['model_state_dict'])
        self.estimator.load_state_dict(loaded['estimator_state_dict'])
        if load_optimizer:
            if self.mode == 'ppo_frozen_estimator' and 'optimizer_state_dict' in loaded:
                self.alg.optimizer.load_state_dict(loaded['optimizer_state_dict'])
                self.alg.set_learning_rate(float(loaded.get('learning_rate', self.alg.learning_rate)))
                self.unfroze_actor = bool(loaded.get('unfroze_actor', False))
            elif self.mode == 'coadapt_frozen_actor' and 'estimator_optimizer_state_dict' in loaded:
                self.estimator_optimizer.load_state_dict(loaded['estimator_optimizer_state_dict'])
                self.set_estimator_lr(float(loaded.get('estimator_learning_rate', self.estimator_lr)))
            self.env.global_steps = int(loaded.get('global_steps', 0))
            self.env.low_speed_wheel_ramp = float(loaded.get('low_speed_wheel_ramp', 1.0))
            self.env.force_curriculum_scale = float(loaded.get('force_curriculum_scale', 1.0))
            self.tot_timesteps = int(loaded.get('tot_timesteps', 0))
            self.tot_time = float(loaded.get('tot_time', 0.0))
        if self.mode == 'ppo_frozen_estimator':
            self.alg.freeze_estimator()
        elif self.mode == 'coadapt_frozen_actor':
            self._freeze_actor_critic()
        else:
            self._freeze_actor_critic()
            self._freeze_estimator()
        self.current_learning_iteration = int(loaded['iter'])
        self.completed_updates = self.current_learning_iteration
        if restore_rng and 'rng_state' in loaded and loaded['rng_state'] is not None:
            rs = loaded['rng_state']
            random.setstate(rs['python'])
            np.random.set_state(rs['numpy'])
            torch.set_rng_state(rs['torch_cpu'].cpu())
            if rs.get('torch_cuda') is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all([s.cpu() for s in rs['torch_cuda']])
        return loaded

    def get_inference_policy(self):
        self.actor_critic.eval()
        self.estimator.eval()

        def policy(obs_dict):
            est_pred = self.estimator(obs_dict['proprio_history'], f_phys_obs=obs_dict.get('f_phys_obs')).detach()
            actor_input = torch.cat((obs_dict['actor_obs'], est_pred), dim=-1)
            return self.actor_critic.act_inference(actor_input)

        return policy

    def predict_estimator(self, obs_dict):
        self.estimator.eval()
        with torch.no_grad():
            return self.estimator(obs_dict['proprio_history'], f_phys_obs=obs_dict.get('f_phys_obs')).detach()
