"""Frozen-base Stage 3A supervised residual estimator runner (ZERO PPO / Actor-Critic updates)."""
import hashlib
import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from legged_gym.b2_gym_learn.rsl_rl_stage2.actor_critic import ActorCriticStage2LogStd
from .estimator import ResidualForceEstimatorStage3A


def state_dict_tensor_hashes(state_dict):
    out = {}
    for k in sorted(state_dict.keys()):
        t = state_dict[k]
        if torch.is_tensor(t):
            arr = t.detach().cpu().contiguous().numpy()
            out[k] = {
                'shape': list(arr.shape),
                'dtype': str(arr.dtype),
                'sha256': hashlib.sha256(arr.tobytes()).hexdigest(),
            }
    return out


class Stage3AAlgorithmProxy:
    """Compatibility shim exposing .actor_critic and .estimator for unified eval scripts."""

    def __init__(self, actor_critic, estimator):
        self.actor_critic = actor_critic
        self.estimator = estimator


class Stage3AFrozenRunner:
    """Runner that strictly freezes Polish4K Actor/Critic/log_std and trains ONLY ResidualForceEstimatorStage3A."""

    def __init__(self, env, train_cfg, device='cpu'):
        self.env = env
        self.device = torch.device(device)
        self.cfg = train_cfg['runner']
        self.alg_cfg = train_cfg['algorithm']
        self.policy_cfg = train_cfg['policy']

        assert env.num_actor_obs == 252, 'Expected 252D actor_obs, got %d' % env.num_actor_obs
        assert env.stage3_num_proprio_history == 24 * 86, 'Expected 2064D proprio history, got %d' % env.stage3_num_proprio_history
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

        # Strictly freeze ALL Actor, Critic, and log_std parameters (no optimizer created for actor_critic)
        self._freeze_actor_critic()

        self.estimator_lr = float(self.alg_cfg.get('estimator_learning_rate', 1.0e-3))
        self.estimator_lr_min = float(self.alg_cfg.get('estimator_lr_min', 2.0e-4))
        self.estimator_num_epochs = int(self.alg_cfg.get('estimator_num_epochs', 5))
        self.estimator_num_mini_batches = int(self.alg_cfg.get('estimator_num_mini_batches', 4))
        self.max_grad_norm = float(self.alg_cfg.get('estimator_max_grad_norm', 1.0))

        self.estimator_optimizer = optim.Adam(self.estimator.parameters(), lr=self.estimator_lr)
        ac_ids = {id(p) for p in self.actor_critic.parameters()}
        est_ids = {id(p) for g in self.estimator_optimizer.param_groups for p in g['params']}
        assert ac_ids.isdisjoint(est_ids), 'Frozen Actor-Critic and Estimator parameters MUST be strictly disjoint!'

        self.alg = Stage3AAlgorithmProxy(self.actor_critic, self.estimator)

        self.num_steps_per_env = int(self.cfg['num_steps_per_env'])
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
        self._step_ptr = 0

        self.tot_timesteps = 0
        self.tot_time = 0.0
        self.current_learning_iteration = 0
        self.completed_updates = 0

    def _freeze_actor_critic(self):
        self.actor_critic.eval()
        for p in self.actor_critic.parameters():
            p.requires_grad_(False)

    def load_frozen_base_polish4k(self, base_ckpt_path):
        """Load ONLY actor_critic state_dict from Polish4K model_4000.pt and lock it frozen."""
        loaded = torch.load(str(base_ckpt_path), map_location=self.device)
        assert loaded.get('format') == 'rsl_rl_stage2_v1', 'Unexpected Stage 2 base format: %s' % loaded.get('format')
        self.actor_critic.load_state_dict(loaded['model_state_dict'])
        self._freeze_actor_critic()
        return loaded

    def actor_critic_hashes(self):
        return state_dict_tensor_hashes(self.actor_critic.state_dict())

    def set_estimator_lr(self, lr):
        self.estimator_lr = float(lr)
        for pg in self.estimator_optimizer.param_groups:
            pg['lr'] = self.estimator_lr

    def reset_buffer(self):
        self._step_ptr = 0

    @torch.no_grad()
    def act_frozen_and_record(self, obs_dict, use_f_phys_only=False):
        """Deterministic frozen Actor inference with strictly .detach() estimator output."""
        self.actor_critic.eval()
        self.estimator.eval()
        proprio = obs_dict['proprio_history']
        target = obs_dict['estimator_target']
        f_phys_obs = obs_dict['f_phys_obs']

        est_pred = self.estimator(proprio, f_phys_obs=f_phys_obs).detach()
        if use_f_phys_only:
            est_for_actor = torch.cat((est_pred[:, :3], f_phys_obs), dim=-1)
        else:
            est_for_actor = est_pred

        actor_input = torch.cat((obs_dict['actor_obs'], est_for_actor), dim=-1)
        actions = self.actor_critic.act_inference(actor_input).detach()

        self.buf_proprio[self._step_ptr].copy_(proprio)
        self.buf_target[self._step_ptr].copy_(target)
        self.buf_fphys[self._step_ptr].copy_(f_phys_obs)
        self._step_ptr += 1
        return actions, est_pred

    def update_estimator(self):
        """Pure supervised residual MSE update on Estimator ONLY (zero Actor/Critic grad or step)."""
        assert self._step_ptr == self.num_steps_per_env
        assert all(not p.requires_grad for p in self.actor_critic.parameters())

        self.estimator.train()
        total_n = self.num_steps_per_env * self.env.num_envs
        flat_proprio = self.buf_proprio.reshape(total_n, -1)
        flat_target = self.buf_target.reshape(total_n, 6)
        flat_fphys = self.buf_fphys.reshape(total_n, 3)

        mb_size = total_n // self.estimator_num_mini_batches
        mean_est_loss = 0.0
        mean_v_loss = 0.0
        mean_f_loss = 0.0
        est_v_sq_sum = 0.0
        est_f_sq_sum = 0.0
        fphys_sq_sum = 0.0
        delta_f_sq_sum = 0.0
        est_count = 0
        num_steps = 0

        for _ in range(self.estimator_num_epochs):
            perm = torch.randperm(total_n, device=self.device)
            for bi in range(self.estimator_num_mini_batches):
                idx = perm[bi * mb_size:(bi + 1) * mb_size]
                ph_b = flat_proprio[idx]
                tg_b = flat_target[idx]
                fp_b = flat_fphys[idx]

                v_hat, fp_ext, df_hat, f_hat = self.estimator.predict_components(ph_b, f_phys_obs=fp_b)
                # Explicit residual supervision: v_hat -> v_gt, delta_F -> (F_gt - F_phys)
                v_loss = F.mse_loss(v_hat, tg_b[:, :3])
                f_res_target = tg_b[:, 3:6] - fp_ext
                f_loss = F.mse_loss(df_hat, f_res_target)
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
                    est_count += int(tg_b.shape[0])

        self._step_ptr = 0
        self.estimator.eval()
        return {
            'mean_estimator_loss': mean_est_loss / max(num_steps, 1),
            'mean_v_loss': mean_v_loss / max(num_steps, 1),
            'mean_f_res_loss': mean_f_loss / max(num_steps, 1),
            'est_v_base_rmse_m_s': float(math.sqrt(est_v_sq_sum / max(est_count, 1))),
            'est_f_ee_rmse_N': float(math.sqrt(est_f_sq_sum / max(est_count, 1))),
            'f_phys_rmse_N': float(math.sqrt(fphys_sq_sum / max(est_count, 1))),
            'delta_f_rms_N': float(math.sqrt(delta_f_sq_sum / max(est_count, 1))),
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
            'format': 'rsl_rl_stage3a_v1',
            'model_state_dict': self.actor_critic.state_dict(),
            'estimator_state_dict': self.estimator.state_dict(),
            'estimator_optimizer_state_dict': self.estimator_optimizer.state_dict(),
            'estimator_learning_rate': float(self.estimator_lr),
            'iter': int(self.current_learning_iteration),
            'tot_timesteps': int(self.tot_timesteps),
            'tot_time': float(self.tot_time),
            'global_steps': int(self.env.global_steps),
            'low_speed_wheel_ramp': float(self.env.low_speed_wheel_ramp),
            'force_curriculum_scale': float(self.env.force_curriculum_scale),
            'actor_critic_frozen': True,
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
        if extra:
            payload.update(extra)
        torch.save(payload, path)

    def load(self, path, load_optimizer=False, restore_rng=False):
        loaded = torch.load(str(path), map_location=self.device)
        assert loaded.get('format') == 'rsl_rl_stage3a_v1', 'Unexpected Stage 3A checkpoint format: %s' % loaded.get('format')
        self.actor_critic.load_state_dict(loaded['model_state_dict'])
        self._freeze_actor_critic()
        self.estimator.load_state_dict(loaded['estimator_state_dict'])
        if load_optimizer:
            self.estimator_optimizer.load_state_dict(loaded['estimator_optimizer_state_dict'])
            self.set_estimator_lr(float(loaded.get('estimator_learning_rate', self.estimator_lr)))
            self.env.global_steps = int(loaded.get('global_steps', 0))
            self.env.low_speed_wheel_ramp = float(loaded.get('low_speed_wheel_ramp', 1.0))
            self.env.force_curriculum_scale = float(loaded.get('force_curriculum_scale', 1.0))
            self.tot_timesteps = int(loaded.get('tot_timesteps', 0))
            self.tot_time = float(loaded.get('tot_time', 0.0))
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
        self._freeze_actor_critic()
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
