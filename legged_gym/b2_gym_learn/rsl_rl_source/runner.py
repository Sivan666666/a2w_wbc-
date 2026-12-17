"""On-policy runner for pure 1:1 source-parity RSL-RL PPO (234D actor / 114D critic / 22D actions)."""
import random
import numpy as np
import torch

from .actor_critic import ActorCriticSourceLogStd
from .ppo import PPOSource


class SourceRunner:
    def __init__(self, env, train_cfg, device='cpu'):
        self.env = env
        self.device = device
        self.cfg = train_cfg['runner']
        self.alg_cfg = train_cfg['algorithm']
        self.policy_cfg = train_cfg['policy']

        assert env.num_actor_obs == 234, f'Expected num_actor_obs=234, got {env.num_actor_obs}'
        assert env.num_privileged_obs == 114, f'Expected num_privileged_obs=114, got {env.num_privileged_obs}'
        assert env.num_actions == 22, f'Expected num_actions=22, got {env.num_actions}'

        actor_critic = ActorCriticSourceLogStd(
            num_actor_obs=env.num_actor_obs,
            num_critic_obs=env.num_privileged_obs,
            num_actions=env.num_actions,
            actor_hidden_dims=tuple(self.policy_cfg['actor_hidden_dims']),
            critic_hidden_dims=tuple(self.policy_cfg['critic_hidden_dims']),
            init_log_std=float(self.policy_cfg.get('init_log_std', 0.0)),
        )
        self.alg = PPOSource(
            actor_critic=actor_critic,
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
            device=device,
        )

        self.num_steps_per_env = int(self.cfg['num_steps_per_env'])
        self.alg.init_storage(
            num_envs=env.num_envs,
            num_transitions_per_env=self.num_steps_per_env,
            actor_obs_dim=env.num_actor_obs,
            critic_obs_dim=env.num_privileged_obs,
            actions_dim=env.num_actions,
        )

        self.tot_timesteps = 0
        self.tot_time = 0.0
        self.current_learning_iteration = 0
        self.completed_updates = 0

    def training_state_dict(self):
        return {
            'learning_rate': float(self.alg.learning_rate),
            'iter': int(self.current_learning_iteration),
            'tot_timesteps': int(self.tot_timesteps),
            'global_steps': int(self.env.global_steps),
            'low_speed_wheel_ramp': float(self.env.low_speed_wheel_ramp),
        }

    def save(self, path, extra=None):
        rng_state = {
            'python': random.getstate(),
            'numpy': np.random.get_state(),
            'torch_cpu': torch.get_rng_state(),
            'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
        payload = {
            'format': 'rsl_rl_source_v1',
            'model_state_dict': self.alg.actor_critic.state_dict(),
            'optimizer_state_dict': self.alg.optimizer.state_dict(),
            'learning_rate': float(self.alg.learning_rate),
            'iter': int(self.current_learning_iteration),
            'tot_timesteps': int(self.tot_timesteps),
            'tot_time': float(self.tot_time),
            'global_steps': int(self.env.global_steps),
            'low_speed_wheel_ramp': float(self.env.low_speed_wheel_ramp),
            'dims': {
                'actor_obs': self.alg.actor_critic.num_actor_obs,
                'critic_obs': self.alg.actor_critic.num_critic_obs,
                'actions': self.alg.actor_critic.num_actions,
            },
            'rng_state': rng_state,
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)

    def load(self, path, load_optimizer=True, restore_rng=False):
        loaded = torch.load(path, map_location=self.device)
        self.alg.actor_critic.load_state_dict(loaded['model_state_dict'])
        if load_optimizer:
            self.alg.optimizer.load_state_dict(loaded['optimizer_state_dict'])
            self.alg.learning_rate = float(loaded['learning_rate'])
            for pg in self.alg.optimizer.param_groups:
                pg['lr'] = self.alg.learning_rate
            self.env.global_steps = int(loaded.get('global_steps', 0))
            self.env.low_speed_wheel_ramp = float(loaded.get('low_speed_wheel_ramp', 1.0))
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
        self.alg.actor_critic.eval()

        def policy(obs_dict):
            return self.alg.actor_critic.act_inference(obs_dict['actor_obs'])

        return policy
