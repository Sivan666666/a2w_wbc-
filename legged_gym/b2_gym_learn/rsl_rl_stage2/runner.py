"""On-policy runner for Stage 2 Force-Compliance PPO + .detach() 24x71D Estimator (258D actor / 131D critic / 22D actions)."""
import random
import numpy as np
import torch

from .actor_critic import ActorCriticStage2LogStd, ProprioEstimatorStage2
from .ppo import PPOStage2


class Stage2Runner:
    def __init__(self, env, train_cfg, device='cpu'):
        self.env = env
        self.device = device
        self.cfg = train_cfg['runner']
        self.alg_cfg = train_cfg['algorithm']
        self.policy_cfg = train_cfg['policy']

        assert env.num_actor_obs == 252, 'Expected num_actor_obs=252 (3x84), got %d' % env.num_actor_obs
        assert env.num_proprio_history == 24 * 71, 'Expected 1704 proprio history, got %d' % env.num_proprio_history
        assert env.num_estimator_output == 6, 'Expected 6D estimator output, got %d' % env.num_estimator_output
        assert env.num_privileged_obs == 131, 'Expected 131D critic obs, got %d' % env.num_privileged_obs
        assert env.num_actions == 22, 'Expected 22D policy actions, got %d' % env.num_actions

        self.actor_input_dim = env.num_actor_obs + env.num_estimator_output  # 258
        actor_critic = ActorCriticStage2LogStd(
            num_actor_input=self.actor_input_dim,
            num_critic_obs=env.num_privileged_obs,
            num_actions=env.num_actions,
            actor_hidden_dims=tuple(self.policy_cfg['actor_hidden_dims']),
            critic_hidden_dims=tuple(self.policy_cfg['critic_hidden_dims']),
            init_log_std=float(self.policy_cfg.get('init_log_std', 0.0)),
        )
        estimator = ProprioEstimatorStage2(
            num_proprio_input=env.num_proprio_history,
            num_output=env.num_estimator_output,
            hidden_dims=tuple(self.policy_cfg.get('estimator_hidden_dims', (512, 256, 128))),
        )
        self.alg = PPOStage2(
            actor_critic=actor_critic,
            estimator=estimator,
            num_learning_epochs=self.alg_cfg['num_learning_epochs'],
            num_mini_batches=self.alg_cfg['num_mini_batches'],
            clip_param=self.alg_cfg['clip_param'],
            gamma=self.alg_cfg['gamma'],
            lam=self.alg_cfg['lam'],
            value_loss_coef=self.alg_cfg['value_loss_coef'],
            entropy_coef=self.alg_cfg['entropy_coef'],
            learning_rate=self.alg_cfg['learning_rate'],
            estimator_learning_rate=self.alg_cfg.get('estimator_learning_rate', 1.0e-3),
            max_grad_norm=self.alg_cfg['max_grad_norm'],
            use_clipped_value_loss=self.alg_cfg['use_clipped_value_loss'],
            schedule=self.alg_cfg['schedule'],
            desired_kl=self.alg_cfg['desired_kl'],
            lr_min=self.alg_cfg.get('lr_min', 1.0e-5),
            lr_max=self.alg_cfg.get('lr_max', 1.0e-2),
            max_log_std=self.alg_cfg.get('max_log_std', None),
            device=device,
        )

        self.num_steps_per_env = int(self.cfg['num_steps_per_env'])
        self.alg.init_storage(
            num_envs=env.num_envs,
            num_transitions_per_env=self.num_steps_per_env,
            actor_input_dim=self.actor_input_dim,
            proprio_history_dim=env.num_proprio_history,
            critic_obs_dim=env.num_privileged_obs,
            estimator_target_dim=env.num_estimator_output,
            actions_dim=env.num_actions,
        )

        self.tot_timesteps = 0
        self.tot_time = 0.0
        self.current_learning_iteration = 0
        self.completed_updates = 0
        self.unfroze_actor = False

    def warm_start_from_stage1(self, stage1_ckpt_path):
        loaded = torch.load(str(stage1_ckpt_path), map_location=self.device)
        assert loaded.get('format') == 'rsl_rl_source_v1', 'Unexpected Stage 1 checkpoint format: %s' % loaded.get('format')
        info = self.alg.actor_critic.warm_start_from_stage1_state_dict(loaded['model_state_dict'])
        info['stage1_iter'] = int(loaded.get('iter', -1))
        return info

    def save(self, path, extra=None):
        rng_state = {
            'python': random.getstate(),
            'numpy': np.random.get_state(),
            'torch_cpu': torch.get_rng_state(),
            'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
        payload = {
            'format': 'rsl_rl_stage2_v1',
            'model_state_dict': self.alg.actor_critic.state_dict(),
            'estimator_state_dict': self.alg.estimator.state_dict(),
            'optimizer_state_dict': self.alg.optimizer.state_dict(),
            'estimator_optimizer_state_dict': self.alg.estimator_optimizer.state_dict(),
            'learning_rate': float(self.alg.learning_rate),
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
                'proprio_history': self.env.num_proprio_history,
                'estimator_output': self.env.num_estimator_output,
                'critic_obs': self.env.num_privileged_obs,
                'actions': self.env.num_actions,
            },
            'rng_state': rng_state,
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)

    def load(self, path, load_optimizer=True, restore_rng=False):
        loaded = torch.load(str(path), map_location=self.device)
        assert loaded.get('format') == 'rsl_rl_stage2_v1', 'Unexpected Stage 2 checkpoint format: %s' % loaded.get('format')
        self.alg.actor_critic.load_state_dict(loaded['model_state_dict'])
        self.alg.estimator.load_state_dict(loaded['estimator_state_dict'])
        if load_optimizer:
            self.alg.optimizer.load_state_dict(loaded['optimizer_state_dict'])
            self.alg.estimator_optimizer.load_state_dict(loaded['estimator_optimizer_state_dict'])
            self.alg.learning_rate = float(loaded['learning_rate'])
            for pg in self.alg.optimizer.param_groups:
                pg['lr'] = self.alg.learning_rate
            self.env.global_steps = int(loaded.get('global_steps', 0))
            self.env.low_speed_wheel_ramp = float(loaded.get('low_speed_wheel_ramp', 1.0))
            self.env.force_curriculum_scale = float(loaded.get('force_curriculum_scale', 0.0))
            self.tot_timesteps = int(loaded.get('tot_timesteps', 0))
            self.tot_time = float(loaded.get('tot_time', 0.0))
            self.unfroze_actor = bool(loaded.get('unfroze_actor', False))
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
        self.alg.estimator.eval()

        def policy(obs_dict):
            est_pred = self.alg.estimator(obs_dict['proprio_history']).detach()
            actor_input = torch.cat((obs_dict['actor_obs'], est_pred), dim=-1)
            return self.alg.actor_critic.act_inference(actor_input)

        return policy

    def predict_estimator(self, obs_dict):
        self.alg.estimator.eval()
        with torch.no_grad():
            return self.alg.estimator(obs_dict['proprio_history']).detach()
