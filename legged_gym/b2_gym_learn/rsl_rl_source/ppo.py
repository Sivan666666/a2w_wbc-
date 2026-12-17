"""Pure single-Adam RSL-RL PPO without estimator or log_std clamp (1:1 aligned with a2w_wbc-)."""
import torch
import torch.nn as nn
import torch.optim as optim

from .actor_critic import ActorCriticSourceLogStd
from .rollout_storage import RolloutStorageSource


class PPOSource:
    def __init__(
        self,
        actor_critic: ActorCriticSourceLogStd,
        num_learning_epochs=5,
        num_mini_batches=4,
        clip_param=0.2,
        gamma=0.99,
        lam=0.95,
        value_loss_coef=1.0,
        entropy_coef=0.005,
        learning_rate=1.0e-3,
        max_grad_norm=1.0,
        use_clipped_value_loss=True,
        schedule='adaptive',
        desired_kl=0.01,
        lr_min=1.0e-5,
        lr_max=1.0e-2,
        device='cpu',
    ):
        self.device = device
        self.actor_critic = actor_critic.to(device)
        self.optimizer = optim.Adam(self.actor_critic.parameters(), lr=learning_rate)

        self.storage = None
        self.transition = RolloutStorageSource.Transition()

        self.num_learning_epochs = int(num_learning_epochs)
        self.num_mini_batches = int(num_mini_batches)
        self.clip_param = float(clip_param)
        self.gamma = float(gamma)
        self.lam = float(lam)
        self.value_loss_coef = float(value_loss_coef)
        self.entropy_coef = float(entropy_coef)
        self.learning_rate = float(learning_rate)
        self.max_grad_norm = float(max_grad_norm)
        self.use_clipped_value_loss = bool(use_clipped_value_loss)
        self.schedule = str(schedule)
        self.desired_kl = float(desired_kl)
        self.lr_min = float(lr_min)
        self.lr_max = float(lr_max)

    def init_storage(self, num_envs, num_transitions_per_env, actor_obs_dim, critic_obs_dim, actions_dim):
        self.storage = RolloutStorageSource(
            num_envs=num_envs,
            num_transitions_per_env=num_transitions_per_env,
            actor_obs_dim=actor_obs_dim,
            critic_obs_dim=critic_obs_dim,
            actions_dim=actions_dim,
            device=self.device,
        )

    def act(self, obs_dict):
        actor_obs = obs_dict['actor_obs']
        critic_obs = obs_dict['critic_obs']

        actions = self.actor_critic.act(actor_obs).detach()
        values = self.actor_critic.evaluate(critic_obs).detach()
        actions_log_prob = self.actor_critic.get_actions_log_prob(actions).detach()

        self.transition.observations = actor_obs.clone()
        self.transition.critic_observations = critic_obs.clone()
        self.transition.actions = actions
        self.transition.values = values
        self.transition.actions_log_prob = actions_log_prob
        self.transition.action_mean = self.actor_critic.action_mean.detach()
        self.transition.action_sigma = self.actor_critic.action_std.detach()
        return actions

    def process_env_step(self, rewards, dones, infos):
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones.clone()
        if 'time_outs' in infos:
            time_outs = infos['time_outs'].to(self.device).float().unsqueeze(1)
            self.transition.rewards += self.gamma * torch.squeeze(self.transition.values * time_outs, 1)
        self.storage.add_transitions(self.transition)
        self.transition.clear()

    def compute_returns(self, last_critic_obs):
        last_values = self.actor_critic.evaluate(last_critic_obs).detach()
        self.storage.compute_returns(last_values, self.gamma, self.lam)

    def update(self):
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy = 0.0
        mean_kl = 0.0

        num_updates = self.num_learning_epochs * self.num_mini_batches
        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        for (
            obs_batch,
            critic_obs_batch,
            actions_batch,
            target_values_batch,
            advantages_batch,
            returns_batch,
            old_actions_log_prob_batch,
            old_mu_batch,
            old_sigma_batch,
        ) in generator:
            self.actor_critic.act(obs_batch)
            actions_log_prob_batch = self.actor_critic.get_actions_log_prob(actions_batch)
            value_batch = self.actor_critic.evaluate(critic_obs_batch)
            mu_batch = self.actor_critic.action_mean
            sigma_batch = self.actor_critic.action_std
            entropy_batch = self.actor_critic.entropy

            with torch.inference_mode():
                kl = torch.sum(
                    torch.log(sigma_batch / old_sigma_batch + 1.0e-5)
                    + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch))
                    / (2.0 * torch.square(sigma_batch))
                    - 0.5,
                    dim=-1,
                )
                kl_mean = torch.mean(kl)
                if self.desired_kl is not None and self.schedule == 'adaptive':
                    if kl_mean > self.desired_kl * 2.0:
                        self.learning_rate = max(self.lr_min, self.learning_rate / 1.5)
                    elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                        self.learning_rate = min(self.lr_max, self.learning_rate * 1.5)
                    for param_group in self.optimizer.param_groups:
                        param_group['lr'] = self.learning_rate

            ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                    -self.clip_param, self.clip_param
                )
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = (value_clipped - returns_batch).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean()

            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_batch.mean()

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
            self.optimizer.step()
            # Strictly NO log_std clamp (1:1 aligned with native rsl-rl-lib GaussianDistribution(std_type='log'))

            mean_value_loss += float(value_loss.item())
            mean_surrogate_loss += float(surrogate_loss.item())
            mean_entropy += float(entropy_batch.mean().item())
            mean_kl += float(kl_mean.item())

        self.storage.clear()

        # Action order in source parity: [0:12]=LEGS, [12:18]=ARM, [18:22]=WHEELS
        with torch.no_grad():
            std = torch.exp(self.actor_critic.log_std)
            std_leg_mean = float(std[:12].mean().item())
            std_arm_mean = float(std[12:18].mean().item())
            std_wheel_mean = float(std[18:22].mean().item())
            log_std_min_val = float(self.actor_critic.log_std.min().item())
            log_std_max_val = float(self.actor_critic.log_std.max().item())

        return {
            'mean_value_loss': mean_value_loss / num_updates,
            'mean_surrogate_loss': mean_surrogate_loss / num_updates,
            'mean_entropy': mean_entropy / num_updates,
            'mean_kl': mean_kl / num_updates,
            'learning_rate': float(self.learning_rate),
            'std_leg_mean': std_leg_mean,
            'std_arm_mean': std_arm_mean,
            'std_wheel_mean': std_wheel_mean,
            'log_std_min': log_std_min_val,
            'log_std_max': log_std_max_val,
        }
