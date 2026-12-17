"""Stage 2 PPO with actor-freeze warmup (updates 0..499), unclamped exp(log_std), and strict .detach() independent Estimator Adam."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from .actor_critic import ActorCriticStage2LogStd, ProprioEstimatorStage2
from .rollout_storage import RolloutStorageStage2


class PPOStage2:
    def __init__(
        self,
        actor_critic: ActorCriticStage2LogStd,
        estimator: ProprioEstimatorStage2,
        num_learning_epochs=5,
        num_mini_batches=4,
        clip_param=0.2,
        gamma=0.99,
        lam=0.95,
        value_loss_coef=1.0,
        entropy_coef=0.005,
        learning_rate=1.0e-3,
        estimator_learning_rate=1.0e-3,
        max_grad_norm=1.0,
        use_clipped_value_loss=True,
        schedule='adaptive',
        desired_kl=0.01,
        lr_min=1.0e-5,
        lr_max=1.0e-2,
        max_log_std=None,
        device='cpu',
    ):
        self.device = device
        self.actor_critic = actor_critic.to(device)
        self.estimator = estimator.to(device)

        self.optimizer = optim.Adam(self.actor_critic.parameters(), lr=learning_rate)
        self.estimator_optimizer = optim.Adam(self.estimator.parameters(), lr=estimator_learning_rate)

        # Strict parameter disjointness assertion
        ac_ids = {id(p) for g in self.optimizer.param_groups for p in g['params']}
        est_ids = {id(p) for g in self.estimator_optimizer.param_groups for p in g['params']}
        assert ac_ids.isdisjoint(est_ids), 'PPO and Estimator optimizers must be strictly disjoint'

        self.storage = None
        self.transition = RolloutStorageStage2.Transition()

        self.num_learning_epochs = int(num_learning_epochs)
        self.num_mini_batches = int(num_mini_batches)
        self.clip_param = float(clip_param)
        self.gamma = float(gamma)
        self.lam = float(lam)
        self.value_loss_coef = float(value_loss_coef)
        self.entropy_coef = float(entropy_coef)
        self.learning_rate = float(learning_rate)
        self.estimator_learning_rate = float(estimator_learning_rate)
        self.max_grad_norm = float(max_grad_norm)
        self.use_clipped_value_loss = bool(use_clipped_value_loss)
        self.schedule = str(schedule)
        self.desired_kl = float(desired_kl)
        self.lr_min = float(lr_min)
        self.lr_max = float(lr_max)
        self.max_log_std = float(max_log_std) if max_log_std is not None else None
        self.actor_frozen = False

    def set_actor_frozen(self, frozen: bool):
        self.actor_frozen = bool(frozen)
        for p in self.actor_critic.actor.parameters():
            p.requires_grad_(not self.actor_frozen)
        self.actor_critic.log_std.requires_grad_(not self.actor_frozen)

    def apply_log_std_cap(self):
        if self.max_log_std is not None:
            with torch.no_grad():
                self.actor_critic.log_std.data.clamp_(max=self.max_log_std)

    def apply_unfreeze_std_floor(self, min_std=0.25):
        floor_log = math.log(float(min_std))
        with torch.no_grad():
            self.actor_critic.log_std.data.clamp_(min=floor_log)
            if self.max_log_std is not None:
                self.actor_critic.log_std.data.clamp_(max=self.max_log_std)

    def set_entropy_coef(self, coef):
        self.entropy_coef = float(coef)

    def set_learning_rate(self, lr):
        self.learning_rate = float(lr)
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = self.learning_rate

    def init_storage(
        self,
        num_envs,
        num_transitions_per_env,
        actor_input_dim,
        proprio_history_dim,
        critic_obs_dim,
        estimator_target_dim,
        actions_dim,
    ):
        self.storage = RolloutStorageStage2(
            num_envs=num_envs,
            num_transitions_per_env=num_transitions_per_env,
            actor_input_dim=actor_input_dim,
            proprio_history_dim=proprio_history_dim,
            critic_obs_dim=critic_obs_dim,
            estimator_target_dim=estimator_target_dim,
            actions_dim=actions_dim,
            device=self.device,
        )

    def act(self, obs_dict):
        actor_obs = obs_dict['actor_obs']
        proprio_history = obs_dict['proprio_history']
        critic_obs = obs_dict['critic_obs']
        estimator_target = obs_dict['estimator_target']

        # Strictly .detach() estimator output before Actor input (zero policy gradient back into estimator)
        est_pred = self.estimator(proprio_history).detach()
        actor_input = torch.cat((actor_obs, est_pred), dim=-1)

        actions = self.actor_critic.act(actor_input).detach()
        values = self.actor_critic.evaluate(critic_obs).detach()
        actions_log_prob = self.actor_critic.get_actions_log_prob(actions).detach()

        self.transition.actor_input = actor_input
        self.transition.proprio_history = proprio_history.clone()
        self.transition.critic_observations = critic_obs.clone()
        self.transition.estimator_targets = estimator_target.clone()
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
        mean_est_loss = 0.0
        est_v_sq_sum = 0.0
        est_f_sq_sum = 0.0
        est_count = 0

        num_updates = self.num_learning_epochs * self.num_mini_batches
        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        for (
            actor_input_batch,
            proprio_hist_batch,
            critic_obs_batch,
            est_target_batch,
            actions_batch,
            target_values_batch,
            advantages_batch,
            returns_batch,
            old_actions_log_prob_batch,
            old_mu_batch,
            old_sigma_batch,
        ) in generator:
            # --- 1. PPO Actor-Critic step ---
            value_batch = self.actor_critic.evaluate(critic_obs_batch)
            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                    -self.clip_param, self.clip_param
                )
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = (value_clipped - returns_batch).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean()

            if self.actor_frozen:
                surrogate_loss_val = 0.0
                entropy_val = 0.0
                kl_mean_val = 0.0
                loss = self.value_loss_coef * value_loss
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor_critic.critic.parameters(), self.max_grad_norm)
                self.optimizer.step()
            else:
                self.actor_critic.act(actor_input_batch)
                actions_log_prob_batch = self.actor_critic.get_actions_log_prob(actions_batch)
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
                kl_abort_thresh = max(self.desired_kl * 10.0, 0.2) if self.desired_kl is not None else 0.5
                if float(kl_mean.item()) > kl_abort_thresh:
                    # Skip Actor update on runaway-KL minibatch to protect warm-start; update Critic only
                    loss = self.value_loss_coef * value_loss
                else:
                    loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_batch.mean()

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
                self.optimizer.step()
                self.apply_log_std_cap()

                surrogate_loss_val = float(surrogate_loss.item())
                entropy_val = float(entropy_batch.mean().item())
                kl_mean_val = float(kl_mean.item())

            # --- 2. Detached Proprioceptive Estimator supervised MSE step ---
            est_pred = self.estimator(proprio_hist_batch)
            est_loss = F.mse_loss(est_pred, est_target_batch)

            self.estimator_optimizer.zero_grad()
            est_loss.backward()
            nn.utils.clip_grad_norm_(self.estimator.parameters(), self.max_grad_norm)
            self.estimator_optimizer.step()

            mean_value_loss += float(value_loss.item())
            mean_surrogate_loss += surrogate_loss_val
            mean_entropy += entropy_val
            mean_kl += kl_mean_val
            mean_est_loss += float(est_loss.item())
            with torch.no_grad():
                dv = (est_pred[:, :3] - est_target_batch[:, :3]) / 2.0
                df = (est_pred[:, 3:6] - est_target_batch[:, 3:6]) / 0.02
                est_v_sq_sum += float(dv.square().sum(dim=-1).sum().item())
                est_f_sq_sum += float(df.square().sum(dim=-1).sum().item())
                est_count += int(est_target_batch.shape[0])

        self.storage.clear()

        # Action order: [0:12]=LEGS, [12:18]=ARM, [18:22]=WHEELS (exact SOURCE_ACTIVE_JOINTS)
        with torch.no_grad():
            std = torch.exp(self.actor_critic.log_std)
            std_leg_mean = float(std[:12].mean().item())
            std_arm_mean = float(std[12:18].mean().item())
            std_wheel_mean = float(std[18:22].mean().item())
            log_std_min_val = float(self.actor_critic.log_std.min().item())
            log_std_max_val = float(self.actor_critic.log_std.max().item())

        return {
            'actor_frozen': bool(self.actor_frozen),
            'mean_value_loss': mean_value_loss / num_updates,
            'mean_surrogate_loss': mean_surrogate_loss / num_updates,
            'mean_entropy': mean_entropy / num_updates,
            'mean_kl': mean_kl / num_updates,
            'mean_estimator_loss': mean_est_loss / num_updates,
            'est_v_base_rmse_m_s': float((est_v_sq_sum / max(est_count, 1)) ** 0.5),
            'est_f_ee_rmse_N': float((est_f_sq_sum / max(est_count, 1)) ** 0.5),
            'learning_rate': float(self.learning_rate),
            'entropy_coef': float(self.entropy_coef),
            'std_leg_mean': std_leg_mean,
            'std_arm_mean': std_arm_mean,
            'std_wheel_mean': std_wheel_mean,
            'log_std_min': log_std_min_val,
            'log_std_max': log_std_max_val,
        }
