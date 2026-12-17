"""Actor-Critic with unconstrained exp(log_std), aligned with rsl-rl-lib GaussianDistribution(std_type='log')."""
import torch
import torch.nn as nn
from torch.distributions import Normal


def _build_mlp(in_dim, hidden_dims, out_dim):
    layers = []
    prev = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(prev, h))
        layers.append(nn.ELU())
        prev = h
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)


class ActorCriticSourceLogStd(nn.Module):
    """Standard RSL-RL Actor-Critic (234D actor / 114D critic / 22D actions) with unclamped log_std."""

    def __init__(
        self,
        num_actor_obs,
        num_critic_obs,
        num_actions,
        actor_hidden_dims=(512, 256, 128),
        critic_hidden_dims=(512, 256, 128),
        init_log_std=0.0,
    ):
        super().__init__()
        self.num_actor_obs = int(num_actor_obs)
        self.num_critic_obs = int(num_critic_obs)
        self.num_actions = int(num_actions)

        self.actor = _build_mlp(self.num_actor_obs, actor_hidden_dims, self.num_actions)
        self.critic = _build_mlp(self.num_critic_obs, critic_hidden_dims, 1)
        self.log_std = nn.Parameter(torch.full((self.num_actions,), float(init_log_std)))

        self.distribution = None
        Normal.set_default_validate_args = False

    @property
    def std(self):
        return torch.exp(self.log_std)

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def update_distribution(self, actor_obs):
        mean = self.actor(actor_obs)
        std = torch.exp(self.log_std)
        self.distribution = Normal(mean, mean * 0.0 + std)

    def act(self, actor_obs):
        self.update_distribution(actor_obs)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, actor_obs):
        return self.actor(actor_obs)

    def evaluate(self, critic_obs):
        return self.critic(critic_obs)
