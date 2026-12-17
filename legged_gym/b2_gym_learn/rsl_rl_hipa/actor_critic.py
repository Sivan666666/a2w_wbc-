"""Actor-Critic with unconstrained forward exp(log_std) and separate proprioceptive estimator."""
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


class ActorCriticLogStd(nn.Module):
    """Standard RSL-RL Actor-Critic using exp(log_std) without forward-graph clamping."""

    def __init__(
        self,
        num_actor_input,
        num_critic_obs,
        num_actions,
        actor_hidden_dims=(512, 256, 128),
        critic_hidden_dims=(512, 256, 128),
        init_log_std=0.0,
    ):
        super().__init__()
        self.num_actor_input = int(num_actor_input)
        self.num_critic_obs = int(num_critic_obs)
        self.num_actions = int(num_actions)

        self.actor = _build_mlp(self.num_actor_input, actor_hidden_dims, self.num_actions)
        self.critic = _build_mlp(self.num_critic_obs, critic_hidden_dims, 1)
        self.log_std = nn.Parameter(torch.full((self.num_actions,), float(init_log_std)))

        self.distribution = None
        Normal.set_default_validate_args = False

    @property
    def std(self):
        # Strictly no torch.clamp in forward graph; post-step in-place projection happens in PPO.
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

    def update_distribution(self, actor_input):
        mean = self.actor(actor_input)
        std = torch.exp(self.log_std)
        self.distribution = Normal(mean, mean * 0.0 + std)

    def act(self, actor_input):
        self.update_distribution(actor_input)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, actor_input):
        return self.actor(actor_input)

    def evaluate(self, critic_obs):
        return self.critic(critic_obs)


class ProprioEstimator(nn.Module):
    """Gradient-isolated proprioceptive history estimator (24x71 -> 6D [v_base*2, F_ee_local*0.02])."""

    def __init__(
        self,
        num_proprio_input=24 * 71,
        num_output=6,
        hidden_dims=(512, 256, 128),
    ):
        super().__init__()
        self.num_proprio_input = int(num_proprio_input)
        self.num_output = int(num_output)
        self.net = _build_mlp(self.num_proprio_input, hidden_dims, self.num_output)

    def forward(self, proprio_history_flat):
        return self.net(proprio_history_flat)
