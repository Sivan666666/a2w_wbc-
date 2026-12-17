"""Stage 2 Actor-Critic (258D -> 22D, unconstrained exp(log_std)) + .detach() 24x71D -> 6D Proprioceptive Estimator."""
import torch
import torch.nn as nn
from torch.distributions import Normal


def _build_mlp(in_dim, hidden_dims, out_dim):
    layers = []
    prev = int(in_dim)
    for h in hidden_dims:
        layers.append(nn.Linear(prev, int(h)))
        layers.append(nn.ELU())
        prev = int(h)
    layers.append(nn.Linear(prev, int(out_dim)))
    return nn.Sequential(*layers)


class ActorCriticStage2LogStd(nn.Module):
    """RSL-RL Actor-Critic with unclamped exp(log_std) and zero-init warm-start from Stage 1 234D Actor."""

    def __init__(
        self,
        num_actor_input=258,
        num_critic_obs=131,
        num_actions=22,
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

    def warm_start_from_stage1_state_dict(self, stage1_sd, frame_stack=3, old_single_dim=78, new_single_dim=84):
        """Zero-init input-column expansion from Stage 1 234D Actor into Stage 2 258D Actor; Critic remains fresh."""
        assert self.num_actor_input == frame_stack * new_single_dim + 6
        old_w0 = stage1_sd['actor.0.weight']
        assert old_w0.shape == (self.actor[0].out_features, frame_stack * old_single_dim), old_w0.shape
        with torch.no_grad():
            new_w0 = torch.zeros_like(self.actor[0].weight)
            mapped_cols = []
            for f in range(frame_stack):
                dst_lo = f * new_single_dim
                src_lo = f * old_single_dim
                new_w0[:, dst_lo:dst_lo + old_single_dim] = old_w0[:, src_lo:src_lo + old_single_dim].to(new_w0.device)
                mapped_cols.append((dst_lo, dst_lo + old_single_dim, src_lo, src_lo + old_single_dim))
            self.actor[0].weight.copy_(new_w0)
            self.actor[0].bias.copy_(stage1_sd['actor.0.bias'].to(self.actor[0].bias.device))

            # Copy all remaining Actor layers and log_std verbatim
            for key in ('actor.2.weight', 'actor.2.bias', 'actor.4.weight', 'actor.4.bias', 'actor.6.weight', 'actor.6.bias'):
                parts = key.split('.')
                mod = self.actor[int(parts[1])]
                param = getattr(mod, parts[2])
                param.copy_(stage1_sd[key].to(param.device))
            self.log_std.copy_(stage1_sd['log_std'].to(self.log_std.device))

        zero_cols = []
        for f in range(frame_stack):
            zero_cols.append([f * new_single_dim + old_single_dim, (f + 1) * new_single_dim])
        zero_cols.append([frame_stack * new_single_dim, self.num_actor_input])
        return {
            'mapped_column_ranges_dst_src': mapped_cols,
            'zero_initialized_column_ranges': zero_cols,
            'copied_actor_layers': ['actor.0(234/258 cols)', 'actor.2', 'actor.4', 'actor.6', 'log_std'],
            'critic_initialized_fresh': True,
        }


class ProprioEstimatorStage2(nn.Module):
    """Gradient-isolated 24x71D -> 6D [v_base*2.0, F_ee_local*0.02] estimator."""

    def __init__(self, num_proprio_input=24 * 71, num_output=6, hidden_dims=(512, 256, 128)):
        super().__init__()
        self.num_proprio_input = int(num_proprio_input)
        self.num_output = int(num_output)
        self.net = _build_mlp(self.num_proprio_input, hidden_dims, self.num_output)

    def forward(self, proprio_history_flat):
        return self.net(proprio_history_flat)
