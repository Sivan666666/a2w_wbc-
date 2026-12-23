"""Force-conditioned Actor fusion; the original supervised estimator is unchanged."""
import copy

import torch
from torch import nn
from torch.distributions import Normal

from force_control.learning import mlp
from .model import Policy
from .learning import Learner


class ForceFiLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.proprio = mlp(820, [256], 128)
        self.force = mlp(30, [64], 64)
        self.modulation = mlp(64, [128], 256)
        # Initially the modulation is the identity, not an old-policy warm start.
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, h, force_history):
        if force_history.dim() != 3 or force_history.shape[1] != 10 or force_history.shape[2] != 3:
            raise ValueError('Expected estimated force history [batch, 10, 3]')
        zp = self.proprio(h)
        # Same fixed 20 N scale as the existing estimator inputs. No PPO -> estimator.
        zf = self.force((force_history.detach() * 0.05).flatten(1))
        gamma, beta = self.modulation(zf).chunk(2, dim=-1)
        return (1.0 + gamma) * zp + beta


class FiLMPolicy(Policy):
    def __init__(self, history_dim, critic_dim, action_dim, cfg, fusion):
        if (history_dim, critic_dim, action_dim) != (820, 308, 22):
            raise ValueError('FiLM variants require terrain critic-only, single critic')
        if fusion not in ('replace', 'append') or cfg.variant != 'residual_inputs':
            raise ValueError('FiLM requires replace/append and the original residual_inputs estimator')
        super().__init__(history_dim, critic_dim, action_dim, cfg)
        self.actor_fusion = fusion
        self.film = ForceFiLM()
        self.actor_input_dim = 134 if fusion == 'replace' else 957
        self.actor = mlp(self.actor_input_dim, [512, 256, 128], action_dim)

    def policy_features(self, h, x, phy, z, rotation, force_history):
        est = self.estimator.for_policy(h, x, phy, z, rotation)
        modulated = self.film(h, force_history)
        if self.actor_fusion == 'replace':
            return torch.cat((modulated, est[:, :3], est[:, 6:]), dim=-1)
        # Preserve the complete original 829-D input, including current force, in order.
        return torch.cat((h, est, modulated), dim=-1)

    def forward(self, h, x, phy, z, rotation, force_history):
        return self.actor(self.policy_features(h, x, phy, z, rotation, force_history))

    def distribution(self, h, x, phy, z, rotation, force_history):
        return Normal(self(h, x, phy, z, rotation, force_history),
                      self.log_std.exp().expand(h.shape[0], -1))


class ForceHistory:
    """Per-environment causal estimates, oldest first; one push per control sample.

    Each vector retains the base-yaw coordinates used by the policy at its own
    timestamp. This is a history of policy observations, not a world-fixed wrench.
    Not part of the checkpoint: environment histories reset on resume.
    """
    def __init__(self, num_envs, device):
        self.history = torch.zeros(num_envs, 10, 3, device=device)
        self.sample_ids = torch.full((num_envs,), -1, device=device, dtype=torch.long)

    def reset(self, env_ids):
        self.history[env_ids] = 0
        self.sample_ids[env_ids] = -1

    @torch.no_grad()
    def observe(self, force, sample_id):
        if force.shape != self.history[:, -1].shape or not torch.isfinite(force).all():
            raise ValueError('Invalid estimated force sample')
        fresh = self.sample_ids != sample_id
        self.history[fresh, :-1] = self.history[fresh, 1:].clone()
        self.history[fresh, -1] = force[fresh].detach()
        self.sample_ids[fresh] = sample_id
        return self.history.clone()


class FiLMExport(nn.Module):
    """Stateless inference ABI: caller maintains/reset the explicit 10x3 history."""
    def __init__(self, model):
        super().__init__()
        self.estimator = copy.deepcopy(model.estimator).cpu()
        self.film = copy.deepcopy(model.film).cpu()
        self.actor = copy.deepcopy(model.actor).cpu()
        self.actor_fusion = model.actor_fusion

    def forward(self, h, x, phy, z, rotation, force_history):
        est = self.estimator.for_policy(h, x, phy, z, rotation)
        modulated = self.film(h, force_history)
        if self.actor_fusion == 'replace':
            features = torch.cat((modulated, est[:, :3], est[:, 6:]), dim=-1)
        else:
            features = torch.cat((h, est, modulated), dim=-1)
        return self.actor(features)

    @torch.jit.export
    def estimate(self, h, x, phy, z, rotation):
        return self.estimator(h, x, phy, z, rotation)


class FiLMLearner(Learner):
    def export(self, path):
        torch.jit.script(FiLMExport(self.model).eval()).save(str(path))
