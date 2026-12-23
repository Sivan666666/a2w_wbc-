"""Force-query proprioception cross-attention, with explicit temporal positions."""
import copy
import math

import torch
from torch import nn
from torch.distributions import Normal

from force_control.learning import mlp
from force_control.inference import POLICY_TERMS
from .model import Policy
from .learning import Learner


class ForceQueryCross(nn.Module):
    def __init__(self):
        super().__init__()
        self.term_blocks = [width * 10 for _, width in POLICY_TERMS]
        self.proprio = mlp(85, [128], 128)
        self.force = mlp(3, [128], 128)
        self.gru = nn.GRU(128, 128, batch_first=True)
        self.query = nn.Linear(128, 128)
        self.key = nn.Linear(128, 128)
        self.value = nn.Linear(128, 128)
        self.cross_projection = nn.Linear(128, 128)
        self.force_projection = nn.Linear(128, 128)
        self.norm = nn.LayerNorm(128)
        # Fixed chronological slots 0..9 (oldest -> newest), saved in state_dict.
        position = torch.arange(10, dtype=torch.float32).unsqueeze(1)
        frequency = torch.exp(torch.arange(0, 128, 2, dtype=torch.float32) * (-math.log(10000.) / 128))
        pe = torch.zeros(1, 10, 128)
        pe[0, :, 0::2] = torch.sin(position * frequency)
        pe[0, :, 1::2] = torch.cos(position * frequency)
        self.register_buffer('time_encoding', pe)

    def frames(self, h):
        if h.dim() != 2 or h.shape[1] != 850:
            raise ValueError('Expected 850-D WBC term-block history')
        # Isaac history is flattened PER TERM, not a flat sequence of 85-D frames.
        blocks = [block.reshape(h.shape[0], 10, -1)
                  for block in h.split(self.term_blocks, dim=1)]
        return torch.cat(blocks, dim=-1)

    def attend(self, h, force_history):
        if force_history.dim() != 3 or force_history.shape[1] != 10 or force_history.shape[2] != 3:
            raise ValueError('Expected estimated force history [batch,10,3]')
        tokens = self.proprio(self.frames(h)) + self.time_encoding
        force_tokens = self.force(force_history.detach() * 0.05)
        # Deliberately no persistent recurrent state beyond this 10-frame window.
        _, hidden = self.gru(force_tokens)
        zf = hidden[-1].unsqueeze(1)
        scores = torch.matmul(self.query(zf), self.key(tokens).transpose(1, 2)) / math.sqrt(128.)
        weights = torch.softmax(scores, dim=-1)
        cross = torch.matmul(weights, self.value(tokens)).squeeze(1)
        fused = self.norm(tokens.mean(dim=1) + self.cross_projection(cross)
                          + self.force_projection(zf.squeeze(1)))
        return fused, weights

    def forward(self, h, force_history):
        return self.attend(h, force_history)[0]


class CrossPolicy(Policy):
    def __init__(self, history_dim, critic_dim, action_dim, cfg, fusion):
        if (history_dim, critic_dim, action_dim) != (850, 312, 23):
            raise ValueError('Cross-attention requires single-critic terrain critic-only')
        if fusion not in ('replace', 'append') or cfg.variant != 'residual_inputs':
            raise ValueError('Expected replace/append with original residual_inputs estimator')
        super().__init__(history_dim, critic_dim, action_dim, cfg)
        self.actor_fusion = fusion
        self.actor_conditioning = 'cross_attention'
        self.conditioning_profile = 'force_query_cross_attention_sinpos_v1'
        self.cross = ForceQueryCross()
        self.actor_input_dim = 134 if fusion == 'replace' else 987
        self.actor = mlp(self.actor_input_dim, [512, 256, 128], action_dim)

    def policy_features(self, h, x, phy, z, rotation, force_history):
        est = self.estimator.for_policy(h, x, phy, z, rotation)
        fused = self.cross(h, force_history)
        if self.actor_fusion == 'replace':
            return torch.cat((fused, est[:, :3], est[:, 6:]), dim=-1)
        return torch.cat((h, est, fused), dim=-1)

    def forward(self, h, x, phy, z, rotation, force_history):
        return self.actor(self.policy_features(h, x, phy, z, rotation, force_history))

    def distribution(self, h, x, phy, z, rotation, force_history):
        return Normal(self(h, x, phy, z, rotation, force_history), self.log_std.exp().expand(h.shape[0], -1))


class CrossExport(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.estimator = copy.deepcopy(model.estimator).cpu()
        self.cross = copy.deepcopy(model.cross).cpu()
        self.actor = copy.deepcopy(model.actor).cpu()
        self.actor_fusion = model.actor_fusion

    def forward(self, h, x, phy, z, rotation, force_history):
        est = self.estimator.for_policy(h, x, phy, z, rotation)
        fused = self.cross(h, force_history)
        if self.actor_fusion == 'replace':
            features = torch.cat((fused, est[:, :3], est[:, 6:]), dim=-1)
        else:
            features = torch.cat((h, est, fused), dim=-1)
        return self.actor(features)

    @torch.jit.export
    def estimate(self, h, x, phy, z, rotation):
        return self.estimator(h, x, phy, z, rotation)

    @torch.jit.export
    def attention_weights(self, h, force_history):
        return self.cross.attend(h, force_history)[1]


class CrossLearner(Learner):
    def export(self, path):
        torch.jit.script(CrossExport(self.model).eval()).save(str(path))
