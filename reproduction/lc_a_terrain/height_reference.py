"""Spatial terrain reference for EE commands; no temporal lag or hidden state."""
import torch

PROFILE = 'scan_mean187_v1'


def mean_valid_height(hits_z, fallback):
    """Uniform mean of finite world-Z ray hits, per environment.

    No-hit environments use their terrain tile datum. Individual missed rays do
    not bias the mean toward the fallback or leak NaN/Inf into observations.
    """
    valid = torch.isfinite(hits_z)
    count = valid.sum(dim=-1)
    total = torch.where(valid, hits_z, torch.zeros_like(hits_z)).sum(dim=-1)
    return torch.where(count > 0, total / count.clamp_min(1), fallback)
