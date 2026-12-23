"""The single post-Actor projection, shared by rollout and deterministic control."""
import torch
from torch import nn


class ActionLimiter(nn.Module):
    def __init__(self):
        super().__init__()
        # Stored with the policy. Broadcast over training and evaluation batches.
        self.register_buffer("lower", torch.zeros(1, 23))
        self.register_buffer("upper", torch.zeros(1, 23))
        self.bound = False

    @torch.no_grad()
    def bind(self, manager):
        """Convert actual PD/velocity target limits back to raw policy units."""
        lo, hi = [], []
        if list(manager.active_terms) != ["joint_pos", "wheel_vel"]:
            raise ValueError("Unexpected V13 action order")
        for name, width in (("joint_pos", 19), ("wheel_vel", 4)):
            term = manager.get_term(name)
            assert term._clip.shape[1:] == (width, 2) and term._scale > 0
            lo.append((term._clip[..., 0] - term._offset) / term._scale)
            hi.append((term._clip[..., 1] - term._offset) / term._scale)
        lower, upper = torch.cat(lo, -1), torch.cat(hi, -1)
        for limits in (lower, upper):
            if not torch.equal(limits, limits[:1].expand_as(limits)):
                raise ValueError("V13 expects common action limits across environments")
        if not (torch.isfinite(lower[0]) & torch.isfinite(upper[0]) & (lower[0] < upper[0])).all():
            raise ValueError("Invalid action limits")
        self.lower.copy_(lower[:1])
        self.upper.copy_(upper[:1])
        self.bound = True

    def forward(self, action: torch.Tensor) -> torch.Tensor:
        if not self.bound:
            raise RuntimeError("Bind V13 limits to the action manager first")
        return torch.clamp(action, min=self.lower, max=self.upper)
