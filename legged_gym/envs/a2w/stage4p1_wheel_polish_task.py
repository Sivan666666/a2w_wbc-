"""Stage 4.1 Wheel-Chatter Polish Task.

Lightweight subclass of A2WStage3bFphysDenoiseTask with ZERO new reward method names.
Overrides ONLY the pre-existing _reward_action_rate_wheel(self) to fix the legacy
full_task.py:461 slice [12:16] (which pointed to arm joint1..joint4 in the 22D HipA/Stage 2..4
action layout [0:12 legs, 12:18 arm, 18:22 wheels]) to the true 4-wheel slice [18:22].
"""
from legged_gym.envs.a2w.stage3b_fphys_denoise_task import A2WStage3bFphysDenoiseTask

__all__ = ['A2WStage4p1WheelPolishTask']


class A2WStage4p1WheelPolishTask(A2WStage3bFphysDenoiseTask):
    """Identical to A2WStage3bFphysDenoiseTask except _reward_action_rate_wheel targets true wheel slice [18:22]."""

    def _reward_action_rate_wheel(self):
        return (self.raw_actions[:, 18:22] - self.last_actions[:, 18:22]).square().sum(dim=1)
