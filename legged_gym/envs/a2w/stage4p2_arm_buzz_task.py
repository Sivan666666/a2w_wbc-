"""Stage 4.2 Parked & Light-Load 6 Hz Arm-Buzz Polish Task.

Lightweight subclass of A2WStage4p1WheelPolishTask with ZERO new reward method names.
Inherits Stage 4.1's fixed _reward_action_rate_wheel ([18:22] wheels) and overrides ONLY the
pre-existing _reward_action_rate_arm(self) to fix the legacy full_task.py:460 slice [16:]
(which mixed arm joint5..joint6 + 4 wheels in the 22D HipA/Stage 2..4.2 action layout
[0:12 legs, 12:18 arm, 18:22 wheels]) to the true 6-arm slice [12:18].
"""
from legged_gym.envs.a2w.stage4p1_wheel_polish_task import A2WStage4p1WheelPolishTask

__all__ = ['A2WStage4p2ArmBuzzPolishTask']


class A2WStage4p2ArmBuzzPolishTask(A2WStage4p1WheelPolishTask):
    """Identical to A2WStage4p1WheelPolishTask except _reward_action_rate_arm targets true 6-arm slice [12:18]."""

    def _reward_action_rate_arm(self):
        return (self.raw_actions[:, 12:18] - self.last_actions[:, 12:18]).square().sum(dim=1)
