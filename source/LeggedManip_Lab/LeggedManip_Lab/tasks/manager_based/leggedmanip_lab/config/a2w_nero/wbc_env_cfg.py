"""19 joint position targets (12 leg, 7 NERO) followed by 4 wheel velocities."""
from copy import deepcopy
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from LeggedManip_Lab.assets.a2w_nero.a2w_nero_articulation_cfg import (
    configure_nero, ARM, LEGS, POSITION_JOINTS, ACTIVE_JOINTS, POSITION, LEG_POSITION,
)
from ..a2w_z1_wheel_v2_precision.wbc_env_cfg import (
    A2WZ1WheelV2PrecisionEnvCfg, A2WZ1WheelV2PrecisionPPORunnerCfg,
)

@configclass
class NeroEnvCfg(A2WZ1WheelV2PrecisionEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = configure_nero(self.scene.robot)
        self.actions = deepcopy(self.actions)
        self.actions.joint_pos.joint_names = POSITION_JOINTS.copy()
        self.actions.joint_pos.clip = {**LEG_POSITION, **POSITION}
        wheel_limit = self.scene.robot.actuators["wheels"].velocity_limit_sim
        assert wheel_limit == 50.0 and self.actions.wheel_vel.scale == 5.0
        self.actions.wheel_vel.clip = {".*": (-wheel_limit, wheel_limit)}
        self.observations = deepcopy(self.observations)
        for group in (self.observations.policy, self.observations.critic):
            group.joint_pos.params["joint_names"] = POSITION_JOINTS.copy()
            group.joint_vel.params["joint_names"] = ACTIVE_JOINTS.copy()
        for name in ("arm_acc_l2", "arm_torques_l2", "arm_deviation"):
            getattr(self.rewards, name).params["asset_cfg"] = SceneEntityCfg(
                "robot", joint_names=ARM.copy(), preserve_order=True,
            )

@configclass
class NeroPlayEnvCfg(NeroEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
        self.commands.ee_pose.ranges = self.commands.ee_pose.limit_ranges

@configclass
class NeroRunnerCfg(A2WZ1WheelV2PrecisionPPORunnerCfg):
    experiment_name = "a2w_nero_wbc_wheel_v2_precision"
