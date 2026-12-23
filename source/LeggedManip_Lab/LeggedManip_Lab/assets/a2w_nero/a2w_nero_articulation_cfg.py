"""A2W with the seven-axis NERO and fixed PiPER fingers, simulation only."""
from pathlib import Path
from xml.etree import ElementTree as ET
from isaaclab.actuators import DelayedPDActuatorCfg
from ..a2w_z1.a2w_z1_articulation_cfg import A2W_Z1_CFG, LEGS, WHEELS

URDF_PATH = Path(__file__).with_name("a2w_nero.urdf")
ARM = [f"joint{i}" for i in range(1, 8)]
POSITION_JOINTS = LEGS + ARM
ACTIVE_JOINTS = POSITION_JOINTS + WHEELS
_tree = ET.parse(URDF_PATH)
LEG_POSITION = {
    name: tuple(float(_tree.find(f"./joint[@name='{name}']/limit").attrib[k])
                for k in ("lower", "upper")) for name in LEGS
}
_limits = {j: _tree.find(f"./joint[@name='{j}']/limit").attrib for j in ARM}
POSITION = {j: (float(l["lower"]), float(l["upper"])) for j, l in _limits.items()}
SPEED = {j: float(l["velocity"]) for j, l in _limits.items()}
EFFORT = {j: float(l["effort"]) for j, l in _limits.items()}
# PiPER has only six joints. Repeat its last wrist gain for NERO J7.
KP = dict(zip(ARM, (50., 50., 80., 30., 30., 20., 20.)))
KD = dict(zip(ARM, (3., 2., 3., 3., 2.5, 1., 1.)))

def configure_nero(robot):
    """Preserve the selected A2W leg/wheel actuators. Never mutate Z1 templates."""
    from copy import deepcopy
    robot = deepcopy(robot)
    robot.spawn.asset_path = str(URDF_PATH)
    robot.spawn.usd_dir = str(URDF_PATH.parent / "usd_nero")
    robot.spawn.usd_file_name = "a2w_nero.usd"
    robot.init_state.joint_pos.pop("joint[1-6]")
    robot.init_state.joint_pos["joint[1-7]"] = 0.
    robot.actuators["arm"] = DelayedPDActuatorCfg(
        joint_names_expr=ARM.copy(), stiffness=KP.copy(), damping=KD.copy(),
        effort_limit=EFFORT.copy(), effort_limit_sim=EFFORT.copy(),
        velocity_limit_sim=SPEED.copy(), armature=.01, min_delay=0, max_delay=4,
    )
    return robot

A2W_NERO_CFG = configure_nero(A2W_Z1_CFG)
