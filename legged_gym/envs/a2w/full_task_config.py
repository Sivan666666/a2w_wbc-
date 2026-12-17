"""B2 UniFP task inheritance; only robot/control/rolling/pose adaptations."""
from legged_gym.envs.b2.b2z1_pos_force_config import B2Z1PosForceRoughCfg, B2Z1PosForceRoughCfgPPO

from legged_gym.robots.a2wz1_wheel_pose import SETTINGS as WHEEL_POSE_SETTINGS

LEGS=tuple(p+'_'+j+'_joint' for p in ('FL','RL','FR','RR') for j in ('hip','thigh','calf'))
WHEELS=tuple(p+'_wheel_joint' for p in ('FL','RL','FR','RR'))
ARMS=tuple('joint%d'%i for i in range(1,7))
ACTION_NAMES=LEGS+WHEELS+ARMS
DEFAULTS=dict(zip(LEGS,[0.,.8,-1.5]*4))
DEFAULTS.update(dict(zip(ARMS,[0.,1.48,-1.5,0.,0.,1.57])))
DEFAULTS.update({k:0. for k in WHEELS});DEFAULTS['jointGripper']=-.785

class A2WFullCfg(B2Z1PosForceRoughCfg):
    class domain_rand(B2Z1PosForceRoughCfg.domain_rand):
        friction_range=[.5,1.2]
        mass_scale_range=[.9,1.1]
        added_com_range_x=[-.05,.05]
        added_com_range_y=[-.05,.05]
        added_com_range_z=[-.01,.01]
        mass_randomization_mode='nominal_scale_existing_base_and_gripper_objects'

    class env(B2Z1PosForceRoughCfg.env):
        num_actions=22
        num_torques=23
        num_gripper_joints=1
        num_single_obs=95
        num_observations=95*32
        single_num_privileged_obs=176
        num_privileged_obs=176*3
    class init_state(B2Z1PosForceRoughCfg.init_state):
        pos=[0.,0.,.55]
        default_joint_angles=DEFAULTS
    class asset(B2Z1PosForceRoughCfg.asset):
        file='{LEGGED_GYM_ROOT_DIR}/resources/robots/a2wz1/urdf/a2wz1_stance.urdf'
        name='a2wz1'
        foot_name='_wheel'
        gripper_name='ee_gripper_link'
        collapse_fixed_joints=True
        flip_visual_attachments=False
        armature=0.
        self_collisions=0
    class control(B2Z1PosForceRoughCfg.control):
        stiffness={'hip':120.,'thigh':120.,'calf':120.,'wheel':0.,'joint1':50.,'joint2':50.,'joint3':80.,'joint4':30.,'joint5':30.,'joint6':20.,'jointGripper':64.}
        damping={'hip':3.,'thigh':3.,'calf':3.,'wheel':.6,'joint1':3.,'joint2':2.,'joint3':3.,'joint4':3.,'joint5':2.5,'joint6':1.,'jointGripper':1.5}
        wheel_scale=5.
        wheel_target_limit=100.
    class rewards(B2Z1PosForceRoughCfg.rewards):
        base_height_target = .45
        base_height_comfort_min = .42
        base_height_comfort_max = .48
        base_height_near_scale = .06
        base_height_outer_scale = .12
        wheel_air_gap_m = .025
        wheel_air_grace_s = .25
        wheel_air_ramp_s = .50
        leg_soft_dof_pos_limit=.9
        wheel_pose = WHEEL_POSE_SETTINGS

        class scales(B2Z1PosForceRoughCfg.rewards.scales):
            # No periodic stepping incentive or penalty on rolling hub translation.
            feet_air_time=0.
            feet_height=0.
            feet_height_high=0.
            feet_drag=0.
            # ref_dof_leg becomes default-relative, contact_number all-wheel fraction.
            wheel_acc=-2.5e-9
            tracking_ee_orientation=1.
            tracking_lin_vel_force_world=0.
            tracking_lin_vel=3.5
            tracking_ang_vel=2.5
            base_height = .65
            sustained_wheel_air = -2.0
            feet_pos_xy = 0.0
            feet_contact_number = 0.0
            wheel_pose = -1.5
            orientation=-.5
            lin_vel_z=-2.
            ang_vel_xy=-.05
            stand_still=0.
            ref_dof_leg=0.
            hip_pos=0.
            hip_deviation=-.1
            thigh_calf_deviation=-.02
            torques=-2.e-5
            hip_torques_max=-8.e-5
            thigh_torques_max=-8.e-5
            calf_torques_max=-5.e-5
            leg_power=-2.e-5
            action_rate=-.01
            action_rate_wheel=-.01
            # Keep original arm position-limit weight and soft fraction.
            dof_pos_limits=-1.
            dof_pos_limits_arm=-10.
            # External has no leg soft torque-limit cost; preserve arm component.
            torque_limits=0.
            torque_limits_arm=-.005
    class sim(B2Z1PosForceRoughCfg.sim):
        class physx(B2Z1PosForceRoughCfg.sim.physx):
            num_threads=2

class A2WFullPPO(B2Z1PosForceRoughCfgPPO):
    class runner(B2Z1PosForceRoughCfgPPO.runner):
        experiment_name='a2wz1-reward10k'
        max_iterations=10000
