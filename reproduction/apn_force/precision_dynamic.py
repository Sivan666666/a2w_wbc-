"""Original Ours Full P6/D4 terms, evaluated against the live heading world goal."""
import torch
PRECISION_TERMS=('precision_position_20mm','precision_position_10mm','precision_position_5mm',
                 'precision_orientation_087','precision_orientation_035','precision_orientation_017')
DYNAMIC_TERMS=('dynamic_motion_position','dynamic_motion_orientation','dynamic_force_position','dynamic_force_orientation')

def ee_errors(env):
    if getattr(env, '_bench_reward_cache_active', False):
        if env._bench_ee_errors is None:env._bench_ee_errors=ee_errors_uncached(env)
        return env._bench_ee_errors
    return ee_errors_uncached(env)

def ee_errors_uncached(env):
    from isaaclab.utils.math import quat_error_magnitude
    pose=env.command_manager.get_term('ee_pose');robot=env.scene['robot']
    goal,stable=pose.target_world()
    position=(robot.data.body_pos_w[:,pose.body_idx]-goal).norm(dim=-1)
    angle=quat_error_magnitude(robot.data.body_quat_w[:,pose.body_idx],pose.world_orientation)
    return position,angle,pose.valid_target & stable


def precision_kernel(error,scale):return 1.-torch.tanh(error/scale)
def dynamic_kernel(error,scale):return 1.-torch.tanh((error/scale).square())
def motion_gate(command):return .2+.8*(command/command.new_tensor([.2,.2,.2])).norm(dim=-1).clamp(max=1.)
def force_gate(force):return (force.norm(dim=-1)/5.).clamp(max=1.)


# These are final weights; the original 0.6 multiplier is only applied to the original 15 terms.
JOINT_EE = {
    'ee_joint_coarse': dict(weight=3., position_std=.04, angle_std=.14),
    'ee_joint_fine': dict(weight=5., position_std=.01, angle_std=.035),
}

def joint_pose_reward(env, position_std, angle_std):
    distance, angle, valid = ee_errors(env)
    return torch.exp(-((distance / position_std).square() + (angle / angle_std).square())) * valid


def precision_reward(env,scale,orientation=False):
    p,r,valid=ee_errors(env)
    return precision_kernel(r if orientation else p,scale)*valid


def dynamic_reward(env,orientation=False,external_force=False):
    from force_control.isaac import term
    p,r,valid=ee_errors(env)
    gate=force_gate(term(env).state.external_w) if external_force else motion_gate(env.command_manager.get_command('base_velocity'))
    return gate*dynamic_kernel(r if orientation else p,.020 if orientation else .005)*valid


def configure_rewards(cfg):
    from isaaclab.managers import RewardTermCfg
    for name,scale in zip(PRECISION_TERMS[:3],[.020,.010,.005]):
        setattr(cfg.rewards,name,RewardTermCfg(func=precision_reward,weight=2.,params=dict(scale=scale)))
    for name,scale in zip(PRECISION_TERMS[3:],[.087,.035,.017]):
        setattr(cfg.rewards,name,RewardTermCfg(func=precision_reward,weight=2.,params=dict(scale=scale,orientation=True)))
    for name,ori,force in zip(DYNAMIC_TERMS,[False,True,False,True],[False,False,True,True]):
        setattr(cfg.rewards,name,RewardTermCfg(func=dynamic_reward,weight=1.,params=dict(orientation=ori,external_force=force)))
    return cfg
