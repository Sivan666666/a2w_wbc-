"""Requested H2-only posture rewards; no changes to policy or auxiliary losses."""
PROFILE = 'pose06_contact_mha_h2_only_posture'
FULL_PROFILE = 'pose06_contact_mha_full_posture'
FULL_DEFAULT15_PROFILE = 'pose06_contact_mha_full_posture_default15'
HEIGHT_TARGET_PROFILE = 'pose06_contact_mha_full_height_target'
LOW_BASE = 'pose06_low_base24'
LOW_JOINT = 'pose06_low_joint24'
from .prime import PROFILES as PRIME
HEIGHT_TARGET_PROFILES = (HEIGHT_TARGET_PROFILE, LOW_BASE, LOW_JOINT,*PRIME)
PROFILES = (PROFILE, FULL_PROFILE, FULL_DEFAULT15_PROFILE, *HEIGHT_TARGET_PROFILES)
SPEC = dict(
    profile='leg_mirror_and_ee_height_scale_v1',
    mirror=dict(term='hip_mirror', weight=-0.2,
                pairs=[['FR', 'FL'], ['RR', 'RL']],
                joint_order=['hip', 'thigh', 'calf'],
                errors=['q_R_hip+q_L_hip', 'q_R_thigh-q_L_thigh',
                        'q_R_calf-q_L_calf'],
                reduction='sum of six squared errors in radians',
                hip_contribution='unchanged from original hip_mirror_l2',
                gate=None, deadband=None, normalization=None,
                default_angle_subtraction=False, includes_wheels=False),
    height=dict(term='track_base_height_exp', target_height_m=0.48,
                std_m=0.02, original_weight=1.0,
                original_kernel='exp(-abs(base_height-0.48)/0.02)',
                base_height_reference='unchanged center ray',
                coefficient_input='ee_pose.height_relative: commanded height above mean187 ground',
                low_height_m=0.20, high_height_m=0.45, min_scale=0.20,
                coefficient='0.2 + 0.8*(3*u**2 - 2*u**3)',
                u='clamp((command_height-0.20)/(0.45-0.20),0,1)',
                actual_ee_height_used=False),
    group='locomotion', other_rewards='unchanged; includes hip/default-angle penalties',
)


def specification(profile):
    from copy import deepcopy
    spec = deepcopy(SPEC)
    if profile in (FULL_PROFILE, FULL_DEFAULT15_PROFILE, *HEIGHT_TARGET_PROFILES):
        scale = 1.5 if profile == FULL_DEFAULT15_PROFILE else 1.0
        spec['default_angle_penalties'] = dict(
            multiplier=scale, terms=['hip_deviation', 'joint_deviation'],
            hip_weight=round(-0.3 * scale, 10),
            thigh_calf_weight=round(-0.02 * scale, 10),
            kernels_and_gates='unchanged', arm_deviation='unchanged',
            hip_comfort='unchanged', mirror='unchanged')
        spec['other_rewards'] = 'unchanged except explicitly listed default-angle terms'
    if profile in HEIGHT_TARGET_PROFILES:
        spec.update(profile='full_height_target_flat_tilt_mirror2_v1',throughput_profile='full_speed_comreward_v1')
        spec['mirror'].update(joint_weights=[-0.2,-0.4,-0.4], reduction='hip + 2*thigh + 2*calf squared pair errors; outer weight -0.2')
        spec['height'] = dict(term='track_base_height_exp', weight=0.35,
            target_min_m=0.34,target_max_m=0.48,command_low_m=0.20,command_high_m=0.45,
            target='0.34 + 0.14*smoothstep(clamp((h_command-0.20)/0.25,0,1))',
            tolerance_m=0.02,std_m=0.05,kernel='exp(-relu(abs(base_height-target)-0.02)/0.05)',
            base_height_reference='center ray',command_height_reference='mean187',
            actual_ee_height_used=False,weight_scaling=False)
        spec['flat_tilt'] = dict(term='flat_excess_tilt',weight=-0.5,
            roll_comfort_deg=10.,pitch_comfort_deg=15.,excess_scale_deg=10.,
            kernel='sum squared normalized positive excess of absolute roll/pitch',
            flat_gate='assigned MeshPlaneTerrainCfg category; not local flat platforms',
            original_flat_orientation_l2_weight=-0.5,original_ang_vel_xy_l2_weight=-0.05)
        spec['terrain_proportions'] = dict(flat=.4,stairs=.1,inverted_stairs=.1,slope=.1,inverted_slope=.1,rough=.1,blocks=.1)
    if profile in (LOW_BASE, LOW_JOINT,*PRIME):
        spec['height'].update(target_min_m=.24,target='0.24 + 0.24*smoothstep(clamp((h_command-0.20)/0.25,0,1))')
    return spec


def leg_mirror_l2(env, asset_cfg, thigh_multiplier=1.0, calf_multiplier=1.0):
    """Order FR, FL, RR, RL; each hip, thigh, calf. Original hip sum retained."""
    angle = env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids]
    angle = angle.reshape(-1, 4, 3)
    fr, fl, rr, rl = angle[:, 0], angle[:, 1], angle[:, 2], angle[:, 3]
    hip = (fr[:, 0] + fl[:, 0]).square() + (rr[:, 0] + rl[:, 0]).square()
    thigh = (fr[:, 1] - fl[:, 1]).square() + (rr[:, 1] - rl[:, 1]).square()
    calf = (fr[:, 2] - fl[:, 2]).square() + (rr[:, 2] - rl[:, 2]).square()
    return hip + thigh_multiplier * thigh + calf_multiplier * calf


def command_scaled_base_height(env, target_height, std, low_height=0.20,
                               high_height=0.45, min_scale=0.20,
                               command_name='ee_pose', asset_cfg=None):
    """Scale the existing base reward with commanded EE height, not actual EE."""
    from lc_a_terrain.config import base_height_reward
    kwargs = {} if asset_cfg is None else {'asset_cfg': asset_cfg}
    original = base_height_reward(env, target_height, std, **kwargs)
    height = env.command_manager.get_term(command_name).height_relative
    u = ((height - low_height) / (high_height - low_height)).clamp(0.0, 1.0)
    alpha = min_scale + (1.0 - min_scale) * (3.0 * u.square() - 2.0 * u.pow(3))
    return alpha * original


def configure_rewards(cfg, profile=PROFILE):
    from isaaclab.managers import SceneEntityCfg
    names = [f'{leg}_{joint}_joint' for leg in ('FR', 'FL', 'RR', 'RL')
             for joint in ('hip', 'thigh', 'calf')]
    # Keep existing reward names, weights and locomotion partition membership.
    cfg.rewards.hip_mirror.func = leg_mirror_l2
    cfg.rewards.hip_mirror.params = {
        'asset_cfg': SceneEntityCfg('robot', joint_names=names, preserve_order=True)}
    cfg.rewards.track_base_height_exp.func = command_scaled_base_height
    cfg.rewards.track_base_height_exp.params.update(
        low_height=0.20, high_height=0.45, min_scale=0.20, command_name='ee_pose')
    if profile == FULL_DEFAULT15_PROFILE:
        for name in ('hip_deviation', 'joint_deviation'):
            term = getattr(cfg.rewards, name)
            term.weight = round(term.weight * 1.5, 10)
    if profile in HEIGHT_TARGET_PROFILES:
        import math
        from isaaclab.managers import RewardTermCfg
        cfg.rewards.hip_mirror.params.update(thigh_multiplier=2.0,calf_multiplier=2.0)
        cfg.rewards.track_base_height_exp.func = command_target_base_height
        cfg.rewards.track_base_height_exp.params = dict(target_min=.24 if profile in (LOW_BASE, LOW_JOINT,*PRIME) else .34,target_max=.48,
            command_low=.20,command_high=.45,tolerance=.02,std=.05)
        cfg.rewards.track_base_height_exp.weight = .35
        cfg.rewards.flat_excess_tilt = RewardTermCfg(func=flat_excess_tilt,weight=-.5,
            params=dict(roll_comfort=math.radians(10),pitch_comfort=math.radians(15),scale=math.radians(10)))
        for name,term in cfg.scene.terrain.terrain_generator.sub_terrains.items():
            term.proportion=.4 if name=='flat' else .1
    return cfg


def height_target(height, target_min=.34,target_max=.48,command_low=.20,command_high=.45):
    u=((height-command_low)/(command_high-command_low)).clamp(0.,1.)
    return target_min+(target_max-target_min)*(3*u.square()-2*u.pow(3))


def command_target_base_height(env,target_min,target_max,command_low,command_high,tolerance,std):
    import torch
    from lc_a_terrain.config import ground_height
    commanded=env.command_manager.get_term('ee_pose').height_relative
    target=height_target(commanded,target_min,target_max,command_low,command_high)
    measured=env.scene['robot'].data.root_pos_w[:,2]-ground_height(env)
    return torch.exp(-((measured-target).abs()-tolerance).clamp_min(0.)/std)


def tilt_excess(gravity,roll_comfort,pitch_comfort,scale):
    import torch
    roll=torch.atan2(-gravity[:,1],-gravity[:,2])
    pitch=torch.atan2(gravity[:,0],torch.sqrt(gravity[:,1].square()+gravity[:,2].square()))
    return ((roll.abs()-roll_comfort).clamp_min(0.)/scale).square()+((pitch.abs()-pitch_comfort).clamp_min(0.)/scale).square()


def flat_excess_tilt(env,roll_comfort,pitch_comfort,scale):
    import torch
    terrain=env.scene.terrain
    generator=terrain.cfg.terrain_generator
    # Type columns are fixed through terrain-level curriculum. Recompute from
    # configuration so formal evaluation can retain its original 60% map.
    if not hasattr(env,'_flat_type_columns'):
        items=list(generator.sub_terrains.items());total=sum(t.proportion for _,t in items)
        lo=0.;mask=torch.zeros(generator.num_cols,dtype=torch.bool,device=env.device)
        centers=(torch.arange(generator.num_cols,device=env.device)+.5)/generator.num_cols
        for name,term in items:
            hi=lo+term.proportion/total
            if name=='flat':mask=(centers>=lo)&(centers<hi)
            lo=hi
        env._flat_type_columns=mask
    flat=env._flat_type_columns[terrain.terrain_types]
    return tilt_excess(env.scene['robot'].data.projected_gravity_b,roll_comfort,pitch_comfort,scale)*flat
