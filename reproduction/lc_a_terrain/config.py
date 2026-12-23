"""Opt-in LC-A terrain adaptation; all geometry uses Isaac Lab collision meshes."""
import torch
import isaaclab.terrains as terrains
from isaaclab.managers import CurriculumTermCfg, ObservationTermCfg, TerminationTermCfg, SceneEntityCfg
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_from_euler_xyz, quat_unique
from isaaclab_tasks.manager_based.locomotion.velocity.mdp.terminations import terrain_out_of_bounds
from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.mdp.pose_command_wbc import UniformPoseWBCCommand
from force_control.isaac import make_cfg as make_lc_cfg, term, reward_spec

PROFILE = 'lc_a_him_terrain_critic187_heading_rpy_filter_scanmean_v4'
PROPORTIONS = dict(flat=.60, stairs=.10, inverted_stairs=.10, slope=.05,
                   inverted_slope=.05, rough=.05, blocks=.05)


def rough_terrain(difficulty, cfg):
    # Native random_uniform_terrain ignores difficulty; set HIM's amplitude explicitly.
    from isaaclab.terrains.height_field.hf_terrains import random_uniform_terrain
    amplitude = .01 + .07 * difficulty
    adjusted = cfg.copy()
    adjusted.noise_range = (-amplitude, amplitude)
    return random_uniform_terrain(difficulty, adjusted)


def ground_height(env):
    """Center ray in the yaw-aligned 17 x 11 grid, at the current base XY."""
    if not hasattr(env, 'observation_manager'):
        return env.scene.env_origins[:, 2]
    hits = env.scene['height_scanner'].data.ray_hits_w[..., 2]
    height = hits[:, 93]
    # At map edges a missed ray uses the tile datum until the boundary termination.
    return torch.where(torch.isfinite(height), height, env.scene.env_origins[:, 2])


def ee_ground_height(env):
    """EE height datum: mean world Z over the full 17x11 body scan footprint."""
    if not hasattr(env, 'observation_manager'):
        return env.scene.env_origins[:, 2]
    from .height_reference import mean_valid_height
    hits = env.scene['height_scanner'].data.ray_hits_w[..., 2]
    return mean_valid_height(hits, env.scene.env_origins[:, 2])


def height_scan(env):
    if not hasattr(env, 'observation_manager'):
        return torch.zeros(env.num_envs, 187, device=env.device)
    data = env.scene['height_scanner'].data
    hits = data.ray_hits_w[..., 2]
    if torch.isnan(hits).any() or not torch.isfinite(data.pos_w).all():
        raise FloatingPointError('Invalid terrain raycast')
    # Same scale/clipping as HIM; WBC's 0.48 m nominal base clearance.
    return ((data.pos_w[:, 2:3] - .48 - hits).clamp(-1., 1.) * 5.).masked_fill(~torch.isfinite(hits), 5.)


from .heading_pose import GroundPoseCommand, orientation_reward, position_reward, target_unavailable
from .world_pose import GroundPoseCommand as LegacyAnchorCommand


def pose_observation(env, command_name='ee_pose'):
    command = env.command_manager.get_command(command_name).clone()
    command[:, 2] -= ee_ground_height(env)
    return command


def actor_pose_observation(env):
    command = pose_observation(env)
    command[:, :3] *= (~term(env).state.mode)[:, None]
    return command


def base_height_reward(env, target_height, std, asset_cfg=SceneEntityCfg('robot')):
    z = env.scene[asset_cfg.name].data.root_pos_w[:, 2] - ground_height(env)
    return torch.exp(-(z - target_height).abs() / std)


def terrain_levels(env, env_ids):
    """HIM's distance test, including its initial-reset guard and top-level randomization."""
    ids = torch.as_tensor(env_ids, dtype=torch.long, device=env.device)
    ids = ids[env.episode_length_buf[ids] > 0]
    terrain = env.scene.terrain
    if ids.numel():
        position = env.scene['robot'].data.root_pos_w[ids, :2]
        distance = (position - env.scene.env_origins[ids, :2]).norm(dim=-1)
        command = env.command_manager.get_command('base_velocity')[ids, :2]
        up = distance > terrain.cfg.terrain_generator.size[0] / 2
        down = (distance < command.norm(dim=-1) * env.max_episode_length_s * .5) & ~up
        terrain.update_env_origins(ids, up, down)
    return terrain.terrain_levels.float().mean()


def make_cfg(device, num_envs, seed=42, *, base_cfg=None, position_reward_boost=True):
    cfg, baseline = make_lc_cfg(device, num_envs, position_disturbance=True) if base_cfg is None else base_cfg
    before = reward_spec(cfg)
    cfg.seed = seed
    terrain = cfg.scene.terrain
    terrain.terrain_type = 'generator'
    terrain.max_init_terrain_level = 5
    stairs = dict(step_height_range=(.05, .23), step_width=.30, platform_width=3.,
                  border_width=1., holes=False)
    terrain.terrain_generator = terrains.TerrainGeneratorCfg(
        seed=seed, size=(8., 8.), num_rows=10, num_cols=20, border_width=20.,
        curriculum=True, horizontal_scale=.1, vertical_scale=.005,
        slope_threshold=.75, use_cache=False,
        sub_terrains={
            'flat': terrains.MeshPlaneTerrainCfg(proportion=.60),
            'stairs': terrains.MeshPyramidStairsTerrainCfg(proportion=.10, **stairs),
            'inverted_stairs': terrains.MeshInvertedPyramidStairsTerrainCfg(proportion=.10, **stairs),
            'slope': terrains.HfPyramidSlopedTerrainCfg(proportion=.05, slope_range=(0., .4), platform_width=3.),
            'inverted_slope': terrains.HfInvertedPyramidSlopedTerrainCfg(proportion=.05, slope_range=(0., .4), platform_width=3.),
            'rough': terrains.HfRandomUniformTerrainCfg(function=rough_terrain, proportion=.05, noise_range=(-.08, .08),
                                                        noise_step=.005, downsampled_scale=.2),
            'blocks': terrains.HfDiscreteObstaclesTerrainCfg(proportion=.05, num_obstacles=20,
                obstacle_width_range=(1., 2.), obstacle_height_range=(.05, .15), platform_width=3.),
        })
    cfg.scene.height_scanner = RayCasterCfg(
        prim_path='{ENV_REGEX_NS}/Robot/base', offset=RayCasterCfg.OffsetCfg(pos=(0., 0., 20.)),
        ray_alignment='yaw', pattern_cfg=patterns.GridPatternCfg(resolution=.1, size=[1.6, 1.0]),
        mesh_prim_paths=['/World/ground'], update_period=cfg.sim.dt * cfg.decimation, debug_vis=False)
    cfg.observations.critic.terrain_heights = ObservationTermCfg(func=height_scan)
    cfg.commands.ee_pose.class_type = GroundPoseCommand
    cfg.commands.ee_pose.ranges.pos_z = (.05, 1.)
    cfg.commands.ee_pose.limit_ranges.pos_z = (.05, 1.)
    cfg.rewards.end_effector_orientation_tracking.func = orientation_reward
    for name in ('end_effector_position_tracking_exp','ee_position_medium','ee_position_fine'):
        getattr(cfg.rewards,name).func = position_reward
    cfg.terminations.ee_target_unavailable = TerminationTermCfg(func=target_unavailable)
    cfg.observations.policy.pos_commands.func = actor_pose_observation
    cfg.observations.critic.pos_commands.func = pose_observation
    cfg.curriculum.terrain_levels = CurriculumTermCfg(func=terrain_levels)
    cfg.terminations.terrain_boundary = TerminationTermCfg(func=terrain_out_of_bounds, time_out=True)
    cfg.rewards.track_base_height_exp.func = base_height_reward
    if (cfg.commands.ee_force.position_disturbance and
            cfg.commands.ee_force.force_options.get('position_disturbance_kind') == 'independent_spring_v1'):
        from copy import deepcopy
        cfg.commands.disturbance_anchor = deepcopy(cfg.commands.ee_pose)
        cfg.commands.disturbance_anchor.class_type = LegacyAnchorCommand
    if position_reward_boost:
        from copy import deepcopy
        for name in ('end_effector_position_tracking_exp','ee_position_medium','ee_position_fine'):
            getattr(cfg.rewards,name).weight *= 2.
        cfg.rewards.ee_position_wide_50cm=deepcopy(cfg.rewards.end_effector_position_tracking_exp)
        cfg.rewards.ee_position_wide_50cm.weight=4.5
        cfg.rewards.ee_position_wide_50cm.params['std']=.5
    after = reward_spec(cfg)
    for name, spec in before.items():
        assert spec['weight'] * (2 if position_reward_boost and name in ('end_effector_position_tracking_exp','ee_position_medium','ee_position_fine') else 1) == after[name]['weight'] and spec['params'] == after[name]['params']
        if name not in ('track_base_height_exp','end_effector_orientation_tracking','end_effector_position_tracking_exp','ee_position_medium','ee_position_fine'):
            assert spec == after[name]
    audit = dict(base=baseline.get('base','LC-B position direct disturbance + residual estimator'), profile=PROFILE, lc_base_commit='6552923', before=before,
                 after=after, position_reward_boost=position_reward_boost, changed_reward_functions=['track_base_height_exp','end_effector_orientation_tracking','end_effector_position_tracking_exp','ee_position_medium','ee_position_fine'],
                 terrain_proportions=PROPORTIONS, terrain_rows=10, terrain_cols=20,
                 max_init_level=5, scan_points=187, scan_hz=50, critic_only_scan=True,
                 ground_reference='EE: uniform mean of finite187 scan world-Z hits; all-miss fallback tile datum; no temporal filter',
                 ee_height_reference='scan_mean187_v1',
                 base_height_reward_reference='unchanged center ray',
                 pose_height='0.05–1.00 m above mean scan ground, rejection-filtered against actual goal terrain',
                 pose_height_range_m=list(cfg.commands.ee_pose.ranges.pos_z),
                 orientation_sampling='heading_direction_rpy_v1: direction-correlated pitch/yaw plus noise, independent roll; yaw follows base, horizontal roll/pitch; root-relative observation',
                 ee_filter=dict(mesh='/World/ground',gripper_center_ee=[-.038,0.,0.],gripper_radius_m=.10,margin_m=.03,max_attempts=16,recheck_hz=50,fail_closed=True,full_arm_or_path_check=False))
    return cfg, audit


def save_terrain(env):
    terrain = env.scene.terrain
    return dict(levels=terrain.terrain_levels.cpu().tolist(), types=terrain.terrain_types.cpu().tolist())


def restore_terrain(env, state):
    terrain = env.scene.terrain
    levels = torch.tensor(state['levels'], device=env.device)
    types = torch.tensor(state['types'], device=env.device)
    assert levels.shape == terrain.terrain_levels.shape and types.shape == levels.shape
    assert ((levels >= 0) & (levels < 10)).all() and ((types >= 0) & (types < 20)).all()
    terrain.terrain_levels.copy_(levels)
    terrain.terrain_types.copy_(types)
    terrain.env_origins[:] = terrain.terrain_origins[levels, types]
    env.episode_length_buf.zero_()
