"""Wheel-center and unoriented axle geometry for the A2W+Z1 reward."""

import torch

WHEEL_NAMES = ('FL_wheel', 'FR_wheel', 'RL_wheel', 'RR_wheel')
AXLE_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
SETTINGS = {
    'reference_width_m': .405806,
    'mirror_x_deadband_m': .05, 'mirror_y_deadband_m': .04, 'width_deadband_m': .055,
    'position_scale_m': .15,
    'tilt_deadband_rad': .17453292519943295, 'tilt_scale_rad': .3490658503988659,
    'parallel_deadband_rad': .20943951023931956, 'parallel_scale_rad': .4363323129985824,
    'component_weights': [.40, .30, .15, .15],
    'turn_relax': [.08, .35, .75], 'lateral_relax': [.10, .35, .45],
    'rough_relax': [.025, .065, .40], 'force_relax': [0., 50., .45],
    'reach_yaw_relax': [.50, 1.30, .30], 'reach_radius_relax': [.72, .90, .30],
}


def left_right(centers):
    left = centers[:, (0, 2)]
    right = centers[:, (1, 3)]
    return (left[..., 0] - right[..., 0]).abs(), (left[..., 1] + right[..., 1]).abs(), (
        left[..., 1] - right[..., 1])


def wheel_axles(quaternion):
    # URDF revolute axis local +Y. Rotation about it leaves the resulting line unchanged.
    x, y, z, w = quaternion.unbind(-1)
    return torch.stack((2*(x*y-z*w), 1-2*(x.square()+z.square()), 2*(y*z+x*w)), dim=-1)


def soft_violation(magnitude, limit, scale):
    excess = ((magnitude-limit)/scale).clamp_min(0.)
    return torch.where(excess <= 1., .5*excess.square(), excess-.5)


def pose_components(centers, quaternion, pairs, cfg):
    dx, sy, width = left_right(centers)
    mirror = .5 * (soft_violation(dx, cfg.mirror_x_deadband_m, cfg.position_scale_m)
                   + soft_violation(sy, cfg.mirror_y_deadband_m, cfg.position_scale_m)).mean(dim=1)
    width_error = (width-cfg.reference_width_m).abs()
    front = soft_violation(width_error[:, 0], cfg.width_deadband_m,
                           getattr(cfg, 'front_width_scale_m', cfg.position_scale_m))
    rear = soft_violation(width_error[:, 1], cfg.width_deadband_m,
                          getattr(cfg, 'rear_width_scale_m', cfg.position_scale_m))
    width = .5 * (front + rear)
    axle = wheel_axles(quaternion)
    tilt = torch.asin(axle[..., 2].abs().clamp(max=1.))
    parallel = torch.acos((axle[:, pairs[0]] * axle[:, pairs[1]]).sum(-1).abs().clamp(max=1.))
    tilt = soft_violation(tilt, cfg.tilt_deadband_rad, cfg.tilt_scale_rad).mean(dim=1)
    parallel = soft_violation(parallel, cfg.parallel_deadband_rad, cfg.parallel_scale_rad).mean(dim=1)
    return torch.stack((mirror, width, tilt, parallel), dim=1)


def pose_gate(commands, wheel_ground_height, external_force, command_force, goal_sphere, cfg):
    def relaxation(value, settings):
        lower, upper, reduction = settings
        return ((value-lower)/(upper-lower)).clamp(0., 1.)*reduction
    terrain_span = wheel_ground_height.amax(dim=1) - wheel_ground_height.amin(dim=1)
    force = torch.maximum(external_force.norm(dim=1), command_force.norm(dim=1))
    reduction = torch.stack((
        relaxation(commands[:, 2].abs(), cfg.turn_relax),
        relaxation(commands[:, 1].abs(), cfg.lateral_relax),
        relaxation(terrain_span, cfg.rough_relax),
        relaxation(force, cfg.force_relax),
        relaxation(goal_sphere[:, 2].abs(), cfg.reach_yaw_relax),
        relaxation(goal_sphere[:, 0], cfg.reach_radius_relax),
    ), dim=1).amax(dim=1)
    return 1. - reduction
