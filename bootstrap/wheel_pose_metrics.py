"""NumPy recomputation of wheel geometry and reward from stored raw poses."""

import numpy as np

from bootstrap.full_task_analysis import matrix

WHEEL_NAMES = ('FL_wheel', 'FR_wheel', 'RL_wheel', 'RR_wheel')
PAIR_START, PAIR_END = np.triu_indices(4, 1)


def geometry(wheel_state, root, wheel_names):
    ordered = wheel_state[..., [wheel_names.index(name) for name in WHEEL_NAMES], :]
    axis = matrix(ordered[..., 3:7])[..., :, 1]
    local = np.einsum('...ji,...kj->...ki', matrix(root[..., 3:7]),
                      ordered[..., :3]-root[..., None, :3])
    left, right = local[..., [0,2], :], local[..., [1,3], :]
    return {
        'mirror_x': np.abs(left[...,0]-right[...,0]),
        'mirror_y': np.abs(left[...,1]+right[...,1]),
        'width': left[...,1]-right[...,1],
        'tilt_rad': np.arcsin(np.minimum(np.abs(axis[...,2]), 1)),
        'parallel_rad': np.arccos(np.minimum(np.abs(
            (axis[..., PAIR_START, :]*axis[..., PAIR_END, :]).sum(-1)), 1)),
        'wheel_world_xy': ordered[..., :2],
    }


def reward_terms(values, command, external, force_command, goal, ground, cfg):
    def huber(value, deadband, scale):
        excess = np.maximum(value-deadband, 0)/scale
        return np.where(excess < 1, .5*excess**2, excess-.5)
    components = np.stack((
        .5*(huber(values['mirror_x'], cfg['mirror_x_deadband_m'], cfg['position_scale_m'])
            + huber(values['mirror_y'], cfg['mirror_y_deadband_m'], cfg['position_scale_m'])).mean(-1),
        .5*(huber(np.abs(values['width'][...,0]-cfg['reference_width_m']),
                   cfg['width_deadband_m'], cfg.get('front_width_scale_m',cfg['position_scale_m']))
            + huber(np.abs(values['width'][...,1]-cfg['reference_width_m']),
                    cfg['width_deadband_m'], cfg.get('rear_width_scale_m',cfg['position_scale_m']))),
        huber(values['tilt_rad'], cfg['tilt_deadband_rad'], cfg['tilt_scale_rad']).mean(-1),
        huber(values['parallel_rad'], cfg['parallel_deadband_rad'], cfg['parallel_scale_rad']).mean(-1),
    ), axis=-1)
    sources = (
        (np.abs(command[...,2]), 'turn_relax'),
        (np.abs(command[...,1]), 'lateral_relax'),
        (np.ptp(ground, axis=-1), 'rough_relax'),
        (np.maximum(np.linalg.norm(external,axis=-1), np.linalg.norm(force_command,axis=-1)), 'force_relax'),
        (np.abs(goal[...,2]), 'reach_yaw_relax'),
        (goal[...,0], 'reach_radius_relax'),
    )
    reductions = []
    for value, name in sources:
        low, high, amplitude = cfg[name]
        reductions.append(np.clip((value-low)/(high-low),0,1)*amplitude)
    return components, 1-np.maximum.reduce(reductions)


def summarize(values, mask, terrain_gate=None):
    dx, dy, width, tilt, parallel = (values[key][mask] for key in (
        'mirror_x','mirror_y','width','tilt_rad','parallel_rad'))
    mirror = np.hypot(dx, dy)
    angle = np.degrees(tilt)
    divergence = np.degrees(parallel)
    width_in_band = np.abs(width-.405806)<=.055
    front, rear = width_in_band.T
    result = {
        'wheel_order': list(WHEEL_NAMES),
        'axle_order': ['front','rear'],
        'pair_order': [[WHEEL_NAMES[i],WHEEL_NAMES[j]] for i,j in zip(PAIR_START, PAIR_END)],
        'mirror_xy_error_RMS_m': float(np.sqrt(np.mean(mirror**2))),
        'mirror_xy_error_per_axle_RMS_m': np.sqrt(np.mean(mirror**2,axis=0)).tolist(),
        'mirror_x_error_per_axle_RMS_m': np.sqrt(np.mean(dx**2,axis=0)).tolist(),
        'mirror_y_error_per_axle_RMS_m': np.sqrt(np.mean(dy**2,axis=0)).tolist(),
        'signed_front_rear_width_mean_m': width.mean(0).tolist(),
        'signed_front_rear_width_p05_p50_p95_m': np.quantile(width,[.05,.5,.95],axis=0).T.tolist(),
        'signed_front_rear_in_width_band_fraction': width_in_band.mean(0).tolist(),
        'width_band_joint_fraction': float((front & rear).mean()),
        'width_band_front_only_fraction': float((front & ~rear).mean()),
        'width_band_rear_only_fraction': float((~front & rear).mean()),
        'width_band_neither_fraction': float((~front & ~rear).mean()),
        'tilt_RMS_deg': float(np.sqrt(np.mean(angle**2))),
        'tilt_RMS_per_wheel_deg': np.sqrt(np.mean(angle**2,axis=0)).tolist(),
        'tilt_p95_per_wheel_deg': np.quantile(angle,.95,axis=0).tolist(),
        'parallel_RMS_deg': float(np.sqrt(np.mean(divergence**2))),
        'parallel_RMS_per_pair_deg': np.sqrt(np.mean(divergence**2,axis=0)).tolist(),
        'parallel_p95_per_pair_deg': np.quantile(divergence,.95,axis=0).tolist(),
    }
    if terrain_gate is not None:
        result['wheel_pose_gate_mean'] = float(terrain_gate[mask].mean())
    return result
