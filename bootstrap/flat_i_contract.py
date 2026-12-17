"""Contract, curriculum schedule, steady-state regimes, and 90s sequence for a2wz1-flat-i-curriculum12k-20261130."""

import math

PLAN_ID = 'a2wz1-flat-i-curriculum12k-20261130'
DELIVERY_ID = 'a2wz1-flat-i-curriculum12k-20261130'
RUN_PREFIX = 'a2wz1-flat-i-curr12k'
BASELINE_COMMIT = '4784fc1e96cc6cbee358759378408091cd1c1357'
BASELINE_DELIVERY = 'a2wz1-support-ghi-20261126'
BASELINE_RECIPE_SHA256 = '6a6b0de309bdc04ea2db2fd702526864a87be2077ea78b7c8333f7632f885e56'

TOTAL_UPDATES = 12000
NUM_ENVS = 4096
STEPS_PER_UPDATE = 24
TRAIN_SEED = 1
STAGE1_END = 4000
STAGE2_END = 8000
FORCE_START_STEP = 8000
SAVE_INTERVAL = 500
BOUNDARY_CHECKPOINTS = (0, 4000, 8000, 12000)

# Exact candidate I reward overrides (unscaled by dt)
I_WHEEL_POSE_OVERRIDES = {
    'position_scale_m': 0.10,
    'front_width_scale_m': 0.05,
    'rear_width_scale_m': 0.05,
}
I_REWARD_SCALE_OVERRIDES = {
    'wheel_pose': -3.0,
    'base_height': 1.0,
    'orientation': -1.5,
    'sustained_wheel_air': -4.0,
    'action_rate_wheel': -0.015,
    'wheel_acc': -3.75e-9,
}

# Exact candidate I full spherical EE & orientation ranges
FULL_EE_RANGES = {
    'pos_l': [0.35, 0.95],
    'pos_p': [-0.4 * math.pi, 0.4 * math.pi],
    'pos_y': [-0.6 * math.pi, 0.6 * math.pi],
    'delta_orn_r': [-0.5, 0.5],
    'delta_orn_p': [-0.5, 0.5],
    'delta_orn_y': [-0.5, 0.5],
}
EE_NEUTRAL_SPHERE = (0.66, 0.0, 0.0)
STAGE1_EE_SPAN = 0.40
STAGE1_EE_TRAJ_TIME = (2.0, 4.0)
STAGE1_EE_HOLD_TIME = (1.5, 3.0)
FULL_EE_TRAJ_TIME = (1.0, 3.0)
FULL_EE_HOLD_TIME = (0.5, 2.0)

TRAIN_RESAMPLING_TIME_S = 8.0
ORIG_EVAL_RESAMPLING_TIME_S = 5.0

# Original I evaluation base ranges (for Group A comparable protocol)
ORIG_EVAL_COMMAND_RANGES = {
    'lin_vel_x': [-0.6, 0.6],
    'lin_vel_y': [-0.4, 0.4],
    'ang_vel_yaw': [-0.6, 0.6],
}
# Wheel-legged training full-domain base ranges (Stage 2 end & Stage 3)
TRAIN_FULL_COMMAND_RANGES = {
    'lin_vel_x': [-0.6, 0.6],
    'lin_vel_y': [-0.2, 0.2],
    'ang_vel_yaw': [-0.6, 0.6],
}


def apply_candidate_i_base_cfg(cfg):
    """Apply exact candidate I reward overrides and switch terrain to analytical plane."""
    cfg.rewards.wheel_pose = {**cfg.rewards.wheel_pose, **I_WHEEL_POSE_OVERRIDES}
    for name, weight in I_REWARD_SCALE_OVERRIDES.items():
        setattr(cfg.rewards.scales, name, weight)
    cfg.terrain.mesh_type = 'plane'
    cfg.terrain.curriculum = False
    cfg.terrain.measure_heights = False
    cfg.terrain.origin_zero_z = True
    cfg.init_state.zero_init_vel = True
    cfg.commands.force_start_step = FORCE_START_STEP
    return cfg


def curriculum_state(update):
    """Deterministic 3-stage wheel-legged curriculum for update u in [1, 12000]."""
    u = int(update)
    if u < 1:
        u = 1
    if u <= STAGE1_END:
        stage = 1
        alpha = 0.0
    elif u <= STAGE2_END:
        stage = 2
        alpha = (u - STAGE1_END) / float(STAGE2_END - STAGE1_END)
    else:
        stage = 3
        alpha = 1.0

    vx_lim = 0.30 + 0.30 * alpha
    vy_lim = 0.20 * alpha
    yaw_lim = 0.30 + 0.30 * alpha

    ee_span = STAGE1_EE_SPAN + (1.0 - STAGE1_EE_SPAN) * alpha
    l0 = EE_NEUTRAL_SPHERE[0]
    goal_ee_ranges = {
        'pos_l': [l0 + ee_span * (FULL_EE_RANGES['pos_l'][0] - l0),
                  l0 + ee_span * (FULL_EE_RANGES['pos_l'][1] - l0)],
        'pos_p': [ee_span * FULL_EE_RANGES['pos_p'][0], ee_span * FULL_EE_RANGES['pos_p'][1]],
        'pos_y': [ee_span * FULL_EE_RANGES['pos_y'][0], ee_span * FULL_EE_RANGES['pos_y'][1]],
        'delta_orn_r': [ee_span * FULL_EE_RANGES['delta_orn_r'][0], ee_span * FULL_EE_RANGES['delta_orn_r'][1]],
        'delta_orn_p': [ee_span * FULL_EE_RANGES['delta_orn_p'][0], ee_span * FULL_EE_RANGES['delta_orn_p'][1]],
        'delta_orn_y': [ee_span * FULL_EE_RANGES['delta_orn_y'][0], ee_span * FULL_EE_RANGES['delta_orn_y'][1]],
    }
    ee_traj_time = [
        STAGE1_EE_TRAJ_TIME[0] + alpha * (FULL_EE_TRAJ_TIME[0] - STAGE1_EE_TRAJ_TIME[0]),
        STAGE1_EE_TRAJ_TIME[1] + alpha * (FULL_EE_TRAJ_TIME[1] - STAGE1_EE_TRAJ_TIME[1]),
    ]
    ee_hold_time = [
        STAGE1_EE_HOLD_TIME[0] + alpha * (FULL_EE_HOLD_TIME[0] - STAGE1_EE_HOLD_TIME[0]),
        STAGE1_EE_HOLD_TIME[1] + alpha * (FULL_EE_HOLD_TIME[1] - STAGE1_EE_HOLD_TIME[1]),
    ]
    return {
        'update': u,
        'stage': stage,
        'alpha': alpha,
        'ee_span': ee_span,
        'command_ranges': {
            'lin_vel_x': [-vx_lim, vx_lim],
            'lin_vel_y': [-vy_lim, vy_lim],
            'ang_vel_yaw': [-yaw_lim, yaw_lim],
        },
        'goal_ee_ranges': goal_ee_ranges,
        'ee_traj_time': ee_traj_time,
        'ee_hold_time': ee_hold_time,
        'push_robots': stage >= 2,
        'max_push_vel_xy': 0.8 * alpha if stage >= 2 else 0.0,
        'force_enabled': stage >= 3,
    }


# Group B: 8 steady-state wheel-legged regimes (4 envs each = 32 envs, 30s)
STEADY_REGIMES = [
    {'id': 0, 'name': 'R0_park_neutral',   'cmd': [0.00, 0.00, 0.00], 'ee_sphere': [0.66,  0.00,  0.00], 'orn_delta': [0.00,  0.00,  0.00]},
    {'id': 1, 'name': 'R1_park_low_reach', 'cmd': [0.00, 0.00, 0.00], 'ee_sphere': [0.88, -0.75,  0.00], 'orn_delta': [0.00,  0.20,  0.00]},
    {'id': 2, 'name': 'R2_park_high_yaw',  'cmd': [0.00, 0.00, 0.00], 'ee_sphere': [0.82,  0.70,  1.10], 'orn_delta': [0.00, -0.20,  0.30]},
    {'id': 3, 'name': 'R3_crawl_fwd',      'cmd': [0.08, 0.00, 0.00], 'ee_sphere': [0.66,  0.00,  0.00], 'orn_delta': [0.00,  0.00,  0.00]},
    {'id': 4, 'name': 'R4_roll_fwd',       'cmd': [0.50, 0.00, 0.00], 'ee_sphere': [0.66,  0.00,  0.00], 'orn_delta': [0.00,  0.00,  0.00]},
    {'id': 5, 'name': 'R5_roll_rev',       'cmd': [-0.50, 0.00, 0.00], 'ee_sphere': [0.66, 0.00,  0.00], 'orn_delta': [0.00,  0.00,  0.00]},
    {'id': 6, 'name': 'R6_turn_inplace',   'cmd': [0.00, 0.00, 0.50], 'ee_sphere': [0.66,  0.00,  0.00], 'orn_delta': [0.00,  0.00,  0.00]},
    {'id': 7, 'name': 'R7_lateral_step',   'cmd': [0.00, 0.15, 0.00], 'ee_sphere': [0.66,  0.00,  0.00], 'orn_delta': [0.00,  0.00,  0.00]},
]
STEADY_FORCE_WORLD_N = [-25.0, 15.0, -20.0]
STEADY_FORCE_RAMP_START_S = 14.0
STEADY_FORCE_RAMP_END_S = 16.0


def _lerp_vec(a, b, s):
    s = max(0.0, min(1.0, float(s)))
    return [a[i] + s * (b[i] - a[i]) for i in range(len(a))]


def steady_targets(t_s, regime_idx, with_force=False):
    """Return (cmd[3], ee_sphere[3], orn_delta[3], force_world[3]) at time t_s for steady regime."""
    reg = STEADY_REGIMES[regime_idx]
    if t_s < 8.0:
        s = 0.0
    elif t_s < 12.0:
        s = (t_s - 8.0) / 4.0
    else:
        s = 1.0
    cmd = _lerp_vec([0.0, 0.0, 0.0], reg['cmd'], s)
    ee = _lerp_vec(list(EE_NEUTRAL_SPHERE), reg['ee_sphere'], s)
    orn = _lerp_vec([0.0, 0.0, 0.0], reg['orn_delta'], s)
    if with_force and t_s >= STEADY_FORCE_RAMP_START_S:
        fs = (t_s - STEADY_FORCE_RAMP_START_S) / (STEADY_FORCE_RAMP_END_S - STEADY_FORCE_RAMP_START_S)
        force = _lerp_vec([0.0, 0.0, 0.0], STEADY_FORCE_WORLD_N, fs)
    else:
        force = [0.0, 0.0, 0.0]
    return cmd, ee, orn, force


# Group C: 90s continuous wheel-legged workflow (0-45s no force, 45-90s original force sampler on)
def sequence90_targets(t_s):
    """Return (stage_label, cmd[3], ee_sphere[3], orn_delta[3]) at time t_s in [0, 90)."""
    t = float(t_s)
    # 0-45s: NO FORCE
    if t < 12.0:
        # Parked large-span spherical EE reach & posture adjustment
        stage = 'S1_park_ee_reach'
        cmd = [0.0, 0.0, 0.0]
        if t < 4.0:
            s = t / 4.0
            ee = _lerp_vec([0.66, 0.0, 0.0], [0.88, -0.70, 0.0], s)
            orn = _lerp_vec([0.0, 0.0, 0.0], [0.0, 0.20, 0.0], s)
        elif t < 8.0:
            s = (t - 4.0) / 4.0
            ee = _lerp_vec([0.88, -0.70, 0.0], [0.80, 0.65, 1.00], s)
            orn = _lerp_vec([0.0, 0.20, 0.0], [0.0, -0.20, 0.25], s)
        else:
            s = (t - 8.0) / 4.0
            ee = _lerp_vec([0.80, 0.65, 1.00], [0.66, 0.0, 0.0], s)
            orn = _lerp_vec([0.0, -0.20, 0.25], [0.0, 0.0, 0.0], s)
    elif t < 24.0:
        # Smooth accel / cruise / decel forward rolling
        stage = 'S2_fwd_roll_smooth'
        if t < 15.0:
            vx = 0.55 * (t - 12.0) / 3.0
        elif t < 21.0:
            vx = 0.55
        else:
            vx = 0.55 * (1.0 - (t - 21.0) / 3.0)
        cmd = [vx, 0.0, 0.0]
        ee = [0.66 + 0.08 * math.sin(2 * math.pi * (t - 12.0) / 12.0),
              0.15 * math.sin(2 * math.pi * (t - 12.0) / 12.0),
              0.25 * math.sin(2 * math.pi * (t - 12.0) / 12.0)]
        orn = [0.0, 0.0, 0.0]
    elif t < 35.0:
        # Arc differential turning while rolling
        stage = 'S3_arc_turn_roll'
        if t < 29.5:
            cmd = [0.30, 0.0, 0.45]
        else:
            cmd = [0.25, 0.0, -0.35]
        ee = [0.66, 0.10 * math.sin(2 * math.pi * (t - 24.0) / 11.0),
              0.30 * math.sin(2 * math.pi * (t - 24.0) / 11.0)]
        orn = [0.0, 0.0, 0.0]
    elif t < 45.0:
        # Small lateral coordination then return to zero park
        stage = 'S4_lateral_to_park'
        if t < 37.0:
            vy = 0.15 * (t - 35.0) / 2.0
        elif t < 41.0:
            vy = 0.15
        elif t < 43.0:
            vy = 0.15 * (1.0 - (t - 41.0) / 2.0)
        else:
            vy = 0.0
        cmd = [0.0, vy, 0.0]
        ee = [0.66, 0.0, 0.0]
        orn = [0.0, 0.0, 0.0]
    # 45-90s: FORCE SAMPLING ENABLED
    elif t < 60.0:
        stage = 'S5_force_park_comply'
        cmd = [0.0, 0.0, 0.0]
        ee = [0.66 + 0.10 * math.sin(2 * math.pi * (t - 45.0) / 15.0),
              0.25 * math.sin(2 * math.pi * (t - 45.0) / 15.0),
              0.40 * math.sin(2 * math.pi * (t - 45.0) / 15.0)]
        orn = [0.0, 0.0, 0.0]
    elif t < 75.0:
        stage = 'S6_force_rev_arc'
        if t < 67.5:
            cmd = [-0.35, 0.0, -0.30]
        else:
            cmd = [0.25, 0.0, 0.30]
        ee = [0.66 + 0.06 * math.sin(2 * math.pi * (t - 60.0) / 15.0),
              0.15 * math.sin(2 * math.pi * (t - 60.0) / 15.0),
              0.25 * math.sin(2 * math.pi * (t - 60.0) / 15.0)]
        orn = [0.0, 0.0, 0.0]
    else:
        stage = 'S7_force_crawl_park'
        if t < 82.0:
            cmd = [0.08, 0.0, 0.0]
        else:
            cmd = [0.0, 0.0, 0.0]
        ee = [0.66, 0.0, 0.0]
        orn = [0.0, 0.0, 0.0]
    return stage, cmd, ee, orn
