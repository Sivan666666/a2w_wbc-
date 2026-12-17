"""Contract, 8 steady regimes, R0 pointing-orn diagnostic, and 60s sequence for a2wz1-hipa-source-parity-10k-20261202."""
import math

PLAN_ID = 'a2wz1-hipa-source-parity-10k-20261202'
DELIVERY_ID = 'a2wz1-hipa-source-parity-10k-20261202'
RUN_PREFIX = 'a2wz1-hipa-src'
BASE_REPO_ANCHOR = 'f42674900eea138578cdce4a62002af673aef14d'
REFERENCE_REPO = 'https://github.com/Sivan666666/a2w_wbc-'
REFERENCE_COMMIT = '5d1555f91b383214d2f5766fd9b16d27337d9178'

TOTAL_UPDATES = 10000
NUM_ENVS = 4096
STEPS_PER_UPDATE = 24
TRAIN_SEED = 42
KEY_CHECKPOINTS = (0, 500, 1000, 2000, 5000, 8000, 10000)
COLLAGE_STAGES = (2000, 5000, 8000, 10000)

# Exact 28 active source-repo Hip-A reward terms (NO collision, NO base_height_floor)
EXPECTED_ACTIVE_REWARDS = {
    'ee_pos_coarse': 4.5,
    'ee_pos_medium': 1.0,
    'ee_pos_fine': 1.5,
    'ee_orn': -4.0,
    'tracking_lin_vel': 3.5,
    'tracking_ang_vel': 2.5,
    'base_height': 0.35,
    'orientation': -0.5,
    'lin_vel_z': -2.0,
    'ang_vel_xy': -0.05,
    'hip_deviation': -0.3,
    'hip_comfort': -1.0,
    'hip_mirror': -0.2,
    'thigh_calf_deviation': -0.02,
    'arm_deviation': -0.1,
    'low_speed_wheel_actual': -0.05,
    'low_speed_wheel_target': -0.01,
    'action_rate': -0.01,
    'torques': -2.0e-5,
    'torques_arm': -2.0e-5,
    'hip_torques_max': -8.0e-5,
    'thigh_torques_max': -8.0e-5,
    'calf_torques_max': -5.0e-5,
    'leg_power': -2.0e-5,
    'dof_acc': -2.5e-7,
    'wheel_acc': -2.5e-9,
    'dof_acc_arm': -2.5e-7,
    'dof_pos_limits': -1.0,
}

# Neutral front-forward EE pose in hybrid frame (x_link0, y_link0, z_world) & link0-local Euler (r, p, y)
NEUTRAL_EE_HYBRID = [0.50, 0.00, 0.55]
NEUTRAL_EE_EULER = [0.00, 0.00, 0.00]

# Natural pointing pitch at nominal height (0.48m + 0.142m link0_z = 0.622m): pitch = -atan2(0.55 - 0.622, 0.50) = +0.143016 rad (+8.194 deg)
NOMINAL_LINK0_Z = 0.48 + 0.142
R0_POINTING_PITCH_RAD = -math.atan2(NEUTRAL_EE_HYBRID[2] - NOMINAL_LINK0_Z, NEUTRAL_EE_HYBRID[0])

# Group A: exact same 8 steady-state regimes as Stage 1 (R0..R6 align with A-results.txt 7-regime avg; R0..R7 align with Stage 1)
STEADY_REGIMES = [
    {'id': 0, 'name': 'R0_park_default',    'cmd': [0.00, 0.00, 0.00], 'ee_hybrid': [0.50, 0.00, 0.55], 'ee_euler': [0.0,  0.0,               0.0]},
    {'id': 1, 'name': 'R1_park_low_p60',    'cmd': [0.00, 0.00, 0.00], 'ee_hybrid': [0.60, 0.00, 0.25], 'ee_euler': [0.0,  math.radians(60),  0.0]},
    {'id': 2, 'name': 'R2_park_high_m45',   'cmd': [0.00, 0.00, 0.00], 'ee_hybrid': [0.55, 0.00, 0.90], 'ee_euler': [0.0,  math.radians(-45), 0.0]},
    {'id': 3, 'name': 'R3_crawl_0p05',      'cmd': [0.05, 0.00, 0.00], 'ee_hybrid': [0.50, 0.00, 0.55], 'ee_euler': [0.0,  0.0,               0.0]},
    {'id': 4, 'name': 'R4_roll_fwd_0p50',   'cmd': [0.50, 0.00, 0.00], 'ee_hybrid': [0.50, 0.00, 0.55], 'ee_euler': [0.0,  0.0,               0.0]},
    {'id': 5, 'name': 'R5_roll_rev_0p50',   'cmd': [-0.50, 0.00, 0.00], 'ee_hybrid': [0.50, 0.00, 0.55], 'ee_euler': [0.0, 0.0,               0.0]},
    {'id': 6, 'name': 'R6_turn_inplace',    'cmd': [0.00, 0.00, 0.50], 'ee_hybrid': [0.50, 0.00, 0.55], 'ee_euler': [0.0,  0.0,               0.0]},
    {'id': 7, 'name': 'R7_lateral_0p15',    'cmd': [0.00, 0.15, 0.00], 'ee_hybrid': [0.50, 0.00, 0.55], 'ee_euler': [0.0,  0.0,               0.0]},
]

# Additional R0 pointing-orientation diagnostic (paired comparison on M10000: 16 envs horizontal zero-pitch vs 16 envs natural pointing pitch)
R0_POINTING_REGIMES = [
    {'id': 0, 'name': 'R0_zero_pitch_0deg',        'cmd': [0.0, 0.0, 0.0], 'ee_hybrid': [0.50, 0.00, 0.55], 'ee_euler': [0.0, 0.0, 0.0]},
    {'id': 1, 'name': 'R0_pointing_pitch_8p19deg', 'cmd': [0.0, 0.0, 0.0], 'ee_hybrid': [0.50, 0.00, 0.55], 'ee_euler': [0.0, R0_POINTING_PITCH_RAD, 0.0]},
]


def _lerp(a, b, s):
    s = max(0.0, min(1.0, float(s)))
    return [a[i] + s * (b[i] - a[i]) for i in range(len(a))]


def steady_targets(t_s, regime_idx):
    """Return (cmd[3], ee_hybrid[3], ee_euler[3]) at t_s in [0, 30)."""
    reg = STEADY_REGIMES[regime_idx]
    if t_s < 8.0:
        s = 0.0
    elif t_s < 12.0:
        s = (t_s - 8.0) / 4.0
    else:
        s = 1.0
    cmd = _lerp([0.0, 0.0, 0.0], reg['cmd'], s)
    ee = _lerp(NEUTRAL_EE_HYBRID, reg['ee_hybrid'], s)
    euler = _lerp(NEUTRAL_EE_EULER, reg['ee_euler'], s)
    return cmd, ee, euler


def r0_pointing_targets(t_s, pair_idx):
    """Return (cmd[3], ee_hybrid[3], ee_euler[3]) at t_s in [0, 30) for R0 pointing-orn diagnostic."""
    reg = R0_POINTING_REGIMES[pair_idx]
    if t_s < 8.0:
        s = 0.0
    elif t_s < 12.0:
        s = (t_s - 8.0) / 4.0
    else:
        s = 1.0
    cmd = [0.0, 0.0, 0.0]
    ee = list(NEUTRAL_EE_HYBRID)
    euler = _lerp(NEUTRAL_EE_EULER, reg['ee_euler'], s)
    return cmd, ee, euler


def sequence60_targets(t_s):
    """Return (stage_label, cmd[3], ee_hybrid[3], ee_euler[3]) at t_s in [0, 60)."""
    t = float(t_s)
    if t < 15.0:
        stage = 'S1_park_multi_ee'
        cmd = [0.0, 0.0, 0.0]
        if t < 4.0:
            s = t / 4.0
            ee = _lerp(NEUTRAL_EE_HYBRID, [0.60, 0.00, 0.25], s)
            eu = _lerp(NEUTRAL_EE_EULER, [0.0, math.radians(55), 0.0], s)
        elif t < 8.0:
            s = (t - 4.0) / 4.0
            ee = _lerp([0.60, 0.00, 0.25], [0.55, 0.22, 0.88], s)
            eu = _lerp([0.0, math.radians(55), 0.0], [0.0, math.radians(-40), math.radians(25)], s)
        elif t < 12.0:
            s = (t - 8.0) / 4.0
            ee = _lerp([0.55, 0.22, 0.88], [0.55, -0.22, 0.60], s)
            eu = _lerp([0.0, math.radians(-40), math.radians(25)], [0.0, 0.0, math.radians(-25)], s)
        else:
            s = (t - 12.0) / 3.0
            ee = _lerp([0.55, -0.22, 0.60], NEUTRAL_EE_HYBRID, s)
            eu = _lerp([0.0, 0.0, math.radians(-25)], NEUTRAL_EE_EULER, s)
    elif t < 30.0:
        stage = 'S2_fwd_rev_roll_arm'
        if t < 17.0:
            vx = 0.55 * (t - 15.0) / 2.0
        elif t < 22.0:
            vx = 0.55
        elif t < 24.0:
            vx = 0.55 - 1.00 * (t - 22.0) / 2.0
        elif t < 28.0:
            vx = -0.45
        else:
            vx = -0.45 * (1.0 - (t - 28.0) / 2.0)
        cmd = [vx, 0.0, 0.0]
        ph = 2.0 * math.pi * (t - 15.0) / 15.0
        ee = [0.52 + 0.12 * math.sin(ph), 0.18 * math.sin(ph), 0.55 + 0.18 * math.cos(ph)]
        eu = [0.0, -0.25 * math.cos(ph), 0.25 * math.sin(ph)]
    elif t < 45.0:
        stage = 'S3_turn_and_arc'
        if t < 37.5:
            cmd = [0.0, 0.0, 0.60]
        else:
            cmd = [0.35, 0.0, -0.45]
        ph = 2.0 * math.pi * (t - 30.0) / 15.0
        ee = [0.50 + 0.08 * math.sin(ph), 0.15 * math.cos(ph), 0.55 + 0.12 * math.sin(ph)]
        eu = [0.0, 0.0, 0.20 * math.cos(ph)]
    else:
        stage = 'S4_lateral_to_park'
        if t < 47.0:
            vy = 0.15 * (t - 45.0) / 2.0
        elif t < 53.0:
            vy = 0.15
        elif t < 55.0:
            vy = 0.15 * (1.0 - (t - 53.0) / 2.0)
        else:
            vy = 0.0
        cmd = [0.0, vy, 0.0]
        ee = list(NEUTRAL_EE_HYBRID)
        eu = list(NEUTRAL_EE_EULER)
    return stage, cmd, ee, eu
