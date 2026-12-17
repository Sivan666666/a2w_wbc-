"""Contract, 9 dual-baseline steady regimes (U0..U6 + L0/L2), and upgraded smooth-ramp 60s sequence for a2wz1-hipa-gym-turn-smooth-10k-20261203."""
import math

PLAN_ID = 'a2wz1-hipa-gym-turn-smooth-10k-20261203'
DELIVERY_ID = 'a2wz1-hipa-gym-turn-smooth-10k-20261203'
RUN_PREFIX = 'a2wz1-hipa-turn'
BASE_REPO_ANCHOR = '154e7c772cb494dce40261a030741d3d505bf2a1'
REFERENCE_REPO = 'https://github.com/Sivan666666/a2w_wbc-'
REFERENCE_COMMIT = '5d1555f91b383214d2f5766fd9b16d27337d9178'

TOTAL_UPDATES = 10000
NUM_ENVS = 4096
STEPS_PER_UPDATE = 24
TRAIN_SEED = 42
KEY_CHECKPOINTS = (0, 500, 1000, 2000, 5000, 8000, 10000)
COLLAGE_STAGES = (2000, 5000, 8000, 10000)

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
    'thigh_calf_mirror': -0.2,
    'collision': -0.5,
}

EXPECTED_WIDE_Z1_LIMITS = {
    'joint1': (-2.618, 2.618, 30.0, 10.0),
    'joint2': (0.0, 3.14, 60.0, 10.0),
    'joint3': (-4.78, 0.0, 30.0, 10.0),
    'joint4': (-1.744, 1.57, 30.0, 10.0),
    'joint5': (-1.727, 1.727, 30.0, 10.0),
    'joint6': (-2.79, 2.79, 30.0, 10.0),
}

UPSTREAM_NEUTRAL_EE = [0.60, 0.00, 0.50]
LEGACY_NEUTRAL_EE = [0.50, 0.00, 0.55]
NEUTRAL_EULER = [0.00, 0.00, 0.00]

STEADY_REGIMES_9 = [
    {'id': 0, 'group': 'upstream', 'name': 'U0_stand_0p60_0p50',       'start_ee': UPSTREAM_NEUTRAL_EE, 'cmd': [0.00, 0.00, 0.00],  'ee_hybrid': [0.60, 0.00, 0.50], 'ee_euler': [0.0,  0.0,               0.0]},
    {'id': 1, 'group': 'upstream', 'name': 'U1_low_ee_0p35_0p20_p60',  'start_ee': UPSTREAM_NEUTRAL_EE, 'cmd': [0.00, 0.00, 0.00],  'ee_hybrid': [0.35, 0.00, 0.20], 'ee_euler': [0.0,  math.radians(60),  0.0]},
    {'id': 2, 'group': 'upstream', 'name': 'U2_pitch_ee_0p65_0p50_m45','start_ee': UPSTREAM_NEUTRAL_EE, 'cmd': [0.00, 0.00, 0.00],  'ee_hybrid': [0.65, 0.00, 0.50], 'ee_euler': [0.0,  math.radians(-45), 0.0]},
    {'id': 3, 'group': 'upstream', 'name': 'U3_creep_0p05',            'start_ee': UPSTREAM_NEUTRAL_EE, 'cmd': [0.05, 0.00, 0.00],  'ee_hybrid': [0.60, 0.00, 0.50], 'ee_euler': [0.0,  0.0,               0.0]},
    {'id': 4, 'group': 'upstream', 'name': 'U4_forward_0p50',          'start_ee': UPSTREAM_NEUTRAL_EE, 'cmd': [0.50, 0.00, 0.00],  'ee_hybrid': [0.60, 0.00, 0.50], 'ee_euler': [0.0,  0.0,               0.0]},
    {'id': 5, 'group': 'upstream', 'name': 'U5_backward_m0p50',        'start_ee': UPSTREAM_NEUTRAL_EE, 'cmd': [-0.50, 0.00, 0.00], 'ee_hybrid': [0.60, 0.00, 0.50], 'ee_euler': [0.0,  0.0,               0.0]},
    {'id': 6, 'group': 'upstream', 'name': 'U6_turn_0p50',             'start_ee': UPSTREAM_NEUTRAL_EE, 'cmd': [0.00, 0.00, 0.50],  'ee_hybrid': [0.60, 0.00, 0.50], 'ee_euler': [0.0,  0.0,               0.0]},
    {'id': 7, 'group': 'legacy',   'name': 'L0_legacy_park_0p50_0p55', 'start_ee': LEGACY_NEUTRAL_EE,   'cmd': [0.00, 0.00, 0.00],  'ee_hybrid': [0.50, 0.00, 0.55], 'ee_euler': [0.0,  0.0,               0.0]},
    {'id': 8, 'group': 'legacy',   'name': 'L2_legacy_high_0p55_0p90_m45','start_ee': LEGACY_NEUTRAL_EE,'cmd': [0.00, 0.00, 0.00],  'ee_hybrid': [0.55, 0.00, 0.90], 'ee_euler': [0.0,  math.radians(-45), 0.0]},
]

UPSTREAM_7_REGIMES = STEADY_REGIMES_9[:7]
LEGACY_2_REGIMES = STEADY_REGIMES_9[7:]


def _lerp(a, b, s):
    s = max(0.0, min(1.0, float(s)))
    return [a[i] + s * (b[i] - a[i]) for i in range(len(a))]


def steady_targets(t_s, regime_idx, regimes=STEADY_REGIMES_9):
    reg = regimes[regime_idx]
    if t_s < 8.0:
        s = 0.0
    elif t_s < 12.0:
        s = (t_s - 8.0) / 4.0
    else:
        s = 1.0
    cmd = _lerp([0.0, 0.0, 0.0], reg['cmd'], s)
    ee = _lerp(reg['start_ee'], reg['ee_hybrid'], s)
    euler = _lerp(NEUTRAL_EULER, reg['ee_euler'], s)
    return cmd, ee, euler


def sequence60_targets(t_s):
    """60s showcase sequence with 2.0s smooth command ramps on S2, S3a (30->32s), S3b (37.5->39.5s), and S4 (45->47s)."""
    t = float(t_s)
    if t < 15.0:
        stage = 'S1_park_multi_ee'
        cmd = [0.0, 0.0, 0.0]
        if t < 4.0:
            s = t / 4.0
            ee = _lerp(UPSTREAM_NEUTRAL_EE, [0.35, 0.00, 0.20], s)
            eu = _lerp(NEUTRAL_EULER, [0.0, math.radians(60), 0.0], s)
        elif t < 8.0:
            s = (t - 4.0) / 4.0
            ee = _lerp([0.35, 0.00, 0.20], [0.65, 0.20, 0.65], s)
            eu = _lerp([0.0, math.radians(60), 0.0], [0.0, math.radians(-40), math.radians(25)], s)
        elif t < 12.0:
            s = (t - 8.0) / 4.0
            ee = _lerp([0.65, 0.20, 0.65], [0.55, -0.22, 0.55], s)
            eu = _lerp([0.0, math.radians(-40), math.radians(25)], [0.0, 0.0, math.radians(-25)], s)
        else:
            s = (t - 12.0) / 3.0
            ee = _lerp([0.55, -0.22, 0.55], UPSTREAM_NEUTRAL_EE, s)
            eu = _lerp([0.0, 0.0, math.radians(-25)], NEUTRAL_EULER, s)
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
        ee = [0.58 + 0.10 * math.sin(ph), 0.18 * math.sin(ph), 0.50 + 0.15 * math.cos(ph)]
        eu = [0.0, -0.25 * math.cos(ph), 0.25 * math.sin(ph)]
    elif t < 45.0:
        if t < 37.5:
            stage = 'S3a_turn_inplace'
            if t < 32.0:
                cmd = _lerp([0.0, 0.0, 0.0], [0.0, 0.0, 0.55], (t - 30.0) / 2.0)
            else:
                cmd = [0.0, 0.0, 0.55]
        else:
            stage = 'S3b_arc_right'
            if t < 39.5:
                cmd = _lerp([0.0, 0.0, 0.55], [0.35, 0.0, -0.45], (t - 37.5) / 2.0)
            else:
                cmd = [0.35, 0.0, -0.45]
        ph = 2.0 * math.pi * (t - 30.0) / 15.0
        ee = [0.58 + 0.08 * math.sin(ph), 0.15 * math.cos(ph), 0.50 + 0.10 * math.sin(ph)]
        eu = [0.0, 0.0, 0.20 * math.cos(ph)]
    else:
        stage = 'S4_park_settle'
        if t < 47.0:
            cmd = _lerp([0.35, 0.0, -0.45], [0.0, 0.0, 0.0], (t - 45.0) / 2.0)
        else:
            cmd = [0.0, 0.0, 0.0]
        ee = list(UPSTREAM_NEUTRAL_EE)
        eu = list(NEUTRAL_EULER)
    return stage, cmd, ee, eu
