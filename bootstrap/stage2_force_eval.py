#!/usr/bin/env python3
"""Unified Stage 2 evaluator & video renderer: record48, simdemo60, U0..U6 (No-DR & PLAY-DR), 12-regime Force/Compliance bench, and force_compliance60s.mp4."""
# IMPORTANT: import isaacgym before torch!
import isaacgym
import legged_gym.envs  # noqa: F401
from isaacgym import gymapi
from isaacgym.torch_utils import quat_apply, quat_from_euler_xyz

from collections import deque
import json
import math
import os
import shutil
import signal
import sys
import time
import traceback
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from bootstrap.full_task_utils import finite_tree, model_hash
from bootstrap.hipa_turn_eval import _project_world_to_pixel
from bootstrap.isaaclab_author_demo_eval import (
    RECORD48_KEYFRAMES,
    RECORD48_PHASES,
    RECORD48_PHASE_SECONDS,
    SIMDEMO60_KEYFRAMES,
    SIMDEMO60_PHASE_BOUNDS,
    _augment_window,
    simdemo60_targets,
)
from bootstrap.isaaclab_bringup_common import (
    LEGS,
    UPSTREAM_7_CASES,
    analyze_lab_window,
    sha256_file,
    write_json,
)
from bootstrap.stage2_force_train import build_stage2
from bootstrap.stage2p1_train import build_stage2p1
from bootstrap.stage2p2_train import build_stage2p2
from bootstrap.stage2_clean60n_train import build_stage2_clean60n
from bootstrap.stage2_clean60n_h043_train import build_stage2_clean60n_h043
from bootstrap.stage2_clean60n_h043_kd15_train import build_stage2_clean60n_h043_kd15
from bootstrap.stage2_clean60n_h043_kd15_polish_train import build_stage2_clean60n_h043_kd15_polish
from bootstrap.stage3a_fphys_train import build_stage3a_fphys
from bootstrap.stage3b_fphys_denoise_train import build_stage3b_fphys_denoise
from bootstrap.stage4_smooth_turn_train import build_stage4
from bootstrap.stage4p1_wheel_polish_train import build_stage4p1
from bootstrap.stage4p2_arm_buzz_train import build_stage4p2
from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.b2_gym_learn.rsl_rl_stage2 import Stage2Runner
from legged_gym.b2_gym_learn.rsl_rl_stage3a import Stage3AFrozenRunner
from legged_gym.b2_gym_learn.rsl_rl_stage3b import Stage3BFrozenRunner
from legged_gym.b2_gym_learn.rsl_rl_stage4 import Stage4DualModeRunner
from legged_gym.utils import class_to_dict

PLAN_ID = 'a2wz1-stage2-force-compliance-10k-20261204'
EXPECTED_LAB_TRACE_SHA256 = 'ddb4af16c735cd9873c7c1fd73ed517077fa01e64c00e3e6afa4be518f8a91b9'

FORCE_BENCH_REGIMES = [
    'F0_stand_zero_force',
    'F1_stand_fext_10N_x',
    'F2_stand_fext_20N_y',
    'F3_stand_fext_30N_z_down',
    'F4_stand_fext_sine_25N',
    'F5_move_fext_20N_xy',
    'F6_stand_fcmd_10N_x',
    'F7_stand_fcmd_20N_y',
    'F8_stand_fcmd_30N_x',
    'F9_balance_25N_xy',
    'F10_move_balance_20N',
    'F11_gripper_sweep_0_m1p2',
]

FORCE60_PHASE_BOUNDS = [
    ('P0_zero_park_0_6s',        'P0: Zero-Force Park',       0.0,  6.0),
    ('P1_passive_xy_6_14s',      'P1: Passive +20N X / +20N Y', 6.0, 14.0),
    ('P2_passive_z_sine_14_22s', 'P2: Passive -25N Z + 3D Sine', 14.0, 22.0),
    ('P3_active_fcmd_22_30s',    'P3: Active Fcmd +25N / -20N', 22.0, 30.0),
    ('P4_equilibrium_30_38s',    'P4: Equilibrium Fext+Fcmd=0', 30.0, 38.0),
    ('P5_move_fext_38_46s',      'P5: Mobile + 20N Passive',  38.0, 46.0),
    ('P6_gripper_load_46_54s',   'P6: Gripper Sweep + 15N',   46.0, 54.0),
    ('P7_return_zero_54_60s',    'P7: Return Zero-Force',     54.0, 60.0),
]

FORCE60_KEYFRAMES = {
    225:  'force60_P1_passive_20N_x_09s.jpg',
    450:  'force60_P2_passive_z_down_18s.jpg',
    650:  'force60_P3_active_fcmd_26s.jpg',
    850:  'force60_P4_equilibrium_34s.jpg',
    1050: 'force60_P5_move_fext_42s.jpg',
    1250: 'force60_P6_gripper_open_50s.jpg',
}

WORKSPACE_CONDPOSE60_PHASE_BOUNDS = [
    ('P0_highz_level_0_7s',         'P0: High-Z Unloaded Level (z=0.88m, 0N)',      0.0,  7.0),
    ('P1_highz_far_near_7_15s',     'P1: High-Z Far/Near Reach (x=0.78->0.28m)',    7.0, 15.0),
    ('P2_highz_lateral_15_23s',     'P2: High-Z Lateral Sweep (y=+0.35->-0.35m)',   15.0, 23.0),
    ('P3_lowz_bow_23_30s',          'P3: Low-Z Bowing Reach (z=0.22m, 0N)',        23.0, 30.0),
    ('P4_return_highz_30_36s',      'P4: Return High-Z Level (z=0.85m, 0N)',       30.0, 36.0),
    ('P5_highz_eq40_60N_36_44s',    'P5: High-Z Wall-Push Eq 40->60N (Level->Bow)', 36.0, 44.0),
    ('P6_midz_eq80_100N_44_53s',    'P6: Mid-Z Wall-Push Eq 80->100N (Full Brace)', 44.0, 53.0),
    ('P7_release_level_53_60s',     'P7: Release -> High-Z Level (z=0.88m, 0N)',   53.0, 60.0),
]

WORKSPACE_CONDPOSE60_KEYFRAMES = {
    125:  'ws60_P0_highz_level_05s.jpg',
    275:  'ws60_P1_highz_far_11s.jpg',
    450:  'ws60_P2_highz_left_18s.jpg',
    675:  'ws60_P3_lowz_bow_27s.jpg',
    1025: 'ws60_P5_highz_eq60N_41s.jpg',
    1250: 'ws60_P6_midz_eq100N_50s.jpg',
}

WORKSPACE_CONDPOSE60_CLEAN60N_PHASE_BOUNDS = [
    ('P0_highz_level_0_7s',         'P0: High-Z Unloaded Level (z=0.88m, 0N)',      0.0,  7.0),
    ('P1_highz_far_near_7_15s',     'P1: High-Z Far/Near Reach (x=0.68->0.28m)',    7.0, 15.0),
    ('P2_highz_lateral_15_23s',     'P2: High-Z Lateral Sweep (y=+0.35->-0.35m)',   15.0, 23.0),
    ('P3_lowz_bow_23_30s',          'P3: Low-Z Bowing Reach (z=0.22m, 0N)',        23.0, 30.0),
    ('P4_return_highz_30_36s',      'P4: Return High-Z Level (z=0.85m, 0N)',       30.0, 36.0),
    ('P5_highz_eq30_45N_36_44s',    'P5: High-Z Wall-Push Eq 30->45N (Level->Bow)', 36.0, 44.0),
    ('P6_midz_eq45_60N_44_53s',     'P6: Mid-Z Wall-Push Eq 45->60N (Full Brace)',  44.0, 53.0),
    ('P7_release_level_53_60s',     'P7: Release -> High-Z Level (z=0.88m, 0N)',   53.0, 60.0),
]

WORKSPACE_CONDPOSE60_CLEAN60N_KEYFRAMES = {
    125:  'ws60_P0_highz_level_05s.jpg',
    250:  'ws60_P1_highz_far_10s.jpg',
    450:  'ws60_P2_highz_left_18s.jpg',
    675:  'ws60_P3_lowz_bow_27s.jpg',
    1025: 'ws60_P5_highz_eq45N_41s.jpg',
    1250: 'ws60_P6_midz_eq60N_50s.jpg',
}

FORCE60N_60_PHASE_BOUNDS = [
    ('P0_zero_level_0_5s',          'P0: Zero-Force High-Z Level (z=0.80m)',        0.0,  5.0),
    ('P1_small_10N_xy_5_13s',       'P1: Small-Force +10N X / +10N Y',              5.0, 13.0),
    ('P2_pass_30_60N_x_13_21s',     'P2: Passive +30N -> +60N X Compliance',       13.0, 21.0),
    ('P3_act_30_60N_x_21_29s',      'P3: Active Fcmd +30N -> +60N X (raw x=0.38)', 21.0, 29.0),
    ('P4_pass_z40_x60_29_37s',      'P4: Passive -40N Z -> +60N X',                29.0, 37.0),
    ('P5_eq_40_60N_37_45s',         'P5: Wall-Push Eq 40N -> 60N X',               37.0, 45.0),
    ('P6_move_30N_grip_45_53s',     'P6: Rolling + 30N XY + Gripper Sweep',        45.0, 53.0),
    ('P7_return_level_53_60s',      'P7: Release -> High-Z Level (z=0.85m)',       53.0, 60.0),
]

FORCE60N_60_KEYFRAMES = {
    200:  'f60n_P1_small_10N_x_08s.jpg',
    450:  'f60n_P2_pass_60N_x_18s.jpg',
    575:  'f60n_P3_act_30N_x_23s.jpg',
    675:  'f60n_P3_act_60N_x_27s.jpg',
    850:  'f60n_P4_pass_60N_x_34s.jpg',
    1050: 'f60n_P5_eq_60N_42s.jpg',
    1250: 'f60n_P6_roll_30N_grip_50s.jpg',
}

FORCE100N_60_PHASE_BOUNDS = [
    ('P0_zero_level_0_5s',          'P0: Zero-Force High-Z Level (z=0.80m)',        0.0,  5.0),
    ('P1_small_10N_xy_5_13s',       'P1: Small-Force +10N X / +10N Y',              5.0, 13.0),
    ('P2_pass_30_60N_x_13_21s',     'P2: Passive +30N -> +60N X Compliance',       13.0, 21.0),
    ('P3_act_60_100N_x_21_29s',     'P3: Active Fcmd +60N -> +100N X',             21.0, 29.0),
    ('P4_pass_z60_x100_29_37s',     'P4: Passive -60N Z -> +100N X',               29.0, 37.0),
    ('P5_eq_60_100N_37_45s',        'P5: Heavy Wall-Push Eq 60N -> 100N',          37.0, 45.0),
    ('P6_move_30N_grip_45_53s',     'P6: Rolling + 30N XY + Gripper Sweep',        45.0, 53.0),
    ('P7_return_level_53_60s',      'P7: Release -> High-Z Level (z=0.85m)',       53.0, 60.0),
]

FORCE100N_60_KEYFRAMES = {
    200:  'f100_P1_small_10N_x_08s.jpg',
    450:  'f100_P2_pass_60N_x_18s.jpg',
    650:  'f100_P3_act_100N_x_26s.jpg',
    850:  'f100_P4_pass_100N_x_34s.jpg',
    1050: 'f100_P5_eq_100N_42s.jpg',
    1250: 'f100_P6_roll_30N_grip_50s.jpg',
}


def workspace_condpose60_targets(t):
    """60 s showcase of conditional level-to-forward-lean posture + full 3D workspace + 40-100 N wall-push equilibrium."""
    vel = (0.0, 0.0, 0.0)
    f_ext_l = (0.0, 0.0, 0.0)
    f_cmd_l = (0.0, 0.0, 0.0)
    q_g = 0.0

    def ramp(u, dur=0.8):
        return max(0.0, min(1.0, u / dur))

    def lerp(a, b, s):
        return a + (b - a) * s

    if t < 7.0:
        key, lbl = WORKSPACE_CONDPOSE60_PHASE_BOUNDS[0][0], WORKSPACE_CONDPOSE60_PHASE_BOUNDS[0][1]
        ee = (0.55, 0.0, 0.88)
    elif t < 15.0:
        key, lbl = WORKSPACE_CONDPOSE60_PHASE_BOUNDS[1][0], WORKSPACE_CONDPOSE60_PHASE_BOUNDS[1][1]
        u = t - 7.0
        if u < 4.0:
            ee = (lerp(0.55, 0.78, ramp(u, 1.5)), 0.0, 0.88)
        else:
            ee = (lerp(0.78, 0.28, ramp(u - 4.0, 2.0)), 0.0, 0.86)
    elif t < 23.0:
        key, lbl = WORKSPACE_CONDPOSE60_PHASE_BOUNDS[2][0], WORKSPACE_CONDPOSE60_PHASE_BOUNDS[2][1]
        u = t - 15.0
        x = lerp(0.28, 0.55, ramp(u, 1.2))
        if u < 4.0:
            y = lerp(0.0, 0.35, ramp(u, 1.8))
        else:
            y = lerp(0.35, -0.35, ramp(u - 4.0, 2.2))
        ee = (x, y, 0.85)
    elif t < 30.0:
        key, lbl = WORKSPACE_CONDPOSE60_PHASE_BOUNDS[3][0], WORKSPACE_CONDPOSE60_PHASE_BOUNDS[3][1]
        u = t - 23.0
        ee = (0.55, lerp(-0.35, 0.0, ramp(u, 1.0)), lerp(0.85, 0.22, ramp(u, 2.0)))
    elif t < 36.0:
        key, lbl = WORKSPACE_CONDPOSE60_PHASE_BOUNDS[4][0], WORKSPACE_CONDPOSE60_PHASE_BOUNDS[4][1]
        u = t - 30.0
        ee = (0.55, 0.0, lerp(0.22, 0.85, ramp(u, 2.0)))
    elif t < 44.0:
        key, lbl = WORKSPACE_CONDPOSE60_PHASE_BOUNDS[5][0], WORKSPACE_CONDPOSE60_PHASE_BOUNDS[5][1]
        u = t - 36.0
        ee = (0.55, 0.0, lerp(0.85, 0.80, ramp(u, 1.0)))
        if u < 4.0:
            mag = 40.0 * ramp(u, 0.6)
        else:
            mag = lerp(40.0, 60.0, ramp(u - 4.0, 0.8))
        f_ext_l = (mag, 0.0, 0.0)
        f_cmd_l = (-mag, 0.0, 0.0)
    elif t < 53.0:
        key, lbl = WORKSPACE_CONDPOSE60_PHASE_BOUNDS[6][0], WORKSPACE_CONDPOSE60_PHASE_BOUNDS[6][1]
        u = t - 44.0
        ee = (0.55, 0.0, lerp(0.80, 0.55, ramp(u, 1.2)))
        if u < 4.5:
            mag = lerp(60.0, 80.0, ramp(u, 1.0))
        else:
            mag = lerp(80.0, 100.0, ramp(u - 4.5, 1.0))
        f_ext_l = (mag, 0.0, 0.0)
        f_cmd_l = (-mag, 0.0, 0.0)
    else:
        key, lbl = WORKSPACE_CONDPOSE60_PHASE_BOUNDS[7][0], WORKSPACE_CONDPOSE60_PHASE_BOUNDS[7][1]
        u = t - 53.0
        mag = 100.0 * (1.0 - ramp(u, 0.8))
        f_ext_l = (mag, 0.0, 0.0)
        f_cmd_l = (-mag, 0.0, 0.0)
        ee = (0.55, 0.0, lerp(0.55, 0.88, ramp(max(u - 0.8, 0.0), 2.0)))

    return key, lbl, vel, ee, f_ext_l, f_cmd_l, q_g


def workspace_condpose60_targets_clean60n(t):
    """Stage 2 Clean 60N variant of workspace_condpose60: P1 far x=0.68m, P5 30->45N, P6 45->60N, P7 release."""
    key, lbl, vel, ee, f_ext_l, f_cmd_l, q_g = workspace_condpose60_targets(t)

    def ramp(u, dur=0.8):
        return max(0.0, min(1.0, u / dur))

    def lerp(a, b, s):
        return a + (b - a) * s

    if 7.0 <= t < 15.0:
        key, lbl = WORKSPACE_CONDPOSE60_CLEAN60N_PHASE_BOUNDS[1][0], WORKSPACE_CONDPOSE60_CLEAN60N_PHASE_BOUNDS[1][1]
        u = t - 7.0
        if u < 4.0:
            ee = (lerp(0.55, 0.68, ramp(u, 1.5)), 0.0, 0.88)
        else:
            ee = (lerp(0.68, 0.28, ramp(u - 4.0, 2.0)), 0.0, 0.86)
    elif 36.0 <= t < 44.0:
        key, lbl = WORKSPACE_CONDPOSE60_CLEAN60N_PHASE_BOUNDS[5][0], WORKSPACE_CONDPOSE60_CLEAN60N_PHASE_BOUNDS[5][1]
        u = t - 36.0
        ee = (0.55, 0.0, lerp(0.85, 0.80, ramp(u, 1.0)))
        if u < 4.0:
            mag = 30.0 * ramp(u, 0.6)
        else:
            mag = lerp(30.0, 45.0, ramp(u - 4.0, 0.8))
        f_ext_l = (mag, 0.0, 0.0)
        f_cmd_l = (-mag, 0.0, 0.0)
    elif 44.0 <= t < 53.0:
        key, lbl = WORKSPACE_CONDPOSE60_CLEAN60N_PHASE_BOUNDS[6][0], WORKSPACE_CONDPOSE60_CLEAN60N_PHASE_BOUNDS[6][1]
        u = t - 44.0
        ee = (0.55, 0.0, lerp(0.80, 0.55, ramp(u, 1.2)))
        if u < 4.5:
            mag = lerp(45.0, 52.5, ramp(u, 1.0))
        else:
            mag = lerp(52.5, 60.0, ramp(u - 4.5, 1.0))
        f_ext_l = (mag, 0.0, 0.0)
        f_cmd_l = (-mag, 0.0, 0.0)
    elif t >= 53.0:
        key, lbl = WORKSPACE_CONDPOSE60_CLEAN60N_PHASE_BOUNDS[7][0], WORKSPACE_CONDPOSE60_CLEAN60N_PHASE_BOUNDS[7][1]
        u = t - 53.0
        mag = 60.0 * (1.0 - ramp(u, 0.8))
        f_ext_l = (mag, 0.0, 0.0)
        f_cmd_l = (-mag, 0.0, 0.0)
        ee = (0.55, 0.0, lerp(0.55, 0.88, ramp(max(u - 0.8, 0.0), 2.0)))
    return key, lbl, vel, ee, f_ext_l, f_cmd_l, q_g


def force60n_60_targets(t):
    """60 s closed-loop [60,30,40] N force-compliance, wall-push eq, rolling load & gripper showcase."""
    vel = (0.0, 0.0, 0.0)
    ee = (0.55, 0.0, 0.55)
    f_ext_l = (0.0, 0.0, 0.0)
    f_cmd_l = (0.0, 0.0, 0.0)
    q_g = 0.0

    def ramp(u, dur=0.6):
        return max(0.0, min(1.0, u / dur))

    def lerp(a, b, s):
        return a + (b - a) * s

    if t < 5.0:
        key, lbl = FORCE60N_60_PHASE_BOUNDS[0][0], FORCE60N_60_PHASE_BOUNDS[0][1]
        ee = (0.55, 0.0, 0.80)
    elif t < 13.0:
        key, lbl = FORCE60N_60_PHASE_BOUNDS[1][0], FORCE60N_60_PHASE_BOUNDS[1][1]
        u = t - 5.0
        ee = (0.55, 0.0, lerp(0.80, 0.55, ramp(u, 1.0)))
        if u < 4.0:
            f_ext_l = (10.0 * ramp(u, 0.5), 0.0, 0.0)
        else:
            g = ramp(u - 4.0, 0.5)
            f_ext_l = (10.0 * (1.0 - g), 10.0 * g, 0.0)
    elif t < 21.0:
        key, lbl = FORCE60N_60_PHASE_BOUNDS[2][0], FORCE60N_60_PHASE_BOUNDS[2][1]
        u = t - 13.0
        if u < 4.0:
            g = ramp(u, 0.6)
            f_ext_l = (30.0 * g, 10.0 * (1.0 - g), 0.0)
        else:
            f_ext_l = (lerp(30.0, 60.0, ramp(u - 4.0, 0.8)), 0.0, 0.0)
    elif t < 29.0:
        key, lbl = FORCE60N_60_PHASE_BOUNDS[3][0], FORCE60N_60_PHASE_BOUNDS[3][1]
        u = t - 21.0
        ee = (lerp(0.55, 0.38, ramp(u, 0.8)), 0.0, 0.55)
        f_ext_l = (60.0 * (1.0 - ramp(u, 0.6)), 0.0, 0.0)
        if u < 4.0:
            f_cmd_l = (30.0 * ramp(u, 0.8), 0.0, 0.0)
        else:
            f_cmd_l = (lerp(30.0, 60.0, ramp(u - 4.0, 0.8)), 0.0, 0.0)
    elif t < 37.0:
        key, lbl = FORCE60N_60_PHASE_BOUNDS[4][0], FORCE60N_60_PHASE_BOUNDS[4][1]
        u = t - 29.0
        ee = (lerp(0.38, 0.55, ramp(u, 0.8)), 0.0, 0.55)
        f_cmd_l = (60.0 * (1.0 - ramp(u, 0.6)), 0.0, 0.0)
        if u < 4.0:
            f_ext_l = (0.0, 0.0, -40.0 * ramp(u, 0.8))
        else:
            g = ramp(u - 4.0, 0.8)
            f_ext_l = (60.0 * g, 0.0, -40.0 * (1.0 - g))
    elif t < 45.0:
        key, lbl = FORCE60N_60_PHASE_BOUNDS[5][0], FORCE60N_60_PHASE_BOUNDS[5][1]
        u = t - 37.0
        if u < 4.0:
            mag = lerp(60.0, 40.0, ramp(u, 0.6))
            f_ext_l = (mag, 0.0, 0.0)
            f_cmd_l = (-40.0 * ramp(u, 0.6), 0.0, 0.0)
        else:
            mag = lerp(40.0, 60.0, ramp(u - 4.0, 0.8))
            f_ext_l = (mag, 0.0, 0.0)
            f_cmd_l = (-mag, 0.0, 0.0)
    elif t < 53.0:
        key, lbl = FORCE60N_60_PHASE_BOUNDS[6][0], FORCE60N_60_PHASE_BOUNDS[6][1]
        u = t - 45.0
        g_in = ramp(u, 0.8) * ramp(53.0 - t, 0.8)
        vel = (0.35 * g_in, 0.0, 0.15 * g_in)
        f_ext_l = (24.0 * g_in, 18.0 * g_in, 0.0)  # 30 N XY
        f_cmd_l = (0.0, 0.0, 0.0)
        q_g = -0.6 * (1.0 - math.cos(1.2 * u))
    else:
        key, lbl = FORCE60N_60_PHASE_BOUNDS[7][0], FORCE60N_60_PHASE_BOUNDS[7][1]
        u = t - 53.0
        ee = (0.55, 0.0, lerp(0.55, 0.85, ramp(u, 2.0)))

    return key, lbl, vel, ee, f_ext_l, f_cmd_l, q_g


def force100n_60_targets(t):
    """60 s closed-loop 10-100 N force-compliance, wall-pushing equilibrium, rolling load & gripper showcase."""
    vel = (0.0, 0.0, 0.0)
    ee = (0.55, 0.0, 0.55)
    f_ext_l = (0.0, 0.0, 0.0)
    f_cmd_l = (0.0, 0.0, 0.0)
    q_g = 0.0

    def ramp(u, dur=0.6):
        return max(0.0, min(1.0, u / dur))

    def lerp(a, b, s):
        return a + (b - a) * s

    if t < 5.0:
        key, lbl = FORCE100N_60_PHASE_BOUNDS[0][0], FORCE100N_60_PHASE_BOUNDS[0][1]
        ee = (0.55, 0.0, 0.80)
    elif t < 13.0:
        key, lbl = FORCE100N_60_PHASE_BOUNDS[1][0], FORCE100N_60_PHASE_BOUNDS[1][1]
        u = t - 5.0
        ee = (0.55, 0.0, lerp(0.80, 0.55, ramp(u, 1.0)))
        if u < 4.0:
            f_ext_l = (10.0 * ramp(u, 0.5), 0.0, 0.0)
        else:
            g = ramp(u - 4.0, 0.5)
            f_ext_l = (10.0 * (1.0 - g), 10.0 * g, 0.0)
    elif t < 21.0:
        key, lbl = FORCE100N_60_PHASE_BOUNDS[2][0], FORCE100N_60_PHASE_BOUNDS[2][1]
        u = t - 13.0
        if u < 4.0:
            g = ramp(u, 0.6)
            f_ext_l = (30.0 * g, 10.0 * (1.0 - g), 0.0)
        else:
            f_ext_l = (lerp(30.0, 60.0, ramp(u - 4.0, 0.8)), 0.0, 0.0)
    elif t < 29.0:
        key, lbl = FORCE100N_60_PHASE_BOUNDS[3][0], FORCE100N_60_PHASE_BOUNDS[3][1]
        u = t - 21.0
        f_ext_l = (60.0 * (1.0 - ramp(u, 0.6)), 0.0, 0.0)
        if u < 4.0:
            f_cmd_l = (60.0 * ramp(u, 0.8), 0.0, 0.0)
        else:
            f_cmd_l = (lerp(60.0, 100.0, ramp(u - 4.0, 0.8)), 0.0, 0.0)
    elif t < 37.0:
        key, lbl = FORCE100N_60_PHASE_BOUNDS[4][0], FORCE100N_60_PHASE_BOUNDS[4][1]
        u = t - 29.0
        f_cmd_l = (100.0 * (1.0 - ramp(u, 0.6)), 0.0, 0.0)
        if u < 4.0:
            f_ext_l = (0.0, 0.0, -60.0 * ramp(u, 0.8))
        else:
            g = ramp(u - 4.0, 0.8)
            f_ext_l = (100.0 * g, 0.0, -60.0 * (1.0 - g))
    elif t < 45.0:
        key, lbl = FORCE100N_60_PHASE_BOUNDS[5][0], FORCE100N_60_PHASE_BOUNDS[5][1]
        u = t - 37.0
        if u < 4.0:
            mag = lerp(100.0, 60.0, ramp(u, 0.6))
            f_ext_l = (mag, 0.0, 0.0)
            f_cmd_l = (-60.0 * ramp(u, 0.6), 0.0, 0.0)
        else:
            mag = lerp(60.0, 100.0, ramp(u - 4.0, 0.8))
            f_ext_l = (mag, 0.0, 0.0)
            f_cmd_l = (-mag, 0.0, 0.0)
    elif t < 53.0:
        key, lbl = FORCE100N_60_PHASE_BOUNDS[6][0], FORCE100N_60_PHASE_BOUNDS[6][1]
        u = t - 45.0
        g_in = ramp(u, 0.8) * ramp(53.0 - t, 0.8)
        vel = (0.35 * g_in, 0.0, 0.15 * g_in)
        f_ext_l = (24.0 * g_in, 18.0 * g_in, 0.0)  # 30 N XY
        f_cmd_l = (0.0, 0.0, 0.0)
        q_g = -0.6 * (1.0 - math.cos(1.2 * u))
    else:
        key, lbl = FORCE100N_60_PHASE_BOUNDS[7][0], FORCE100N_60_PHASE_BOUNDS[7][1]
        u = t - 53.0
        ee = (0.55, 0.0, lerp(0.55, 0.85, ramp(u, 2.0)))

    return key, lbl, vel, ee, f_ext_l, f_cmd_l, q_g


def _wxyz_to_xyzw_posw(q_wxyz):
    w, x, y, z = float(q_wxyz[0]), float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3])
    if w < 0.0:
        w, x, y, z = -w, -x, -y, -z
    return (x, y, z, w)


def force60_targets(t):
    """60 s closed-loop force-compliance & gripper showcase trajectory."""
    ee_home = (0.60, 0.0, 0.50)
    vel = (0.0, 0.0, 0.0)
    f_ext_l = (0.0, 0.0, 0.0)  # expressed in base_yaw frame (rotated to world by caller)
    f_cmd_l = (0.0, 0.0, 0.0)
    q_g = 0.0

    def ramp(u, dur=0.5):
        return max(0.0, min(1.0, u / dur))

    if t < 6.0:
        key, lbl = FORCE60_PHASE_BOUNDS[0][0], FORCE60_PHASE_BOUNDS[0][1]
    elif t < 14.0:
        key, lbl = FORCE60_PHASE_BOUNDS[1][0], FORCE60_PHASE_BOUNDS[1][1]
        if t < 10.0:
            g = ramp(t - 6.0)
            f_ext_l = (20.0 * g, 0.0, 0.0)
        else:
            g = ramp(t - 10.0)
            f_ext_l = (20.0 * (1.0 - g), 20.0 * g, 0.0)
    elif t < 22.0:
        key, lbl = FORCE60_PHASE_BOUNDS[2][0], FORCE60_PHASE_BOUNDS[2][1]
        if t < 18.0:
            g = ramp(t - 14.0)
            f_ext_l = (0.0, 20.0 * (1.0 - g), -25.0 * g)
        else:
            u = t - 18.0
            f_ext_l = (18.0 * math.sin(1.6 * u), 15.0 * math.cos(1.2 * u), -12.0 * math.sin(1.0 * u))
    elif t < 30.0:
        key, lbl = FORCE60_PHASE_BOUNDS[3][0], FORCE60_PHASE_BOUNDS[3][1]
        if t < 26.0:
            g = ramp(t - 22.0)
            f_cmd_l = (25.0 * g, 0.0, 0.0)
        else:
            g = ramp(t - 26.0)
            f_cmd_l = (25.0 * (1.0 - g), -20.0 * g, 0.0)
    elif t < 38.0:
        key, lbl = FORCE60_PHASE_BOUNDS[4][0], FORCE60_PHASE_BOUNDS[4][1]
        g = ramp(t - 30.0) * ramp(38.0 - t)
        f_ext_l = (20.0 * g, 15.0 * g, 0.0)
        f_cmd_l = (-20.0 * g, -15.0 * g, 0.0)
    elif t < 46.0:
        key, lbl = FORCE60_PHASE_BOUNDS[5][0], FORCE60_PHASE_BOUNDS[5][1]
        g = ramp(t - 38.0) * ramp(46.0 - t)
        vel = (0.35 * g, 0.0, 0.15 * g)
        f_ext_l = (16.0 * g, -12.0 * g, 0.0)
    elif t < 54.0:
        key, lbl = FORCE60_PHASE_BOUNDS[6][0], FORCE60_PHASE_BOUNDS[6][1]
        u = t - 46.0
        g = ramp(u) * ramp(54.0 - t)
        f_ext_l = (0.0, 15.0 * g, 0.0)
        q_g = -0.6 * (1.0 - math.cos(1.2 * u))  # smooth 0.0 <-> -1.2 rad sweep
    else:
        key, lbl = FORCE60_PHASE_BOUNDS[7][0], FORCE60_PHASE_BOUNDS[7][1]

    return key, lbl, vel, ee_home, f_ext_l, f_cmd_l, q_g


def _estimator_metrics(D, env_indices, s0, s1):
    envs = list(env_indices)
    steps = D['step']
    win = (steps >= s0) & (steps < s1)
    v_true = D['base_lin_vel_b'][win][:, envs]
    v_hat = D['est_v_base'][win][:, envs]
    f_true = D['applied_f_ext_local'][win][:, envs]
    f_hat = D['est_f_ee_local'][win][:, envs]
    dv = v_hat - v_true
    df = f_hat - f_true
    g_q = D['gripper_q'][win][:, envs]
    g_cmd = D['gripper_target'][win][:, envs]
    ee_tgt_err = D['ee_target_hybrid_cm'][win][:, envs]
    adm_norm = np.linalg.norm(D['admittance_delta_hybrid'][win][:, envs], axis=-1) * 100.0
    raw_disp = np.linalg.norm(D['ee_hybrid_pos'][win][:, envs] - D['ee_goal_hybrid_pos'][win][:, envs], axis=-1)
    f_net_norm = np.linalg.norm(D['f_ext_local'][win][:, envs] + D['f_cmd_local'][win][:, envs], axis=-1)
    k_eff = float(f_net_norm.mean() / raw_disp.mean()) if (f_net_norm.mean() > 2.0 and raw_disp.mean() > 0.005) else None
    return {
        'est_v_base_rmse_m_s': round(float(np.sqrt(np.mean(np.sum(dv ** 2, axis=-1)))), 4),
        'est_v_base_mae_axis_m_s': [round(float(np.abs(dv[..., c]).mean()), 4) for c in range(3)],
        'est_f_ee_rmse_N': round(float(np.sqrt(np.mean(np.sum(df ** 2, axis=-1)))), 3),
        'est_f_ee_mae_N': round(float(np.mean(np.linalg.norm(df, axis=-1))), 3),
        'est_f_ee_mae_axis_N': [round(float(np.abs(df[..., c]).mean()), 3) for c in range(3)],
        'f_ext_norm_mean_N': round(float(np.linalg.norm(f_true, axis=-1).mean()), 2),
        'f_cmd_norm_mean_N': round(float(np.linalg.norm(D['f_cmd_local'][win][:, envs], axis=-1).mean()), 2),
        'ee_target_hybrid_cm': round(float(ee_tgt_err.mean()), 3),
        'ee_target_hybrid_p95_cm': round(float(np.percentile(ee_tgt_err, 95)), 3),
        'admittance_delta_mean_cm': round(float(adm_norm.mean()), 3),
        'achieved_stiffness_N_per_m': round(k_eff, 2) if k_eff is not None else None,
        'gripper_mae_rad': round(float(np.abs(g_q - g_cmd).mean()), 4),
        'gripper_rmse_rad': round(float(np.sqrt(np.mean((g_q - g_cmd) ** 2))), 4),
    }


def _step_delay_ms(D, env_indices, step_onset, axis_idx, target_val, dt=0.02):
    envs = list(env_indices)
    sign = 1.0 if target_val >= 0 else -1.0
    mag = abs(target_val)
    d50, d63 = [], []
    for ei in envs:
        sig = sign * D['est_f_ee_local'][step_onset:step_onset + 250, ei, axis_idx]
        idx50 = np.where(sig >= 0.50 * mag)[0]
        idx63 = np.where(sig >= 0.632 * mag)[0]
        d50.append(float(idx50[0] * dt * 1000.0) if len(idx50) > 0 else None)
        d63.append(float(idx63[0] * dt * 1000.0) if len(idx63) > 0 else None)
    v50 = [x for x in d50 if x is not None]
    v63 = [x for x in d63 if x is not None]
    return {
        'delay_50pct_ms_mean': round(float(np.mean(v50)), 1) if v50 else None,
        'delay_63pct_ms_mean': round(float(np.mean(v63)), 1) if v63 else None,
    }


def main():
    run = Path(os.environ['UNIFP_RUN'])
    s2_mode = os.environ['UNIFP_STAGE2_MODE']
    seed = int(os.environ['UNIFP_SEED'])
    task_version = os.environ.get('UNIFP_TASK_VERSION', 'stage2').strip().lower()
    plan_id = os.environ.get('UNIFP_PLAN_ID', PLAN_ID)
    skip_video = os.environ.get('UNIFP_SKIP_VIDEO', '0').strip().lower() in ('1', 'true', 'yes')
    ckpt_path = Path(os.environ['UNIFP_EVAL_CHECKPOINT']).resolve(strict=True)
    ckpt_sha = sha256_file(ckpt_path)

    is_video = s2_mode in ('eval_record48', 'eval_simdemo60', 'video_force60', 'video_workspace_condpose60', 'video_force100n_60', 'video_force60n_60')
    render_video = is_video and (not skip_video)
    video_name_map = {
        'eval_record48': 'author_record48s.mp4',
        'eval_simdemo60': 'author_simdemo60s.mp4',
        'video_force60': 'force_compliance60s.mp4',
        'video_workspace_condpose60': 'workspace_and_condpose60s.mp4',
        'video_force100n_60': 'force_compliance100n_60s.mp4',
        'video_force60n_60': 'force_compliance60n_60s.mp4',
    }
    video_filename = video_name_map.get(s2_mode) if render_video else None

    status = {
        'plan_id': plan_id,
        'task_version': task_version,
        'mode': s2_mode,
        'seed': seed,
        'checkpoint': str(ckpt_path),
        'checkpoint_sha256': ckpt_sha,
        'video_filename': video_filename,
        'skip_video': skip_video,
        'stage': 'starting',
        'passed': False,
        'disk_root_free_bytes_before': shutil.disk_usage('/').free,
    }
    write_json(run / 'result.json', status)

    def interrupted(signum, frame):
        raise InterruptedError('Interrupted by signal %d' % signum)

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)

    env = None
    writer = None
    t_start = time.monotonic()

    try:
        lab_trace_info = None
        if s2_mode == 'eval_record48':
            num_envs, total_steps, build_mode = 1, 2400, 'video'
            keyframe_map = RECORD48_KEYFRAMES
            lab_trace_path = Path(os.environ['UNIFP_LAB_RECORD48_TRACE']).resolve(strict=True)
            lab_trace_sha = sha256_file(lab_trace_path)
            assert lab_trace_sha == EXPECTED_LAB_TRACE_SHA256
            lab_npz = np.load(lab_trace_path)
            lab_ee_cmd = lab_npz['ee_command'][:, 0, :].astype(np.float32)
            lab_vel_cmd = lab_npz['vel_command'][:, 0, :].astype(np.float32)
            lab_ee_quat_xyzw = np.asarray([_wxyz_to_xyzw_posw(lab_ee_cmd[i, 3:7]) for i in range(2400)], dtype=np.float32)
            lab_trace_info = {'server_path': str(lab_trace_path), 'sha256': lab_trace_sha, 'steps_loaded': 2400}
        elif s2_mode == 'eval_simdemo60':
            num_envs, total_steps, build_mode = 1, 3000, 'video'
            keyframe_map = SIMDEMO60_KEYFRAMES
        elif s2_mode == 'video_force60':
            num_envs, total_steps, build_mode = 1, 3000, 'video'
            keyframe_map = FORCE60_KEYFRAMES
        elif s2_mode == 'video_workspace_condpose60':
            num_envs, total_steps, build_mode = 1, 3000, 'video'
            keyframe_map = WORKSPACE_CONDPOSE60_CLEAN60N_KEYFRAMES if task_version in ('stage2_clean60n', 'stage2_clean60n_h043', 'stage2_clean60n_h043_kd15', 'stage2_clean60n_h043_kd15_polish', 'stage3a_fphys', 'stage3b_fphys_denoise', 'stage4_arm_a', 'stage4_arm_b', 'stage4p1_wheel_polish', 'stage4p2_arm_buzz') else WORKSPACE_CONDPOSE60_KEYFRAMES
        elif s2_mode == 'video_force100n_60':
            num_envs, total_steps, build_mode = 1, 3000, 'video'
            keyframe_map = FORCE100N_60_KEYFRAMES
        elif s2_mode == 'video_force60n_60':
            num_envs, total_steps, build_mode = 1, 3000, 'video'
            keyframe_map = FORCE60N_60_KEYFRAMES
        elif s2_mode == 'eval_u06_nodr':
            num_envs, total_steps, build_mode = len(UPSTREAM_7_CASES) * 4, 1500, 'nodr_eval'
            keyframe_map = {}
        elif s2_mode == 'eval_u06_playdr':
            num_envs, total_steps, build_mode = len(UPSTREAM_7_CASES) * 4, 1500, 'playdr_eval'
            keyframe_map = {}
        elif s2_mode == 'eval_force_bench':
            num_envs, total_steps, build_mode = len(FORCE_BENCH_REGIMES) * 4, 1000, 'nodr_eval'
            keyframe_map = {}
        else:
            raise ValueError('Unknown mode: ' + s2_mode)

        if task_version == 'stage4p2_arm_buzz':
            env, train = build_stage4p2(num_envs=num_envs, seed=seed, mode=build_mode)
        elif task_version == 'stage4p1_wheel_polish':
            env, train = build_stage4p1(num_envs=num_envs, seed=seed, mode=build_mode)
        elif task_version in ('stage4_arm_a', 'stage4_arm_b'):
            arm_key = 'arm_a' if task_version == 'stage4_arm_a' else 'arm_b'
            env, train = build_stage4(arm=arm_key, num_envs=num_envs, seed=seed, mode=build_mode)
        elif task_version == 'stage3b_fphys_denoise':
            env, train = build_stage3b_fphys_denoise(num_envs=num_envs, seed=seed, mode=build_mode)
        elif task_version == 'stage3a_fphys':
            env, train = build_stage3a_fphys(num_envs=num_envs, seed=seed, mode=build_mode)
        elif task_version == 'stage2_clean60n_h043_kd15_polish':
            env, train = build_stage2_clean60n_h043_kd15_polish(num_envs=num_envs, seed=seed, mode=build_mode)
        elif task_version == 'stage2_clean60n_h043_kd15':
            env, train = build_stage2_clean60n_h043_kd15(num_envs=num_envs, seed=seed, mode=build_mode)
        elif task_version == 'stage2_clean60n_h043':
            env, train = build_stage2_clean60n_h043(num_envs=num_envs, seed=seed, mode=build_mode)
        elif task_version == 'stage2_clean60n':
            env, train = build_stage2_clean60n(num_envs=num_envs, seed=seed, mode=build_mode)
        elif task_version == 'stage2p2':
            env, train = build_stage2p2(num_envs=num_envs, seed=seed, mode=build_mode)
        elif task_version == 'stage2p1':
            env, train = build_stage2p1(num_envs=num_envs, seed=seed, mode=build_mode)
        else:
            env, train = build_stage2(num_envs=num_envs, seed=seed, mode=build_mode)
        env.low_speed_wheel_ramp = 1.0
        env.force_curriculum_scale = 0.0

        # Command override per mode
        if s2_mode == 'eval_record48':
            ee_pos_t = torch.from_numpy(lab_ee_cmd[:, :3]).to(env.device)
            ee_q_t = torch.from_numpy(lab_ee_quat_xyzw).to(env.device)
            vel_t = torch.from_numpy(lab_vel_cmd).to(env.device)

            def _override(e, step_idx):
                idx = min(int(step_idx), total_steps - 1)
                e.commands[:, :3] = vel_t[idx]
                e.ee_goal_hybrid[:] = ee_pos_t[idx]
                e.ee_goal_orn_local_quat[:] = ee_q_t[idx]
                e.current_f_ext_world[:] = 0.0
                e.current_f_cmd_local[:] = 0.0
                e.gripper_target[:] = 0.0
        elif s2_mode == 'eval_simdemo60':
            def _override(e, step_idx):
                idx = min(int(step_idx), total_steps - 1)
                _, _, vel3, pose7 = simdemo60_targets(idx * 0.02)
                q_xyzw = _wxyz_to_xyzw_posw(pose7[3:7])
                e.commands[:, :3] = torch.tensor(vel3, dtype=torch.float32, device=e.device)
                e.ee_goal_hybrid[:] = torch.tensor(pose7[:3], dtype=torch.float32, device=e.device)
                e.ee_goal_orn_local_quat[:] = torch.tensor(q_xyzw, dtype=torch.float32, device=e.device)
                e.current_f_ext_world[:] = 0.0
                e.current_f_cmd_local[:] = 0.0
                e.gripper_target[:] = 0.0
        elif s2_mode in ('video_force60', 'video_workspace_condpose60', 'video_force100n_60', 'video_force60n_60'):
            if s2_mode == 'video_force60':
                _target_fn = force60_targets
            elif s2_mode == 'video_workspace_condpose60':
                _target_fn = workspace_condpose60_targets_clean60n if task_version in ('stage2_clean60n', 'stage2_clean60n_h043', 'stage2_clean60n_h043_kd15', 'stage2_clean60n_h043_kd15_polish', 'stage3a_fphys', 'stage3b_fphys_denoise', 'stage4_arm_a', 'stage4_arm_b', 'stage4p1_wheel_polish', 'stage4p2_arm_buzz') else workspace_condpose60_targets
            elif s2_mode == 'video_force60n_60':
                _target_fn = force60n_60_targets
            else:
                _target_fn = force100n_60_targets
            disable_gripper_sweep = (s2_mode == 'video_force60n_60' and os.environ.get('UNIFP_DISABLE_GRIPPER_SWEEP', '0').strip() == '1')
            def _override(e, step_idx):
                idx = min(int(step_idx), total_steps - 1)
                _, _, vel3, ee3, f_ext_l, f_cmd_l, q_g = _target_fn(idx * 0.02)
                if disable_gripper_sweep:
                    q_g = 0.0
                e.commands[:, :3] = torch.tensor(vel3, dtype=torch.float32, device=e.device)
                e.ee_goal_hybrid[:] = torch.tensor(ee3, dtype=torch.float32, device=e.device)
                e.ee_goal_orn_local_quat[:] = torch.tensor((0.0, 0.0, 0.0, 1.0), dtype=torch.float32, device=e.device)
                fl_t = torch.tensor(f_ext_l, dtype=torch.float32, device=e.device).unsqueeze(0).expand(e.num_envs, 3)
                e.current_f_ext_world[:] = quat_apply(e.base_yaw_quat, fl_t)
                e.current_f_cmd_local[:] = torch.tensor(f_cmd_l, dtype=torch.float32, device=e.device)
                e.gripper_target[:] = float(q_g)
        elif s2_mode in ('eval_u06_nodr', 'eval_u06_playdr'):
            def _override(e, step_idx):
                t_s = int(step_idx) * 0.02
                alpha = min(max((t_s - 8.0) / 4.0, 0.0), 1.0)
                for j, (_, x, z, pitch, vx, yaw) in enumerate(UPSTREAM_7_CASES):
                    ang = math.radians(pitch) * alpha
                    s, e_i = j * 4, (j + 1) * 4
                    e.commands[s:e_i, 0] = vx * alpha
                    e.commands[s:e_i, 1] = 0.0
                    e.commands[s:e_i, 2] = yaw * alpha
                    e.ee_goal_hybrid[s:e_i, 0] = 0.6 + (x - 0.6) * alpha
                    e.ee_goal_hybrid[s:e_i, 1] = 0.0
                    e.ee_goal_hybrid[s:e_i, 2] = 0.5 + (z - 0.5) * alpha
                    # xyzw quaternion for pitch around Y
                    e.ee_goal_orn_local_quat[s:e_i] = torch.tensor(
                        (0.0, math.sin(ang / 2.0), 0.0, math.cos(ang / 2.0)), dtype=torch.float32, device=e.device
                    )
                e.current_f_ext_world[:] = 0.0
                e.current_f_cmd_local[:] = 0.0
                e.gripper_target[:] = 0.0
        elif s2_mode == 'eval_force_bench':
            def _override(e, step_idx):
                t_s = int(step_idx) * 0.02
                e.commands[:, :3] = 0.0
                e.ee_goal_hybrid[:] = torch.tensor((0.60, 0.0, 0.50), dtype=torch.float32, device=e.device)
                e.ee_goal_orn_local_quat[:] = torch.tensor((0.0, 0.0, 0.0, 1.0), dtype=torch.float32, device=e.device)
                e.current_f_ext_world[:] = 0.0
                e.current_f_cmd_local[:] = 0.0
                e.gripper_target[:] = 0.0
                active = t_s >= 4.0
                u = max(t_s - 4.0, 0.0)
                rmp = min(u / 0.5, 1.0)
                f_ext_local = torch.zeros((e.num_envs, 3), dtype=torch.float32, device=e.device)
                if active:
                    # F1..F3: crisp step onset at t=4.0s (for true step-response delay measurement)
                    f_ext_local[4:8, 0] = 10.0                                     # F1: +10N X
                    f_ext_local[8:12, 1] = 20.0                                    # F2: +20N Y
                    f_ext_local[12:16, 2] = -30.0                                  # F3: -30N Z
                    # F4: 3D sine 25N
                    f_ext_local[16:20, 0] = 20.0 * math.sin(1.2 * u)
                    f_ext_local[16:20, 1] = 15.0 * math.cos(0.9 * u)
                    f_ext_local[16:20, 2] = -12.0 * math.sin(0.7 * u)
                    # F5: move + 20N passive
                    e.commands[20:24, 0] = 0.40 * rmp
                    f_ext_local[20:24, 0] = 15.0 * rmp
                    f_ext_local[20:24, 1] = -13.0 * rmp
                    # F6..F8: active F_cmd 10/20/30N
                    e.current_f_cmd_local[24:28, 0] = 10.0 * rmp
                    e.current_f_cmd_local[28:32, 1] = -20.0 * rmp
                    e.current_f_cmd_local[32:36, 0] = 30.0 * rmp
                    # F9: standing equilibrium 25N
                    f_ext_local[36:40, 0] = 20.0 * rmp
                    f_ext_local[36:40, 1] = 15.0 * rmp
                    e.current_f_cmd_local[36:40, 0] = -20.0 * rmp
                    e.current_f_cmd_local[36:40, 1] = -15.0 * rmp
                    # F10: moving equilibrium 20N
                    e.commands[40:44, 0] = 0.30 * rmp
                    e.commands[40:44, 2] = 0.15 * rmp
                    f_ext_local[40:44, 0] = 16.0 * rmp
                    f_ext_local[40:44, 1] = -12.0 * rmp
                    e.current_f_cmd_local[40:44, 0] = -16.0 * rmp
                    e.current_f_cmd_local[40:44, 1] = 12.0 * rmp
                    # F11: gripper sweep 0.0 <-> -1.2 rad + slow walk
                    e.commands[44:48, 0] = 0.20 * rmp
                    e.gripper_target[44:48, 0] = -0.6 * (1.0 - math.cos(1.0 * u))
                e.current_f_ext_world[:] = quat_apply(e.base_yaw_quat, f_ext_local)

        env.set_command_override_fn(_override)
        obs = env.reset_all_and_fill_obs()

        if task_version in ('stage4p2_arm_buzz', 'stage4p1_wheel_polish', 'stage4_arm_a', 'stage4_arm_b'):
            runner = Stage4DualModeRunner(env, class_to_dict(train), mode='eval', device=env.device)
        elif task_version == 'stage3b_fphys_denoise':
            runner = Stage3BFrozenRunner(env, class_to_dict(train), device=env.device)
        elif task_version == 'stage3a_fphys':
            runner = Stage3AFrozenRunner(env, class_to_dict(train), device=env.device)
        else:
            runner = Stage2Runner(env, class_to_dict(train), device=env.device)
        loaded = runner.load(str(ckpt_path), load_optimizer=False)
        policy = runner.get_inference_policy()
        before_ac_hash = model_hash(runner.alg.actor_critic)
        before_est_hash = model_hash(runner.alg.estimator)

        dof_names = list(env.dof_names)
        hip_idx = [dof_names.index('%s_hip_joint' % l) for l in LEGS]
        thigh_idx = [dof_names.index('%s_thigh_joint' % l) for l in LEGS]
        calf_idx = [dof_names.index('%s_calf_joint' % l) for l in LEGS]
        wi_idx = [dof_names.index('%s_wheel_joint' % l) for l in LEGS]
        j4_idx = dof_names.index('joint4')
        j4_lo = float(env.hard_lower[j4_idx].item())
        j4_hi = float(env.hard_upper[j4_idx].item())
        wi_env_list = [int(x) for x in env.wi.cpu().numpy().tolist()]
        wt_order = [wi_env_list.index(i) for i in wi_idx]
        wheel_body_names = [
            next(name for name, i in env.body_names_to_idx.items() if i == int(idx))
            for idx in env.feet_indices
        ]
        wb_order = [wheel_body_names.index('%s_wheel' % l) for l in LEGS]

        urdf_path = Path(env.cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR)).resolve()
        env0_s = env.randomization_samples[0]
        write_json(run / 'effective-config.json', {
            'plan_id': plan_id,
            'task_version': task_version,
            'mode': s2_mode,
            'skip_video': skip_video,
            'seed': seed,
            'num_envs': num_envs,
            'steps': total_steps,
            'dt': 0.02,
            'checkpoint': str(ckpt_path),
            'checkpoint_sha256': ckpt_sha,
            'checkpoint_iter': loaded.get('iter'),
            'urdf_path': str(urdf_path),
            'urdf_sha256': sha256_file(urdf_path),
            'env0_effective_friction': env0_s['effective_combined_friction'],
            'env0_effective_restitution': env0_s['effective_combined_restitution'],
            'env0_actual_total_mass_kg': env0_s['actual_total_mass_kg'],
            'dof_names_23d': dof_names,
            'lab_record48_trace_reuse': lab_trace_info,
        })

        cam = None
        font = small = None
        if render_video:
            cam_props = gymapi.CameraProperties()
            cam_props.width = 1280
            cam_props.height = 720
            cam = env.gym.create_camera_sensor(env.envs[0], cam_props)
            assert cam >= 0
            video_path = run / video_filename
            writer = imageio.get_writer(str(video_path), fps=25, codec='libx264', quality=8, macro_block_size=1)
            font_path = str(Path(matplotlib.get_data_path()) / 'fonts/ttf/DejaVuSans.ttf')
            mono_path = str(Path(matplotlib.get_data_path()) / 'fonts/ttf/DejaVuSansMono.ttf')
            font = ImageFont.truetype(font_path, 19)
            small = ImageFont.truetype(mono_path if Path(mono_path).is_file() else font_path, 15)

        rows = []
        contact_hist = deque(maxlen=3)
        video_frames = 0
        saved_keyframes = []
        fails_env0 = 0

        for step in range(total_steps):
            t_cmd = step * 0.02
            with torch.no_grad():
                est_out = runner.predict_estimator(obs)  # (N, 6): [v_base*2.0, F_ee_local*0.02]
                f_phys_before = obs['f_phys_yaw_N'].detach().cpu().numpy().astype(np.float32) if 'f_phys_yaw_N' in obs else None
                cmd_before = env.commands[:, :3].clone()
                ee_h_before = env.ee_goal_hybrid.clone()
                ee_q_before = env.ee_goal_orn_local_quat.clone()
                action = policy(obs)
                obs, reward, done, info = env.step(action)
                assert finite_tree((reward, action, env.root_states, env.dof_state))

            cap = env.capture
            q_np = cap['q'].cpu().numpy()
            dq_np = cap['dq'].cpu().numpy()
            tau_np = cap['torques'].cpu().numpy()
            wt_np = env.wheel_targets.cpu().numpy()[:, wt_order]
            root_np = cap['root'].cpu().numpy()
            root_quat_wxyz = root_np[:, [6, 3, 4, 5]]
            wp_np = cap['wheel_position'].cpu().numpy()[:, wb_order, :]
            wc_np = cap['wheel_contact'].cpu().numpy()[:, wb_order, :]

            if len(contact_hist) == 0:
                for _ in range(3):
                    contact_hist.append(wc_np.copy())
            else:
                contact_hist.append(wc_np.copy())
            wc_hist_np = np.stack(list(contact_hist), axis=1)  # (N, 3, 4, 3)

            ee_h_pos = cap['ee_hybrid'].cpu().numpy()
            ee_g_pos = cap['target_hybrid'].cpu().numpy()
            ee_t_pos = cap['ee_target_hybrid'].cpu().numpy()
            ee_h_cm = np.linalg.norm(ee_h_pos - ee_g_pos, axis=-1) * 100.0
            ee_tgt_cm = np.linalg.norm(ee_h_pos - ee_t_pos, axis=-1) * 100.0
            ee_w_cm = np.linalg.norm(cap['ee'].cpu().numpy() - cap['ee_target_world'].cpu().numpy(), axis=-1) * 100.0
            dot_q = np.clip(np.abs((cap['ee_quat'].cpu().numpy() * cap['target_quat'].cpu().numpy()).sum(axis=-1)), 0.0, 1.0)
            ee_orn_deg = np.degrees(2.0 * np.arccos(dot_q))
            rp_deg = np.degrees(cap['roll_pitch'].cpu().numpy())

            est_np = est_out.cpu().numpy()
            est_v = est_np[:, :3] / 2.0
            est_f = est_np[:, 3:6] / 0.02

            term_np = cap['done'].cpu().numpy().astype(bool)
            to_np = cap['timeout'].cpu().numpy().astype(bool)
            if bool(term_np[0] and not to_np[0]):
                fails_env0 += 1

            ee_cmd_wxyz = np.concatenate([ee_h_before.cpu().numpy(), ee_q_before.cpu().numpy()[:, [3, 0, 1, 2]]], axis=-1)

            row = {
                'hip_q': q_np[:, hip_idx].astype(np.float32),
                'thigh_q': q_np[:, thigh_idx].astype(np.float32),
                'calf_q': q_np[:, calf_idx].astype(np.float32),
                'j4_q': q_np[:, j4_idx].astype(np.float32),
                'wheel_q': q_np[:, wi_idx].astype(np.float32),
                'wheel_dq': dq_np[:, wi_idx].astype(np.float32),
                'wheel_target': wt_np.astype(np.float32),
                'wheel_torque': tau_np[:, wi_idx].astype(np.float32),
                'root_pos': root_np[:, :3].astype(np.float32),
                'root_quat': root_quat_wxyz.astype(np.float32),
                'base_lin_vel_b': cap['base_lin_vel'].cpu().numpy().astype(np.float32),
                'base_ang_vel_b': cap['base_ang_vel'].cpu().numpy().astype(np.float32),
                'roll_pitch_deg': rp_deg.astype(np.float32),
                'base_rel_height': cap['base_relative_height'].cpu().numpy().astype(np.float32),
                'wheel_pos_w': wp_np.astype(np.float32),
                'wheel_contact_w': wc_np.astype(np.float32),
                'wheel_contact_hist_w': wc_hist_np.astype(np.float32),
                'non_wheel_contact_count': cap['non_wheel_contact_count'].cpu().numpy().astype(np.float32),
                'vel_command': cmd_before.cpu().numpy().astype(np.float32),
                'ee_command': ee_cmd_wxyz.astype(np.float32),
                'ee_hybrid_pos': ee_h_pos.astype(np.float32),
                'ee_goal_hybrid_pos': ee_g_pos.astype(np.float32),
                'ee_hybrid_cm': ee_h_cm.astype(np.float32),
                'ee_target_hybrid_cm': ee_tgt_cm.astype(np.float32),
                'ee_world_cm': ee_w_cm.astype(np.float32),
                'ee_orn_deg': ee_orn_deg.astype(np.float32),
                'f_ext_local': cap['f_ext_local'].cpu().numpy().astype(np.float32),
                'applied_f_ext_local': cap['applied_f_ext_local'].cpu().numpy().astype(np.float32),
                'f_cmd_local': cap['f_cmd_local'].cpu().numpy().astype(np.float32),
                'admittance_delta_hybrid': cap['admittance_delta_hybrid'].cpu().numpy().astype(np.float32),
                'est_v_base': est_v.astype(np.float32),
                'est_f_ee_local': est_f.astype(np.float32),
                'f_phys_yaw_N': (f_phys_before if f_phys_before is not None else np.zeros_like(est_f, dtype=np.float32)),
                'gripper_q': cap['gripper_q'].cpu().numpy().astype(np.float32),
                'gripper_target': cap['gripper_target'].cpu().numpy().astype(np.float32),
                'terminated': term_np,
                'timeout': to_np,
                'base_contact': cap['base_contact'].cpu().numpy().astype(bool),
                'bad_orientation': cap['bad_orientation'].cpu().numpy().astype(bool),
                'step': np.int32(step),
                'time': np.float32((step + 1) * 0.02),
            }
            rows.append(row)

            if render_video and (step % 2 == 0):
                root_p = env.root_states[0, :3].cpu().numpy()
                yaw = float(env.base_yaw_euler[0, 2].item())
                cy, sy = math.cos(yaw), math.sin(yaw)
                cx_off = 1.75 * cy - (-1.75) * sy
                cy_off = 1.75 * sy + (-1.75) * cy
                lx_off = 0.15 * cy
                ly_off = 0.15 * sy
                env.gym.set_camera_location(
                    cam, env.envs[0],
                    gymapi.Vec3(float(root_p[0] + cx_off), float(root_p[1] + cy_off), float(root_p[2] + 0.92)),
                    gymapi.Vec3(float(root_p[0] + lx_off), float(root_p[1] + ly_off), float(root_p[2] + 0.14)),
                )
                env.gym.fetch_results(env.sim, True)
                env.gym.step_graphics(env.sim)
                env.gym.render_all_camera_sensors(env.sim)
                frame = env.gym.get_camera_image(env.sim, env.envs[0], cam, gymapi.IMAGE_COLOR).reshape(720, 1280, 4)
                im = Image.fromarray(frame[:, :, :3])
                draw = ImageDraw.Draw(im)

                vmat = env.gym.get_camera_view_matrix(env.sim, env.envs[0], cam)
                pmat = env.gym.get_camera_proj_matrix(env.sim, env.envs[0], cam)
                raw_px = _project_world_to_pixel(cap['target'][0].cpu().numpy(), vmat, pmat, 1280, 720)
                tgt_px = _project_world_to_pixel(cap['ee_target_world'][0].cpu().numpy(), vmat, pmat, 1280, 720)
                ee_px = _project_world_to_pixel(cap['ee'][0].cpu().numpy(), vmat, pmat, 1280, 720)
                if raw_px is not None and s2_mode in ('video_force60', 'video_workspace_condpose60', 'video_force100n_60', 'video_force60n_60'):
                    rx, ry = raw_px
                    draw.line((rx - 9, ry - 9, rx + 9, ry + 9), fill=(210, 210, 210), width=2)
                    draw.line((rx - 9, ry + 9, rx + 9, ry - 9), fill=(210, 210, 210), width=2)
                if tgt_px is not None:
                    tx, ty = tgt_px
                    draw.ellipse((tx - 12, ty - 12, tx + 12, ty + 12), outline=(60, 255, 110), width=3)
                    draw.line((tx - 16, ty, tx + 16, ty), fill=(60, 255, 110), width=2)
                    draw.line((tx, ty - 16, tx, ty + 16), fill=(60, 255, 110), width=2)
                if ee_px is not None:
                    ex, ey = ee_px
                    draw.ellipse((ex - 6, ey - 6, ex + 6, ey + 6), fill=(0, 230, 255), outline=(255, 255, 255), width=2)
                if tgt_px is not None and ee_px is not None:
                    draw.line((tgt_px[0], tgt_px[1], ee_px[0], ee_px[1]), fill=(255, 230, 80), width=2)

                t_cur = float(row['time'])
                if s2_mode == 'eval_record48':
                    p_idx = min(int((t_cmd + 1e-8) / RECORD48_PHASE_SECONDS), len(RECORD48_PHASES) - 1)
                    stage_label = RECORD48_PHASES[p_idx][1]
                    tag = 'Record48s'
                elif s2_mode == 'eval_simdemo60':
                    _, stage_label, _, _ = simdemo60_targets(t_cmd)
                    tag = 'SimDemo60s'
                elif s2_mode == 'video_workspace_condpose60':
                    _ws_fn = workspace_condpose60_targets_clean60n if task_version in ('stage2_clean60n', 'stage2_clean60n_h043', 'stage2_clean60n_h043_kd15', 'stage2_clean60n_h043_kd15_polish', 'stage3a_fphys', 'stage3b_fphys_denoise', 'stage4_arm_a', 'stage4_arm_b', 'stage4p1_wheel_polish', 'stage4p2_arm_buzz') else workspace_condpose60_targets
                    _, stage_label, _, _, _, _, _ = _ws_fn(t_cmd)
                    tag = 'WorkspaceCond60s'
                elif s2_mode == 'video_force100n_60':
                    _, stage_label, _, _, _, _, _ = force100n_60_targets(t_cmd)
                    tag = 'Force100N60s'
                elif s2_mode == 'video_force60n_60':
                    _, stage_label, _, _, _, _, _ = force60n_60_targets(t_cmd)
                    if os.environ.get('UNIFP_DISABLE_GRIPPER_SWEEP', '0').strip() == '1' and stage_label.startswith('P6:'):
                        stage_label = 'P6: Rolling + 30N XY (Gripper Closed 0.0 rad)'
                    tag = 'Force60N60s'
                else:
                    _, stage_label, _, _, _, _, _ = force60_targets(t_cmd)
                    tag = 'Force60s'

                draw.rectangle((0, 0, 1280, 134), fill=(18, 22, 30))
                cmd0 = row['vel_command'][0]
                lv0 = row['base_lin_vel_b'][0]
                av0 = row['base_ang_vel_b'][0]
                rp0 = row['roll_pitch_deg'][0]
                fz0 = row['wheel_contact_w'][0, :, 2]
                dq0 = row['wheel_dq'][0]
                fe0 = row['f_ext_local'][0]
                fh0 = row['est_f_ee_local'][0]
                fc0 = row['f_cmd_local'][0]
                dp0 = row['admittance_delta_hybrid'][0] * 100.0
                gq0 = float(row['gripper_q'][0, 0])
                gc0 = float(row['gripper_target'][0, 0])

                hud_override = os.environ.get('UNIFP_HUD_PREFIX', '').strip()
                _hud_map = {
                    'stage4p2_arm_buzz': 'Stage4.2-ArmBuzzPolish M2.5K+E1K',
                    'stage4p1_wheel_polish': 'Stage4.1-WheelPolish M3K+E1K',
                    'stage4_arm_a': 'Stage4-ArmA-H043-KD15 M4K+E1K',
                    'stage4_arm_b': 'Stage4-ArmB-H046-KD10 M4K+E1K',
                    'stage3b_fphys_denoise': 'Stage3B-Fphys-Denoise M4K',
                    'stage3a_fphys': 'Stage3A-Fphys M3K',
                    'stage2_clean60n_h043_kd15_polish': 'Stage2-Clean60N-H043-KD15-Polish M4K',
                    'stage2_clean60n_h043_kd15': 'Stage2-Clean60N-H043-KD15 M8K',
                    'stage2_clean60n_h043': 'Stage2-Clean60N-H043 M8K',
                    'stage2_clean60n': 'Stage2-Clean60N M8K',
                    'stage2p2': 'Stage2.2 Cond100N M10K',
                    'stage2p1': 'Stage2.1 Polish M5K',
                }
                hud_prefix = hud_override if hud_override else _hud_map.get(task_version, 'Stage2 Force M10K')
                h0_m = float(row['base_rel_height'][0])
                draw.text(
                    (14, 7),
                    '%s (%s) | %s | t=%05.2fs | h=%.2fm p=%+.1f r=%+.1f | fails=%d'
                    % (hud_prefix, tag, stage_label, t_cur, h0_m, rp0[1], rp0[0], fails_env0),
                    font=font, fill='white',
                )
                if s2_mode in ('video_force60', 'video_workspace_condpose60', 'video_force100n_60', 'video_force60n_60'):
                    draw.text(
                        (14, 37),
                        'F_ext=(%+5.1f,%+5.1f,%+5.1f)N | F_hat=(%+5.1f,%+5.1f,%+5.1f)N | F_cmd=(%+5.1f,%+5.1f,%+5.1f)N'
                        % (fe0[0], fe0[1], fe0[2], fh0[0], fh0[1], fh0[2], fc0[0], fc0[1], fc0[2]),
                        font=small, fill='#d8f3ff',
                    )
                    draw.text(
                        (14, 67),
                        'Admit dp=(%+4.1f,%+4.1f,%+4.1f)cm | EE_tgt=%.2fcm orn=%.1fd | Grip q=%+.2f cmd=%+.2f rad'
                        % (dp0[0], dp0[1], dp0[2], row['ee_target_hybrid_cm'][0], row['ee_orn_deg'][0], gq0, gc0),
                        font=small, fill='#c5f7c5',
                    )
                    draw.text(
                        (14, 97),
                        'Fz(FR/FL/RR/RL): %5.1f/%5.1f/%5.1f/%5.1f N | dq: %+4.1f/%+4.1f/%+4.1f/%+4.1f | CMD(%+.2f,%+.2f) ACT(%+.2f,%+.2f)'
                        % (fz0[0], fz0[1], fz0[2], fz0[3], dq0[0], dq0[1], dq0[2], dq0[3], cmd0[0], cmd0[2], lv0[0], av0[2]),
                        font=small, fill='#ffe6b3',
                    )
                else:
                    hq0 = np.degrees(row['hip_q'][0])
                    draw.text(
                        (14, 37),
                        'CMD(%+.2f,%+.2f,%+.2f) ACT(%+.2f,%+.2f,%+.2f) | EE h=%.2fcm w=%.2fcm orn=%.1fd | F_hat=(%+.1f,%+.1f,%+.1f)N'
                        % (cmd0[0], cmd0[1], cmd0[2], lv0[0], lv0[1], av0[2], row['ee_hybrid_cm'][0], row['ee_world_cm'][0], row['ee_orn_deg'][0], fh0[0], fh0[1], fh0[2]),
                        font=small, fill='#d8f3ff',
                    )
                    draw.text(
                        (14, 67),
                        'Fz(FR/FL/RR/RL): %5.1f / %5.1f / %5.1f / %5.1f N | dq: %+5.1f / %+5.1f / %+5.1f / %+5.1f rad/s'
                        % (fz0[0], fz0[1], fz0[2], fz0[3], dq0[0], dq0[1], dq0[2], dq0[3]),
                        font=small, fill='#ffe6b3',
                    )
                    draw.text(
                        (14, 97),
                        'hip(FR/FL/RR/RL): %+5.1f / %+5.1f / %+5.1f / %+5.1f deg | grip=%+.2f rad | GREEN=Target CYAN=Actual'
                        % (hq0[0], hq0[1], hq0[2], hq0[3], gq0),
                        font=small, fill='#c5f7c5',
                    )
                writer.append_data(np.asarray(im))
                if video_frames in keyframe_map:
                    kf_name = keyframe_map[video_frames]
                    kf_path = run / kf_name
                    im.save(kf_path, quality=92)
                    saved_keyframes.append({
                        'frame': video_frames,
                        'time_s': round(t_cur, 2),
                        'stage': stage_label,
                        'file': kf_name,
                        'sha256': sha256_file(kf_path),
                    })
                video_frames += 1

            if (step + 1) % 500 == 0:
                print('STEP %d/%d elapsed=%.1fs' % (step + 1, total_steps, time.monotonic() - t_start), flush=True)

        assert model_hash(runner.alg.actor_critic) == before_ac_hash
        assert model_hash(runner.alg.estimator) == before_est_hash
        if writer is not None:
            writer.close()
            writer = None

        D = {k: np.stack([r[k] for r in rows], axis=0) for k in rows[0]}
        trace_path = run / 'trace.npz'
        np.savez_compressed(trace_path, **D)

        summary = {
            'plan_id': plan_id,
            'task_version': task_version,
            'mode': s2_mode,
            'skip_video': skip_video,
            'seed': seed,
            'num_envs': num_envs,
            'steps': total_steps,
            'elapsed_s': round(time.monotonic() - t_start, 2),
            'checkpoint': str(ckpt_path),
            'checkpoint_sha256': ckpt_sha,
            'model_unchanged': True,
            'trace': {'file': str(trace_path), 'bytes': int(trace_path.stat().st_size), 'sha256': sha256_file(trace_path)},
        }
        if is_video:
            if render_video:
                vp = run / video_filename
                summary['video'] = {
                    'file': str(vp), 'filename': video_filename, 'bytes': int(vp.stat().st_size),
                    'sha256': sha256_file(vp), 'frames': video_frames, 'fps': 25, 'duration_s': round(video_frames / 25.0, 2),
                }
                summary['keyframes'] = saved_keyframes
            fm = _augment_window(D, analyze_lab_window(D, [0], 0, total_steps, j4_lo, dt=0.02), 0, total_steps, dt=0.02)
            fm.update(_estimator_metrics(D, [0], 0, total_steps))
            summary['full_run'] = fm
            phases = {}
            bounds = (
                [(k, l, t0, t1) for k, l, _, t0, t1 in RECORD48_PHASES] if s2_mode == 'eval_record48'
                else (
                    SIMDEMO60_PHASE_BOUNDS if s2_mode == 'eval_simdemo60'
                    else (
                        (WORKSPACE_CONDPOSE60_CLEAN60N_PHASE_BOUNDS if task_version in ('stage2_clean60n', 'stage2_clean60n_h043', 'stage2_clean60n_h043_kd15', 'stage2_clean60n_h043_kd15_polish', 'stage3a_fphys', 'stage3b_fphys_denoise', 'stage4_arm_a', 'stage4_arm_b', 'stage4p1_wheel_polish', 'stage4p2_arm_buzz') else WORKSPACE_CONDPOSE60_PHASE_BOUNDS)
                        if s2_mode == 'video_workspace_condpose60'
                        else (
                            FORCE60N_60_PHASE_BOUNDS if s2_mode == 'video_force60n_60'
                            else (FORCE100N_60_PHASE_BOUNDS if s2_mode == 'video_force100n_60' else FORCE60_PHASE_BOUNDS)
                        )
                    )
                )
            )
            for p_key, p_label, t0, t1 in bounds:
                s0, s1 = round(t0 / 0.02), round(t1 / 0.02)
                wm = _augment_window(D, analyze_lab_window(D, [0], s0, s1, j4_lo, dt=0.02), s0, s1, dt=0.02)
                wm.update(_estimator_metrics(D, [0], s0, s1))
                wm['label'] = p_label
                wm['start_s'] = t0
                wm['end_s'] = t1
                phases[p_key] = wm
            summary['phases'] = phases
            print('STAGE2_VIDEO_SUMMARY', json.dumps({
                'mode': s2_mode, 'frames': video_frames, 'fails': fm['fails_full_ep'],
                'ee_h_cm': fm['ee_hybrid_cm'], 'ee_tgt_cm': fm['ee_target_hybrid_cm'],
                'pitch_deg': fm['pitch_deg'], 'est_f_rmse_N': fm['est_f_ee_rmse_N'],
                'est_v_rmse': fm['est_v_base_rmse_m_s'], 'histC': fm['hist_contact_gt_1N_frac_FR_FL_RR_RL'],
            }), flush=True)
        elif s2_mode in ('eval_u06_nodr', 'eval_u06_playdr'):
            regimes = {}
            for ri, (rname, *_) in enumerate(UPSTREAM_7_CASES):
                eids = range(ri * 4, (ri + 1) * 4)
                rm = analyze_lab_window(D, eids, 1250, 1500, j4_lo, dt=0.02)
                rm.update(_estimator_metrics(D, eids, 1250, 1500))
                regimes[rname] = rm
            summary['regimes'] = regimes
            summary['overall_7_regimes'] = {
                'ee_hybrid_cm': round(float(np.mean([v['ee_hybrid_cm'] for v in regimes.values()])), 3),
                'ee_orn_deg': round(float(np.mean([v['ee_orn_deg'] for v in regimes.values()])), 3),
                'fails': int(sum(v['fails_full_ep'] for v in regimes.values())),
                'max_non_wheel_contact_rate': round(float(max(v['non_wheel_contact_rate'] for v in regimes.values())), 5),
                'zero_force_est_f_rmse_N': round(float(np.mean([v['est_f_ee_rmse_N'] for v in regimes.values()])), 3),
                'est_v_base_rmse_m_s': round(float(np.mean([v['est_v_base_rmse_m_s'] for v in regimes.values()])), 4),
            }
            print('STAGE2_U06_SUMMARY', json.dumps({'mode': s2_mode, 'overall': summary['overall_7_regimes']}), flush=True)
        elif s2_mode == 'eval_force_bench':
            regimes = {}
            step_specs = {
                'F1_stand_fext_10N_x': (0, 10.0),
                'F2_stand_fext_20N_y': (1, 20.0),
                'F3_stand_fext_30N_z_down': (2, -30.0),
            }
            for ri, rname in enumerate(FORCE_BENCH_REGIMES):
                eids = range(ri * 4, (ri + 1) * 4)
                rm = analyze_lab_window(D, eids, 400, 900, j4_lo, dt=0.02)
                rm.update(_estimator_metrics(D, eids, 400, 900))
                if rname in step_specs:
                    ax, val = step_specs[rname]
                    rm['step_response'] = _step_delay_ms(D, eids, 200, ax, val, dt=0.02)
                regimes[rname] = rm
            summary['regimes'] = regimes
            summary['overall_12_regimes'] = {
                'fails_total': int(sum(v['fails_full_ep'] for v in regimes.values())),
                'mean_est_f_rmse_N': round(float(np.mean([v['est_f_ee_rmse_N'] for v in regimes.values()])), 3),
                'mean_est_v_rmse_m_s': round(float(np.mean([v['est_v_base_rmse_m_s'] for v in regimes.values()])), 4),
                'mean_ee_target_cm': round(float(np.mean([v['ee_target_hybrid_cm'] for v in regimes.values()])), 3),
                'f0_zero_drift_N': regimes['F0_stand_zero_force']['est_f_ee_rmse_N'],
                'f11_gripper_mae_rad': regimes['F11_gripper_sweep_0_m1p2']['gripper_mae_rad'],
            }
            print('STAGE2_FORCE_BENCH_SUMMARY', json.dumps(summary['overall_12_regimes']), flush=True)

        write_json(run / 'summary.json', summary)
        status['stage'] = 'complete'
        status['passed'] = True
        status['summary_sha256'] = sha256_file(run / 'summary.json')
    except BaseException as exc:
        status['stage'] = 'failed'
        status['error'] = repr(exc)
        status['traceback'] = traceback.format_exc()
        raise
    finally:
        if writer is not None:
            writer.close()
        if env is not None:
            env.gym.destroy_sim(env.sim)
        status['disk_root_free_bytes_after'] = shutil.disk_usage('/').free
        status['disk_data_free_bytes_after'] = shutil.disk_usage('/data').free
        write_json(run / 'result.json', status)


if __name__ == '__main__':
    main()
