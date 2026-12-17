"""Shared constants, asset helpers, and unified turn telemetry for a2wz1-isaaclab-bringup-verify-20261204."""
import hashlib
import json
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

PLAN_ID = 'a2wz1-isaaclab-bringup-verify-20261204'
DELIVERY_ID = 'a2wz1-isaaclab-bringup-verify-20261204'
RUN_PREFIX = 'a2wz1-isaaclab-bringup'
BASE_REPO_ANCHOR = '96dfba6cb161041c38d7c3bbfa4d9d287d03b3a3'
ISAACLAB_EXPECTED_COMMIT = '47c9f95eeab90dc3611981d894d59f163191f5b1'
A2W_WBC_EXPECTED_COMMIT = '5d1555f91b383214d2f5766fd9b16d27337d9178'
PPO10K_EXPECTED_SHA256 = '15f1d7c295d42ee12d75e1a7c241612c2a73471000da1beb3bc4a22a083fe87c'
ACTOR_PARITY_EXPECTED_SHA256 = '31ee35648f15716b702bc7b4b29eac225bc8871817468144828afec2f7714c8e'
TRAINING_URDF_EXPECTED_SHA256 = 'acc213be86c7fd9d10c50ec5f5eee716c866125a4973f879ccfe25fda8db1ef7'

LEGS = ('FR', 'FL', 'RR', 'RL')
WHEEL_RADIUS_M = 0.094861

UPSTREAM_7_CASES = [
    ('U0_stand_0p60_0p50',         0.60, 0.50,   0.0,  0.00, 0.00),
    ('U1_low_ee_0p35_0p20_p60',    0.35, 0.20,  60.0,  0.00, 0.00),
    ('U2_pitch_ee_0p65_0p50_m45',  0.65, 0.50, -45.0,  0.00, 0.00),
    ('U3_creep_0p05',              0.60, 0.50,   0.0,  0.05, 0.00),
    ('U4_forward_0p50',            0.60, 0.50,   0.0,  0.50, 0.00),
    ('U5_backward_m0p50',          0.60, 0.50,   0.0, -0.50, 0.00),
    ('U6_turn_0p50',               0.60, 0.50,   0.0,  0.00, 0.50),
]

UPSTREAM_PPO10K_LAB_REF = {
    'source': 'inputs/hip-ee10k-20261126/a2w_wbc-reference/docs/evaluation/hip_a_20261125/abcd_10k.txt',
    'overall_7_regimes': {
        'ee_hybrid_cm': 1.545,
        'ee_orn_deg': 1.539,
        'fails': 0,
    },
    'regimes': {
        'U0_stand_0p60_0p50':        {'ee_cm': 1.576, 'orn_deg': 1.835, 'vx':  0.00000, 'wz': -0.00390, 'wheel_tgt_abs': 1.9977, 'wheel_dq_abs': 0.00044, 'rot_5s_deg': 0.1252, 'xy_5s_mm': 0.3387, 'fails': 0},
        'U1_low_ee_0p35_0p20_p60':   {'ee_cm': 1.220, 'orn_deg': 1.147, 'vx': -0.00005, 'wz': -0.00474, 'wheel_tgt_abs': 1.9540, 'wheel_dq_abs': 0.00031, 'rot_5s_deg': 0.0894, 'xy_5s_mm': 0.1201, 'fails': 0},
        'U2_pitch_ee_0p65_0p50_m45': {'ee_cm': 2.420, 'orn_deg': 1.254, 'vx':  0.00007, 'wz': -0.00227, 'wheel_tgt_abs': 2.0927, 'wheel_dq_abs': 0.00018, 'rot_5s_deg': 0.0501, 'xy_5s_mm': 0.0485, 'fails': 0},
        'U3_creep_0p05':             {'ee_cm': 1.220, 'orn_deg': 1.929, 'vx': -0.00020, 'wz': -0.00489, 'wheel_tgt_abs': 3.2318, 'wheel_dq_abs': 0.00016, 'rot_5s_deg': 0.0462, 'xy_5s_mm': 0.0757, 'fails': 0},
        'U4_forward_0p50':           {'ee_cm': 1.732, 'orn_deg': 1.500, 'vx':  0.44510, 'wz':  0.04161, 'wheel_tgt_abs': 7.4254, 'wheel_dq_abs': 10.4048, 'rot_5s_deg': 2968.83, 'xy_5s_mm': 2295.04, 'fails': 0},
        'U5_backward_m0p50':         {'ee_cm': 1.477, 'orn_deg': 1.012, 'vx': -0.49948, 'wz':  0.00747, 'wheel_tgt_abs': 8.2050, 'wheel_dq_abs': 11.6109, 'rot_5s_deg': 3312.99, 'xy_5s_mm': 2563.40, 'fails': 0},
        'U6_turn_0p50':              {'ee_cm': 1.168, 'orn_deg': 2.096, 'vx':  0.00299, 'wz':  0.48501, 'wheel_tgt_abs': 7.7207, 'wheel_dq_abs': 5.9624, 'rot_5s_deg': 1701.26, 'xy_5s_mm': 658.02, 'fails': 0},
    },
}


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=False) + '\n')
    tmp.replace(path)


def _normalized_xml(text: str) -> bytes:
    root = ET.fromstring(text)
    for mesh in root.iter('mesh'):
        mesh.set('filename', Path(mesh.get('filename')).name)
    return ET.tostring(root)


def prepare_training_urdf(a2w_wbc_root: Path, usd_cache_dir: Path):
    """Create a relocated copy of docs/provenance/a2wz1_wbc.training.urdf inside the isolated USD cache."""
    src_urdf = Path(a2w_wbc_root) / 'docs/provenance/a2wz1_wbc.training.urdf'
    meshes_dir = Path(a2w_wbc_root) / 'source/LeggedManip_Lab/LeggedManip_Lab/assets/a2w_z1/meshes'
    assert src_urdf.is_file(), f'Missing upstream training URDF: {src_urdf}'
    assert meshes_dir.is_dir(), f'Missing upstream meshes dir: {meshes_dir}'

    src_sha = sha256_file(src_urdf)
    assert src_sha == TRAINING_URDF_EXPECTED_SHA256, (
        f'Training URDF SHA256 mismatch: {src_sha} != {TRAINING_URDF_EXPECTED_SHA256}'
    )

    old_text = src_urdf.read_text()
    mesh_count = 0
    for mesh in ET.fromstring(old_text).iter('mesh'):
        expected = meshes_dir / Path(mesh.get('filename')).name
        if not expected.is_file():
            raise FileNotFoundError(f'Missing mesh referenced by training URDF: {expected}')
        mesh_count += 1

    def _replace(m):
        return m.group(1) + str(meshes_dir / Path(m.group(2)).name) + m.group(3)

    new_text = re.sub(r'(<mesh\s+filename=")([^"]+)(")', _replace, old_text)
    assert _normalized_xml(old_text) == _normalized_xml(new_text), 'Non-path XML change detected during URDF relocation'

    usd_dir = Path(usd_cache_dir) / 'training_wide_limits'
    usd_dir.mkdir(parents=True, exist_ok=True)
    relocated_urdf = usd_dir / 'a2wz1_wbc.training.relocated.urdf'
    if not relocated_urdf.is_file() or relocated_urdf.read_text() != new_text:
        relocated_urdf.write_text(new_text)

    usd_file_name = 'a2wz1_wbc_training_wide_limits.usd'
    info = {
        'source_urdf': str(src_urdf),
        'source_urdf_sha256': src_sha,
        'relocated_urdf': str(relocated_urdf),
        'relocated_urdf_sha256': sha256_file(relocated_urdf),
        'meshes_dir': str(meshes_dir),
        'mesh_references_verified': mesh_count,
        'usd_dir': str(usd_dir),
        'usd_file_name': usd_file_name,
        'usd_path': str(usd_dir / usd_file_name),
        'only_mesh_paths_changed': True,
    }
    return relocated_urdf, usd_dir, usd_file_name, info


def kit_args_from_env() -> str:
    kit_args = os.environ.get('UNIFP_ISAACLAB_KIT_ARGS', '').strip()
    assert kit_args, 'UNIFP_ISAACLAB_KIT_ARGS not set (must run through activate_isaaclab.sh + launcher)'
    for token in ('--portable-root', '--/renderer/multiGpu/enabled=false', '--/renderer/activeGpu=', '--/physics/cudaDevice=0'):
        assert token in kit_args, f'Missing mandatory Kit guardrail {token} in {kit_args}'
    return kit_args


def quat_rot_inv_wxyz(q, v):
    """Inverse rotate vector v by quaternion q in wxyz convention."""
    w = q[..., 0:1]
    qv = q[..., 1:4]
    a = v * (2.0 * w ** 2 - 1.0)
    b = np.cross(-qv, v) * w * 2.0
    c = qv * (qv * v).sum(-1, keepdims=True) * 2.0
    return a + b + c


def fft_dom_hz(sig, dt=0.02) -> float:
    x = np.asarray(sig, dtype=np.float64)
    x = x - x.mean()
    if len(x) < 16 or float(np.std(x)) < 1e-6:
        return 0.0
    freqs = np.fft.rfftfreq(len(x), d=dt)
    mag = np.abs(np.fft.rfft(x))
    mask = freqs >= 1.0
    if not mask.any():
        return 0.0
    return float(freqs[mask][int(np.argmax(mag[mask]))])


def analyze_lab_window(D, env_indices, step_lo: int, step_hi: int, j4_lo: float, dt: float = 0.02, cmd_override=None):
    """Unified turning & tracking telemetry over [step_lo, step_hi) matching Gym ppo10k_turn_analyze.py."""
    envs = list(env_indices)
    steps = D['step']
    win = (steps >= step_lo) & (steps < step_hi)

    term_full = D['terminated'][:, envs].astype(bool)
    timeout_full = D['timeout'][:, envs].astype(bool)
    fail_full = term_full & (~timeout_full)
    fails_total = int(fail_full.sum())
    fails_win = int((D['terminated'][win][:, envs].astype(bool) & (~D['timeout'][win][:, envs].astype(bool))).sum())

    hip_q = D['hip_q'][win][:, envs]           # (T, E, 4) FR, FL, RR, RL
    thigh_q = D['thigh_q'][win][:, envs]
    calf_q = D['calf_q'][win][:, envs]
    j4_q = D['j4_q'][win][:, envs]
    wq = D['wheel_q'][win][:, envs]
    wdq = D['wheel_dq'][win][:, envs]
    wt = D['wheel_target'][win][:, envs]
    wtau = D['wheel_torque'][win][:, envs]
    root_pos = D['root_pos'][win][:, envs]
    root_quat = D['root_quat'][win][:, envs]   # wxyz
    wp = D['wheel_pos_w'][win][:, envs]        # (T, E, 4, 3)
    wc = D['wheel_contact_w'][win][:, envs]    # (T, E, 4, 3)
    wc_hist = D['wheel_contact_hist_w'][win][:, envs]  # (T, E, H, 4, 3)
    lv = D['base_lin_vel_b'][win][:, envs]     # (T, E, 3)
    av = D['base_ang_vel_b'][win][:, envs]     # (T, E, 3)
    rp = D['roll_pitch_deg'][win][:, envs]     # (T, E, 2) deg
    h = D['base_rel_height'][win][:, envs]
    cmd = D['vel_command'][win][:, envs]       # (T, E, 3)
    cmd_ref = np.broadcast_to(np.asarray(cmd_override, dtype=np.float64), cmd.shape) if cmd_override is not None else cmd

    ee_h_cm = D['ee_hybrid_cm'][win][:, envs]
    ee_w_cm = D['ee_world_cm'][win][:, envs]
    ee_orn_deg = D['ee_orn_deg'][win][:, envs]
    nw_rate = float((D['non_wheel_contact_count'][win][:, envs] > 0.5).mean())

    # Wheel positions in base frame
    rel = wp - root_pos[:, :, None, :]
    relb = quat_rot_inv_wxyz(np.repeat(root_quat[:, :, None, :], 4, axis=2), rel)
    wheel_pos_base = {
        LEGS[i]: [round(float(relb[..., i, c].mean()), 4) for c in range(3)]
        for i in range(4)
    }

    # Instantaneous Fz (matching Gym contact sensor convention) AND history max-norm (matching upstream eval_stage.py)
    fz = wc[..., 2]
    fz_mean = [round(float(fz[..., i].mean()), 2) for i in range(4)]
    fz_lt_1n = [round(float((fz[..., i] < 1.0).mean()), 4) for i in range(4)]
    hist_contact = np.linalg.norm(wc_hist, axis=-1).max(axis=2) > 1.0  # (T, E, 4)
    hist_contact_frac = [round(float(hist_contact[..., i].mean()), 4) for i in range(4)]
    fz_max = float(fz.max())
    front_load_n = float(fz[..., 0].mean() + fz[..., 1].mean())
    rear_load_n = float(fz[..., 2].mean() + fz[..., 3].mean())
    tot_load = front_load_n + rear_load_n + 1e-9
    fz_fft_hz = [round(float(np.mean([fft_dom_hz(fz[:, e, i], dt=dt) for e in range(len(envs))])), 2) for i in range(4)]

    # Wheel flips, parked rotation, XY path (excluding reset intervals)
    sign_flips = ((np.diff(np.sign(wdq), axis=0) != 0).sum(axis=0).mean(axis=0))
    zero_cross = (((wdq[:-1] * wdq[1:]) < 0.0).sum(axis=0).mean(axis=0))

    valid = ~(D['terminated'][win][:, envs][:-1].astype(bool) | D['timeout'][win][:, envs][:-1].astype(bool))
    d_ang = np.diff(wq, axis=0)
    cum_wheel_rot_deg = float(np.degrees((np.abs(d_ang) * valid[:, :, None]).sum(axis=0).mean()))
    diff_dq_abs_mean = float((np.abs(d_ang) * valid[:, :, None]).sum() / max(int(valid.sum()) * 4, 1) / dt)
    d_xy = np.linalg.norm(np.diff(root_pos[:, :, :2], axis=0), axis=-1)
    xy_path_mm = float((d_xy * valid).sum(axis=0).mean() * 1000.0)

    # Kinematic no-slip wheel speeds & lateral scrub at wheel centers
    vx_w = lv[:, :, None, 0] - av[:, :, None, 2] * relb[..., 1]
    vy_w = lv[:, :, None, 1] + av[:, :, None, 2] * relb[..., 0]
    kin_dq = vx_w / WHEEL_RADIUS_M
    lat_scrub_abs = [round(float(np.abs(vy_w[..., i]).mean()), 4) for i in range(4)]
    kin_dq_mean = [round(float(kin_dq[..., i].mean()), 3) for i in range(4)]

    wz_mean = float(av[..., 2].mean())
    vx_mean = float(lv[..., 0].mean())
    vy_mean = float(lv[..., 1].mean())
    icr_base = [round(-vy_mean / wz_mean, 4), round(vx_mean / wz_mean, 4)] if abs(wz_mean) > 0.05 else None

    hip_mirror_front_deg = float(np.degrees(np.abs(hip_q[..., 0] + hip_q[..., 1]).mean()))
    hip_mirror_rear_deg = float(np.degrees(np.abs(hip_q[..., 2] + hip_q[..., 3]).mean()))
    thigh_fr_fl_diff = float((thigh_q[..., 0] - thigh_q[..., 1]).mean())
    thigh_rr_rl_diff = float((thigh_q[..., 2] - thigh_q[..., 3]).mean())
    calf_fr_fl_diff = float((calf_q[..., 0] - calf_q[..., 1]).mean())
    calf_rr_rl_diff = float((calf_q[..., 2] - calf_q[..., 3]).mean())
    j4_sat_rate = float((j4_q <= j4_lo + 0.02).mean())

    return {
        'frames': int(hip_q.shape[0]),
        'num_envs': len(envs),
        'fails_full_ep': fails_total,
        'fails_window': fails_win,
        'ee_hybrid_cm': round(float(ee_h_cm.mean()), 3),
        'ee_hybrid_p95_cm': round(float(np.percentile(ee_h_cm, 95)), 3),
        'ee_world_cm': round(float(ee_w_cm.mean()), 3),
        'ee_orn_deg': round(float(ee_orn_deg.mean()), 3),
        'ee_orn_p95_deg': round(float(np.percentile(ee_orn_deg, 95)), 3),
        'non_wheel_contact_rate': round(nw_rate, 5),
        'height_m': round(float(h.mean()), 4),
        'roll_deg': round(float(rp[..., 0].mean()), 2),
        'pitch_deg': round(float(rp[..., 1].mean()), 2),
        'vx_mean': round(vx_mean, 4),
        'vy_mean': round(vy_mean, 4),
        'wz_mean': round(wz_mean, 4),
        'vx_rmse': round(float(np.sqrt(np.mean((lv[..., 0] - cmd_ref[..., 0]) ** 2))), 4),
        'vy_rmse': round(float(np.sqrt(np.mean((lv[..., 1] - cmd_ref[..., 1]) ** 2))), 4),
        'wz_rmse': round(float(np.sqrt(np.mean((av[..., 2] - cmd_ref[..., 2]) ** 2))), 4),
        'front_load_N': round(front_load_n, 2),
        'rear_load_N': round(rear_load_n, 2),
        'front_load_pct': round(100.0 * front_load_n / tot_load, 2),
        'rear_load_pct': round(100.0 * rear_load_n / tot_load, 2),
        'fz_mean_FR_FL_RR_RL': fz_mean,
        'fz_lt_1N_frac_FR_FL_RR_RL': fz_lt_1n,
        'hist_contact_gt_1N_frac_FR_FL_RR_RL': hist_contact_frac,
        'fz_max_N': round(fz_max, 2),
        'fz_fft_hz_FR_FL_RR_RL': fz_fft_hz,
        'lat_scrub_m_s_FR_FL_RR_RL': lat_scrub_abs,
        'icr_base_xy_m': icr_base,
        'wheel_pos_base_m': wheel_pos_base,
        'wheel_target_mean_FR_FL_RR_RL': [round(float(wt[..., i].mean()), 3) for i in range(4)],
        'wheel_target_abs_mean': round(float(np.abs(wt).mean()), 4),
        'wheel_dq_mean_FR_FL_RR_RL': [round(float(wdq[..., i].mean()), 3) for i in range(4)],
        'wheel_dq_std_FR_FL_RR_RL': [round(float(wdq[..., i].std()), 3) for i in range(4)],
        'wheel_dq_abs_mean': round(float(np.abs(wdq).mean()), 4),
        'wheel_diff_dq_abs_mean': round(diff_dq_abs_mean, 5),
        'wheel_kin_req_dq_FR_FL_RR_RL': kin_dq_mean,
        'wheel_sign_flips_FR_FL_RR_RL': [round(float(v), 2) for v in sign_flips],
        'wheel_zero_cross_FR_FL_RR_RL': [round(float(v), 2) for v in zero_cross],
        'wheel_tau_mean_FR_FL_RR_RL': [round(float(wtau[..., i].mean()), 3) for i in range(4)],
        'wheel_tau_abs_mean_FR_FL_RR_RL': [round(float(np.abs(wtau[..., i]).mean()), 3) for i in range(4)],
        'wheel_tau_max_FR_FL_RR_RL': [round(float(np.abs(wtau[..., i]).max()), 2) for i in range(4)],
        'cum_wheel_rot_deg': round(cum_wheel_rot_deg, 3),
        'xy_path_mm': round(xy_path_mm, 3),
        'hip_q_mean_FR_FL_RR_RL': [round(float(hip_q[..., i].mean()), 4) for i in range(4)],
        'hip_q_deg_FR_FL_RR_RL': [round(float(np.degrees(hip_q[..., i].mean())), 2) for i in range(4)],
        'hip_mirror_front_rear_deg': [round(hip_mirror_front_deg, 2), round(hip_mirror_rear_deg, 2)],
        'thigh_q_mean_FR_FL_RR_RL': [round(float(thigh_q[..., i].mean()), 4) for i in range(4)],
        'calf_q_mean_FR_FL_RR_RL': [round(float(calf_q[..., i].mean()), 4) for i in range(4)],
        'thigh_diff_FR_minus_FL_rad': round(thigh_fr_fl_diff, 4),
        'thigh_diff_RR_minus_RL_rad': round(thigh_rr_rl_diff, 4),
        'calf_diff_FR_minus_FL_rad': round(calf_fr_fl_diff, 4),
        'calf_diff_RR_minus_RL_rad': round(calf_rr_rl_diff, 4),
        'joint4_lower_sat_frac': round(j4_sat_rate, 4),
    }
