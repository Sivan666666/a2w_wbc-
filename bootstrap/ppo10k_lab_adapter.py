#!/usr/bin/env python3
"""Pure data-reordering Lab->Gym adapter for Precision PPO10K + CPU-only parity & static mapping tests."""
import argparse
import hashlib
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from collections import deque
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

PLAN_ID = 'a2wz1-ppo10k-gym-replay-diag-20261203'
DELIVERY_ID = 'a2wz1-ppo10k-gym-replay-diag-20261203'
RUN_PREFIX = 'a2wz1-ppo10k-diag'
BASE_COMMIT = 'e8c93004ce924308ac4693e8d04bf95ff6dc05d0'
PPO10K_EXPECTED_SHA256 = '15f1d7c295d42ee12d75e1a7c241612c2a73471000da1beb3bc4a22a083fe87c'

# Exact IsaacLab Precision PPO10K ordering (from a2w_deploy/policy.py)
LAB_LEGS = tuple(
    f'{leg}_{part}_joint'
    for leg in ('FR', 'FL', 'RR', 'RL')
    for part in ('hip', 'thigh', 'calf')
)
LAB_ARMS = tuple(f'joint{i}' for i in range(1, 7))
LAB_WHEELS = tuple(f'{leg}_wheel_joint' for leg in ('FR', 'FL', 'RR', 'RL'))
LAB_POS_JOINTS = LAB_LEGS + LAB_ARMS
LAB_JOINTS = LAB_POS_JOINTS + LAB_WHEELS
LAB_DEFAULT_Q = np.array([0.0, 0.8, -1.5] * 4 + [0.0] * 10, dtype=np.float32)

# Single-frame 78D observation terms in both Lab and Gym
OBS_TERMS = (
    ('base_ang_vel', 0, 3),
    ('projected_gravity', 3, 6),
    ('joint_pos', 6, 24),
    ('joint_vel', 24, 46),
    ('actions', 46, 68),
    ('velocity_commands', 68, 71),
    ('pos_commands', 71, 78),
)
FRAME_STACK = 3
SINGLE_OBS_DIM = 78
TOTAL_OBS_DIM = SINGLE_OBS_DIM * FRAME_STACK  # 234


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def build_joint_maps(gym_active_joints):
    """Build explicit name-based index permutations between Gym active joints and Lab joints."""
    gym_list = list(gym_active_joints)
    assert len(gym_list) == 22, f'Expected 22 active joints, got {len(gym_list)}'
    assert set(gym_list) == set(LAB_JOINTS), f'Joint set mismatch: {set(gym_list) ^ set(LAB_JOINTS)}'
    gym_pos_list = gym_list[:18]
    assert set(gym_pos_list) == set(LAB_POS_JOINTS), 'First 18 active joints must be 12 leg + 6 arm position joints'

    # lab_from_gym_22[i_lab] = index in gym_list
    lab_from_gym_22 = [gym_list.index(name) for name in LAB_JOINTS]
    # lab_from_gym_18[i_lab] = index in gym_pos_list
    lab_from_gym_18 = [gym_pos_list.index(name) for name in LAB_POS_JOINTS]
    # gym_from_lab_22[i_gym] = index in LAB_JOINTS
    gym_from_lab_22 = [LAB_JOINTS.index(name) for name in gym_list]
    return lab_from_gym_18, lab_from_gym_22, gym_from_lab_22


def build_gym234_to_lab234_index(gym_active_joints=LAB_JOINTS):
    """Build exact 234-element index vector mapping Gym frame-major xyzw obs -> Lab term-major wxyz obs.

    Gym actor_obs layout (N, 234) = flatten(N, 3, 78), oldest frame t-2 at f=0, newest t at f=2:
      per frame (78D):
        [0:3]   ang_vel * 0.2
        [3:6]   projected_gravity
        [6:24]  q_rel (18 pos joints in gym_active_joints[:18])
        [24:46] dq * 0.05 (22 active joints in gym_active_joints)
        [46:68] last_action (22 active joints in gym_active_joints)
        [68:71] velocity_commands [vx, vy, wz]
        [71:78] pos_commands [x_l0, y_l0, z_w, qx, qy, qz, qw] (xyzw, qw>=0)

    Lab actor_obs layout (N, 234) = term-major, each term stacked [t-2, t-1, t]:
      [0:9]     ang_vel * 0.2 (3x3)
      [9:18]    projected_gravity (3x3)
      [18:72]   q_rel in LAB_POS_JOINTS (3x18)
      [72:138]  dq * 0.05 in LAB_JOINTS (3x22)
      [138:204] last_action in LAB_JOINTS (3x22)
      [204:213] velocity_commands (3x3)
      [213:234] pos_commands [x_l0, y_l0, z_w, qw, qx, qy, qz] (wxyz, qw>=0) (3x7)
    """
    lab_from_gym_18, lab_from_gym_22, _ = build_joint_maps(gym_active_joints)

    # Local within-frame (78D) indices in Lab convention for each term
    term_local_idx = {
        'base_ang_vel': [0, 1, 2],
        'projected_gravity': [3, 4, 5],
        'joint_pos': [6 + i for i in lab_from_gym_18],
        'joint_vel': [24 + i for i in lab_from_gym_22],
        'actions': [46 + i for i in lab_from_gym_22],
        'velocity_commands': [68, 69, 70],
        # Gym [71,72,73, 74(qx),75(qy),76(qz),77(qw)] -> Lab [x,y,z, qw,qx,qy,qz]
        'pos_commands': [71, 72, 73, 77, 74, 75, 76],
    }

    perm = []
    for term_name, start, end in OBS_TERMS:
        local = term_local_idx[term_name]
        assert len(local) == (end - start), (term_name, len(local), end - start)
        for f in range(FRAME_STACK):  # oldest t-2 (0) -> t-1 (1) -> newest t (2)
            base = f * SINGLE_OBS_DIM
            perm.extend(base + idx for idx in local)

    assert len(perm) == TOTAL_OBS_DIM
    assert sorted(perm) == list(range(TOTAL_OBS_DIM)), 'Mapping must be a bijection over 234 dims'
    return perm


def action_targets_lab(action_lab: np.ndarray):
    """Exact copy of a2w_deploy/policy.py action_targets(action)."""
    a = np.asarray(action_lab, dtype=np.float32)
    q = LAB_DEFAULT_Q.copy()
    dq = np.zeros(22, dtype=np.float32)
    q[:18] = np.clip(LAB_DEFAULT_Q[:18] + 0.25 * a[:18], -10.0, 10.0)
    dq[18:] = np.clip(5.0 * a[18:], -100.0, 100.0)
    return q, dq


def load_ppo10k_actor_mlp(checkpoint_path: Path, device='cpu'):
    """Load exact deterministic Precision PPO10K actor MLP from model_10000.pt (zero architecture edits)."""
    import torch
    from torch import nn

    ckpt = torch.load(str(checkpoint_path), map_location='cpu')
    assert 'actor_state_dict' in ckpt, f'Missing actor_state_dict in {checkpoint_path}'
    source = ckpt['actor_state_dict']
    # Python 3.8 compatible prefix stripping (no str.removeprefix)
    mlp_state = {k[len('mlp.'):]: v for k, v in source.items() if k.startswith('mlp.')}
    expected_keys = {'0.weight', '0.bias', '2.weight', '2.bias', '4.weight', '4.bias', '6.weight', '6.bias'}
    assert set(mlp_state.keys()) == expected_keys, f'Unexpected actor MLP keys: {sorted(mlp_state.keys())}'

    model = nn.Sequential(
        nn.Linear(234, 512),
        nn.ELU(),
        nn.Linear(512, 256),
        nn.ELU(),
        nn.Linear(256, 128),
        nn.ELU(),
        nn.Linear(128, 22),
    ).eval()
    model.load_state_dict(mlp_state, strict=True)
    model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    meta = {
        'checkpoint_path': str(checkpoint_path),
        'checkpoint_sha256': sha256_file(checkpoint_path),
        'checkpoint_iter': ckpt.get('iter'),
        'actor_state_keys': list(source.keys()),
        'obs_normalizer': 'Identity',
    }
    return model, meta


class LabToGymPPO10KPolicy:
    """Pure data-reordering Lab->Gym wrapper around unmodified Precision PPO10K actor."""

    def __init__(self, checkpoint_path: Path, gym_active_joints=LAB_JOINTS, device='cpu'):
        import torch

        self.device = torch.device(device)
        self.gym_active_joints = tuple(gym_active_joints)
        self.model, self.meta = load_ppo10k_actor_mlp(Path(checkpoint_path), device=self.device)
        _, _, gym_from_lab_22 = build_joint_maps(self.gym_active_joints)
        perm_obs = build_gym234_to_lab234_index(self.gym_active_joints)
        self.obs_perm = torch.tensor(perm_obs, dtype=torch.long, device=self.device)
        self.act_perm_gym_from_lab = torch.tensor(gym_from_lab_22, dtype=torch.long, device=self.device)
        self.identity_joint_order = (self.gym_active_joints == LAB_JOINTS)

    def adapt_obs(self, gym_actor_obs):
        """Reorder (N, 234) Gym frame-major xyzw actor obs -> (N, 234) Lab term-major wxyz actor obs."""
        return gym_actor_obs.index_select(1, self.obs_perm)

    def adapt_action(self, lab_action):
        """Reorder (N, 22) Lab action -> (N, 22) Gym active-joint action."""
        if self.identity_joint_order:
            return lab_action
        return lab_action.index_select(1, self.act_perm_gym_from_lab)

    def __call__(self, obs):
        import torch

        actor_obs = obs['actor_obs'] if isinstance(obs, dict) else obs
        lab_obs = self.adapt_obs(actor_obs)
        with torch.no_grad():
            lab_act = self.model(lab_obs)
        return self.adapt_action(lab_act)

    def param_sha256(self) -> str:
        h = hashlib.sha256()
        for k, v in sorted(self.model.state_dict().items()):
            h.update(k.encode('utf-8'))
            h.update(v.detach().cpu().numpy().tobytes())
        return h.hexdigest()


def make_wheel_variant_urdf(src_urdf: Path, variant: str, out_urdf: Path) -> Path:
    """Create temporary probe URDF with absolute mesh paths and verified wheel collision geometry.

    Supported variants:
      - 'cyl50': original 50.16 mm cylinder (radius=0.094861, length=0.050160)
      - 'cyl20': narrow 20.00 mm cylinder (radius=0.094861, length=0.020000)
      - 'mesh_link4': upstream Link4.STL mesh collision (matches a2wz1_wbc.training.urdf)
    """
    text = src_urdf.read_text(encoding='utf-8')
    mesh_dir = (src_urdf.parent / '../meshes').resolve()
    text = text.replace('../meshes/', str(mesh_dir) + '/')

    if variant == 'cyl50':
        pass
    elif variant == 'cyl20':
        pattern = re.compile(
            r'<cylinder\s+(?:radius="0\.094861"\s+length="0\.050160"|length="0\.050160"\s+radius="0\.094861")\s*/>'
        )
        text, count = pattern.subn('<cylinder radius="0.094861" length="0.020000" />', text)
        assert count == 4, f'Expected 4 wheel cylinder replacements for cyl20, got {count}'
        assert 'length="0.050160"' not in text
    elif variant == 'mesh_link4':
        wheel_meshes = {
            'FL_wheel': str(mesh_dir / 'left_front_Link4.STL'),
            'RL_wheel': str(mesh_dir / 'left_hind_Link4.STL'),
            'FR_wheel': str(mesh_dir / 'right_front_Link4.STL'),
            'RR_wheel': str(mesh_dir / 'right_hind_Link4.STL'),
        }
        root = ET.fromstring(text)
        replaced = 0
        for link in root.findall('link'):
            name = link.attrib.get('name', '')
            if name in wheel_meshes:
                assert Path(wheel_meshes[name]).is_file(), f'Missing STL: {wheel_meshes[name]}'
                cols = link.findall('collision')
                assert len(cols) == 1, f'Expected 1 collision on {name}, got {len(cols)}'
                col = cols[0]
                col.clear()
                orig = ET.SubElement(col, 'origin')
                orig.set('xyz', '0 0 0')
                orig.set('rpy', '0 0 0')
                geom = ET.SubElement(col, 'geometry')
                mesh = ET.SubElement(geom, 'mesh')
                mesh.set('filename', wheel_meshes[name])
                replaced += 1
        assert replaced == 4, f'Expected 4 wheel mesh replacements, got {replaced}'
        text = ET.tostring(root, encoding='unicode')
        assert 'length="0.050160"' not in text
    else:
        raise ValueError(f'Unknown wheel variant: {variant}')

    out_urdf.parent.mkdir(parents=True, exist_ok=True)
    out_urdf.write_text(text, encoding='utf-8')

    # Re-parse written URDF to verify geometry strictly took effect
    parsed = ET.parse(out_urdf).getroot()
    for wname in ('FL_wheel', 'RL_wheel', 'FR_wheel', 'RR_wheel'):
        col = parsed.find(f"link[@name='{wname}']/collision")
        assert col is not None, f'Missing collision on {wname}'
        if variant == 'cyl50':
            cyl = col.find('geometry/cylinder')
            assert cyl is not None and abs(float(cyl.attrib['length']) - 0.05016) < 1e-6
        elif variant == 'cyl20':
            cyl = col.find('geometry/cylinder')
            assert cyl is not None and abs(float(cyl.attrib['length']) - 0.020) < 1e-6
        elif variant == 'mesh_link4':
            mesh = col.find('geometry/mesh')
            assert mesh is not None and mesh.attrib['filename'].endswith('Link4.STL')
            assert Path(mesh.attrib['filename']).is_file()
    return out_urdf


def _quat_rotate_inverse_xyzw(q_xyzw: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Exact NumPy equivalent of Isaac Gym quat_rotate_inverse(q_xyzw, v)."""
    x, y, z, w = q_xyzw
    qv = np.array([x, y, z], dtype=np.float64)
    v64 = np.asarray(v, dtype=np.float64)
    a = v64 * (2.0 * w * w - 1.0)
    b = np.cross(qv, v64) * w * 2.0
    c = qv * float(np.dot(qv, v64)) * 2.0
    return (a - b + c).astype(np.float32)


def run_static_adapter_tests(checkpoint_path: Path, parity_npz_path: Path, urdf_path: Path, tmp_dir: Path):
    """Pure CPU static verification of adapter, weights, parity_npz, URDF visual fix, and wheel generators."""
    assert os.environ.get('CUDA_VISIBLE_DEVICES', None) == '', 'CPU preflight requires CUDA_VISIBLE_DEVICES=""'
    assert 'UNIFP_GPU_UUID' not in os.environ, 'CPU preflight requires unset UNIFP_GPU_UUID'
    import isaacgym  # noqa: F401
    import torch
    from scipy.spatial.transform import Rotation
    from legged_gym.envs.a2w.hipa_turn_config import SOURCE_ACTIVE_JOINTS, SOURCE_DEFAULTS

    assert not torch.cuda.is_initialized(), 'CPU preflight must not initialize CUDA'

    ckpt_sha = sha256_file(checkpoint_path)
    assert ckpt_sha == PPO10K_EXPECTED_SHA256, f'PPO10K SHA256 mismatch: {ckpt_sha} != {PPO10K_EXPECTED_SHA256}'

    # 1. Verify checkpoint weights against verification/actor_parity.npz
    policy = LabToGymPPO10KPolicy(checkpoint_path, gym_active_joints=SOURCE_ACTIVE_JOINTS, device='cpu')
    samples = np.load(str(parity_npz_path))
    obs_ref = samples['observations'].astype(np.float32)
    act_ref = samples['actions'].astype(np.float32)
    with torch.no_grad():
        act_got = policy.model(torch.from_numpy(obs_ref)).numpy()
    diff = np.abs(act_got - act_ref)
    max_abs_err = float(diff.max())
    mean_abs_err = float(diff.mean())
    np.testing.assert_allclose(act_got, act_ref, atol=1e-4, rtol=1e-5)

    # 2. Verify Gym SOURCE_ACTIVE_JOINTS and SOURCE_DEFAULTS match Lab exact order/values
    assert tuple(SOURCE_ACTIVE_JOINTS) == LAB_JOINTS
    gym_defaults = np.array([SOURCE_DEFAULTS[j] for j in SOURCE_ACTIVE_JOINTS], dtype=np.float32)
    np.testing.assert_array_equal(gym_defaults, LAB_DEFAULT_Q)

    # 3. Term-by-term multi-step observation mapping test (reference Lab Observation.build vs Gym->Lab adapter)
    rng = np.random.default_rng(20261203)
    # Test BOTH identity joint order AND an intentionally scrambled Gym joint order (18 pos + 4 wheels)
    scrambled_pos = list(LAB_POS_JOINTS[::-1])
    scrambled_whl = list(LAB_WHEELS[::-1])
    scrambled_gym_joints = tuple(scrambled_pos + scrambled_whl)

    mapping_results = {}
    for case_name, gym_joints in (('source_active_order', SOURCE_ACTIVE_JOINTS), ('scrambled_order', scrambled_gym_joints)):
        adapter = LabToGymPPO10KPolicy(checkpoint_path, gym_active_joints=gym_joints, device='cpu')
        gym_idx_of_lab = [gym_joints.index(j) for j in LAB_JOINTS]
        lab_idx_of_gym = [LAB_JOINTS.index(j) for j in gym_joints]

        # Exact Lab reference Observation.build (verbatim logic from a2w_deploy/policy.py)
        lab_hist = None
        gym_hist = np.zeros((1, FRAME_STACK, SINGLE_OBS_DIM), dtype=np.float32)
        prev_act_lab = np.zeros(22, dtype=np.float32)
        prev_act_gym = np.zeros(22, dtype=np.float32)
        max_obs_diff = 0.0
        max_act_diff = 0.0
        max_grav_diff = 0.0

        for step in range(6):
            if step == 4:
                # Test reset repetition mid-trajectory
                lab_hist = None
                prev_act_lab[:] = 0.0
                prev_act_gym[:] = 0.0

            gyro = rng.uniform(-2.0, 2.0, size=3).astype(np.float32)
            # Random non-trivial orientation quaternion (canonical w >= 0)
            q_xyzw = Rotation.random(random_state=rng).as_quat().astype(np.float32)
            if q_xyzw[3] < 0:
                q_xyzw = -q_xyzw
            q_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float32)

            # Gravity check: scipy Rotation.inv().apply([0,0,-1]) vs Gym quat_rotate_inverse
            grav_lab = Rotation.from_quat(q_xyzw).inv().apply([0.0, 0.0, -1.0]).astype(np.float32)
            grav_gym = _quat_rotate_inverse_xyzw(q_xyzw, np.array([0.0, 0.0, -1.0], dtype=np.float32))
            max_grav_diff = max(max_grav_diff, float(np.abs(grav_lab - grav_gym).max()))

            q_lab = rng.uniform(-1.2, 1.2, size=22).astype(np.float32)
            dq_lab = rng.uniform(-10.0, 10.0, size=22).astype(np.float32)
            vel_cmd = rng.uniform(-0.8, 0.8, size=3).astype(np.float32)
            ee_pos = rng.uniform([0.2, -0.3, 0.2], [0.8, 0.3, 0.9]).astype(np.float32)
            ee_q_xyzw = Rotation.random(random_state=rng).as_quat().astype(np.float32)
            if ee_q_xyzw[3] < 0:
                ee_q_xyzw = -ee_q_xyzw
            ee_q_wxyz = np.array([ee_q_xyzw[3], ee_q_xyzw[0], ee_q_xyzw[1], ee_q_xyzw[2]], dtype=np.float32)

            # Lab reference term-major build
            ee_lab = np.concatenate([ee_pos, ee_q_wxyz])
            terms = [
                gyro * 0.2,
                grav_lab,
                q_lab[:18] - LAB_DEFAULT_Q[:18],
                dq_lab * 0.05,
                prev_act_lab.copy(),
                vel_cmd,
                ee_lab,
            ]
            terms = [np.asarray(t, dtype=np.float32).copy() for t in terms]
            if lab_hist is None:
                lab_hist = [deque([t.copy() for _ in range(3)], maxlen=3) for t in terms]
            else:
                for h, t in zip(lab_hist, terms):
                    h.append(t)
            obs_lab_ref = np.concatenate([np.concatenate(h) for h in lab_hist]).astype(np.float32)

            # Gym frame-major build (using grav_lab so floating-point gravity matches identically, plus separate grav check)
            q_gym = q_lab[lab_idx_of_gym]
            dq_gym = dq_lab[lab_idx_of_gym]
            def_gym = LAB_DEFAULT_Q[lab_idx_of_gym]
            frame_gym = np.concatenate([
                gyro * 0.2,
                grav_lab,
                q_gym[:18] - def_gym[:18],
                dq_gym * 0.05,
                prev_act_gym,
                vel_cmd,
                ee_pos,
                ee_q_xyzw,
            ]).astype(np.float32)
            if step in (0, 4):
                gym_hist[0, :, :] = frame_gym[None, :]
            else:
                gym_hist[0, :-1, :] = gym_hist[0, 1:, :]
                gym_hist[0, -1, :] = frame_gym
            obs_gym_flat = torch.from_numpy(gym_hist.reshape(1, TOTAL_OBS_DIM))

            obs_lab_got = adapter.adapt_obs(obs_gym_flat).numpy()[0]
            max_obs_diff = max(max_obs_diff, float(np.abs(obs_lab_got - obs_lab_ref).max()))
            assert max_obs_diff == 0.0, f'{case_name} step {step} obs mismatch: {max_obs_diff}'

            # Forward through actor and compare Gym-adapted action vs Lab direct action
            with torch.no_grad():
                act_lab_ref = adapter.model(torch.from_numpy(obs_lab_ref[None])).numpy()[0]
            act_gym_got = adapter({'actor_obs': obs_gym_flat}).numpy()[0]
            act_lab_from_gym = act_gym_got[gym_idx_of_lab]
            max_act_diff = max(max_act_diff, float(np.abs(act_lab_from_gym - act_lab_ref).max()))
            assert max_act_diff == 0.0, f'{case_name} step {step} act mismatch: {max_act_diff}'

            prev_act_lab = act_lab_ref.copy()
            prev_act_gym = act_gym_got.copy()

        # 4. Action target formula parity check (q0 + 0.25a clipped [-10,10], 5a clipped [-100,100])
        test_a = rng.uniform(-50.0, 50.0, size=22).astype(np.float32)
        q_lab_t, dq_lab_t = action_targets_lab(test_a)
        q_gym_t = np.clip(LAB_DEFAULT_Q[:18] + 0.25 * test_a[:18], -10.0, 10.0)
        dq_gym_t = np.clip(5.0 * test_a[18:], -100.0, 100.0)
        target_diff = float(max(np.abs(q_lab_t[:18] - q_gym_t).max(), np.abs(dq_lab_t[18:] - dq_gym_t).max()))
        assert target_diff == 0.0

        mapping_results[case_name] = {
            'obs_234d_max_abs_diff': max_obs_diff,
            'action_22d_max_abs_diff': max_act_diff,
            'gravity_projection_max_abs_diff': max_grav_diff,
            'action_targets_max_abs_diff': target_diff,
            'passed': True,
        }

    # 5. URDF wrist visual rpy fix & wheel collision variant generator check
    urdf_root = ET.parse(urdf_path).getroot()
    wrist_visuals = {}
    for wlink in ('wrist_up_mount', 'wrist_down_mount'):
        orig = urdf_root.find(f"link[@name='{wlink}']/visual/origin")
        assert orig is not None
        rpy = [float(x) for x in orig.attrib.get('rpy', '0 0 0').split()]
        assert abs(rpy[0] - 1.5707963267948966) < 1e-6 and abs(rpy[1]) < 1e-9 and abs(rpy[2]) < 1e-9, (wlink, rpy)
        wrist_visuals[wlink] = rpy

    links = urdf_root.findall('link')
    total_mass = sum(float(l.find('inertial/mass').attrib['value']) for l in links if l.find('inertial/mass') is not None)
    assert len(links) == 32
    assert abs(total_mass - 54.616971) < 1e-4

    v_cyl20 = make_wheel_variant_urdf(urdf_path, 'cyl20', tmp_dir / 'test_cyl20.urdf')
    v_mesh = make_wheel_variant_urdf(urdf_path, 'mesh_link4', tmp_dir / 'test_mesh_link4.urdf')
    assert v_cyl20.is_file() and v_mesh.is_file()

    assert not torch.cuda.is_initialized(), 'CUDA must remain uninitialized after CPU preflight'
    return {
        'passed': True,
        'plan_id': PLAN_ID,
        'cuda_initialized': False,
        'checkpoint_sha256': ckpt_sha,
        'checkpoint_expected_sha256': PPO10K_EXPECTED_SHA256,
        'actor_parity_npz_sha256': sha256_file(parity_npz_path),
        'actor_parity_frames': int(len(obs_ref)),
        'actor_parity_max_abs_err': max_abs_err,
        'actor_parity_mean_abs_err': mean_abs_err,
        'actor_param_sha256': policy.param_sha256(),
        'mapping_tests': mapping_results,
        'urdf_checks': {
            'urdf': str(urdf_path),
            'links': len(links),
            'total_mass_kg': round(total_mass, 6),
            'wrist_visual_rpy': wrist_visuals,
            'cyl20_generator_verified': True,
            'mesh_link4_generator_verified': True,
        },
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--parity-npz', required=True)
    p.add_argument('--out-json', required=True)
    p.add_argument('--tmp-dir', default='/data/zyf/unifp/tmp/ppo10k_preflight')
    args = p.parse_args()

    urdf = (CODE / 'resources/robots/a2wz1/urdf/a2wz1_hipa_turn.urdf').resolve()
    res = run_static_adapter_tests(Path(args.checkpoint), Path(args.parity_npz), urdf, Path(args.tmp_dir))
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
