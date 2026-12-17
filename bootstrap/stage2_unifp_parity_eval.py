#!/usr/bin/env python3
"""Zero-training wheel-legged UniFP-parity evaluator (Suite A: 64x3000 noisy full-DR; Suite B: 28-regime 3-axis force spectrum)."""
# IMPORTANT: import isaacgym before torch!
import isaacgym
import legged_gym.envs  # noqa: F401
from isaacgym import gymapi
from isaacgym.torch_utils import quat_apply, quat_from_euler_xyz

import hashlib
import json
import math
import os
import random
import signal
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from bootstrap.eval_metrics import load_chunks, offset_target, summarize, validate_raw
from bootstrap.full_task_utils import finite_tree
from bootstrap.isaaclab_bringup_common import sha256_file, write_json
from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.b2_gym_learn.rsl_rl_stage2 import Stage2Runner
from legged_gym.b2_gym_learn.rsl_rl_stage3a import Stage3AFrozenRunner
from legged_gym.b2_gym_learn.rsl_rl_stage3b import Stage3BFrozenRunner
from legged_gym.b2_gym_learn.rsl_rl_stage4 import Stage4DualModeRunner
from legged_gym.envs.a2w.stage3a_fphys_config import A2WStage3aFphysCfg, A2WStage3aFphysTrainCfg
from legged_gym.envs.a2w.stage3a_fphys_task import A2WStage3aFphysTask
from legged_gym.envs.a2w.stage3b_fphys_denoise_config import (
    A2WStage3bFphysDenoiseCfg,
    A2WStage3bFphysDenoiseTrainCfg,
)
from legged_gym.envs.a2w.stage3b_fphys_denoise_task import A2WStage3bFphysDenoiseTask
from legged_gym.envs.a2w.stage4_smooth_turn_config import STAGE4_ARMS
from legged_gym.envs.a2w.stage4p1_wheel_polish_config import (
    A2WStage4p1WheelPolishCfg,
    A2WStage4p1WheelPolishTrainCfg,
)
from legged_gym.envs.a2w.stage4p1_wheel_polish_task import A2WStage4p1WheelPolishTask
from legged_gym.envs.a2w.stage4p2_arm_buzz_config import (
    A2WStage4p2ArmBuzzPolishCfg,
    A2WStage4p2ArmBuzzPolishTrainCfg,
)
from legged_gym.envs.a2w.stage4p2_arm_buzz_task import A2WStage4p2ArmBuzzPolishTask
from legged_gym.envs.a2w.stage2_force_config import A2WStage2ForceCfg, A2WStage2ForceTrainCfg
from legged_gym.envs.a2w.stage2_force_task import A2WStage2ForceTask
from legged_gym.envs.a2w.stage2p1_force_config import A2WStage2p1ForceCfg, A2WStage2p1ForceTrainCfg
from legged_gym.envs.a2w.stage2p1_force_task import A2WStage2p1ForceTask
from legged_gym.envs.a2w.stage2p2_force_config import A2WStage2p2ForceCfg, A2WStage2p2ForceTrainCfg
from legged_gym.envs.a2w.stage2p2_force_task import A2WStage2p2ForceTask
from legged_gym.envs.a2w.stage2_clean60n_config import A2WStage2Clean60nCfg, A2WStage2Clean60nTrainCfg
from legged_gym.envs.a2w.stage2_clean60n_h043_config import A2WStage2Clean60nH043Cfg, A2WStage2Clean60nH043TrainCfg
from legged_gym.envs.a2w.stage2_clean60n_h043_kd15_config import (
    A2WStage2Clean60nH043Kd15Cfg,
    A2WStage2Clean60nH043Kd15TrainCfg,
)
from legged_gym.envs.a2w.stage2_clean60n_h043_kd15_polish_config import (
    A2WStage2Clean60nH043Kd15PolishCfg,
    A2WStage2Clean60nH043Kd15PolishTrainCfg,
)
from legged_gym.envs.a2w.stage2_clean60n_task import A2WStage2Clean60nTask
from legged_gym.utils import class_to_dict

PLAN_ID = 'a2wz1-stage2-unifp-parity-eval-20261205'
EXPECTED_CKPT_SHA256 = '2b7bdbb064fe966f93f5664ac962f24de07abbdda21e53b1c044a6ca2737e75d'
EXPECTED_CKPT_BYTES = 18879374
KP_NOMINAL = 200.0
FORCE_SCALE = 0.02
VEL_SCALE = 2.0


def _seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _tensor_hashes(state_dict):
    out = {}
    for k in sorted(state_dict.keys()):
        t = state_dict[k]
        if torch.is_tensor(t):
            arr = t.detach().cpu().contiguous().numpy()
            out[k] = {
                'shape': list(arr.shape),
                'dtype': str(arr.dtype),
                'sha256': hashlib.sha256(arr.tobytes()).hexdigest(),
            }
    return out


def _quat_xyzw_to_yaw_quat_np(q_xyzw):
    q = np.asarray(q_xyzw, dtype=np.float64)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    half = 0.5 * yaw
    out = np.zeros_like(q, dtype=np.float32)
    out[..., 2] = np.sin(half).astype(np.float32)
    out[..., 3] = np.cos(half).astype(np.float32)
    return out


def _vec_stats_np(err, mask):
    x = np.asarray(err, dtype=np.float64)[mask]
    if len(x) == 0:
        return {'n': 0, 'mean_l2': None, 'vector_rmse': None, 'axis_rmse': None, 'axis_bias': None, 'axis_mae': None}
    sq = np.sum(x * x, axis=-1)
    return {
        'n': int(len(x)),
        'mean_l2': float(np.sqrt(sq).mean()),
        'vector_rmse': float(np.sqrt(sq.mean())),
        'axis_rmse': np.sqrt((x * x).mean(axis=0)).tolist(),
        'axis_bias': x.mean(axis=0).tolist(),
        'axis_mae': np.abs(x).mean(axis=0).tolist(),
    }


def _build_env_and_policy(num_envs, seed, ckpt_path, dr_mode, add_noise, teleop_mode):
    _seed_all(seed)
    task_ver = os.environ.get('UNIFP_TASK_VERSION', 'stage2').strip()
    if task_ver == 'stage4p2_arm_buzz':
        cfg = A2WStage4p2ArmBuzzPolishCfg()
        task_cls = A2WStage4p2ArmBuzzPolishTask
        train_cfg = A2WStage4p2ArmBuzzPolishTrainCfg()
    elif task_ver == 'stage4p1_wheel_polish':
        cfg = A2WStage4p1WheelPolishCfg()
        task_cls = A2WStage4p1WheelPolishTask
        train_cfg = A2WStage4p1WheelPolishTrainCfg()
    elif task_ver in ('stage4_arm_a', 'stage4_arm_b'):
        arm_key = 'arm_a' if task_ver == 'stage4_arm_a' else 'arm_b'
        cfg = STAGE4_ARMS[arm_key]['cfg_cls']()
        task_cls = A2WStage3bFphysDenoiseTask
        train_cfg = STAGE4_ARMS[arm_key]['train_cls']()
    elif task_ver == 'stage3b_fphys_denoise':
        cfg = A2WStage3bFphysDenoiseCfg()
        task_cls = A2WStage3bFphysDenoiseTask
        train_cfg = A2WStage3bFphysDenoiseTrainCfg()
    elif task_ver == 'stage3a_fphys':
        cfg = A2WStage3aFphysCfg()
        task_cls = A2WStage3aFphysTask
        train_cfg = A2WStage3aFphysTrainCfg()
    elif task_ver == 'stage2_clean60n_h043_kd15_polish':
        cfg = A2WStage2Clean60nH043Kd15PolishCfg()
        task_cls = A2WStage2Clean60nTask
        train_cfg = A2WStage2Clean60nH043Kd15PolishTrainCfg()
    elif task_ver == 'stage2_clean60n_h043_kd15':
        cfg = A2WStage2Clean60nH043Kd15Cfg()
        task_cls = A2WStage2Clean60nTask
        train_cfg = A2WStage2Clean60nH043Kd15TrainCfg()
    elif task_ver == 'stage2_clean60n_h043':
        cfg = A2WStage2Clean60nH043Cfg()
        task_cls = A2WStage2Clean60nTask
        train_cfg = A2WStage2Clean60nH043TrainCfg()
    elif task_ver == 'stage2_clean60n':
        cfg = A2WStage2Clean60nCfg()
        task_cls = A2WStage2Clean60nTask
        train_cfg = A2WStage2Clean60nTrainCfg()
    elif task_ver == 'stage2p2':
        cfg = A2WStage2p2ForceCfg()
        task_cls = A2WStage2p2ForceTask
        train_cfg = A2WStage2p2ForceTrainCfg()
    elif task_ver == 'stage2p1':
        cfg = A2WStage2p1ForceCfg()
        task_cls = A2WStage2p1ForceTask
        train_cfg = A2WStage2p1ForceTrainCfg()
    else:
        cfg = A2WStage2ForceCfg()
        task_cls = A2WStage2ForceTask
        train_cfg = A2WStage2ForceTrainCfg()
    cfg.env.num_envs = int(num_envs)
    cfg.env.teleop_mode = bool(teleop_mode)
    cfg.env.send_timeouts = True
    cfg.seed = int(seed)
    cfg.noise.add_noise = bool(add_noise)
    cfg.domain_rand.push_robots = False
    # Wheel-legged motion: disable non-holonomic lateral strafe vy
    cfg.commands.ranges.lin_vel_y = [0.0, 0.0]
    # Fixed closed gripper alignment
    cfg.control.gripper_closed_prob = 1.0
    cfg.control.gripper_closed_rad = 0.0

    if dr_mode == 'nodr':
        cfg.domain_rand.randomize_friction = False
        cfg.domain_rand.randomize_restitution = False
        cfg.domain_rand.randomize_base_mass = False
        cfg.domain_rand.randomize_base_com = False
        cfg.domain_rand.randomize_pd_gains = False
        cfg.domain_rand.randomize_action_delay = False
        cfg.init_state.origin_perturb_range = 0.0
    elif dr_mode == 'playdr':
        cfg.domain_rand.randomize_friction = True
        cfg.domain_rand.randomize_restitution = True
        cfg.domain_rand.randomize_base_mass = True
        cfg.domain_rand.randomize_base_com = True
        cfg.domain_rand.randomize_pd_gains = True
        cfg.domain_rand.randomize_action_delay = True
        cfg.init_state.origin_perturb_range = 0.0
    elif dr_mode == 'full_stage2_dr':
        cfg.domain_rand.randomize_friction = True
        cfg.domain_rand.randomize_restitution = True
        cfg.domain_rand.randomize_base_mass = True
        cfg.domain_rand.randomize_base_com = True
        cfg.domain_rand.randomize_pd_gains = True
        cfg.domain_rand.randomize_action_delay = True
    else:
        raise ValueError('Unknown dr_mode: ' + dr_mode)

    sim_params = gymapi.SimParams()
    sim_params.dt = cfg.sim.dt
    sim_params.substeps = cfg.sim.substeps
    sim_params.up_axis = gymapi.UP_AXIS_Z
    sim_params.gravity = gymapi.Vec3(*cfg.sim.gravity)
    sim_params.use_gpu_pipeline = True
    sim_params.physx.solver_type = cfg.sim.physx.solver_type
    sim_params.physx.num_position_iterations = cfg.sim.physx.num_position_iterations
    sim_params.physx.num_velocity_iterations = cfg.sim.physx.num_velocity_iterations
    sim_params.physx.contact_offset = cfg.sim.physx.contact_offset
    sim_params.physx.rest_offset = cfg.sim.physx.rest_offset
    sim_params.physx.bounce_threshold_velocity = cfg.sim.physx.bounce_threshold_velocity
    sim_params.physx.max_depenetration_velocity = cfg.sim.physx.max_depenetration_velocity
    sim_params.physx.max_gpu_contact_pairs = cfg.sim.physx.max_gpu_contact_pairs
    sim_params.physx.default_buffer_size_multiplier = cfg.sim.physx.default_buffer_size_multiplier
    sim_params.physx.contact_collection = gymapi.ContactCollection(cfg.sim.physx.contact_collection)
    sim_params.physx.use_gpu = True

    gym = gymapi.acquire_gym()
    env = task_cls(cfg, sim_params, gymapi.SIM_PHYSX, 'cuda:0', headless=True)

    train_dict = class_to_dict(train_cfg)
    if task_ver in ('stage4p2_arm_buzz', 'stage4p1_wheel_polish', 'stage4_arm_a', 'stage4_arm_b'):
        runner = Stage4DualModeRunner(env, train_dict, mode='eval', device='cuda:0')
    elif task_ver == 'stage3b_fphys_denoise':
        runner = Stage3BFrozenRunner(env, train_dict, device='cuda:0')
    elif task_ver == 'stage3a_fphys':
        runner = Stage3AFrozenRunner(env, train_dict, device='cuda:0')
    else:
        runner = Stage2Runner(env, train_dict, device='cuda:0')

    ckpt_p = Path(ckpt_path).resolve(strict=True)
    ckpt_sha = sha256_file(ckpt_p)
    ckpt_bytes = int(ckpt_p.stat().st_size)
    if task_ver == 'stage2':
        assert ckpt_sha == EXPECTED_CKPT_SHA256 and ckpt_bytes == EXPECTED_CKPT_BYTES, (
            'STOP CONDITION: checkpoint mismatch sha=%s bytes=%d' % (ckpt_sha, ckpt_bytes)
        )
    loaded = runner.load(str(ckpt_p), load_optimizer=False, restore_rng=False)
    exp_iter = int(os.environ.get('UNIFP_EXPECTED_ITER', '5000' if task_ver == 'stage2p1' else '10000'))
    assert int(loaded.get('iter', -1)) == exp_iter, 'Expected iter %d, got %s' % (exp_iter, loaded.get('iter'))
    runner.alg.actor_critic.eval()
    runner.alg.estimator.eval()
    for p in runner.alg.actor_critic.parameters():
        p.requires_grad_(False)
    for p in runner.alg.estimator.parameters():
        p.requires_grad_(False)

    pre_hashes = {
        'checkpoint_file': str(ckpt_p),
        'checkpoint_sha256': ckpt_sha,
        'checkpoint_bytes': ckpt_bytes,
        'actor_critic': _tensor_hashes(runner.alg.actor_critic.state_dict()),
        'estimator': _tensor_hashes(runner.alg.estimator.state_dict()),
    }
    return env, runner, pre_hashes, cfg


def _verify_unchanged(runner, pre_hashes, out_path: Path):
    post_ac = _tensor_hashes(runner.alg.actor_critic.state_dict())
    post_est = _tensor_hashes(runner.alg.estimator.state_dict())
    ac_changed = [k for k in pre_hashes['actor_critic'] if pre_hashes['actor_critic'][k] != post_ac[k]]
    est_changed = [k for k in pre_hashes['estimator'] if pre_hashes['estimator'][k] != post_est[k]]
    post_file_sha = sha256_file(Path(pre_hashes['checkpoint_file']))
    ok = (not ac_changed) and (not est_changed) and (post_file_sha == pre_hashes['checkpoint_sha256'])
    payload = {
        'checkpoint_file': pre_hashes['checkpoint_file'],
        'checkpoint_sha256_before': pre_hashes['checkpoint_sha256'],
        'checkpoint_sha256_after': post_file_sha,
        'checkpoint_bytes': pre_hashes['checkpoint_bytes'],
        'actor_critic_tensor_count': len(post_ac),
        'estimator_tensor_count': len(post_est),
        'actor_critic_changed': ac_changed,
        'estimator_changed': est_changed,
        'all_unchanged': ok,
    }
    write_json(out_path, payload)
    assert ok, 'STOP CONDITION: model weights mutated during zero-training eval!'
    return payload


def run_suite_a(run_dir: Path, condition: str, seed: int, ckpt_path: str):
    num_envs = 64
    total_steps = 3000
    warmup_steps = 250
    chunk_size = 1000
    assert condition in ('noforce', 'force')

    env, runner, pre_hashes, cfg = _build_env_and_policy(
        num_envs=num_envs, seed=seed, ckpt_path=ckpt_path,
        dr_mode='full_stage2_dr', add_noise=True, teleop_mode=False,
    )
    policy = runner.get_inference_policy()

    if condition == 'noforce':
        env.force_curriculum_scale = 0.0
        if hasattr(env, 'force_axis_limit_n'):
            env.force_axis_limit_n = 0.0
            env.force_norm_limit_n = 0.0
        if hasattr(env, 'force_axis_limit_xyz_n'):
            env.force_axis_limit_xyz_n = (0.0, 0.0, 0.0)
        env.target_f_ext_world[:] = 0.0
        env.current_f_ext_world[:] = 0.0
        env.target_f_cmd_local[:] = 0.0
        env.current_f_cmd_local[:] = 0.0
    else:
        env.set_force_curriculum_for_update(10000)  # full force ceiling (40N for stage2/2p1, 100N for stage2p2)

    obs = env.reset_all_and_fill_obs()
    if condition == 'force':
        all_ids = torch.arange(num_envs, device=env.device)
        env._resample_force_targets(all_ids)
        env.update_curr_ee_goal(allow_resample=False)
        env.compute_observations()
        obs = env.get_observations()

    eff_cfg = {
        'plan_id': os.environ.get('UNIFP_PLAN_ID', PLAN_ID),
        'task_version': os.environ.get('UNIFP_TASK_VERSION', 'stage2'),
        'suite': 'suite_a_wheel_legged_random_long',
        'condition': condition,
        'seed': int(seed),
        'num_envs': num_envs,
        'total_steps': total_steps,
        'warmup_steps': warmup_steps,
        'main_samples': (total_steps - warmup_steps) * num_envs,
        'dt': float(env.dt),
        'add_noise': bool(env.add_noise),
        'dr_mode': 'full_stage2_dr',
        'push_robots': bool(cfg.domain_rand.push_robots),
        'lin_vel_x_range': list(cfg.commands.ranges.lin_vel_x),
        'lin_vel_y_range': list(cfg.commands.ranges.lin_vel_y),
        'ang_vel_yaw_range': list(cfg.commands.ranges.ang_vel_yaw),
        'wheel_legged_mixture': bool(getattr(cfg.commands, 'wheel_legged_mixture', False)),
        'force_curriculum_scale': float(env.force_curriculum_scale),
        'force_per_axis_max_n': float(cfg.commands.force_per_axis_max_n),
        'force_per_axis_max_xyz_n': list(getattr(cfg.commands, 'force_per_axis_max_xyz_n', [float(cfg.commands.force_per_axis_max_n)] * 3)),
        'force_norm_max_n': float(cfg.commands.force_norm_max_n),
        'admittance_kp_n_per_m': float(env.admittance_kp),
        'gripper_closed_prob': float(cfg.control.gripper_closed_prob),
        'gripper_closed_rad': float(cfg.control.gripper_closed_rad),
        'gpu_uuid': os.environ.get('UNIFP_GPU_UUID', ''),
    }
    write_json(run_dir / 'effective-config.json', eff_cfg)

    metric_contract = {
        'eval_metrics_module': 'bootstrap/eval_metrics.py (unmodified verbatim)',
        'warmup_steps': warmup_steps,
        'gripper_force_est_N': 'Causal alignment: estimator(proprio_history_t)[3:6]/0.02 vs applied_f_ext_local_t (base_yaw frame), threshold 1e-6 N',
        'base_force_est_N': 'Stage 2 has EE-only force and 6D estimator [v_base, F_ee] with no base-force head; base external force and pred are identically 0 (documented explicitly, not a learned head)',
        'ee_raw_m': 'Orthogonal world frame: ee_position_world_m - ee_raw_target_world_m',
        'ee_offset_m': 'UniFP orthogonal world formula: ee_raw_target_world_m + (F_ext_world + R_yaw @ F_cmd_yaw) / 200.0 (validated <1e-4 m by eval_metrics.validate_raw)',
        'ee_offset_internal_world_m': 'Stage 2 internal workspace-clamped tilted-link0 target ee_target_world_m',
        'ee_offset_hybrid_m': 'Stage 2 hybrid target (x_link0, y_link0, z_world)',
        'termination_flags_columns': ['contact', 'roll', 'pitch', 'timeout'],
    }
    write_json(run_dir / 'metric-contract.json', metric_contract)

    # Chunk buffers
    def _empty_buf(size):
        return {
            'step': np.zeros((size,), dtype=np.int32),
            'observation_base_quat_xyzw': np.zeros((size, num_envs, 4), dtype=np.float32),
            'force_world_at_observation_N': np.zeros((size, num_envs, 3), dtype=np.float32),
            'force_label_yaw_N': np.zeros((size, num_envs, 3), dtype=np.float32),
            'force_pred_yaw_N': np.zeros((size, num_envs, 3), dtype=np.float32),
            'f_phys_pred_yaw_N': np.zeros((size, num_envs, 3), dtype=np.float32),
            'base_force_world_at_observation_N': np.zeros((size, num_envs, 3), dtype=np.float32),
            'base_force_label_yaw_N': np.zeros((size, num_envs, 3), dtype=np.float32),
            'base_force_pred_yaw_N': np.zeros((size, num_envs, 3), dtype=np.float32),
            'base_lin_vel_label_m_s': np.zeros((size, num_envs, 3), dtype=np.float32),
            'base_lin_vel_pred_m_s': np.zeros((size, num_envs, 3), dtype=np.float32),
            'command_used': np.zeros((size, num_envs, 3), dtype=np.float32),
            'base_lin_vel_body_m_s': np.zeros((size, num_envs, 3), dtype=np.float32),
            'base_ang_vel_body_rad_s': np.zeros((size, num_envs, 3), dtype=np.float32),
            'ee_position_world_m': np.zeros((size, num_envs, 3), dtype=np.float32),
            'ee_raw_target_world_m': np.zeros((size, num_envs, 3), dtype=np.float32),
            'ee_offset_target_world_m': np.zeros((size, num_envs, 3), dtype=np.float32),
            'ee_internal_offset_target_world_m': np.zeros((size, num_envs, 3), dtype=np.float32),
            'ee_hybrid_m': np.zeros((size, num_envs, 3), dtype=np.float32),
            'ee_internal_offset_target_hybrid_m': np.zeros((size, num_envs, 3), dtype=np.float32),
            'force_applied_world_N': np.zeros((size, num_envs, 3), dtype=np.float32),
            'force_cmd_yaw_N': np.zeros((size, num_envs, 3), dtype=np.float32),
            'base_yaw_quat_xyzw': np.zeros((size, num_envs, 4), dtype=np.float32),
            'gripper_stiffness_N_per_m': np.full((size, num_envs, 1), KP_NOMINAL, dtype=np.float32),
            'done': np.zeros((size, num_envs), dtype=np.bool_),
            'actual_reset': np.zeros((size, num_envs), dtype=np.bool_),
            'termination_flags': np.zeros((size, num_envs, 4), dtype=np.bool_),
            'pitch_deg': np.zeros((size, num_envs), dtype=np.float32),
            'roll_deg': np.zeros((size, num_envs), dtype=np.float32),
            'height_m': np.zeros((size, num_envs), dtype=np.float32),
            'non_wheel_contact_any': np.zeros((size, num_envs), dtype=np.bool_),
            'wheel_contact_gt_1N': np.zeros((size, num_envs, 4), dtype=np.bool_),
            'gripper_err_rad': np.zeros((size, num_envs), dtype=np.float32),
            'dof_acc_arm_sq': np.zeros((size, num_envs), dtype=np.float32),
            'dof_acc_arm_rms': np.zeros((size, num_envs), dtype=np.float32),
            'action_rate_sq': np.zeros((size, num_envs), dtype=np.float32),
            'action_rate_arm_sq': np.zeros((size, num_envs), dtype=np.float32),
            'front_thigh_fr_fl': np.zeros((size, num_envs, 2), dtype=np.float32),
            'rear_wheel_x_yaw': np.zeros((size, num_envs, 2), dtype=np.float32),
            'rear_calf_rr_rl': np.zeros((size, num_envs, 2), dtype=np.float32),
        }

    t0 = time.monotonic()
    chunk_idx = 0
    buf = _empty_buf(min(chunk_size, total_steps))
    local_i = 0

    with torch.no_grad():
        for t in range(total_steps):
            # 1. Capture pre-action, observation-aligned quantities
            est_pred = runner.predict_estimator(obs)  # (N, 6)
            est_tgt = obs['estimator_target']          # (N, 6)
            assert finite_tree((est_pred, est_tgt, env.base_quat, env.applied_f_ext_world))

            obs_q = env.base_quat.detach().cpu().numpy().astype(np.float32)
            obs_f_w = env.applied_f_ext_world.detach().cpu().numpy().astype(np.float32)
            obs_f_lbl = (est_tgt[:, 3:6] / FORCE_SCALE).detach().cpu().numpy().astype(np.float32)
            obs_f_pred = (est_pred[:, 3:6] / FORCE_SCALE).detach().cpu().numpy().astype(np.float32)
            obs_f_phys = (
                obs['f_phys_yaw_N'].detach().cpu().numpy().astype(np.float32)
                if 'f_phys_yaw_N' in obs
                else np.zeros_like(obs_f_pred)
            )
            obs_v_lbl = (est_tgt[:, 0:3] / VEL_SCALE).detach().cpu().numpy().astype(np.float32)
            obs_v_pred = (est_pred[:, 0:3] / VEL_SCALE).detach().cpu().numpy().astype(np.float32)
            cmd_used = env.commands[:, :3].detach().cpu().numpy().astype(np.float32)
            assert float(np.max(np.abs(cmd_used[:, 1]))) == 0.0, 'Non-zero vy command leaked!'

            actions = policy(obs)
            assert finite_tree(actions)
            obs, _, _, _ = env.step(actions)
            cap = env.capture

            # 2. Capture post-physics, PRE-reset quantities from env.capture
            ee_w = cap['ee'].cpu().numpy().astype(np.float32)
            ee_raw_w = cap['target'].cpu().numpy().astype(np.float32)
            ee_int_w = cap['ee_target_world'].cpu().numpy().astype(np.float32)
            f_app_w = cap['f_ext_world'].cpu().numpy().astype(np.float32)
            f_cmd_y = cap['f_cmd_local'].cpu().numpy().astype(np.float32)
            root_q = cap['root'][:, 3:7].cpu().numpy().astype(np.float32)
            yaw_q = _quat_xyzw_to_yaw_quat_np(root_q)
            ee_off_w = offset_target(ee_raw_w, f_app_w, f_cmd_y, yaw_q, KP_NOMINAL).astype(np.float32)

            done_np = cap['done'].cpu().numpy().astype(np.bool_)
            to_np = cap['timeout'].cpu().numpy().astype(np.bool_)
            bc_np = cap['base_contact'].cpu().numpy().astype(np.bool_)
            bo_np = cap['bad_orientation'].cpu().numpy().astype(np.bool_)
            rp_np = cap['roll_pitch'].cpu().numpy().astype(np.float32)
            roll_dom = np.abs(rp_np[:, 0]) >= np.abs(rp_np[:, 1])
            flags_np = np.stack([bc_np, bo_np & roll_dom, bo_np & (~roll_dom), to_np], axis=-1)
            assert np.array_equal(done_np, flags_np.any(axis=-1))

            w_cf = np.linalg.norm(cap['wheel_contact'].cpu().numpy(), axis=-1) > 1.0
            g_err = np.abs((cap['gripper_q'] - cap['gripper_target']).cpu().numpy().reshape(-1)).astype(np.float32)

            buf['step'][local_i] = t
            buf['observation_base_quat_xyzw'][local_i] = obs_q
            buf['force_world_at_observation_N'][local_i] = obs_f_w
            buf['force_label_yaw_N'][local_i] = obs_f_lbl
            buf['force_pred_yaw_N'][local_i] = obs_f_pred
            buf['f_phys_pred_yaw_N'][local_i] = obs_f_phys
            buf['base_lin_vel_label_m_s'][local_i] = obs_v_lbl
            buf['base_lin_vel_pred_m_s'][local_i] = obs_v_pred
            buf['command_used'][local_i] = cmd_used
            buf['base_lin_vel_body_m_s'][local_i] = cap['base_lin_vel'].cpu().numpy().astype(np.float32)
            buf['base_ang_vel_body_rad_s'][local_i] = cap['base_ang_vel'].cpu().numpy().astype(np.float32)
            buf['ee_position_world_m'][local_i] = ee_w
            buf['ee_raw_target_world_m'][local_i] = ee_raw_w
            buf['ee_offset_target_world_m'][local_i] = ee_off_w
            buf['ee_internal_offset_target_world_m'][local_i] = ee_int_w
            buf['ee_hybrid_m'][local_i] = cap['ee_hybrid'].cpu().numpy().astype(np.float32)
            buf['ee_internal_offset_target_hybrid_m'][local_i] = cap['ee_target_hybrid'].cpu().numpy().astype(np.float32)
            buf['force_applied_world_N'][local_i] = f_app_w
            buf['force_cmd_yaw_N'][local_i] = f_cmd_y
            buf['base_yaw_quat_xyzw'][local_i] = yaw_q
            buf['done'][local_i] = done_np
            buf['actual_reset'][local_i] = done_np
            buf['termination_flags'][local_i] = flags_np
            buf['roll_deg'][local_i] = rp_np[:, 0] * (180.0 / math.pi)
            buf['pitch_deg'][local_i] = rp_np[:, 1] * (180.0 / math.pi)
            buf['height_m'][local_i] = cap['base_relative_height'].cpu().numpy().astype(np.float32)
            buf['non_wheel_contact_any'][local_i] = cap['non_wheel_contact_any'].cpu().numpy().astype(np.bool_)
            buf['wheel_contact_gt_1N'][local_i] = w_cf
            buf['gripper_err_rad'][local_i] = g_err
            if 'dof_acc_arm_sq' in cap:
                buf['dof_acc_arm_sq'][local_i] = cap['dof_acc_arm_sq'].cpu().numpy().astype(np.float32)
                buf['dof_acc_arm_rms'][local_i] = cap['dof_acc_arm_rms'].cpu().numpy().astype(np.float32)
                buf['action_rate_sq'][local_i] = cap['action_rate_sq'].cpu().numpy().astype(np.float32)
                buf['action_rate_arm_sq'][local_i] = cap['action_rate_arm_sq'].cpu().numpy().astype(np.float32)
            if 'front_thigh_fr_fl' in cap:
                buf['front_thigh_fr_fl'][local_i] = cap['front_thigh_fr_fl'].cpu().numpy().astype(np.float32)
            if 'rear_wheel_x_yaw' in cap:
                buf['rear_wheel_x_yaw'][local_i] = cap['rear_wheel_x_yaw'].cpu().numpy().astype(np.float32)
            if 'rear_calf_rr_rl' in cap:
                buf['rear_calf_rr_rl'][local_i] = cap['rear_calf_rr_rl'].cpu().numpy().astype(np.float32)

            local_i += 1
            if local_i == len(buf['step']):
                np.savez(run_dir / ('chunk-%03d.npz' % chunk_idx), **buf)
                chunk_idx += 1
                rem = total_steps - (t + 1)
                if rem > 0:
                    buf = _empty_buf(min(chunk_size, rem))
                    local_i = 0

    _verify_unchanged(runner, pre_hashes, run_dir / 'model-unchanged.json')

    # Verbatim UniFP eval_metrics validation & summary
    data = load_chunks(run_dir)
    for k, arr in data.items():
        if np.issubdtype(arr.dtype, np.floating):
            assert np.all(np.isfinite(arr)), 'STOP CONDITION: Non-finite array ' + k
    validation = validate_raw(data)
    summary = summarize(data, warmup_steps=warmup_steps)

    # Extra Stage 2 wheel-legged & internal target decomposition
    steps = data['step'].reshape(-1)
    main = np.broadcast_to((steps >= warmup_steps)[:, None], (len(steps), num_envs))
    force_post = np.linalg.norm(data['force_applied_world_N'], axis=-1) > 1e-6
    force_pre = np.linalg.norm(data['force_label_yaw_N'], axis=-1) > 1e-6
    done_main = data['done'].astype(bool) & main
    to_main = data['termination_flags'][..., 3].astype(bool) & main
    non_timeout_resets = int((done_main & (~to_main)).sum())

    extra = {
        'non_timeout_resets_main': non_timeout_resets,
        'base_vx_m_s': {
            b: _vec_stats_np(data['base_lin_vel_body_m_s'][..., 0:1] - data['command_used'][..., 0:1], main & m)
            for b, m in [('all', np.ones_like(main)), ('zero_external', ~force_post), ('nonzero_external', force_post)]
        },
        'base_lin_vel_est_m_s': {
            b: _vec_stats_np(data['base_lin_vel_pred_m_s'] - data['base_lin_vel_label_m_s'], main & m)
            for b, m in [('all', np.ones_like(main)), ('zero_external', ~force_pre), ('nonzero_external', force_pre)]
        },
        'f_phys_alone_est_N': {
            b: _vec_stats_np(data['f_phys_pred_yaw_N'] - data['force_label_yaw_N'], main & m)
            for b, m in [('all', np.ones_like(main)), ('zero_external', ~force_pre), ('nonzero_external', force_pre)]
        },
        'ee_offset_internal_world_m': {
            b: _vec_stats_np(data['ee_position_world_m'] - data['ee_internal_offset_target_world_m'], main & m)
            for b, m in [('all', np.ones_like(main)), ('zero_external', ~force_post), ('nonzero_external', force_post)]
        },
        'ee_offset_hybrid_m': {
            b: _vec_stats_np(data['ee_hybrid_m'] - data['ee_internal_offset_target_hybrid_m'], main & m)
            for b, m in [('all', np.ones_like(main)), ('zero_external', ~force_post), ('nonzero_external', force_post)]
        },
        'target_gap_unifp_vs_internal_world_m': {
            b: _vec_stats_np(data['ee_offset_target_world_m'] - data['ee_internal_offset_target_world_m'], main & m)
            for b, m in [('all', np.ones_like(main)), ('zero_external', ~force_post), ('nonzero_external', force_post)]
        },
        'wheel_legged_companion': {
            'height_mean_m': float(data['height_m'][main].mean()),
            'height_min_m': float(data['height_m'][main].min()),
            'height_p05_m': float(np.percentile(data['height_m'][main], 5)),
            'height_lt_0p40_frac': float((data['height_m'][main] < 0.40).mean()),
            'height_lt_0p35_frac': float((data['height_m'][main] < 0.35).mean()),
            'pitch_mean_deg': float(data['pitch_deg'][main].mean()),
            'pitch_std_deg': float(data['pitch_deg'][main].std()),
            'pitch_p95_deg': float(np.percentile(data['pitch_deg'][main], 95)),
            'pitch_p99_deg': float(np.percentile(data['pitch_deg'][main], 99)),
            'pitch_max_deg': float(data['pitch_deg'][main].max()),
            'roll_mean_deg': float(data['roll_deg'][main].mean()),
            'roll_abs_p95_deg': float(np.percentile(np.abs(data['roll_deg'][main]), 95)),
            'roll_abs_max_deg': float(np.abs(data['roll_deg'][main]).max()),
            'tilt_abs_p95_deg': float(np.percentile(np.hypot(data['roll_deg'][main], data['pitch_deg'][main]), 95)),
            'tilt_abs_p99_deg': float(np.percentile(np.hypot(data['roll_deg'][main], data['pitch_deg'][main]), 99)),
            'tilt_abs_max_deg': float(np.hypot(data['roll_deg'][main], data['pitch_deg'][main]).max()),
            'non_wheel_contact_rate': float(data['non_wheel_contact_any'][main].mean()),
            'wheel_contact_gt_1N_frac_FR_FL_RR_RL': [
                float(data['wheel_contact_gt_1N'][..., i][main].mean()) for i in range(4)
            ],
            'rear_wheel_unload_frac_RR_RL': [
                float(1.0 - data['wheel_contact_gt_1N'][..., 2][main].mean()),
                float(1.0 - data['wheel_contact_gt_1N'][..., 3][main].mean()),
            ],
            'gripper_mae_rad': float(data['gripper_err_rad'][main].mean()),
            'dof_acc_arm_sq_mean': float(data['dof_acc_arm_sq'][main].mean()) if ('dof_acc_arm_sq' in data and np.any(data['dof_acc_arm_sq'][main] != 0.0)) else None,
            'dof_acc_arm_rms_mean': float(data['dof_acc_arm_rms'][main].mean()) if ('dof_acc_arm_rms' in data and np.any(data['dof_acc_arm_rms'][main] != 0.0)) else None,
            'dof_acc_arm_rms_p95': float(np.percentile(data['dof_acc_arm_rms'][main], 95)) if ('dof_acc_arm_rms' in data and np.any(data['dof_acc_arm_rms'][main] != 0.0)) else None,
            'action_rate_sq_mean': float(data['action_rate_sq'][main].mean()) if ('action_rate_sq' in data and np.any(data['action_rate_sq'][main] != 0.0)) else None,
            'action_rate_arm_sq_mean': float(data['action_rate_arm_sq'][main].mean()) if ('action_rate_arm_sq' in data and np.any(data['action_rate_arm_sq'][main] != 0.0)) else None,
            'front_thigh_min_rad': float(data['front_thigh_fr_fl'][main].min()) if ('front_thigh_fr_fl' in data and np.any(data['front_thigh_fr_fl'][main] != 0.0)) else None,
            'front_thigh_lt_0_frac': float((data['front_thigh_fr_fl'][main] < 0.0).mean()) if ('front_thigh_fr_fl' in data and np.any(data['front_thigh_fr_fl'][main] != 0.0)) else None,
            'front_thigh_lt_0p45_frac': float((data['front_thigh_fr_fl'][main] < 0.45).mean()) if ('front_thigh_fr_fl' in data and np.any(data['front_thigh_fr_fl'][main] != 0.0)) else None,
            'front_thigh_abs_diff_deg_mean': float(np.degrees(np.abs(data['front_thigh_fr_fl'][main][..., 0] - data['front_thigh_fr_fl'][main][..., 1])).mean()) if ('front_thigh_fr_fl' in data and np.any(data['front_thigh_fr_fl'][main] != 0.0)) else None,
            'rear_wheel_x_yaw_min_m': float(data['rear_wheel_x_yaw'][main].min()) if ('rear_wheel_x_yaw' in data and np.any(data['rear_wheel_x_yaw'][main] != 0.0)) else None,
            'rear_wheel_x_yaw_mean_m': float(data['rear_wheel_x_yaw'][main].mean()) if ('rear_wheel_x_yaw' in data and np.any(data['rear_wheel_x_yaw'][main] != 0.0)) else None,
            'rear_wheel_x_lt_m0p42_frac': float((data['rear_wheel_x_yaw'][main] < -0.42).mean()) if ('rear_wheel_x_yaw' in data and np.any(data['rear_wheel_x_yaw'][main] != 0.0)) else None,
            'rear_calf_mean_rad': float(data['rear_calf_rr_rl'][main].mean()) if ('rear_calf_rr_rl' in data and np.any(data['rear_calf_rr_rl'][main] != 0.0)) else None,
            'rear_calf_max_rad': float(data['rear_calf_rr_rl'][main].max()) if ('rear_calf_rr_rl' in data and np.any(data['rear_calf_rr_rl'][main] != 0.0)) else None,
            'rear_calf_at_stop_frac': float((data['rear_calf_rr_rl'][main] > -0.56).mean()) if ('rear_calf_rr_rl' in data and np.any(data['rear_calf_rr_rl'][main] != 0.0)) else None,
        },
    }

    ext_rms = summary['exposure']['external_vector_rms_N']
    ext_nz_frac = float(summary['exposure']['external_nonzero']) / max(float(summary['exposure']['samples_main']), 1.0)
    ext_rms_nonzero = (float(ext_rms) / math.sqrt(ext_nz_frac)) if (ext_rms and ext_nz_frac > 1e-9) else None
    nz_est = summary['metrics']['gripper_force_est_N']['nonzero_external']['vector_rmse']
    all_est = summary['metrics']['gripper_force_est_N']['all']['vector_rmse']
    extra['normalized_force_est'] = {
        'external_vector_rms_N': ext_rms,
        'external_vector_rms_nonzero_N': ext_rms_nonzero,
        'all_rmse_over_ext_rms': (float(all_est / ext_rms) if (ext_rms and ext_rms > 1e-6 and all_est is not None) else None),
        'nonzero_rmse_over_ext_rms': (float(nz_est / ext_rms) if (ext_rms and ext_rms > 1e-6 and nz_est is not None) else None),
        'nonzero_rmse_over_ext_rms_nonzero': (
            float(nz_est / ext_rms_nonzero) if (ext_rms_nonzero and ext_rms_nonzero > 1e-6 and nz_est is not None) else None
        ),
    }

    plan_id = os.environ.get('UNIFP_PLAN_ID', PLAN_ID)
    if condition == 'noforce':
        assert summary['exposure']['external_nonzero'] == 0, 'noforce condition had nonzero external force!'
        assert summary['exposure']['command_nonzero'] == 0, 'noforce condition had nonzero command force!'
    out = {
        'plan_id': plan_id,
        'task_version': os.environ.get('UNIFP_TASK_VERSION', 'stage2'),
        'suite': 'suite_a',
        'condition': condition,
        'seed': int(seed),
        'elapsed_s': round(time.monotonic() - t0, 3),
        'validation': validation,
        'unifp_summary': summary,
        'stage2_extra': extra,
    }
    write_json(run_dir / 'metrics.json', out)
    print(
        'SUITE_A_DONE cond=%s seed=%d est_all=%.3fN est_nz=%s ee_off=%.4fm ee_int=%.4fm non_to=%d elapsed=%.1fs'
        % (
            condition,
            seed,
            summary['metrics']['gripper_force_est_N']['all']['vector_rmse'],
            'None' if nz_est is None else ('%.3fN' % nz_est),
            summary['metrics']['ee_offset_m']['all']['vector_rmse'],
            extra['ee_offset_internal_world_m']['all']['vector_rmse'],
            non_timeout_resets,
            out['elapsed_s'],
        ),
        flush=True,
    )


SUITE_B_SPECS = [
    # (name, category, primary_axis_idx_or_None, target_mag_N, vx_cmd, wz_cmd, f_ext_world_N, f_cmd_yaw_N, is_equilibrium)
    ('B00_zero_force', 'zero', None, 0.0, 0.0, 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), False),
    # Passive 3-axis x 4 magnitudes (X, Y positive; Z downward)
    ('B01_pass_X_5N', 'passive', 0, 5.0, 0.0, 0.0, (5.0, 0.0, 0.0), (0.0, 0.0, 0.0), False),
    ('B02_pass_X_10N', 'passive', 0, 10.0, 0.0, 0.0, (10.0, 0.0, 0.0), (0.0, 0.0, 0.0), False),
    ('B03_pass_X_20N', 'passive', 0, 20.0, 0.0, 0.0, (20.0, 0.0, 0.0), (0.0, 0.0, 0.0), False),
    ('B04_pass_X_30N', 'passive', 0, 30.0, 0.0, 0.0, (30.0, 0.0, 0.0), (0.0, 0.0, 0.0), False),
    ('B05_pass_Y_5N', 'passive', 1, 5.0, 0.0, 0.0, (0.0, 5.0, 0.0), (0.0, 0.0, 0.0), False),
    ('B06_pass_Y_10N', 'passive', 1, 10.0, 0.0, 0.0, (0.0, 10.0, 0.0), (0.0, 0.0, 0.0), False),
    ('B07_pass_Y_20N', 'passive', 1, 20.0, 0.0, 0.0, (0.0, 20.0, 0.0), (0.0, 0.0, 0.0), False),
    ('B08_pass_Y_30N', 'passive', 1, 30.0, 0.0, 0.0, (0.0, 30.0, 0.0), (0.0, 0.0, 0.0), False),
    ('B09_pass_Z_m5N', 'passive', 2, 5.0, 0.0, 0.0, (0.0, 0.0, -5.0), (0.0, 0.0, 0.0), False),
    ('B10_pass_Z_m10N', 'passive', 2, 10.0, 0.0, 0.0, (0.0, 0.0, -10.0), (0.0, 0.0, 0.0), False),
    ('B11_pass_Z_m20N', 'passive', 2, 20.0, 0.0, 0.0, (0.0, 0.0, -20.0), (0.0, 0.0, 0.0), False),
    ('B12_pass_Z_m30N', 'passive', 2, 30.0, 0.0, 0.0, (0.0, 0.0, -30.0), (0.0, 0.0, 0.0), False),
    # Active F_cmd 3-axis x 3 magnitudes (F_ext = 0)
    ('B13_act_X_10N', 'active', 0, 10.0, 0.0, 0.0, (0.0, 0.0, 0.0), (10.0, 0.0, 0.0), False),
    ('B14_act_X_20N', 'active', 0, 20.0, 0.0, 0.0, (0.0, 0.0, 0.0), (20.0, 0.0, 0.0), False),
    ('B15_act_X_30N', 'active', 0, 30.0, 0.0, 0.0, (0.0, 0.0, 0.0), (30.0, 0.0, 0.0), False),
    ('B16_act_Y_10N', 'active', 1, 10.0, 0.0, 0.0, (0.0, 0.0, 0.0), (0.0, 10.0, 0.0), False),
    ('B17_act_Y_20N', 'active', 1, 20.0, 0.0, 0.0, (0.0, 0.0, 0.0), (0.0, 20.0, 0.0), False),
    ('B18_act_Y_30N', 'active', 1, 30.0, 0.0, 0.0, (0.0, 0.0, 0.0), (0.0, 30.0, 0.0), False),
    ('B19_act_Z_m10N', 'active', 2, 10.0, 0.0, 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, -10.0), False),
    ('B20_act_Z_m20N', 'active', 2, 20.0, 0.0, 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, -20.0), False),
    ('B21_act_Z_m30N', 'active', 2, 30.0, 0.0, 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, -30.0), False),
    # Equilibrium & rolling+turning under force
    ('B22_eq_park_15N_xy', 'equilibrium', None, 15.0, 0.0, 0.0, (12.0, 9.0, 0.0), (-12.0, -9.0, 0.0), True),
    ('B23_eq_park_25N_xy', 'equilibrium', None, 25.0, 0.0, 0.0, (20.0, 15.0, 0.0), (-20.0, -15.0, 0.0), True),
    ('B24_roll_pass_10N_xy', 'rolling_passive', None, 10.0, 0.4, 0.2, (8.0, -6.0, 0.0), (0.0, 0.0, 0.0), False),
    ('B25_roll_pass_20N_xy', 'rolling_passive', None, 20.0, 0.4, 0.2, (16.0, -12.0, 0.0), (0.0, 0.0, 0.0), False),
    ('B26_roll_eq_10N_xy', 'rolling_equilibrium', None, 10.0, 0.4, 0.2, (0.0, 0.0, 0.0), (-8.0, 6.0, 0.0), True),
    ('B27_roll_eq_20N_xy', 'rolling_equilibrium', None, 20.0, 0.4, 0.2, (0.0, 0.0, 0.0), (-16.0, 12.0, 0.0), True),
]

# Extended 60/80/100 N & high-Z posture switching regimes (enabled via UNIFP_SUITE_B_EXTENDED=1)
SUITE_B_EXTENDED_100N_SPECS = SUITE_B_SPECS + [
    ('B28_pass_X_60N', 'passive', 0, 60.0, 0.0, 0.0, (60.0, 0.0, 0.0), (0.0, 0.0, 0.0), False),
    ('B29_pass_X_80N', 'passive', 0, 80.0, 0.0, 0.0, (80.0, 0.0, 0.0), (0.0, 0.0, 0.0), False),
    ('B30_pass_X_100N', 'passive', 0, 100.0, 0.0, 0.0, (100.0, 0.0, 0.0), (0.0, 0.0, 0.0), False),
    ('B31_pass_Y_60N', 'passive', 1, 60.0, 0.0, 0.0, (0.0, 60.0, 0.0), (0.0, 0.0, 0.0), False),
    ('B32_pass_Z_m60N', 'passive', 2, 60.0, 0.0, 0.0, (0.0, 0.0, -60.0), (0.0, 0.0, 0.0), False),
    ('B33_pass_Z_m80N', 'passive', 2, 80.0, 0.0, 0.0, (0.0, 0.0, -80.0), (0.0, 0.0, 0.0), False),
    ('B34_act_X_60N', 'active', 0, 60.0, 0.0, 0.0, (0.0, 0.0, 0.0), (60.0, 0.0, 0.0), False),
    ('B35_act_X_100N', 'active', 0, 100.0, 0.0, 0.0, (0.0, 0.0, 0.0), (100.0, 0.0, 0.0), False),
    ('B36_act_Z_m60N', 'active', 2, 60.0, 0.0, 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, -60.0), False),
    ('B37_eq_park_60N_x', 'equilibrium', 0, 60.0, 0.0, 0.0, (60.0, 0.0, 0.0), (-60.0, 0.0, 0.0), True),
    ('B38_eq_park_80N_x', 'equilibrium', 0, 80.0, 0.0, 0.0, (80.0, 0.0, 0.0), (-80.0, 0.0, 0.0), True),
    ('B39_eq_park_100N_x', 'equilibrium', 0, 100.0, 0.0, 0.0, (100.0, 0.0, 0.0), (-100.0, 0.0, 0.0), True),
    ('B40_highZ_0p85_zero', 'highz_zero', None, 0.0, 0.0, 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), False),
    ('B41_highZ_0p85_eq60N_x', 'highz_equilibrium', 0, 60.0, 0.0, 0.0, (60.0, 0.0, 0.0), (-60.0, 0.0, 0.0), True),
]


def run_suite_b(run_dir: Path, mode: str, seed: int, ckpt_path: str):
    assert mode in ('nodr_noiseless', 'playdr_noisy')
    use_ext = os.environ.get('UNIFP_SUITE_B_EXTENDED', '0').strip().lower() in ('1', 'true', 'yes')
    specs = SUITE_B_EXTENDED_100N_SPECS if use_ext else SUITE_B_SPECS
    per_reg = 4
    num_envs = len(specs) * per_reg
    total_steps = 1000  # 20.0 s @ 50 Hz
    step_onset = 200    # 4.0 s settle, 16.0 s measurement
    dr_mode = 'nodr' if mode == 'nodr_noiseless' else 'playdr'
    add_noise = (mode == 'playdr_noisy')

    env, runner, pre_hashes, cfg = _build_env_and_policy(
        num_envs=num_envs, seed=seed, ckpt_path=ckpt_path,
        dr_mode=dr_mode, add_noise=add_noise, teleop_mode=True,
    )
    policy = runner.get_inference_policy()

    def override_fn(e, step_i):
        e.commands[:, :] = 0.0
        e.ee_goal_hybrid[:, 0] = 0.55
        e.ee_goal_hybrid[:, 1] = 0.00
        e.ee_goal_hybrid[:, 2] = 0.50
        e.ee_goal_orn_local_quat[:, :] = 0.0
        e.ee_goal_orn_local_quat[:, 3] = 1.0
        e.gripper_target[:, 0] = 0.0
        e.current_f_ext_world[:, :] = 0.0
        e.current_f_cmd_local[:, :] = 0.0

        active_force = (step_i >= step_onset)
        ramp_hi = min(max((step_i - step_onset) / 20.0, 0.0), 1.0)  # 0.40 s ramp for >=60N regimes
        for idx, spec in enumerate(specs):
            rname, cat, _, mag, vx, wz, fext, fcmd, is_eq = spec
            sl = slice(idx * per_reg, (idx + 1) * per_reg)
            if cat.startswith('highz_'):
                e.ee_goal_hybrid[sl, 2] = 0.85
            e.commands[sl, 0] = vx
            e.commands[sl, 2] = wz
            if active_force:
                g = ramp_hi if mag >= 60.0 else 1.0
                if is_eq:
                    fc = torch.tensor(fcmd, dtype=torch.float32, device=e.device).unsqueeze(0).expand(per_reg, 3) * g
                    e.current_f_cmd_local[sl] = fc
                    # Exact yaw-frame equilibrium cancellation: F_ext_world = -R_yaw @ F_cmd_local
                    e.current_f_ext_world[sl] = -quat_apply(e.base_yaw_quat[sl], fc)
                else:
                    # Apply passive F_ext along robot base_yaw local X/Y/Z so each axis spectrum is pure in yaw frame
                    fe_local = torch.tensor(fext, dtype=torch.float32, device=e.device).unsqueeze(0).expand(per_reg, 3) * g
                    fc_local = torch.tensor(fcmd, dtype=torch.float32, device=e.device).unsqueeze(0).expand(per_reg, 3) * g
                    e.current_f_ext_world[sl] = quat_apply(e.base_yaw_quat[sl], fe_local)
                    e.current_f_cmd_local[sl] = fc_local

    env.set_command_override_fn(override_fn)
    obs = env.reset_all_and_fill_obs()

    eff_cfg = {
        'plan_id': os.environ.get('UNIFP_PLAN_ID', PLAN_ID),
        'task_version': os.environ.get('UNIFP_TASK_VERSION', 'stage2'),
        'suite': 'suite_b_stratified_force_spectrum',
        'extended_100n': use_ext,
        'mode': mode,
        'dr_mode': dr_mode,
        'add_noise': add_noise,
        'seed': int(seed),
        'num_regimes': len(specs),
        'envs_per_regime': per_reg,
        'num_envs': num_envs,
        'total_steps': total_steps,
        'settle_steps': step_onset,
        'ee_nominal_hybrid': [0.55, 0.00, 0.50],
        'admittance_kp_n_per_m': float(env.admittance_kp),
        'gpu_uuid': os.environ.get('UNIFP_GPU_UUID', ''),
    }
    write_json(run_dir / 'effective-config.json', eff_cfg)

    t0 = time.monotonic()
    rec = {
        'step': np.zeros((total_steps,), dtype=np.int32),
        'force_label_yaw_N': np.zeros((total_steps, num_envs, 3), dtype=np.float32),
        'force_pred_yaw_N': np.zeros((total_steps, num_envs, 3), dtype=np.float32),
        'f_phys_pred_yaw_N': np.zeros((total_steps, num_envs, 3), dtype=np.float32),
        'force_applied_world_N': np.zeros((total_steps, num_envs, 3), dtype=np.float32),
        'force_cmd_yaw_N': np.zeros((total_steps, num_envs, 3), dtype=np.float32),
        'base_lin_vel_label_m_s': np.zeros((total_steps, num_envs, 3), dtype=np.float32),
        'base_lin_vel_pred_m_s': np.zeros((total_steps, num_envs, 3), dtype=np.float32),
        'ee_position_world_m': np.zeros((total_steps, num_envs, 3), dtype=np.float32),
        'ee_raw_target_world_m': np.zeros((total_steps, num_envs, 3), dtype=np.float32),
        'ee_offset_target_world_m': np.zeros((total_steps, num_envs, 3), dtype=np.float32),
        'ee_internal_offset_target_world_m': np.zeros((total_steps, num_envs, 3), dtype=np.float32),
        'ee_hybrid_m': np.zeros((total_steps, num_envs, 3), dtype=np.float32),
        'ee_internal_offset_target_hybrid_m': np.zeros((total_steps, num_envs, 3), dtype=np.float32),
        'done': np.zeros((total_steps, num_envs), dtype=np.bool_),
        'timeout': np.zeros((total_steps, num_envs), dtype=np.bool_),
        'non_wheel_contact_any': np.zeros((total_steps, num_envs), dtype=np.bool_),
        'wheel_contact_gt_1N': np.zeros((total_steps, num_envs, 4), dtype=np.bool_),
        'pitch_deg': np.zeros((total_steps, num_envs), dtype=np.float32),
        'roll_deg': np.zeros((total_steps, num_envs), dtype=np.float32),
        'height_m': np.zeros((total_steps, num_envs), dtype=np.float32),
    }

    with torch.no_grad():
        for t in range(total_steps):
            est_pred = runner.predict_estimator(obs)
            est_tgt = obs['estimator_target']
            assert finite_tree((est_pred, est_tgt))
            rec['step'][t] = t
            rec['force_label_yaw_N'][t] = (est_tgt[:, 3:6] / FORCE_SCALE).cpu().numpy().astype(np.float32)
            rec['force_pred_yaw_N'][t] = (est_pred[:, 3:6] / FORCE_SCALE).cpu().numpy().astype(np.float32)
            if 'f_phys_yaw_N' in obs:
                rec['f_phys_pred_yaw_N'][t] = obs['f_phys_yaw_N'].cpu().numpy().astype(np.float32)
            rec['base_lin_vel_label_m_s'][t] = (est_tgt[:, 0:3] / VEL_SCALE).cpu().numpy().astype(np.float32)
            rec['base_lin_vel_pred_m_s'][t] = (est_pred[:, 0:3] / VEL_SCALE).cpu().numpy().astype(np.float32)

            actions = policy(obs)
            obs, _, _, _ = env.step(actions)
            cap = env.capture

            ee_w = cap['ee'].cpu().numpy().astype(np.float32)
            ee_raw_w = cap['target'].cpu().numpy().astype(np.float32)
            ee_int_w = cap['ee_target_world'].cpu().numpy().astype(np.float32)
            f_app_w = cap['f_ext_world'].cpu().numpy().astype(np.float32)
            f_cmd_y = cap['f_cmd_local'].cpu().numpy().astype(np.float32)
            yaw_q = _quat_xyzw_to_yaw_quat_np(cap['root'][:, 3:7].cpu().numpy().astype(np.float32))
            ee_off_w = offset_target(ee_raw_w, f_app_w, f_cmd_y, yaw_q, KP_NOMINAL).astype(np.float32)

            rec['ee_position_world_m'][t] = ee_w
            rec['ee_raw_target_world_m'][t] = ee_raw_w
            rec['ee_offset_target_world_m'][t] = ee_off_w
            rec['ee_internal_offset_target_world_m'][t] = ee_int_w
            rec['ee_hybrid_m'][t] = cap['ee_hybrid'].cpu().numpy().astype(np.float32)
            rec['ee_internal_offset_target_hybrid_m'][t] = cap['ee_target_hybrid'].cpu().numpy().astype(np.float32)
            rec['force_applied_world_N'][t] = f_app_w
            rec['force_cmd_yaw_N'][t] = f_cmd_y
            rec['done'][t] = cap['done'].cpu().numpy().astype(np.bool_)
            rec['timeout'][t] = cap['timeout'].cpu().numpy().astype(np.bool_)
            rec['non_wheel_contact_any'][t] = cap['non_wheel_contact_any'].cpu().numpy().astype(np.bool_)
            rec['wheel_contact_gt_1N'][t] = np.linalg.norm(cap['wheel_contact'].cpu().numpy(), axis=-1) > 1.0
            rec['pitch_deg'][t] = cap['roll_pitch'][:, 1].cpu().numpy().astype(np.float32) * (180.0 / math.pi)
            rec['roll_deg'][t] = cap['roll_pitch'][:, 0].cpu().numpy().astype(np.float32) * (180.0 / math.pi)
            rec['height_m'][t] = cap['base_relative_height'].cpu().numpy().astype(np.float32)

    _verify_unchanged(runner, pre_hashes, run_dir / 'model-unchanged.json')
    np.savez(run_dir / 'chunk-000.npz', **rec)

    # Summarize all 28 regimes on steady window [step_onset + 50 : total_steps] for steady metrics + [step_onset : total_steps] for full force window
    regimes = {}
    t_eval_start = step_onset + 1  # causal alignment: first step where estimator observes step_onset applied force
    for idx, spec in enumerate(specs):
        name, cat, p_axis, mag, vx, wz, fext, fcmd, is_eq = spec
        sl = slice(idx * per_reg, (idx + 1) * per_reg)
        # For >=60N ramped regimes (0.40s = 20 steps), evaluate steady plateau [step_onset+25 : total_steps]
        w_start = (step_onset + 25) if mag >= 60.0 else t_eval_start
        w = slice(w_start, total_steps)
        m_all = np.ones((total_steps - w_start, per_reg), dtype=bool)

        f_err = rec['force_pred_yaw_N'][w, sl] - rec['force_label_yaw_N'][w, sl]
        fphys_err = rec['f_phys_pred_yaw_N'][w, sl] - rec['force_label_yaw_N'][w, sl]
        v_err = rec['base_lin_vel_pred_m_s'][w, sl] - rec['base_lin_vel_label_m_s'][w, sl]
        ee_raw_err = rec['ee_position_world_m'][w, sl] - rec['ee_raw_target_world_m'][w, sl]
        ee_off_err = rec['ee_position_world_m'][w, sl] - rec['ee_offset_target_world_m'][w, sl]
        ee_int_err = rec['ee_position_world_m'][w, sl] - rec['ee_internal_offset_target_world_m'][w, sl]
        ee_hyb_err = rec['ee_hybrid_m'][w, sl] - rec['ee_internal_offset_target_hybrid_m'][w, sl]

        f_st = _vec_stats_np(f_err, m_all)
        fp_st = _vec_stats_np(fphys_err, m_all)
        v_st = _vec_stats_np(v_err, m_all)
        raw_st = _vec_stats_np(ee_raw_err, m_all)
        off_st = _vec_stats_np(ee_off_err, m_all)
        int_st = _vec_stats_np(ee_int_err, m_all)
        hyb_st = _vec_stats_np(ee_hyb_err, m_all)

        # Crosstalk MAE on off-axes for single-axis passive/active regimes
        crosstalk_mae = None
        if p_axis is not None:
            off_axes = [a for a in (0, 1, 2) if a != p_axis]
            crosstalk_mae = float(np.mean([f_st['axis_mae'][a] for a in off_axes]))

        # Achieved stiffness Kp in BOTH hybrid frame (reward space) and world frame over steady window [step_onset+50:]
        achieved_kp_hybrid = None
        achieved_kp_world = None
        if cat in ('passive', 'active', 'rolling_passive') and mag > 0.0:
            ws = slice(step_onset + 50, total_steps)
            nominal_hyb = np.array([0.55, 0.00, 0.85 if cat.startswith('highz_') else 0.50], dtype=np.float32)
            dp_hyb = np.linalg.norm(rec['ee_hybrid_m'][ws, sl] - nominal_hyb, axis=-1).mean()
            dp_w = np.linalg.norm(rec['ee_position_world_m'][ws, sl] - rec['ee_raw_target_world_m'][ws, sl], axis=-1).mean()
            if dp_hyb > 1e-4:
                achieved_kp_hybrid = float(mag / dp_hyb)
            if dp_w > 1e-4:
                achieved_kp_world = float(mag / dp_w)

        # Step response delay (50% & 63% of true step magnitude) for single-axis passive regimes
        delay_50 = None
        delay_63 = None
        if cat == 'passive' and p_axis is not None:
            sgn = 1.0 if fext[p_axis] > 0 else -1.0
            d50_list, d63_list = [], []
            for e_i in range(per_reg):
                sig = sgn * rec['force_pred_yaw_N'][step_onset:step_onset + 100, idx * per_reg + e_i, p_axis]
                h50 = np.where(sig >= 0.50 * mag)[0]
                h63 = np.where(sig >= 0.63 * mag)[0]
                if len(h50) > 0:
                    d50_list.append(float(h50[0]) * 20.0)
                if len(h63) > 0:
                    d63_list.append(float(h63[0]) * 20.0)
            delay_50 = float(np.mean(d50_list)) if len(d50_list) == per_reg else None
            delay_63 = float(np.mean(d63_list)) if len(d63_list) == per_reg else None

        fails = int((rec['done'][:, sl] & (~rec['timeout'][:, sl])).sum())
        regimes[name] = {
            'category': cat,
            'primary_axis': ['X', 'Y', 'Z'][p_axis] if p_axis is not None else 'XY',
            'target_mag_N': mag,
            'vx_cmd': vx,
            'wz_cmd': wz,
            'fails_non_timeout': fails,
            'est_f_rmse_N': round(f_st['vector_rmse'], 4),
            'f_phys_rmse_N': round(fp_st['vector_rmse'], 4),
            'est_f_mean_l2_N': round(f_st['mean_l2'], 4),
            'est_f_axis_rmse_N': [round(x, 4) for x in f_st['axis_rmse']],
            'f_phys_axis_rmse_N': [round(x, 4) for x in fp_st['axis_rmse']],
            'est_f_axis_bias_N': [round(x, 4) for x in f_st['axis_bias']],
            'f_phys_axis_bias_N': [round(x, 4) for x in fp_st['axis_bias']],
            'est_f_axis_mae_N': [round(x, 4) for x in f_st['axis_mae']],
            'crosstalk_mae_N': round(crosstalk_mae, 4) if crosstalk_mae is not None else None,
            'est_v_rmse_m_s': round(v_st['vector_rmse'], 4),
            'ee_raw_world_rmse_m': round(raw_st['vector_rmse'], 5),
            'ee_offset_world_rmse_m': round(off_st['vector_rmse'], 5),
            'ee_offset_internal_world_rmse_m': round(int_st['vector_rmse'], 5),
            'ee_offset_hybrid_rmse_m': round(hyb_st['vector_rmse'], 5),
            'delta_f_eq_world_N': round(KP_NOMINAL * off_st['vector_rmse'], 3),
            'delta_f_eq_internal_N': round(KP_NOMINAL * int_st['vector_rmse'], 3),
            'delta_f_eq_hybrid_N': round(KP_NOMINAL * hyb_st['vector_rmse'], 3),
            'achieved_kp_hybrid_N_per_m': round(achieved_kp_hybrid, 2) if achieved_kp_hybrid is not None else None,
            'achieved_kp_world_N_per_m': round(achieved_kp_world, 2) if achieved_kp_world is not None else None,
            'delay_50pct_ms': round(delay_50, 1) if delay_50 is not None else None,
            'delay_63pct_ms': round(delay_63, 1) if delay_63 is not None else None,
            'non_wheel_contact_rate': round(float(rec['non_wheel_contact_any'][w, sl].mean()), 5),
            'wheel_contact_gt_1N_min': round(float(rec['wheel_contact_gt_1N'][w, sl].mean(axis=(0, 1)).min()), 4),
            'pitch_mean_deg': round(float(rec['pitch_deg'][w, sl].mean()), 2),
            'roll_abs_max_deg': round(float(np.abs(rec['roll_deg'][w, sl]).max()), 2),
            'height_mean_m': round(float(rec['height_m'][w, sl].mean()), 4),
            'height_min_m': round(float(rec['height_m'][w, sl].min()), 4),
        }

    out = {
        'plan_id': os.environ.get('UNIFP_PLAN_ID', PLAN_ID),
        'task_version': os.environ.get('UNIFP_TASK_VERSION', 'stage2'),
        'suite': 'suite_b',
        'mode': mode,
        'seed': int(seed),
        'elapsed_s': round(time.monotonic() - t0, 3),
        'total_non_timeout_fails': sum(v['fails_non_timeout'] for v in regimes.values()),
        'regimes': regimes,
    }
    write_json(run_dir / 'spectrum.json', out)
    print(
        'SUITE_B_DONE mode=%s fails=%d B00_estF=%.3fN B02_X10=%.3fN B03_X20=%.3fN B07_Y20=%.3fN B12_Z30=%.3fN elapsed=%.1fs'
        % (
            mode,
            out['total_non_timeout_fails'],
            regimes['B00_zero_force']['est_f_rmse_N'],
            regimes['B02_pass_X_10N']['est_f_rmse_N'],
            regimes['B03_pass_X_20N']['est_f_rmse_N'],
            regimes['B07_pass_Y_20N']['est_f_rmse_N'],
            regimes['B12_pass_Z_m30N']['est_f_rmse_N'],
            out['elapsed_s'],
        ),
        flush=True,
    )


def main():
    run_dir = Path(os.environ['UNIFP_RUN']).resolve(strict=True)
    suite = os.environ['UNIFP_PARITY_SUITE']
    submode = os.environ['UNIFP_PARITY_SUBMODE']
    seed = int(os.environ.get('UNIFP_SEED', '1'))
    ckpt = os.environ['UNIFP_EVAL_CHECKPOINT']

    try:
        if suite == 'suite_a':
            run_suite_a(run_dir, submode, seed, ckpt)
        elif suite == 'suite_b':
            run_suite_b(run_dir, submode, seed, ckpt)
        else:
            raise ValueError('Unknown suite: ' + suite)
    except BaseException:
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
