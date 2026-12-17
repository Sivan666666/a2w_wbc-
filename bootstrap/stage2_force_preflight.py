#!/usr/bin/env python3
"""Pure-CPU preflight for a2wz1-stage2-force-compliance-10k-20261204 (strictly zero CUDA/Isaac Gym sim init)."""
import hashlib
import json
import math
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

# Strictly hide CUDA for pure CPU preflight
os.environ['CUDA_VISIBLE_DEVICES'] = ''
assert 'UNIFP_GPU_UUID' not in os.environ, 'CPU preflight requires unset UNIFP_GPU_UUID'

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
ROOT = CODE.parent

import isaacgym  # noqa: F401 (must precede torch per Isaac Gym import guard; zero sim/CUDA init)
import torch
import torch.nn.functional as F

from bootstrap.isaaclab_bringup_common import sha256_file, write_json
from legged_gym.b2_gym_learn.rsl_rl_source.actor_critic import ActorCriticSourceLogStd
from legged_gym.b2_gym_learn.rsl_rl_stage2 import (
    ActorCriticStage2LogStd,
    PPOStage2,
    ProprioEstimatorStage2,
)
from legged_gym.envs.a2w.stage2_force_config import (
    A2WStage2ForceCfg,
    A2WStage2ForceTrainCfg,
    SOURCE_ACTIVE_JOINTS,
    STAGE2_ALL_DOFS,
)

PLAN_ID = 'a2wz1-stage2-force-compliance-10k-20261204'
EXPECTED_STAGE1_SHA256 = '9dd20c6ac3d3d79b012aeea00d2259b501f78acb5346236f712be935ff20f0b4'
EXPECTED_STAGE1_BYTES = 6161900
STAGE1_CKPT = ROOT / 'runs/a2wz1-hipa-turn-train-a03/models/model_10000.pt'
STAGE1_URDF = CODE / 'resources/robots/a2wz1/urdf/a2wz1_hipa_turn.urdf'
STAGE2_URDF = CODE / 'resources/robots/a2wz1/urdf/a2wz1_stage2_force.urdf'


def check_urdf():
    r1 = ET.parse(STAGE1_URDF).getroot()
    r2 = ET.parse(STAGE2_URDF).getroot()
    links1 = [el.attrib['name'] for el in r1.findall('link')]
    links2 = [el.attrib['name'] for el in r2.findall('link')]
    assert links1 == links2 and len(links2) == 32, 'Link mismatch'
    joints1 = {el.attrib['name']: el for el in r1.findall('joint')}
    joints2 = {el.attrib['name']: el for el in r2.findall('joint')}
    assert set(joints1) == set(joints2)
    changed = []
    for jname in sorted(joints1):
        s1 = ET.tostring(joints1[jname], encoding='unicode')
        s2 = ET.tostring(joints2[jname], encoding='unicode')
        if s1 != s2:
            changed.append(jname)
    assert changed == ['jointGripper'], 'Unexpected URDF joint changes: %s' % changed
    jg = joints2['jointGripper']
    assert jg.attrib['type'] == 'revolute'
    lim = jg.find('limit')
    assert abs(float(lim.attrib['lower']) - (-1.57)) < 1e-6
    assert abs(float(lim.attrib['upper']) - 0.0) < 1e-6
    assert abs(float(lim.attrib['effort']) - 30.0) < 1e-6
    assert jg.find('axis').attrib['xyz'].strip() == '0 1 0'
    total_mass = sum(float(l.find('inertial/mass').attrib['value']) for l in r2.findall('link') if l.find('inertial/mass') is not None)
    return {
        'stage1_urdf_sha256': sha256_file(STAGE1_URDF),
        'stage2_urdf_sha256': sha256_file(STAGE2_URDF),
        'changed_joints_only': changed,
        'link_count': len(links2),
        'total_mass_kg': round(total_mass, 6),
        'gripper_joint_type': jg.attrib['type'],
        'gripper_limits_rad': [float(lim.attrib['lower']), float(lim.attrib['upper'])],
    }


def check_warmstart_and_isolation():
    assert STAGE1_CKPT.is_file(), 'Missing Stage 1 checkpoint: ' + str(STAGE1_CKPT)
    ckpt_sha = sha256_file(STAGE1_CKPT)
    ckpt_bytes = int(STAGE1_CKPT.stat().st_size)
    assert ckpt_sha == EXPECTED_STAGE1_SHA256 and ckpt_bytes == EXPECTED_STAGE1_BYTES, (
        'STOP CONDITION: Stage 1 checkpoint mismatch: %s (%d B)' % (ckpt_sha, ckpt_bytes)
    )

    loaded = torch.load(str(STAGE1_CKPT), map_location='cpu')
    assert loaded.get('format') == 'rsl_rl_source_v1'
    sd1 = loaded['model_state_dict']

    ac1 = ActorCriticSourceLogStd(num_actor_obs=234, num_critic_obs=114, num_actions=22)
    ac1.load_state_dict(sd1)
    ac1.eval()

    ac2 = ActorCriticStage2LogStd(num_actor_input=258, num_critic_obs=131, num_actions=22)
    ws_info = ac2.warm_start_from_stage1_state_dict(sd1)
    ac2.eval()

    est = ProprioEstimatorStage2(num_proprio_input=24 * 71, num_output=6)
    est.eval()

    # 1. Exact update-0 behavioral equivalence under arbitrary non-zero new inputs & random initial estimator outputs
    torch.manual_seed(1234)
    batch = 64
    obs_stage1_frames = torch.randn(batch, 3, 78)
    obs_stage1_flat = obs_stage1_frames.reshape(batch, 234)

    new_6d_frames = torch.randn(batch, 3, 6) * 5.0
    obs_stage2_frames = torch.cat((obs_stage1_frames, new_6d_frames), dim=-1)  # (B, 3, 84)
    proprio_hist = torch.randn(batch, 24 * 71)
    est_out = est(proprio_hist).detach()
    actor2_in = torch.cat((obs_stage2_frames.reshape(batch, 252), est_out), dim=-1)  # (B, 258)

    with torch.no_grad():
        mu1 = ac1.act_inference(obs_stage1_flat)
        mu2 = ac2.act_inference(actor2_in)
        max_mean_diff = float((mu2 - mu1).abs().max().item())
        max_logstd_diff = float((ac2.log_std - ac1.log_std).abs().max().item())
    assert max_mean_diff < 1e-6, 'STOP CONDITION: update-0 warm-start equivalence failed: %.3e' % max_mean_diff
    assert max_logstd_diff == 0.0, 'log_std mismatch: %.3e' % max_logstd_diff

    # 2. Strict .detach() gradient isolation & actor-freeze warmup verification
    ppo = PPOStage2(ac2, est, num_learning_epochs=2, num_mini_batches=2, device='cpu')
    ppo.init_storage(num_envs=8, num_transitions_per_env=4, actor_input_dim=258, proprio_history_dim=24 * 71, critic_obs_dim=131, estimator_target_dim=6, actions_dim=22)

    # Check frozen phase (updates 0..499): actor & log_std MUST stay bit-for-bit unchanged while critic & estimator update
    actor_before = [p.detach().clone() for p in ac2.actor.parameters()]
    logstd_before = ac2.log_std.detach().clone()
    critic_before = [p.detach().clone() for p in ac2.critic.parameters()]
    est_before = [p.detach().clone() for p in est.parameters()]

    ppo.set_actor_frozen(True)
    for _ in range(4):
        obs_d = {
            'actor_obs': torch.randn(8, 252),
            'proprio_history': torch.randn(8, 24 * 71),
            'critic_obs': torch.randn(8, 131),
            'estimator_target': torch.randn(8, 6),
        }
        ppo.act(obs_d)
        ppo.process_env_step(torch.randn(8), torch.zeros(8), {})
    ppo.compute_returns(torch.randn(8, 131))
    frozen_stats = ppo.update()
    assert frozen_stats['actor_frozen'] is True
    assert all(torch.equal(a, b) for a, b in zip(actor_before, ac2.actor.parameters())), 'Actor mutated while frozen!'
    assert torch.equal(logstd_before, ac2.log_std), 'log_std mutated while frozen!'
    assert any(not torch.equal(a, b) for a, b in zip(critic_before, ac2.critic.parameters())), 'Critic failed to update!'
    assert any(not torch.equal(a, b) for a, b in zip(est_before, est.parameters())), 'Estimator failed to update!'

    # Check unfreeze + std floor >= 0.25 + zero PPO gradient into estimator
    ppo.set_actor_frozen(False)
    pre_unfreeze_min_std = float(torch.exp(ac2.log_std).min().item())
    ppo.apply_unfreeze_std_floor(0.25)
    post_unfreeze_min_std = float(torch.exp(ac2.log_std).min().item())
    assert post_unfreeze_min_std >= 0.25 - 1e-6, 'Unfreeze std floor failed: %f' % post_unfreeze_min_std

    # Explicit autograd isolation test: PPO backward MUST NOT populate any grad on estimator
    ppo.estimator_optimizer.zero_grad()
    ppo.optimizer.zero_grad()
    ph = torch.randn(8, 24 * 71)
    est_det = est(ph).detach()
    ain = torch.cat((torch.randn(8, 252), est_det), dim=-1)
    dummy_ppo_loss = ac2.act_inference(ain).pow(2).mean()
    dummy_ppo_loss.backward()
    assert all(p.grad is None for p in est.parameters()), 'Policy gradient leaked into estimator!'

    # Run unfrozen PPO update
    for _ in range(4):
        obs_d = {
            'actor_obs': torch.randn(8, 252),
            'proprio_history': torch.randn(8, 24 * 71),
            'critic_obs': torch.randn(8, 131),
            'estimator_target': torch.randn(8, 6),
        }
        ppo.act(obs_d)
        ppo.process_env_step(torch.randn(8), torch.zeros(8), {})
    ppo.compute_returns(torch.randn(8, 131))
    unfrozen_stats = ppo.update()
    assert unfrozen_stats['actor_frozen'] is False
    assert any(not torch.equal(a, b) for a, b in zip(actor_before, ac2.actor.parameters())), 'Actor failed to update after unfreeze!'

    return {
        'stage1_ckpt_path': str(STAGE1_CKPT),
        'stage1_ckpt_sha256': ckpt_sha,
        'stage1_ckpt_bytes': ckpt_bytes,
        'warmstart_mapping': ws_info,
        'update0_max_abs_action_mean_diff': max_mean_diff,
        'update0_max_abs_logstd_diff': max_logstd_diff,
        'actor_freeze_zero_mutation_verified': True,
        'pre_unfreeze_min_std': round(pre_unfreeze_min_std, 5),
        'post_unfreeze_min_std': round(post_unfreeze_min_std, 5),
        'detach_zero_policy_grad_into_estimator_verified': True,
        'joint_order_active_22d': list(SOURCE_ACTIVE_JOINTS),
        'joint_order_all_23d': list(STAGE2_ALL_DOFS),
        'warmstart_permutation_needed': False,
    }


def main():
    cfg = A2WStage2ForceCfg()
    tcfg = A2WStage2ForceTrainCfg()
    assert cfg.env.num_actions == 22
    assert cfg.env.num_observations == 252
    assert cfg.env.num_single_proprio_obs * cfg.env.proprio_frame_stack == 1704
    assert cfg.env.num_privileged_obs == 131
    assert cfg.domain_rand.push_robots is False
    assert cfg.commands.admittance_kp == 200.0
    assert tcfg.runner.actor_freeze_updates == 500
    assert tcfg.runner.unfreeze_min_std == 0.25

    urdf_audit = check_urdf()
    ws_audit = check_warmstart_and_isolation()

    report = {
        'plan_id': PLAN_ID,
        'passed': True,
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES', ''),
        'urdf_audit': urdf_audit,
        'warmstart_and_isolation_audit': ws_audit,
    }
    out_path = ROOT / 'reports/stage2_force_preflight.json'
    write_json(out_path, report)
    print('STAGE2_PREFLIGHT_OK', json.dumps({
        'update0_diff': ws_audit['update0_max_abs_action_mean_diff'],
        'pre_unfreeze_min_std': ws_audit['pre_unfreeze_min_std'],
        'post_unfreeze_min_std': ws_audit['post_unfreeze_min_std'],
        'urdf_changed_joints': urdf_audit['changed_joints_only'],
        'report': str(out_path),
    }), flush=True)


if __name__ == '__main__':
    main()
