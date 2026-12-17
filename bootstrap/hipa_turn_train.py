#!/usr/bin/env python3
"""10K from-scratch training for a2wz1-hipa-gym-turn-smooth-10k-20261203."""
import json
import math
import os
import random
import signal
import sys
import time
import traceback
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from bootstrap.hipa_source_train import UpdateAuditSource, json_default, sha, write


def build(num_envs, seed, mode='train'):
    import isaacgym
    import legged_gym.envs  # noqa: F401
    from isaacgym import gymapi, gymutil
    import numpy as np
    import torch
    from legged_gym.envs.a2w.hipa_turn_config import A2WHipATurnCfg, A2WHipATurnTrainCfg
    from legged_gym.envs.a2w.hipa_turn_task import A2WHipATurnTask
    from legged_gym.utils import class_to_dict
    from bootstrap.hipa_turn_contract import EXPECTED_ACTIVE_REWARDS, PLAN_ID, TOTAL_UPDATES

    torch.set_num_threads(2)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    cfg = A2WHipATurnCfg()
    cfg.env.num_envs = num_envs
    cfg.seed = seed

    if mode == 'train':
        pass
    elif mode == 'steady':
        # No-DR steady eval: nominal effective friction 0.85 (plane 0.5 + robot 1.2), restitution 0.0, noise OFF
        cfg.env.episode_length_s = 31.0
        cfg.env.teleop_mode = True
        cfg.noise.add_noise = False
        cfg.domain_rand.randomize_pd_gains = False
        cfg.domain_rand.randomize_action_delay = False
        cfg.domain_rand.randomize_friction = False
        cfg.domain_rand.randomize_restitution = False
    elif mode == 'steady_play_dr':
        # Strictly aligned with upstream eval_stage.py: noise OFF, native PLAY DR (eff friction [0.50, 1.20], eff rest [0, 0.10], mass/inertia/com/PD/delay) ON
        cfg.env.episode_length_s = 31.0
        cfg.env.teleop_mode = True
        cfg.noise.add_noise = False
        cfg.domain_rand.randomize_pd_gains = True
        cfg.domain_rand.randomize_action_delay = True
        cfg.domain_rand.randomize_friction = True
        cfg.domain_rand.randomize_restitution = True
    elif mode == 'random':
        cfg.env.episode_length_s = 20.0
        cfg.env.teleop_mode = False
        cfg.noise.add_noise = False
        cfg.domain_rand.randomize_pd_gains = False
        cfg.domain_rand.randomize_action_delay = False
        cfg.domain_rand.randomize_friction = False
        cfg.domain_rand.randomize_restitution = False
    elif mode == 'sequence':
        # Upgraded sequence60s: locked initial yaw=0 (and zero origin perturb) + nominal effective friction 0.85
        cfg.env.episode_length_s = 65.0
        cfg.env.teleop_mode = True
        cfg.noise.add_noise = False
        cfg.domain_rand.randomize_pd_gains = False
        cfg.domain_rand.randomize_action_delay = False
        cfg.domain_rand.randomize_friction = False
        cfg.domain_rand.randomize_restitution = False
        cfg.init_state.origin_perturb_range = 0.0
        cfg.init_state.rand_yaw_range = 0.0
    elif mode == 'collage':
        cfg.env.episode_length_s = 20.0
        cfg.env.teleop_mode = True
        cfg.noise.add_noise = False
        cfg.domain_rand.randomize_pd_gains = False
        cfg.domain_rand.randomize_action_delay = False
        cfg.domain_rand.randomize_all_body_mass = False
        cfg.domain_rand.randomize_all_body_inertia = False
        cfg.domain_rand.randomize_base_com = False
        cfg.domain_rand.randomize_friction = False
        cfg.domain_rand.randomize_restitution = False
        cfg.init_state.origin_perturb_range = 0.0
        cfg.init_state.rand_yaw_range = 0.0
    else:
        raise ValueError(f'Unknown mode: {mode}')

    train = A2WHipATurnTrainCfg()
    train.seed = seed
    train.runner.experiment_name = PLAN_ID
    train.runner.max_iterations = TOTAL_UPDATES

    sim = gymapi.SimParams()
    gymutil.parse_sim_config(class_to_dict(cfg.sim), sim)
    sim.use_gpu_pipeline = True
    sim.physx.use_gpu = True
    sim.physx.num_threads = 2

    env = A2WHipATurnTask(cfg, sim, gymapi.SIM_PHYSX, 'cuda:0', True)
    assert Path(sys.modules[type(env).__module__].__file__).resolve() == CODE / 'legged_gym/envs/a2w/hipa_turn_task.py'
    assert env.cfg.terrain.mesh_type == 'plane' and env.terrain is None and env.height_samples is None
    assert env.cfg.asset.self_collisions == 1 and env.cfg.asset.replace_cylinder_with_capsule is False
    assert env.cfg.asset.collapse_fixed_joints is False and float(env.cfg.asset.thickness) == 0.0 and float(env.cfg.asset.density) == 0.0
    assert env.cfg.asset.terminate_after_contacts_on == ['base_link']
    assert env.cfg.domain_rand.push_robots is False and env.cfg.normalization.clip_actions is None
    assert env.sim_params.physx.num_velocity_iterations == cfg.sim.physx.num_velocity_iterations
    assert env.num_dofs == 22 and env.num_bodies == 32 and env.num_actor_obs == 234 and env.num_privileged_obs == 114
    expected = {k: v for k, v in class_to_dict(env.cfg.rewards.scales).items() if v != 0}
    assert expected == EXPECTED_ACTIVE_REWARDS and set(env.reward_names) == set(expected)
    assert 'base_height_floor' not in expected
    assert all(abs(env.reward_scales[k] - v * env.dt) < 1e-10 for k, v in expected.items())

    run = Path(os.environ['UNIFP_RUN'])
    write(run / 'reward-physics-audit.json', dict(
        passed=True,
        mode=mode,
        active_reward_count=len(expected),
        active_reward_scales=env.reward_scales,
        unscaled_weights=expected,
        ground='isaacgym native plane z=0',
        physics_material_audit=env.physics_material_audit,
        physx_audit=env.physx_audit,
        collision_filter_audit=env.collision_filter_audit,
        nominal_total_mass_kg=env.nominal_total_mass_kg,
        push_robots=env.cfg.domain_rand.push_robots,
        clip_actions=env.cfg.normalization.clip_actions,
        num_dofs=env.num_dofs,
        num_bodies=env.num_bodies,
        num_actor_obs=env.num_actor_obs,
        num_privileged_obs=env.num_privileged_obs,
        entropy_coef=train.algorithm.entropy_coef,
        add_noise=env.add_noise,
        randomize_friction=env.cfg.domain_rand.randomize_friction,
        randomize_restitution=env.cfg.domain_rand.randomize_restitution,
        randomize_pd_gains=env.cfg.domain_rand.randomize_pd_gains,
        randomize_action_delay=env.cfg.domain_rand.randomize_action_delay,
        environment_module=sys.modules[type(env).__module__].__file__,
        control_dt=env.dt,
        physics_dt=env.sim_params.dt,
    ))
    return env, train


def main():
    import isaacgym
    import legged_gym.envs  # noqa: F401
    import numpy as np
    import torch
    from legged_gym.b2_gym_learn.rsl_rl_source import SourceRunner
    from legged_gym.utils import class_to_dict
    from bootstrap.full_task_utils import append, finite_tree
    from bootstrap.hipa_turn_contract import (
        BASE_REPO_ANCHOR,
        KEY_CHECKPOINTS,
        NUM_ENVS,
        PLAN_ID,
        REFERENCE_COMMIT,
        REFERENCE_REPO,
        STEPS_PER_UPDATE,
        TOTAL_UPDATES,
        TRAIN_SEED,
    )

    run = Path(os.environ['UNIFP_RUN'])
    models = run / 'models'
    models.mkdir(parents=True, exist_ok=True)
    seed = int(os.environ.get('UNIFP_SEED', str(TRAIN_SEED)))
    resume_cp = os.environ.get('UNIFP_RESUME_CHECKPOINT', '')

    env = None
    done_updates = 0
    started = time.monotonic()
    status = {'passed': False, 'completed_updates': 0, 'target_updates': TOTAL_UPDATES}
    log_path = run / 'training.jsonl'

    def interrupted(signum, frame):
        raise InterruptedError(f'Training interrupted by signal {signum}')

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)

    def save_cp(path: Path, runner, update: int):
        runner.completed_updates = update
        runner.current_learning_iteration = update
        tmp = path.with_suffix('.tmp')
        runner.save(str(tmp), extra={
            'plan_id': PLAN_ID,
            'update': update,
            'samples': update * NUM_ENVS * STEPS_PER_UPDATE,
            'seed': seed,
        })
        os.replace(tmp, path)

    try:
        env, train = build(NUM_ENVS, seed, mode='train')
        runner = SourceRunner(env, class_to_dict(train), device=env.device)
        auditor = UpdateAuditSource(runner)

        start_update = 0
        if resume_cp:
            runner.load(resume_cp, load_optimizer=True, restore_rng=True)
            start_update = int(runner.completed_updates)
            runner.current_learning_iteration = start_update
        else:
            save_cp(models / 'model_0.pt', runner, 0)

        done_updates = start_update
        status['start_update'] = start_update
        status['completed_updates'] = done_updates

        eff = {
            'plan_id': PLAN_ID,
            'base_repo_anchor': BASE_REPO_ANCHOR,
            'reference_external': {'repo': REFERENCE_REPO, 'commit': REFERENCE_COMMIT},
            'env': class_to_dict(env.cfg),
            'train': class_to_dict(train),
            'seed': seed,
            'num_envs': NUM_ENVS,
            'steps_per_update': STEPS_PER_UPDATE,
            'total_updates': TOTAL_UPDATES,
            'start_update': start_update,
            'resume_checkpoint': resume_cp or None,
            'resume_checkpoint_sha256': sha(resume_cp) if resume_cp else None,
            'dof_names': list(env.dof_names),
            'body_names': list(env.body_names),
            'non_wheel_body_names': list(env.non_wheel_body_names),
            'nominal_total_mass_kg': env.nominal_total_mass_kg,
            'z1_limits_profile': 'upstream_a2wz1_wbc_training_wide_limits',
            'hard_lower': env.hard_lower.cpu().numpy().tolist(),
            'hard_upper': env.hard_upper.cpu().numpy().tolist(),
            'default_dof_pos': env.default_dof_pos.cpu().numpy().tolist(),
            'kp': env.p_gains.cpu().numpy().tolist(),
            'kd': env.d_gains.cpu().numpy().tolist(),
            'torque_limits': env.torque_limits.cpu().numpy().tolist(),
            'physics_material_audit': env.physics_material_audit,
            'physx_audit': env.physx_audit,
            'collision_filter_audit': env.collision_filter_audit,
            'actor_obs_dim': env.num_actor_obs,
            'critic_obs_dim': env.num_privileged_obs,
            'key_checkpoints': list(KEY_CHECKPOINTS),
            'gpu_uuid': os.environ.get('UNIFP_GPU_UUID', ''),
            'wheel_debug_spheres': 'retained',
            'wrist_camera_mounts': ['wrist_up_mount', 'wrist_down_mount'],
            'periodic_randomize_dof_props_removed': True,
        }
        write(run / 'effective-config.json', eff)
        write(run / 'recipe.json', {
            'plan_id': PLAN_ID,
            'stage': 'Isaac Gym full physics/asset alignment (restored wrist mounts + eff friction [0.50,1.20] + thickness=0 + collapse_fixed=False) + thigh_calf_mirror (-0.2) + collision (-0.5)',
            'reward_scales': {k: v for k, v in class_to_dict(env.cfg.rewards.scales).items() if v != 0},
            'ppo': class_to_dict(train.algorithm),
            'policy': class_to_dict(train.policy),
            'physx_audit': env.physx_audit,
            'material_audit': env.physics_material_audit,
        })
        write(run / 'randomization-samples.json', env.randomization_samples)
        write(run / 'initial-progress.json', {
            'update': start_update,
            'target_updates': TOTAL_UPDATES,
            'samples': start_update * NUM_ENVS * STEPS_PER_UPDATE,
        })

        obs = env.reset_all_and_fill_obs()
        env.episode_length_buf = torch.randint_like(env.episode_length_buf, high=int(env.max_episode_length))
        assert finite_tree(obs)
        assert obs['actor_obs'].shape == (NUM_ENVS, 234)
        assert obs['critic_obs'].shape == (NUM_ENVS, 114)

        j4_col = env.dof_names.index('joint4')
        j4_lo_thr = float(env.hard_lower[j4_col].item()) + 0.02

        for u in range(start_update + 1, TOTAL_UPDATES + 1):
            t_u = time.monotonic()
            env.low_speed_wheel_ramp = min(1.0, float(u - 1) / float(env.cfg.rewards.low_speed_wheel_ramp_updates))

            rew_sum = 0.0
            h_sum = 0.0
            pitch_sum = 0.0
            roll_sum = 0.0
            hip_sym_sq = 0.0
            thigh_sym_sq = 0.0
            calf_sym_sq = 0.0
            j4_sat_sum = 0.0
            nw_contact_sum = 0.0
            ended = 0
            timeouts = 0
            failed = 0
            base_c = 0
            bad_o = 0

            with torch.no_grad():
                for _ in range(STEPS_PER_UPDATE):
                    action = runner.alg.act(obs)
                    obs, reward, done, info = env.step(action)
                    assert finite_tree((action, obs, reward))
                    runner.alg.process_env_step(reward, done, info)

                    rew_sum += float(reward.mean().item())
                    h_sum += float(env.base_relative_height.mean().item())
                    pitch_sum += float(env.base_euler_xyz[:, 1].mean().item())
                    roll_sum += float(env.base_euler_xyz[:, 0].mean().item())
                    hip_sym_sq += float(((env.dof_pos[:, env.li[3]] + env.dof_pos[:, env.li[0]]).square()
                                        + (env.dof_pos[:, env.li[9]] + env.dof_pos[:, env.li[6]]).square()).mean().item()) * 0.5
                    thigh_sym_sq += float(((env.dof_pos[:, env.li[4]] - env.dof_pos[:, env.li[1]]).square()
                                          + (env.dof_pos[:, env.li[10]] - env.dof_pos[:, env.li[7]]).square()).mean().item()) * 0.5
                    calf_sym_sq += float(((env.dof_pos[:, env.li[5]] - env.dof_pos[:, env.li[2]]).square()
                                         + (env.dof_pos[:, env.li[11]] - env.dof_pos[:, env.li[8]]).square()).mean().item()) * 0.5
                    j4_sat_sum += float((env.dof_pos[:, j4_col] <= j4_lo_thr).float().mean().item())
                    nw_contact_sum += float((env.non_wheel_contact_count > 0.5).float().mean().item())

                    d_bool = done.bool()
                    to_bool = info['time_outs'].bool()
                    ended += int(d_bool.sum().item())
                    timeouts += int(to_bool.sum().item())
                    failed += int((d_bool & (~to_bool)).sum().item())
                    base_c += int(env.base_contact_buf.sum().item())
                    bad_o += int(env.bad_orientation_buf.sum().item())

                runner.alg.compute_returns(obs['critic_obs'])

            auditor.begin()
            losses = runner.alg.update()
            runner.completed_updates = u
            runner.current_learning_iteration = u
            done_updates = u
            status['completed_updates'] = u
            audit = auditor.finish(losses)

            if not audit['finite_all']:
                raise FloatingPointError(f'Non-finite update at u={u}: {audit}')
            assert all(math.isfinite(float(v)) for v in losses.values()), f'Non-finite losses at u={u}: {losses}'

            rec = {
                'update': u,
                'samples': u * NUM_ENVS * STEPS_PER_UPDATE,
                'wall_seconds': time.monotonic() - t_u,
                'total_wall_seconds': time.monotonic() - started,
                'low_speed_wheel_ramp': float(env.low_speed_wheel_ramp),
                'mean_reward': rew_sum / STEPS_PER_UPDATE,
                'mean_height_m': h_sum / STEPS_PER_UPDATE,
                'pitch_mean_deg': math.degrees(pitch_sum / STEPS_PER_UPDATE),
                'roll_mean_deg': math.degrees(roll_sum / STEPS_PER_UPDATE),
                'hip_sym_rms_rad': math.sqrt(max(hip_sym_sq / STEPS_PER_UPDATE, 0.0)),
                'thigh_sym_rms_rad': math.sqrt(max(thigh_sym_sq / STEPS_PER_UPDATE, 0.0)),
                'calf_sym_rms_rad': math.sqrt(max(calf_sym_sq / STEPS_PER_UPDATE, 0.0)),
                'joint4_lower_sat_rate': j4_sat_sum / STEPS_PER_UPDATE,
                'non_wheel_contact_rate': nw_contact_sum / STEPS_PER_UPDATE,
                'ended': ended,
                'timeouts': timeouts,
                'failed': failed,
                'base_contact': base_c,
                'bad_orientation': bad_o,
                'learning_rate': float(losses['learning_rate']),
                'mean_kl': float(losses['mean_kl']),
                'value_loss': float(losses['mean_value_loss']),
                'surrogate_loss': float(losses['mean_surrogate_loss']),
                'entropy_loss': float(losses['mean_entropy']),
                'std_leg_mean': float(losses['std_leg_mean']),
                'std_arm_mean': float(losses['std_arm_mean']),
                'std_wheel_mean': float(losses['std_wheel_mean']),
                'log_std_min': float(losses['log_std_min']),
                'log_std_max': float(losses['log_std_max']),
                'grad_steps': audit['policy_steps'],
                'weight_delta': audit['parameter_delta_L2'],
            }
            if 'episode' in env.extras and env.extras['episode']:
                rec['episode_rewards'] = {
                    k: float(v.item() if hasattr(v, 'item') else v)
                    for k, v in env.extras['episode'].items()
                }
            append(log_path, rec)

            if u % 50 == 0 or u == 1 or u == TOTAL_UPDATES:
                save_cp(models / 'last_complete.pt', runner, u)
                write(run / 'progress.json', {
                    'update': u,
                    'target_updates': TOTAL_UPDATES,
                    'samples': rec['samples'],
                    'mean_reward': rec['mean_reward'],
                    'mean_height_m': rec['mean_height_m'],
                    'pitch_mean_deg': rec['pitch_mean_deg'],
                    'roll_mean_deg': rec['roll_mean_deg'],
                    'thigh_sym_rms_rad': rec['thigh_sym_rms_rad'],
                    'calf_sym_rms_rad': rec['calf_sym_rms_rad'],
                    'non_wheel_contact_rate': rec['non_wheel_contact_rate'],
                    'failed': failed,
                    'learning_rate': rec['learning_rate'],
                    'mean_kl': rec['mean_kl'],
                    'wall_seconds': rec['total_wall_seconds'],
                })
                print(json.dumps({
                    'u': u,
                    'rew': round(rec['mean_reward'], 4),
                    'h': round(rec['mean_height_m'], 3),
                    'p': round(rec['pitch_mean_deg'], 2),
                    'r': round(rec['roll_mean_deg'], 2),
                    't_sym': round(rec['thigh_sym_rms_rad'], 3),
                    'c_sym': round(rec['calf_sym_rms_rad'], 3),
                    'nw': round(rec['non_wheel_contact_rate'], 4),
                    'fail': failed,
                    'lr': round(rec['learning_rate'], 6),
                    'kl': round(rec['mean_kl'], 4),
                    'std': [round(rec['std_leg_mean'], 3), round(rec['std_arm_mean'], 3), round(rec['std_wheel_mean'], 3)],
                    'sec': round(rec['wall_seconds'], 2),
                }), flush=True)

            if u in KEY_CHECKPOINTS:
                save_cp(models / f'model_{u}.pt', runner, u)

        status['passed'] = True
        status['final_checkpoint'] = str(models / f'model_{TOTAL_UPDATES}.pt')
        status['final_checkpoint_sha256'] = sha(models / f'model_{TOTAL_UPDATES}.pt')
    except BaseException:
        status['error'] = traceback.format_exc()
        raise
    finally:
        if env is not None:
            env.gym.destroy_sim(env.sim)
        status['wall_seconds'] = time.monotonic() - started
        write(run / 'result.json', status)


if __name__ == '__main__':
    main()
