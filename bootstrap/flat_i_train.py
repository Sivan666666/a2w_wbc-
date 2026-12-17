#!/usr/bin/env python3
"""From-scratch 12K PPO training on flat plane with candidate I rewards and 3-stage wheel-legged curriculum."""
import hashlib
import json
import os
import random
import signal
import sys
import time
import traceback
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))


def json_default(x):
    if hasattr(x, 'tolist'):
        return x.tolist()
    if hasattr(x, 'item'):
        return x.item()
    raise TypeError(type(x).__name__)


def write(path, payload):
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2, default=json_default) + '\n')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8388608), b''):
            h.update(chunk)
    return h.hexdigest()


def build(num_envs, seed, mode='train'):
    import isaacgym
    import legged_gym.envs  # noqa: F401
    from isaacgym import gymapi, gymutil
    import numpy as np
    import torch
    from legged_gym.envs.a2w.full_task import A2WFullTask
    from legged_gym.envs.a2w.full_task_config import A2WFullCfg, A2WFullPPO
    from legged_gym.utils import class_to_dict
    from bootstrap.flat_i_contract import (
        ORIG_EVAL_COMMAND_RANGES,
        ORIG_EVAL_RESAMPLING_TIME_S,
        PLAN_ID,
        TOTAL_UPDATES,
        TRAIN_RESAMPLING_TIME_S,
        apply_candidate_i_base_cfg,
    )

    torch.set_num_threads(2)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    cfg = apply_candidate_i_base_cfg(A2WFullCfg())
    cfg.env.num_envs = num_envs
    cfg.seed = seed

    if mode == 'train':
        cfg.commands.resampling_time = TRAIN_RESAMPLING_TIME_S
        cfg.commands.wheel_legged_mixture = True
        cfg.domain_rand.push_robots = False
        cfg.domain_rand.max_push_vel_xy = 0.0
    elif mode == 'eval':
        # Group A: original UniFP random evaluation sampler for historical comparability
        cfg.domain_rand.push_robots = False
        cfg.domain_rand.max_push_vel_xy = 0.0
        cfg.commands.wheel_legged_mixture = False
        cfg.commands.resampling_time = ORIG_EVAL_RESAMPLING_TIME_S
        cfg.commands.zero_vel_cmd_prob = 0.3
        cfg.commands.ranges.lin_vel_x = list(ORIG_EVAL_COMMAND_RANGES['lin_vel_x'])
        cfg.commands.ranges.lin_vel_y = list(ORIG_EVAL_COMMAND_RANGES['lin_vel_y'])
        cfg.commands.ranges.ang_vel_yaw = list(ORIG_EVAL_COMMAND_RANGES['ang_vel_yaw'])
        cfg.noise.add_noise = True
    elif mode == 'steady':
        # Group B: 8 steady-state regimes, 30s, episode_length_s=31s, noise off
        cfg.domain_rand.push_robots = False
        cfg.domain_rand.max_push_vel_xy = 0.0
        cfg.commands.wheel_legged_mixture = False
        cfg.env.episode_length_s = 31.0
        cfg.env.teleop_mode = True
        cfg.noise.add_noise = False
    elif mode == 'sequence':
        # Group C: 90s continuous sequence, episode_length_s=95s, noise on
        cfg.domain_rand.push_robots = False
        cfg.domain_rand.max_push_vel_xy = 0.0
        cfg.commands.wheel_legged_mixture = False
        cfg.env.episode_length_s = 95.0
        cfg.env.teleop_mode = True
        cfg.noise.add_noise = True
    else:
        raise ValueError(f'Unknown build mode: {mode}')

    train = A2WFullPPO()
    train.seed = seed
    train.runner.experiment_name = PLAN_ID
    train.runner.max_iterations = TOTAL_UPDATES

    sim = gymapi.SimParams()
    gymutil.parse_sim_config(class_to_dict(cfg.sim), sim)
    sim.use_gpu_pipeline = True
    sim.physx.use_gpu = True
    sim.physx.num_threads = 2

    env = A2WFullTask(cfg, sim, gymapi.SIM_PHYSX, 'cuda:0', True)
    assert Path(sys.modules[type(env).__module__].__file__).resolve() == CODE / 'legged_gym/envs/a2w/full_task.py'
    assert Path(legged_gym.__file__).resolve() == CODE / 'legged_gym/__init__.py'
    assert env.cfg.terrain.mesh_type == 'plane' and env.terrain is None and env.height_samples is None
    assert env.cfg.asset.self_collisions == 0 and env.cfg.commands.force_start_step == 8000
    expected = {k: v for k, v in class_to_dict(env.cfg.rewards.scales).items() if v != 0}
    assert set(env.reward_names) == set(expected)
    assert all(abs(env.reward_scales[k] - v * env.dt) < 1e-10 for k, v in expected.items())

    run = Path(os.environ['UNIFP_RUN'])
    write(run / 'reward-physics-audit.json', dict(
        passed=True,
        mode=mode,
        active_reward_scales=env.reward_scales,
        unscaled_weights=expected,
        wheel_pose_cfg=env.cfg.rewards.wheel_pose,
        ground='isaacgym native plane z=0 (analytical height and wheel gap)',
        self_collisions=env.cfg.asset.self_collisions,
        fixed_filters=env.collision_filter_audit,
        push_robots=env.cfg.domain_rand.push_robots,
        force_start_update=env.cfg.commands.force_start_step,
        environment_module=sys.modules[type(env).__module__].__file__,
        control_dt=env.dt,
        physics_dt=env.sim_params.dt,
    ))
    return env, train


def randomize_start_episode_age(env):
    import torch
    env.episode_length_buf = torch.randint_like(env.episode_length_buf, high=int(env.max_episode_length))


def main():
    import isaacgym
    import legged_gym.envs  # noqa: F401
    import numpy as np
    import torch
    from legged_gym.b2_gym_learn.ppo_cse_pf.on_policy_runner import OnPolicyRunner
    from legged_gym.utils import class_to_dict
    from bootstrap.flat_i_contract import (
        BASELINE_COMMIT,
        BASELINE_DELIVERY,
        BASELINE_RECIPE_SHA256,
        BOUNDARY_CHECKPOINTS,
        NUM_ENVS,
        PLAN_ID,
        SAVE_INTERVAL,
        STEPS_PER_UPDATE,
        TOTAL_UPDATES,
        TRAIN_SEED,
        curriculum_state,
    )
    from bootstrap.full_task_utils import UpdateAudit, append, cpu_tree, finite_tree
    from bootstrap.verify_resume import snapshot

    run = Path(os.environ['UNIFP_RUN'])
    models = run / 'models'
    models.mkdir(parents=True, exist_ok=True)
    env = None
    runner = None
    writer = None
    status = {'completed_updates': 0, 'passed': False}
    started = time.monotonic()
    samples = []

    def interrupted(signum, frame):
        raise InterruptedError(f'Training interrupted by signal {signum}')

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)

    try:
        env, train = build(NUM_ENVS, TRAIN_SEED, mode='train')
        init_curr = curriculum_state(1)
        env.apply_curriculum_state(init_curr)

        recipe = {
            'plan_id': PLAN_ID,
            'baseline_commit': BASELINE_COMMIT,
            'baseline_delivery': BASELINE_DELIVERY,
            'baseline_recipe_sha256': BASELINE_RECIPE_SHA256,
            'env': class_to_dict(env.cfg),
            'train': class_to_dict(train),
            'startup_episode_age': 'torch.randint_like(episode_length_buf, high=int(max_episode_length)) before first training rollout',
            'from_scratch': True,
            'curriculum': {
                'stage1': curriculum_state(1),
                'stage2_start': curriculum_state(4001),
                'stage2_end': curriculum_state(8000),
                'stage3': curriculum_state(8001),
            },
        }
        fingerprint = hashlib.sha256(json.dumps(recipe, sort_keys=True, default=json_default).encode()).hexdigest()

        write(run / 'effective-config.json', dict(
            recipe=recipe,
            recipe_sha256=fingerprint,
            python=sys.executable,
            torch=torch.__version__,
            module_paths={
                'torch': torch.__file__,
                'environment': sys.modules[type(env).__module__].__file__,
                'isaacgym': isaacgym.__file__,
            },
            cache_environment={k: v for k, v in os.environ.items() if k in [
                'PYTHONPATH', 'TORCH_EXTENSIONS_DIR', 'XDG_CACHE_HOME', 'TMPDIR',
                'CUDA_CACHE_PATH', 'UNIFP_ROOT', 'UNIFP_CODE',
            ]},
            mappings={
                'actions': env.ai.tolist(),
                'legs': env.li.tolist(),
                'wheels': env.wi.tolist(),
                'arm': env.ari.tolist(),
                'gripper': env.gi,
                'bodies': env.body_names_to_idx,
            },
            collision_filter=env.collision_filter_audit,
            actor_properties=env.actor_properties,
        ))
        np.savez_compressed(
            run / 'environment.npz',
            terrain_mesh_type=np.array('plane'),
            origins=env.env_origins.cpu().numpy(),
            mass_parameters=env.mass_params_tensor.cpu().numpy(),
            friction=env.friction_coeffs_tensor.cpu().numpy(),
            motor_strength=env.motor_strength.cpu().numpy(),
            default_q=env.default_dof_pos.cpu().numpy(),
            kp=env.p_gains.cpu().numpy(),
            kd=env.d_gains.cpu().numpy(),
        )
        write(run / 'reward-term-order.json', env.reward_names)
        write(run / 'randomization-samples.json', {
            'samples': env.randomization_samples[:16],
            'total_envs': len(env.randomization_samples),
            'mass_label_semantics': 'actual minus nominal mass in kg; unchanged privileged-observation contract',
        })

        runner = OnPolicyRunner(env, class_to_dict(train), log_dir=None, device=env.device)
        runner.audit_run = run
        runner.completed_updates = 0
        audit = UpdateAudit(runner)

        resume_env = os.environ.get('UNIFP_RESUME_CHECKPOINT', '').strip()
        if resume_env:
            resume_path = Path(resume_env).resolve(strict=True)
            runner.load(str(resume_path))
            runner.completed_updates = int(runner.current_learning_iteration)
            status['completed_updates'] = runner.completed_updates
            write(run / 'resume.json', {
                'checkpoint': str(resume_path),
                'checkpoint_sha256': sha(resume_path),
                'resumed_update': runner.completed_updates,
                'training_state': runner.training_state_dict(),
            })
        else:
            # Fresh from-scratch initialization: re-apply stage 1 commands after runner's initial env.reset()
            env.apply_curriculum_state(init_curr)
            all_ids = torch.arange(env.num_envs, device=env.device)
            env._resample_commands(all_ids)
            env.compute_observations()
            np.savez_compressed(
                run / 'initial-state.npz',
                root=env.root_states.cpu().numpy(),
                dof=env.dof_state.cpu().numpy(),
                commands=env.commands.cpu().numpy(),
                obs=env.get_observations()['obs'].cpu().numpy(),
            )

        randomize_start_episode_age(env)
        startup_ages = env.episode_length_buf.cpu().numpy().copy()
        physical_ages = env.physical_episode_steps.cpu().numpy().copy()
        np.savez_compressed(
            run / 'startup-episode-ages.npz',
            episode_length=startup_ages,
            physical_steps=physical_ages,
            max_episode_length=np.array(env.max_episode_length),
        )

        def save(path, kind):
            runner.current_learning_iteration = runner.completed_updates
            temp = path.with_suffix('.tmp')
            runner.save(str(temp))
            cp = torch.load(temp, map_location='cpu')
            cp['recipe_sha256'] = fingerprint
            cp['recipe'] = recipe
            torch.save(cp, temp)
            temp.replace(path)
            append(run / 'checkpoints.jsonl', {
                'file': str(path),
                'sha256': sha(path),
                'iteration': runner.completed_updates,
                'kind': kind,
            })

        if runner.completed_updates == 0:
            save(models / 'model_0.pt', 'initial_from_scratch')

        obs = env.get_observations()
        loop_streak = 0
        coverage_streak = 0
        force_streak = 0
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(run / 'tensorboard'))

        for update in range(runner.completed_updates + 1, TOTAL_UPDATES + 1):
            t0 = time.monotonic()
            curr = curriculum_state(update)
            env.apply_curriculum_state(curr)
            if update in (1, 4000, 4001, 8000, 8001, 12000) or update % 500 == 0:
                append(run / 'curriculum.jsonl', curr)

            reward_sum = 0.0
            ended = short = failed = old = move = force_rows = cmd_force_rows = 0
            min_age = 10**9
            max_age = 0
            reward_terms_sum = torch.zeros(len(env.reward_names), device=env.device)
            force_max = 0.0
            write(run / 'in-progress.json', {'update': update, 'stage': curr['stage'], 'phase': 'rollout'})

            for step in range(STEPS_PER_UPDATE):
                with torch.no_grad():
                    action = runner.alg.act(obs['obs'], obs['privileged_obs'], obs['obs_pred'])
                    before = obs
                    command = env.commands[:, :3].clone()
                    obs, reward, done, info = env.step(action)
                    assert finite_tree((obs, reward, action, env.root_states, env.dof_state, env.forces))
                    runner.alg.process_env_step(reward, done, info)
                    assert torch.equal(runner.alg.storage.observations[step], before['obs'])
                    reward_terms_sum += torch.stack([env.last_reward_terms[k].sum() for k in env.reward_names])
                    c = env.capture
                    if update <= 8000 and (c['force'].abs().max() > 0 or c['force_cmd'].abs().max() > 0):
                        raise RuntimeError(f'Unexpected force at update {update} before force_start_step=8000')
                    ages = c['physical_episode_steps']
                    term = c['done'].bool()
                    ended += int(term.sum())
                    short += int((term & (ages <= 5)).sum())
                    failed += int((term & ~c['timeout']).sum())
                    old += int((ages >= 10).sum())
                    move += int((command.norm(dim=1) > 1e-4).sum())
                    f_nz = int((c['force'].norm(dim=1) > 1e-6).sum())
                    fc_nz = int((c['force_cmd'].norm(dim=1) > 1e-6).sum())
                    force_rows += f_nz
                    cmd_force_rows += fc_nz
                    f_abs = float(c['force'].abs().max())
                    force_max = max(force_max, f_abs)
                    min_age = min(min_age, int(ages.min()))
                    max_age = max(max_age, int(ages.max()))
                    reward_sum += float(reward.sum())
                    if update >= 8000 or step == 0:
                        append(run / 'force-coverage.jsonl', {
                            'update': update, 'step': step, 'global_steps': env.global_steps,
                            'force_nonzero': f_nz, 'force_command_nonzero': fc_nz,
                            'max_abs_N': f_abs, 'base_force_max': float(c['base_force'].abs().max()),
                        })
                    if step == STEPS_PER_UPDATE - 1:
                        row_s = {k: v[:8].cpu().numpy() for k, v in c.items()}
                        row_s['weighted_reward_terms'] = torch.stack(
                            [env.last_reward_terms[k][:8] for k in env.reward_names], dim=-1
                        ).cpu().numpy()
                        row_s['update'] = np.array(update)
                        samples.append(row_s)

            with torch.no_grad():
                runner.alg.compute_returns(obs['privileged_obs'])
            write(run / 'in-progress.json', {'update': update, 'stage': curr['stage'], 'phase': 'optimizer'})
            audit.begin()
            losses = runner.alg.update()
            auditrow = audit.finish(losses)

            runner.completed_updates = update
            runner.current_learning_iteration = update
            runner.tot_timesteps = update * STEPS_PER_UPDATE * NUM_ENVS
            runner.tot_time += time.monotonic() - t0

            loop = ended >= NUM_ENVS and short / max(ended, 1) >= 0.95 and old / (STEPS_PER_UPDATE * NUM_ENVS) <= 0.001
            loop_streak = loop_streak + 1 if loop else 0
            coverage_streak = coverage_streak + 1 if move == 0 else 0
            force_streak = force_streak + 1 if update > 8000 and (force_rows == 0 or cmd_force_rows == 0) else 0

            row = dict(
                update=update,
                stage=curr['stage'],
                alpha=curr['alpha'],
                global_steps=env.global_steps,
                samples=runner.tot_timesteps,
                mean_reward=reward_sum / (STEPS_PER_UPDATE * NUM_ENVS),
                ended=ended,
                failed=failed,
                short_episodes=short,
                age_ge10_rows=old,
                min_age=min_age,
                max_age=max_age,
                moving_command_rows=move,
                nonzero_force_rows=force_rows,
                nonzero_force_command_rows=cmd_force_rows,
                max_force_N=force_max,
                short_loop_streak=loop_streak,
                missing_motion_streak=coverage_streak,
                missing_force_streak=force_streak,
                reward_terms={k: float(v / (STEPS_PER_UPDATE * NUM_ENVS)) for k, v in zip(env.reward_names, reward_terms_sum)},
                losses=losses,
                learning_rate=runner.alg.learning_rate,
                seconds=time.monotonic() - t0,
                **auditrow,
            )
            append(run / 'training.jsonl', row)
            write(run / 'progress.json', row)
            for k in ('mean_reward', 'failed', 'learning_rate', 'nonzero_force_rows'):
                writer.add_scalar(k, row[k], update)

            if update % 50 == 0 or update in BOUNDARY_CHECKPOINTS or update == TOTAL_UPDATES:
                save(models / 'last_complete.pt', 'rolling')
            if update % SAVE_INTERVAL == 0 or update in BOUNDARY_CHECKPOINTS or max(loop_streak, coverage_streak, force_streak) >= 32:
                save(models / f'model_{update}.pt', 'periodic_or_boundary')
                if samples:
                    np.savez_compressed(
                        run / f'trace-{update:05d}.npz',
                        **{k: np.stack([r[k] for r in samples]) for k in samples[0]},
                    )
                    samples = []
            status['completed_updates'] = update
            if update == 1 or update % 50 == 0 or update in (4000, 4001, 8000, 8001, 12000):
                print(json.dumps({
                    'u': update, 'st': curr['stage'], 'rew': round(row['mean_reward'], 4),
                    'fail': failed, 'lr': row['learning_rate'], 'f_nz': force_rows,
                    'sec': round(row['seconds'], 2),
                }), flush=True)
            if loop_streak >= 32:
                raise RuntimeError('Persistent short-episode reset loop: required early stop')
            if coverage_streak >= 32:
                raise RuntimeError('Lost motion command coverage: required early stop')
            if force_streak >= 32:
                raise RuntimeError('Lost force task coverage: required early stop')

        status['passed'] = True
    except BaseException:
        status['error'] = traceback.format_exc()
        if runner is not None:
            torch.save({'non_resumable_failure': cpu_tree(snapshot(runner))}, run / 'failure-state.pt')
        raise
    finally:
        if writer is not None:
            writer.close()
        if samples:
            np.savez_compressed(
                run / 'trace-final.npz',
                **{k: np.stack([r[k] for r in samples]) for k in samples[0]},
            )
        status['wall_seconds'] = time.monotonic() - started
        write(run / 'result.json', status)
        if env is not None:
            env.gym.destroy_sim(env.sim)


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        result = Path(os.environ['UNIFP_RUN']) / 'result.json'
        if not result.exists():
            write(result, {'passed': False, 'completed_updates': None, 'stage': 'startup', 'error': traceback.format_exc()})
        raise
