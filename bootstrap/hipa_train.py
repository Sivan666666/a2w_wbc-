#!/usr/bin/env python3
"""Stage A 10K from-scratch PPO training for a2w_wbc- Hip-A + UniFP 32-step estimator pre-warming."""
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
    from legged_gym.envs.a2w.hipa_task import A2WHipATask
    from legged_gym.envs.a2w.hipa_task_config import A2WHipACfg, A2WHipAPPO
    from legged_gym.utils import class_to_dict
    from bootstrap.hipa_contract import EXPECTED_ACTIVE_REWARDS, PLAN_ID, TOTAL_UPDATES

    torch.set_num_threads(2)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    cfg = A2WHipACfg()
    cfg.env.num_envs = num_envs
    cfg.seed = seed

    if mode == 'train':
        pass
    elif mode == 'steady':
        cfg.env.episode_length_s = 31.0
        cfg.env.teleop_mode = True
        cfg.noise.add_noise = False
        cfg.domain_rand.randomize_pd_gains = False
        cfg.domain_rand.randomize_action_delay = False
    elif mode == 'random':
        cfg.env.episode_length_s = 20.0
        cfg.env.teleop_mode = False
        cfg.noise.add_noise = True
        cfg.domain_rand.randomize_pd_gains = False
        cfg.domain_rand.randomize_action_delay = False
    elif mode == 'sequence':
        cfg.env.episode_length_s = 65.0
        cfg.env.teleop_mode = True
        cfg.noise.add_noise = True
        cfg.domain_rand.randomize_pd_gains = False
        cfg.domain_rand.randomize_action_delay = False
    else:
        raise ValueError(f'Unknown mode: {mode}')

    train = A2WHipAPPO()
    train.seed = seed
    train.runner.experiment_name = PLAN_ID
    train.runner.max_iterations = TOTAL_UPDATES

    sim = gymapi.SimParams()
    gymutil.parse_sim_config(class_to_dict(cfg.sim), sim)
    sim.use_gpu_pipeline = True
    sim.physx.use_gpu = True
    sim.physx.num_threads = 2

    env = A2WHipATask(cfg, sim, gymapi.SIM_PHYSX, 'cuda:0', True)
    assert Path(sys.modules[type(env).__module__].__file__).resolve() == CODE / 'legged_gym/envs/a2w/hipa_task.py'
    assert env.cfg.terrain.mesh_type == 'plane' and env.terrain is None and env.height_samples is None
    assert env.cfg.asset.self_collisions == 1 and env.cfg.domain_rand.push_robots is False
    expected = {k: v for k, v in class_to_dict(env.cfg.rewards.scales).items() if v != 0}
    assert expected == EXPECTED_ACTIVE_REWARDS and set(env.reward_names) == set(expected)
    assert all(abs(env.reward_scales[k] - v * env.dt) < 1e-10 for k, v in expected.items())

    run = Path(os.environ['UNIFP_RUN'])
    write(run / 'reward-physics-audit.json', dict(
        passed=True,
        mode=mode,
        active_reward_count=len(expected),
        active_reward_scales=env.reward_scales,
        unscaled_weights=expected,
        ground='isaacgym native plane z=0',
        self_collisions=env.cfg.asset.self_collisions,
        push_robots=env.cfg.domain_rand.push_robots,
        entropy_coef=train.algorithm.entropy_coef,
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
    from legged_gym.b2_gym_learn.ppo_cse_pf.on_policy_runner import OnPolicyRunner
    from legged_gym.utils import class_to_dict
    from bootstrap.full_task_utils import UpdateAudit, append, cpu_tree, finite_tree
    from bootstrap.hipa_contract import (
        BASE_REPO_ANCHOR,
        KEY_CHECKPOINTS,
        NUM_ENVS,
        PLAN_ID,
        REFERENCE_COMMIT,
        REFERENCE_REPO,
        SAVE_INTERVAL,
        STEPS_PER_UPDATE,
        TOTAL_UPDATES,
        TRAIN_SEED,
    )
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
        recipe = {
            'plan_id': PLAN_ID,
            'stage': 'Stage A (non-force Hip-A + UniFP estimator pre-warming)',
            'base_repo_anchor': BASE_REPO_ANCHOR,
            'reference_external_repo': REFERENCE_REPO,
            'reference_external_commit': REFERENCE_COMMIT,
            'env': class_to_dict(env.cfg),
            'train': class_to_dict(train),
            'from_scratch': True,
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
                'hips_fr_fl_rr_rl': env.hip_indices.tolist(),
                'bodies': env.body_names_to_idx,
            },
            actor_properties=env.actor_properties,
        ))
        np.savez_compressed(
            run / 'environment.npz',
            terrain_mesh_type=np.array('plane'),
            origins=env.env_origins.cpu().numpy(),
            mass_parameters=env.mass_params_tensor.cpu().numpy(),
            friction=env.friction_coeffs_tensor.cpu().numpy(),
            default_q=env.default_dof_pos.cpu().numpy(),
            kp=env.p_gains.cpu().numpy(),
            kd=env.d_gains.cpu().numpy(),
        )
        write(run / 'reward-term-order.json', env.reward_names)
        write(run / 'randomization-samples.json', {'samples': env.randomization_samples})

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
            np.savez_compressed(
                run / 'initial-state.npz',
                root=env.root_states.cpu().numpy(),
                dof=env.dof_state.cpu().numpy(),
                commands=env.commands.cpu().numpy(),
                obs=env.get_observations()['obs'].cpu().numpy(),
            )

        env.episode_length_buf = torch.randint_like(env.episode_length_buf, high=int(env.max_episode_length))

        def save(path, kind):
            runner.current_learning_iteration = runner.completed_updates
            temp = path.with_suffix('.tmp')
            runner.save(str(temp))
            cp = torch.load(temp, map_location='cpu')
            cp['recipe_sha256'] = fingerprint
            cp['recipe'] = recipe
            cp['low_speed_wheel_ramp'] = float(env.low_speed_wheel_ramp)
            torch.save(cp, temp)
            temp.replace(path)
            append(run / 'checkpoints.jsonl', {
                'file': str(path), 'sha256': sha(path),
                'iteration': runner.completed_updates, 'kind': kind,
            })

        if runner.completed_updates == 0:
            env.low_speed_wheel_ramp = 0.0
            save(models / 'model_0.pt', 'initial_from_scratch')

        obs = env.get_observations()
        loop_streak = 0
        coverage_streak = 0
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(run / 'tensorboard'))
        ramp_n = float(env.cfg.rewards.low_speed_wheel_ramp_updates)

        for update in range(runner.completed_updates + 1, TOTAL_UPDATES + 1):
            t0 = time.monotonic()
            env.low_speed_wheel_ramp = min(1.0, update / ramp_n)
            reward_sum = 0.0
            ended = short = failed = old = move = 0
            reward_terms_sum = torch.zeros(len(env.reward_names), device=env.device)
            write(run / 'in-progress.json', {'update': update, 'phase': 'rollout'})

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
                    assert float(c['force'].abs().max()) == 0.0 and float(c['force_cmd'].abs().max()) == 0.0
                    ages = c['physical_episode_steps']
                    term = c['done'].bool()
                    ended += int(term.sum())
                    short += int((term & (ages <= 5)).sum())
                    failed += int((term & ~c['timeout']).sum())
                    old += int((ages >= 10).sum())
                    move += int((command.norm(dim=1) > 1e-4).sum())
                    reward_sum += float(reward.sum())
                    if step == STEPS_PER_UPDATE - 1:
                        row_s = {k: v[:8].cpu().numpy() for k, v in c.items()}
                        row_s['weighted_reward_terms'] = torch.stack(
                            [env.last_reward_terms[k][:8] for k in env.reward_names], dim=-1
                        ).cpu().numpy()
                        row_s['update'] = np.array(update)
                        samples.append(row_s)

            with torch.no_grad():
                runner.alg.compute_returns(obs['privileged_obs'])
            write(run / 'in-progress.json', {'update': update, 'phase': 'optimizer'})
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

            row = dict(
                update=update,
                global_steps=env.global_steps,
                samples=runner.tot_timesteps,
                low_speed_wheel_ramp=env.low_speed_wheel_ramp,
                mean_reward=reward_sum / (STEPS_PER_UPDATE * NUM_ENVS),
                ended=ended,
                failed=failed,
                short_episodes=short,
                age_ge10_rows=old,
                moving_command_rows=move,
                short_loop_streak=loop_streak,
                missing_motion_streak=coverage_streak,
                reward_terms={k: float(v / (STEPS_PER_UPDATE * NUM_ENVS)) for k, v in zip(env.reward_names, reward_terms_sum)},
                losses=losses,
                learning_rate=runner.alg.learning_rate,
                seconds=time.monotonic() - t0,
                **auditrow,
            )
            append(run / 'training.jsonl', row)
            write(run / 'progress.json', row)
            for k in ('mean_reward', 'failed', 'learning_rate'):
                writer.add_scalar(k, row[k], update)

            if update % 50 == 0 or update in KEY_CHECKPOINTS:
                save(models / 'last_complete.pt', 'rolling')
            if update % SAVE_INTERVAL == 0 or update in KEY_CHECKPOINTS or max(loop_streak, coverage_streak) >= 32:
                save(models / f'model_{update}.pt', 'periodic_or_key')
                if samples:
                    np.savez_compressed(
                        run / f'trace-{update:05d}.npz',
                        **{k: np.stack([r[k] for r in samples]) for k in samples[0]},
                    )
                    samples = []
            status['completed_updates'] = update
            if update == 1 or update % 50 == 0 or update in KEY_CHECKPOINTS:
                print(json.dumps({
                    'u': update, 'ramp': round(env.low_speed_wheel_ramp, 3),
                    'rew': round(row['mean_reward'], 4), 'fail': failed,
                    'lr': row['learning_rate'], 'sec': round(row['seconds'], 2),
                }), flush=True)
            if loop_streak >= 32:
                raise RuntimeError('Persistent short-episode reset loop: early stop')
            if coverage_streak >= 32:
                raise RuntimeError('Lost motion command coverage: early stop')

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
