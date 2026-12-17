#!/usr/bin/env python3
"""10K from-scratch training for 100% 1:1 source-parity a2w_wbc- Hip-A inside Isaac Gym 1.0rc3."""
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


class UpdateAuditSource:
    """Audit single-Adam RSL-RL PPO steps per update (unclamped log_std, no estimator)."""

    def __init__(self, runner):
        import torch
        self.r = runner
        self.current = None
        opt = runner.alg.optimizer
        original = opt.step

        def step(*args, _opt=opt, _original=original, **kwargs):
            grads = [p.grad.detach().flatten() for g in _opt.param_groups for p in g['params'] if p.grad is not None]
            if not grads:
                raise RuntimeError('policy optimizer called without any gradient')
            vec = torch.cat(grads)
            if not bool(torch.isfinite(vec).all()):
                raise FloatingPointError('Nonfinite policy gradients')
            norm = float(vec.norm().item())
            res = _original(*args, **kwargs)
            self.current['policy_steps'] += 1
            self.current['policy_grad_norm'].append(norm)
            return res

        opt.step = step

    def begin(self):
        self.current = dict(policy_steps=0, policy_grad_norm=[])
        self.before_ac = {k: v.detach().clone() for k, v in self.r.alg.actor_critic.named_parameters()}

    def finish(self, losses):
        import torch
        from bootstrap.full_task_utils import finite_tree
        alg = self.r.alg
        expected_steps = alg.num_learning_epochs * alg.num_mini_batches
        assert self.current['policy_steps'] == expected_steps, (self.current['policy_steps'], expected_steps)
        assert finite_tree(losses)
        assert finite_tree(alg.actor_critic.state_dict())
        assert finite_tree(alg.optimizer.state_dict())
        assert bool((alg.actor_critic.std > 0).all())

        delta = {}
        for prefix in ('actor', 'critic', 'log_std'):
            ts = [
                ((v.detach() - self.before_ac[k]) ** 2).sum()
                for k, v in alg.actor_critic.named_parameters()
                if k == prefix or k.startswith(prefix + '.')
            ]
            delta[prefix] = float(torch.stack(ts).sum().sqrt().item())

        cur = self.current
        vals = cur.pop('policy_grad_norm')
        cur['policy_grad_norm_min'] = min(vals)
        cur['policy_grad_norm_max'] = max(vals)
        cur['parameter_delta_L2'] = delta
        cur['finite_all'] = True
        self.before_ac = None
        self.current = None
        return cur


def build(num_envs, seed, mode='train'):
    import isaacgym
    import legged_gym.envs  # noqa: F401
    from isaacgym import gymapi, gymutil
    import numpy as np
    import torch
    from legged_gym.envs.a2w.hipa_source_config import A2WHipASourceCfg, A2WHipASourceTrainCfg
    from legged_gym.envs.a2w.hipa_source_task import A2WHipASourceTask
    from legged_gym.utils import class_to_dict
    from bootstrap.hipa_source_contract import EXPECTED_ACTIVE_REWARDS, PLAN_ID, TOTAL_UPDATES

    torch.set_num_threads(2)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    cfg = A2WHipASourceCfg()
    cfg.env.num_envs = num_envs
    cfg.seed = seed

    if mode == 'train':
        pass
    elif mode in ('steady', 'r0_pointing'):
        cfg.env.episode_length_s = 31.0
        cfg.env.teleop_mode = True
        cfg.noise.add_noise = False
        cfg.domain_rand.randomize_pd_gains = False
        cfg.domain_rand.randomize_action_delay = False
    elif mode == 'random':
        cfg.env.episode_length_s = 20.0
        cfg.env.teleop_mode = False
        cfg.noise.add_noise = False
        cfg.domain_rand.randomize_pd_gains = False
        cfg.domain_rand.randomize_action_delay = False
    elif mode == 'sequence':
        cfg.env.episode_length_s = 65.0
        cfg.env.teleop_mode = True
        cfg.noise.add_noise = False
        cfg.domain_rand.randomize_pd_gains = False
        cfg.domain_rand.randomize_action_delay = False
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

    train = A2WHipASourceTrainCfg()
    train.seed = seed
    train.runner.experiment_name = PLAN_ID
    train.runner.max_iterations = TOTAL_UPDATES

    sim = gymapi.SimParams()
    gymutil.parse_sim_config(class_to_dict(cfg.sim), sim)
    sim.use_gpu_pipeline = True
    sim.physx.use_gpu = True
    sim.physx.num_threads = 2

    env = A2WHipASourceTask(cfg, sim, gymapi.SIM_PHYSX, 'cuda:0', True)
    assert Path(sys.modules[type(env).__module__].__file__).resolve() == CODE / 'legged_gym/envs/a2w/hipa_source_task.py'
    assert env.cfg.terrain.mesh_type == 'plane' and env.terrain is None and env.height_samples is None
    assert env.cfg.asset.self_collisions == 1 and env.cfg.asset.replace_cylinder_with_capsule is False
    assert env.cfg.domain_rand.push_robots is False and env.cfg.normalization.clip_actions is None
    assert env.num_dofs == 22 and env.num_actor_obs == 234 and env.num_privileged_obs == 114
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
        physics_material_audit=env.physics_material_audit,
        self_collisions=env.cfg.asset.self_collisions,
        replace_cylinder_with_capsule=env.cfg.asset.replace_cylinder_with_capsule,
        push_robots=env.cfg.domain_rand.push_robots,
        clip_actions=env.cfg.normalization.clip_actions,
        num_dofs=env.num_dofs,
        num_bodies=env.num_bodies,
        termination_bodies=env.collision_filter_audit['termination_bodies'],
        non_wheel_collision_bodies=env.collision_filter_audit['non_wheel_collision_bodies'],
        num_actor_obs=env.num_actor_obs,
        num_privileged_obs=env.num_privileged_obs,
        entropy_coef=train.algorithm.entropy_coef,
        add_noise=env.add_noise,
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
    from bootstrap.hipa_source_contract import (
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
            'stage': '1:1 Pure Source-Repo (a2w_wbc- Hip-A, 5d1555f) Parity Comparison inside Isaac Gym 1.0rc3',
            'base_repo_anchor': BASE_REPO_ANCHOR,
            'reference_external_repo': REFERENCE_REPO,
            'reference_external_commit': REFERENCE_COMMIT,
            'env': class_to_dict(env.cfg),
            'train': class_to_dict(train),
            'from_scratch': True,
        }
        fingerprint = hashlib.sha256(json.dumps(recipe, sort_keys=True, default=json_default).encode()).hexdigest()

        j4_idx = env.dof_names.index('joint4')
        j4_lower = float(env.hard_lower[j4_idx].item())

        write(run / 'effective-config.json', dict(
            recipe=recipe,
            recipe_sha256=fingerprint,
            python=sys.executable,
            torch=torch.__version__,
            module_paths={
                'torch': torch.__file__,
                'environment': sys.modules[type(env).__module__].__file__,
                'isaacgym': isaacgym.__file__,
                'learner': sys.modules[SourceRunner.__module__].__file__,
            },
            cache_environment={k: v for k, v in os.environ.items() if k in [
                'PYTHONPATH', 'TORCH_EXTENSIONS_DIR', 'XDG_CACHE_HOME', 'TMPDIR',
                'CUDA_CACHE_PATH', 'UNIFP_ROOT', 'UNIFP_CODE',
            ]},
            physics_material_audit=env.physics_material_audit,
            mappings={
                'dof_names': list(env.dof_names),
                'actions_active_22': env.ai.tolist(),
                'legs_fr_fl_rr_rl_12': env.li.tolist(),
                'arm_6': env.ari.tolist(),
                'wheels_fr_fl_rr_rl_4': env.wi.tolist(),
                'hips_fr_fl_rr_rl_4': env.hip_indices.tolist(),
                'delay_groups': {k: v.tolist() for k, v in env.delay_group_indices.items()},
                'wheel_bodies_fr_fl_rr_rl': env.wheel_body_fr_fl_rr_rl_indices.tolist(),
                'bodies': env.body_names_to_idx,
                'termination_bodies': env.collision_filter_audit['termination_bodies'],
                'non_wheel_collision_bodies': env.collision_filter_audit['non_wheel_collision_bodies'],
            },
            actor_properties=env.actor_properties,
        ))
        np.savez_compressed(
            run / 'environment.npz',
            terrain_mesh_type=np.array('plane'),
            origins=env.env_origins.cpu().numpy(),
            body_mass_scale_delta=env.body_mass_scale_delta.cpu().numpy(),
            body_inertia_scale=env.body_inertia_scale.cpu().numpy(),
            base_com_offset=env.base_com_offset.cpu().numpy(),
            friction=env.friction_coeffs_tensor.cpu().numpy(),
            restitution=env.restitution_coeffs.squeeze(-1).cpu().numpy(),
            default_q=env.default_dof_pos.cpu().numpy(),
            kp=env.p_gains.cpu().numpy(),
            kd=env.d_gains.cpu().numpy(),
        )
        write(run / 'reward-term-order.json', env.reward_names)
        write(run / 'randomization-samples.json', {'samples': env.randomization_samples})

        runner = SourceRunner(env, class_to_dict(train), device=env.device)
        audit = UpdateAuditSource(runner)

        resume_env = os.environ.get('UNIFP_RESUME_CHECKPOINT', '').strip()
        if resume_env:
            resume_path = Path(resume_env).resolve(strict=True)
            runner.load(str(resume_path), load_optimizer=True, restore_rng=True)
            status['completed_updates'] = runner.completed_updates
            write(run / 'resume.json', {
                'checkpoint': str(resume_path),
                'checkpoint_sha256': sha(resume_path),
                'resumed_update': runner.completed_updates,
                'training_state': runner.training_state_dict(),
            })
        else:
            obs0 = env.get_observations()
            assert float(env.actor_obs_history[:, 0, 3:6].norm(dim=-1).min()) > 0.5, 'Reset actor history has zero gravity!'
            assert float(env.actor_obs_history[:, :, 46:68].abs().max()) == 0.0, 'Reset actor history must have zero last_action!'
            np.savez_compressed(
                run / 'initial-state.npz',
                root=env.root_states.cpu().numpy(),
                dof=env.dof_state.cpu().numpy(),
                commands=env.commands.cpu().numpy(),
                actor_obs=obs0['actor_obs'].cpu().numpy(),
            )

        env.episode_length_buf = torch.randint_like(env.episode_length_buf, high=int(env.max_episode_length))

        def save(path, kind):
            runner.current_learning_iteration = runner.completed_updates
            temp = path.with_suffix('.tmp')
            runner.save(str(temp), extra={
                'recipe_sha256': fingerprint,
                'recipe': recipe,
            })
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

        # Indices for quick training-time symmetry diagnostics
        i_fr_h, i_fl_h, i_rr_h, i_rl_h = [env.dof_names.index(f'{p}_hip_joint') for p in ('FR', 'FL', 'RR', 'RL')]
        i_fr_t, i_fl_t, i_rr_t, i_rl_t = [env.dof_names.index(f'{p}_thigh_joint') for p in ('FR', 'FL', 'RR', 'RL')]
        i_fr_c, i_fl_c, i_rr_c, i_rl_c = [env.dof_names.index(f'{p}_calf_joint') for p in ('FR', 'FL', 'RR', 'RL')]

        for update in range(runner.completed_updates + 1, TOTAL_UPDATES + 1):
            t0 = time.monotonic()
            env.low_speed_wheel_ramp = min(1.0, update / ramp_n)
            reward_sum = 0.0
            ended = short = failed = old = move = 0
            height_sum = 0.0
            nw_contact_sum = 0.0
            pitch_deg_sum = 0.0
            roll_deg_sum = 0.0
            j4_sat_sum = 0.0
            hip_sym_sq_sum = 0.0
            thigh_sym_sq_sum = 0.0
            calf_sym_sq_sum = 0.0
            reward_terms_sum = torch.zeros(len(env.reward_names), device=env.device)
            write(run / 'in-progress.json', {'update': update, 'phase': 'rollout'})

            for step in range(STEPS_PER_UPDATE):
                with torch.no_grad():
                    action = runner.alg.act(obs)
                    command = env.commands[:, :3].clone()
                    obs, reward, done, info = env.step(action)
                    assert finite_tree((obs, reward, action, env.root_states, env.dof_state))
                    runner.alg.process_env_step(reward, done, info)
                    reward_terms_sum += torch.stack([env.last_reward_terms[k].sum() for k in env.reward_names])
                    c = env.capture
                    ages = c['physical_episode_steps']
                    term = c['done'].bool()
                    ended += int(term.sum())
                    short += int((term & (ages <= 5)).sum())
                    failed += int((term & ~c['timeout']).sum())
                    old += int((ages >= 10).sum())
                    move += int((command.norm(dim=1) > 1e-4).sum())
                    reward_sum += float(reward.sum())
                    height_sum += float(c['base_relative_height'].sum())
                    nw_contact_sum += float(c['non_wheel_contact_any'].float().sum())
                    pitch_deg_sum += float(c['roll_pitch'][:, 1].sum()) * (180.0 / math.pi)
                    roll_deg_sum += float(c['roll_pitch'][:, 0].sum()) * (180.0 / math.pi)
                    q_cur = c['q']
                    j4_sat_sum += float((q_cur[:, j4_idx] <= j4_lower + 0.01).float().sum())
                    hip_sym_sq_sum += float(((q_cur[:, i_fr_h] + q_cur[:, i_fl_h]).square() + (q_cur[:, i_rr_h] + q_cur[:, i_rl_h]).square()).sum()) * 0.5
                    thigh_sym_sq_sum += float(((q_cur[:, i_fl_t] - q_cur[:, i_fr_t]).square() + (q_cur[:, i_rl_t] - q_cur[:, i_rr_t]).square()).sum()) * 0.5
                    calf_sym_sq_sum += float(((q_cur[:, i_fl_c] - q_cur[:, i_fr_c]).square() + (q_cur[:, i_rl_c] - q_cur[:, i_rr_c]).square()).sum()) * 0.5
                    if step == STEPS_PER_UPDATE - 1:
                        row_s = {k: v[:8].cpu().numpy() for k, v in c.items()}
                        row_s['weighted_reward_terms'] = torch.stack(
                            [env.last_reward_terms[k][:8] for k in env.reward_names], dim=-1
                        ).cpu().numpy()
                        row_s['update'] = np.array(update)
                        samples.append(row_s)

            with torch.no_grad():
                runner.alg.compute_returns(obs['critic_obs'])
            write(run / 'in-progress.json', {'update': update, 'phase': 'optimizer'})
            audit.begin()
            losses = runner.alg.update()
            auditrow = audit.finish(losses)

            runner.completed_updates = update
            runner.current_learning_iteration = update
            runner.tot_timesteps = update * STEPS_PER_UPDATE * NUM_ENVS
            runner.tot_time += time.monotonic() - t0

            total_rows = STEPS_PER_UPDATE * NUM_ENVS
            loop = ended >= NUM_ENVS and short / max(ended, 1) >= 0.95 and old / total_rows <= 0.001
            loop_streak = loop_streak + 1 if loop else 0
            coverage_streak = coverage_streak + 1 if move == 0 else 0

            row = dict(
                update=update,
                global_steps=env.global_steps,
                samples=runner.tot_timesteps,
                low_speed_wheel_ramp=env.low_speed_wheel_ramp,
                mean_reward=reward_sum / total_rows,
                mean_height_m=height_sum / total_rows,
                pitch_mean_deg=pitch_deg_sum / total_rows,
                roll_mean_deg=roll_deg_sum / total_rows,
                joint4_lower_sat_rate=j4_sat_sum / total_rows,
                hip_sym_rms_rad=math.sqrt(hip_sym_sq_sum / total_rows),
                thigh_sym_rms_rad=math.sqrt(thigh_sym_sq_sum / total_rows),
                calf_sym_rms_rad=math.sqrt(calf_sym_sq_sum / total_rows),
                non_wheel_contact_rate=nw_contact_sum / total_rows,
                ended=ended,
                failed=failed,
                short_episodes=short,
                age_ge10_rows=old,
                moving_command_rows=move,
                short_loop_streak=loop_streak,
                missing_motion_streak=coverage_streak,
                reward_terms={k: float(v / total_rows) for k, v in zip(env.reward_names, reward_terms_sum)},
                losses=losses,
                learning_rate=losses['learning_rate'],
                mean_kl=losses['mean_kl'],
                std_leg_mean=losses['std_leg_mean'],
                std_arm_mean=losses['std_arm_mean'],
                std_wheel_mean=losses['std_wheel_mean'],
                log_std_min=losses['log_std_min'],
                log_std_max=losses['log_std_max'],
                seconds=time.monotonic() - t0,
                **auditrow,
            )
            append(run / 'training.jsonl', row)
            write(run / 'progress.json', row)
            for k in ('mean_reward', 'mean_height_m', 'pitch_mean_deg', 'non_wheel_contact_rate',
                      'thigh_sym_rms_rad', 'joint4_lower_sat_rate', 'failed', 'learning_rate', 'mean_kl',
                      'std_leg_mean', 'std_arm_mean', 'std_wheel_mean'):
                writer.add_scalar(k, row[k], update)

            if update % 50 == 0 or update in KEY_CHECKPOINTS:
                save(models / 'last_complete.pt', 'rolling')
            if update in KEY_CHECKPOINTS or max(loop_streak, coverage_streak) >= 32:
                save(models / f'model_{update}.pt', 'key_checkpoint')
                if samples:
                    np.savez_compressed(
                        run / f'trace-{update:05d}.npz',
                        **{k: np.stack([r[k] for r in samples]) for k in samples[0]},
                    )
                    samples = []
            elif update % 500 == 0 and samples:
                np.savez_compressed(
                    run / f'trace-{update:05d}.npz',
                    **{k: np.stack([r[k] for r in samples]) for k in samples[0]},
                )
                samples = []

            status['completed_updates'] = update
            if update == 1 or update % 50 == 0 or update in KEY_CHECKPOINTS:
                print(json.dumps({
                    'u': update,
                    'rew': round(row['mean_reward'], 4),
                    'h': round(row['mean_height_m'], 3),
                    'pitch': round(row['pitch_mean_deg'], 2),
                    't_sym': round(row['thigh_sym_rms_rad'], 3),
                    'j4_sat': round(row['joint4_lower_sat_rate'], 3),
                    'nw': round(row['non_wheel_contact_rate'], 4),
                    'fail': failed,
                    'lr': round(row['learning_rate'], 6),
                    'kl': round(row['mean_kl'], 4),
                    'std': [round(row['std_leg_mean'], 3), round(row['std_arm_mean'], 3), round(row['std_wheel_mean'], 3)],
                    'sec': round(row['seconds'], 2),
                }), flush=True)
            if loop_streak >= 32:
                raise RuntimeError('Persistent short-episode reset loop: early stop')
            if coverage_streak >= 32:
                raise RuntimeError('Lost motion command coverage: early stop')

        status['passed'] = True
    except BaseException:
        status['error'] = traceback.format_exc()
        if runner is not None:
            try:
                runner.save(str(run / 'failure-state.pt'))
            except Exception:
                pass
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
