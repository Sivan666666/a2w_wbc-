#!/usr/bin/env python3
"""GPU entrypoint for a later, explicitly budgeted run. Not used in preparation."""
import json
import os
from pathlib import Path
import sys

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))


def main():
    run = Path(os.environ['UNIFP_RUN'])
    import isaacgym  # Must precede torch and envs.
    from legged_gym.envs import task_registry
    from legged_gym.utils import get_args, class_to_dict
    args = get_args()
    assert args.task == 'b2z1_pos_force'
    assert args.num_envs and args.max_iterations and args.seed is not None
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    # Upstream copies the config seed before applying the CLI seed to train_cfg.
    # Set both explicitly so the recorded seed is also the environment seed.
    env_cfg.seed = train_cfg.seed = args.seed
    env_cfg.env.num_envs = args.num_envs
    train_cfg.runner.max_iterations = args.max_iterations
    train_cfg.runner.run_name = run.name
    train_cfg.runner.resume = False
    effective = {'env': class_to_dict(env_cfg), 'train': class_to_dict(train_cfg),
                 'resume_checkpoint': os.environ.get('UNIFP_RESUME_CHECKPOINT'), 'argv': sys.argv}
    (run / 'effective-config.json').write_text(json.dumps(effective, indent=2) + '\n')
    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    runner, _ = task_registry.make_alg_runner(env=env, name=args.task, args=args,
                                             train_cfg=train_cfg, log_root=str(run / 'train'))
    checkpoint = os.environ.get('UNIFP_RESUME_CHECKPOINT')
    if checkpoint:
        runner.load(checkpoint)
    from bootstrap.verify_resume import snapshot, compare
    import torch
    before_snapshot = snapshot(runner)
    torch.save(before_snapshot, run / 'training-state-before.pt')
    if checkpoint:
        saved = torch.load(checkpoint, map_location=runner.device)
        compare({k: saved[k] for k in before_snapshot}, before_snapshot)
    def state():
        return {'iteration': runner.current_learning_iteration,
                'resume_status': getattr(runner, 'resume_status', 'fresh'),
                'history_complete': getattr(runner, 'history_complete', True),
                'global_steps': env.global_steps,
                'learning_rate_scalar': runner.alg.learning_rate,
                'ppo_optimizer_lr': runner.alg.optimizer.param_groups[0]['lr'],
                'ppo_adam_state_entries': len(runner.alg.optimizer.state),
                'estimator_adam_state_entries': len(runner.alg.adaptation_module_optimizer.state)}
    (run / 'state-before-learn.json').write_text(json.dumps(state(), indent=2) + '\n')
    if os.environ.get('UNIFP_BASELINE_AUDIT') == '1':
        from bootstrap.baseline_audit import install
        install(runner, run)
    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)
    torch.save(snapshot(runner), run / 'training-state-after.pt')
    (run / 'state-after-learn.json').write_text(json.dumps(state(), indent=2) + '\n')
    if os.environ.get('UNIFP_BASELINE_AUDIT') == '1':
        import swanlab
        runner.writer.flush()
        runner.writer.close()
        swanlab.finish()


if __name__ == '__main__':
    main()
