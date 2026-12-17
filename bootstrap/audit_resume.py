#!/usr/bin/env python3
"""Audit the actual runner using tiny CPU fixtures; no Gym or PPO training."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
sys.path.insert(0, str(CODE))


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Hide CUDA for this audit'
    import torch
    from legged_gym.b2_gym_learn.ppo_cse_pf.on_policy_runner import OnPolicyRunner
    torch.set_num_threads(2)
    assert not torch.cuda.is_initialized()

    class TinyPolicy(torch.nn.Linear):
        def __init__(self):
            super().__init__(3, 1)

        def get_student_latent(self, observations):
            return observations[:, :1]

    class FixtureEnv:
        num_envs = 2
        max_episode_length = 100

        def __init__(self, steps=0):
            self.global_steps = steps
            self.episode_length_buf = torch.zeros(2, dtype=torch.long)

        def get_observations(self):
            return {'obs': torch.zeros(2, 3), 'privileged_obs': torch.zeros(2, 3),
                    'obs_pred': torch.zeros(2, 1)}

        def step(self, actions):
            self.global_steps += 1
            return self.get_observations(), torch.zeros(2), torch.zeros(2, dtype=torch.long), {}

    class FixtureAlgorithm:
        def __init__(self, prime=False):
            self.actor_critic = TinyPolicy()
            self.learning_rate = 5e-4 if prime else 1e-3
            self.optimizer = torch.optim.Adam(self.actor_critic.parameters(), lr=self.learning_rate)
            self.adaptation_module_optimizer = torch.optim.Adam(self.actor_critic.parameters(), lr=1e-5)
            self.updates = 0
            if prime:
                # Initialize tiny fixture Adam histories without any PPO rollout/update.
                for optimizer in [self.optimizer, self.adaptation_module_optimizer]:
                    optimizer.zero_grad()
                    for p in self.actor_critic.parameters():
                        p.grad = torch.ones_like(p)
                    optimizer.step()

        def act(self, *args):
            return torch.zeros(2, 1)

        def process_env_step(self, *args):
            pass

        def compute_returns(self, *args):
            pass

        def update(self):
            self.updates += 1
            return 0.0, 0.0, 0.0, {}

    def runner(folder, prime=False, steps=0):
        r = OnPolicyRunner.__new__(OnPolicyRunner)
        r.alg = FixtureAlgorithm(prime=prime)
        r.env = FixtureEnv(steps)
        r.device = 'cpu'
        r.num_steps_per_env = 24
        r.save_interval = 1
        r.log_dir = str(folder)
        r.writer = object()  # Skip W&B/TensorBoard startup in the actual learn() method.
        r.current_learning_iteration = 0
        r.log = lambda *args, **kwargs: None
        return r

    initial_steps = 8000 * 24 - 24
    with tempfile.TemporaryDirectory(prefix='resume-audit-', dir=str(ROOT / 'tmp')) as folder:
        source = runner(folder, prime=True, steps=initial_steps)
        snapshots = []
        def capture(path, infos=None):
            OnPolicyRunner.save(source, path, infos)
            saved = torch.load(path, map_location='cpu')
            snapshots.append({'filename': Path(path).name, 'completed_fixture_updates': source.alg.updates,
                              'saved_iteration': saved['iter'], 'global_steps_at_save': source.env.global_steps,
                              'saved_keys': sorted(saved)})
        source.save = capture
        source.learn(num_learning_iterations=2, init_at_random_ep_len=False)
        final_path = Path(folder) / 'model_2.pt'
        target = runner(folder)
        target.load(str(final_path))
        restore = {
            'network_equal': all(torch.equal(a, b) for a, b in zip(
                source.alg.actor_critic.parameters(), target.alg.actor_critic.parameters())),
            'iteration_expected': source.current_learning_iteration,
            'iteration_restored': target.current_learning_iteration,
            'global_steps_expected': source.env.global_steps,
            'global_steps_restored': target.env.global_steps,
            'ppo_adam_state_entries_expected': len(source.alg.optimizer.state),
            'ppo_adam_state_entries_restored': len(target.alg.optimizer.state),
            'estimator_adam_state_entries_expected': len(source.alg.adaptation_module_optimizer.state),
            'estimator_adam_state_entries_restored': len(target.alg.adaptation_module_optimizer.state),
            'learning_rate_scalar_expected': source.alg.learning_rate,
            'learning_rate_scalar_restored': target.alg.learning_rate,
            'ppo_optimizer_lr_restored': target.alg.optimizer.param_groups[0]['lr'],
            'force_gate_at_saved_count': source.env.global_steps > 8000 * 24,
            'force_gate_at_restored_count': target.env.global_steps > 8000 * 24,
        }
        assert restore['network_equal'] and restore['iteration_restored'] == 2
        findings = {
            'periodic_iteration_lags_completed_updates': any(
                s['saved_iteration'] != s['completed_fixture_updates'] for s in snapshots),
            'environment_global_steps_not_restored': restore['global_steps_expected'] != restore['global_steps_restored'],
            'estimator_adam_not_restored': restore['estimator_adam_state_entries_expected'] != restore['estimator_adam_state_entries_restored'],
            'adaptive_learning_rate_scalar_not_restored': restore['learning_rate_scalar_expected'] != restore['learning_rate_scalar_restored'],
        }
    assert not torch.cuda.is_initialized()
    assert not any(n == 'isaacgym' or n.startswith('isaacgym.') for n in sys.modules)
    module_path = CODE / 'legged_gym/b2_gym_learn/ppo_cse_pf/on_policy_runner.py'
    report = {'method': 'Actual OnPolicyRunner.learn/save/load; mocked CPU environment and algorithm updates',
              'head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=CODE, text=True).strip(),
              'runner_sha256': hashlib.sha256(module_path.read_bytes()).hexdigest(),
              'initial_fixture_global_steps': initial_steps, 'snapshots': snapshots,
              'restore': restore, 'findings': findings, 'gpu_initialized': False,
              'gym_imported': False, 'actual_ppo_updates': 0,
              'limits': 'Fixture counter test only; no simulator/RNG/physical-state continuation tested.'}
    output = ROOT / 'reports/stage2/resume-audit-baseline.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
