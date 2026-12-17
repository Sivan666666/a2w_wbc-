"""On-policy rollout storage with per-epoch fresh randperm shuffling and estimator supervision targets."""
import torch


class RolloutStorageHipA:
    class Transition:
        def __init__(self):
            self.actor_input = None
            self.proprio_history = None
            self.critic_observations = None
            self.estimator_targets = None
            self.actions = None
            self.rewards = None
            self.dones = None
            self.values = None
            self.actions_log_prob = None
            self.action_mean = None
            self.action_sigma = None

        def clear(self):
            self.__init__()

    def __init__(
        self,
        num_envs,
        num_transitions_per_env,
        actor_input_dim,
        proprio_history_dim,
        critic_obs_dim,
        estimator_target_dim,
        actions_dim,
        device='cpu',
    ):
        self.device = device
        self.num_envs = int(num_envs)
        self.num_transitions_per_env = int(num_transitions_per_env)

        self.actor_input = torch.zeros(num_transitions_per_env, num_envs, actor_input_dim, device=device)
        self.proprio_history = torch.zeros(num_transitions_per_env, num_envs, proprio_history_dim, device=device)
        self.critic_observations = torch.zeros(num_transitions_per_env, num_envs, critic_obs_dim, device=device)
        self.estimator_targets = torch.zeros(num_transitions_per_env, num_envs, estimator_target_dim, device=device)

        self.actions = torch.zeros(num_transitions_per_env, num_envs, actions_dim, device=device)
        self.rewards = torch.zeros(num_transitions_per_env, num_envs, 1, device=device)
        self.dones = torch.zeros(num_transitions_per_env, num_envs, 1, device=device, dtype=torch.uint8)
        self.values = torch.zeros(num_transitions_per_env, num_envs, 1, device=device)
        self.actions_log_prob = torch.zeros(num_transitions_per_env, num_envs, 1, device=device)
        self.mu = torch.zeros(num_transitions_per_env, num_envs, actions_dim, device=device)
        self.sigma = torch.zeros(num_transitions_per_env, num_envs, actions_dim, device=device)

        self.returns = torch.zeros(num_transitions_per_env, num_envs, 1, device=device)
        self.advantages = torch.zeros(num_transitions_per_env, num_envs, 1, device=device)

        self.step = 0

    def add_transitions(self, transition: Transition):
        if self.step >= self.num_transitions_per_env:
            raise AssertionError('Rollout buffer overflow')
        self.actor_input[self.step].copy_(transition.actor_input)
        self.proprio_history[self.step].copy_(transition.proprio_history)
        self.critic_observations[self.step].copy_(transition.critic_observations)
        self.estimator_targets[self.step].copy_(transition.estimator_targets)
        self.actions[self.step].copy_(transition.actions)
        self.rewards[self.step].copy_(transition.rewards.view(-1, 1))
        self.dones[self.step].copy_(transition.dones.view(-1, 1))
        self.values[self.step].copy_(transition.values)
        self.actions_log_prob[self.step].copy_(transition.actions_log_prob.view(-1, 1))
        self.mu[self.step].copy_(transition.action_mean)
        self.sigma[self.step].copy_(transition.action_sigma)
        self.step += 1

    def clear(self):
        self.step = 0

    def compute_returns(self, last_values, gamma, lam):
        advantage = 0
        for step in reversed(range(self.num_transitions_per_env)):
            if step == self.num_transitions_per_env - 1:
                next_values = last_values
            else:
                next_values = self.values[step + 1]
            next_is_not_terminal = 1.0 - self.dones[step].float()
            delta = self.rewards[step] + next_is_not_terminal * gamma * next_values - self.values[step]
            advantage = delta + next_is_not_terminal * gamma * lam * advantage
            self.returns[step] = advantage + self.values[step]
        self.advantages = self.returns - self.values
        self.advantages = (self.advantages - self.advantages.mean()) / (self.advantages.std() + 1e-8)

    def mini_batch_generator(self, num_mini_batches, num_epochs):
        batch_size = self.num_envs * self.num_transitions_per_env
        mini_batch_size = batch_size // num_mini_batches

        actor_input = self.actor_input.flatten(0, 1)
        proprio_history = self.proprio_history.flatten(0, 1)
        critic_observations = self.critic_observations.flatten(0, 1)
        estimator_targets = self.estimator_targets.flatten(0, 1)
        actions = self.actions.flatten(0, 1)
        values = self.values.flatten(0, 1)
        returns = self.returns.flatten(0, 1)
        old_actions_log_prob = self.actions_log_prob.flatten(0, 1)
        advantages = self.advantages.flatten(0, 1)
        old_mu = self.mu.flatten(0, 1)
        old_sigma = self.sigma.flatten(0, 1)

        for _ in range(num_epochs):
            # Fresh random permutation every learning epoch
            indices = torch.randperm(batch_size, device=self.device)
            for i in range(num_mini_batches):
                start = i * mini_batch_size
                end = (i + 1) * mini_batch_size
                batch_idx = indices[start:end]
                yield (
                    actor_input[batch_idx],
                    proprio_history[batch_idx],
                    critic_observations[batch_idx],
                    estimator_targets[batch_idx],
                    actions[batch_idx],
                    values[batch_idx],
                    advantages[batch_idx],
                    returns[batch_idx],
                    old_actions_log_prob[batch_idx],
                    old_mu[batch_idx],
                    old_sigma[batch_idx],
                )
