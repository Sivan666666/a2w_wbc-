"""Connect FiLM histories to the existing environment reset and 50 Hz sample clock."""
import torch
from .isaac import APNEnv
from .film_policy import ForceHistory


class FiLMEnv(APNEnv):
    def bind_film_model(self, model):
        self.film_model = model
        self.film_history = ForceHistory(self.num_envs, self.device)

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if hasattr(self, 'film_history'):
            self.film_history.reset(env_ids)

    @torch.no_grad()
    def pack(self, obs):
        obs = super().pack(obs)
        if hasattr(self, 'film_model'):
            est = self.film_model.estimator.for_policy(
                obs['policy'], obs['apn_history'], obs['apn_phy'],
                obs['apn_gate'], obs['apn_rotation'])
            # pack may be called repeatedly without a physics step; never double-push.
            obs['film_history'] = self.film_history.observe(est[:, 3:6], self.sample_count)
        return obs
