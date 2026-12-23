"""Scheme D: keep Scheme B Actor, add a training-only 128 -> 60 response head."""
from force_control.learning import mlp
from .cross_policy import CrossPolicy, CrossLearner
from .response import PROFILE, SPEC, response_loss


class ResponsePolicy(CrossPolicy):
    def __init__(self, history_dim, critic_dim, action_dim, cfg, fusion):
        super().__init__(history_dim, critic_dim, action_dim, cfg, fusion)
        self.actor_conditioning = 'response_prediction'
        self.conditioning_profile = PROFILE
        self.response_spec = SPEC
        self.response_head = mlp(128, [128], 60)

    def predict_response(self, h, force_history):
        return self.response_head(self.cross(h, force_history)).reshape(-1, 5, 12)


class ResponseLearner(CrossLearner):
    def auxiliary_loss(self, batch):
        pred = self.model.predict_response(batch['h'], batch['fh'])
        loss, metrics = response_loss(pred, batch['response_target'], batch['response_valid'])
        return loss, {'response_loss': loss, **metrics,
                      'response_valid_fraction': batch['response_valid'].float().mean()}
