"""Frame-stacked 24x86D -> 6D [v_base_hat*2.0, (F_phys_yaw + delta_F_mlp)*0.02] residual estimator."""
import torch
import torch.nn as nn

from legged_gym.b2_gym_learn.rsl_rl_stage2.actor_critic import _build_mlp


class ResidualForceEstimatorStage3A(nn.Module):
    """Residual force + base-velocity estimator over 24x86D proprioceptive+physics history.

    Each 86D frame ends with:
      [-15:-12]: F_phys_yaw * 0.02 (3D)
      [-12:-6]:  tau_arm * 0.05    (6D)
      [-6:]:     delta_tau * 0.05  (6D)
    The MLP predicts [v_base_hat * 2.0 (3D), delta_F_yaw * 0.02 (3D)].
    Final output is [v_base_hat * 2.0, F_phys_obs + delta_F_obs] (6D),
    with delta_F output rows zero-initialized so update 0 starts cleanly at F_hat = F_phys.
    """

    def __init__(
        self,
        num_proprio_input=24 * 86,
        frame_dim=86,
        num_output=6,
        hidden_dims=(512, 256, 128),
        zero_init_delta_f=True,
    ):
        super().__init__()
        self.num_proprio_input = int(num_proprio_input)
        self.frame_dim = int(frame_dim)
        self.num_output = int(num_output)
        self.net = _build_mlp(self.num_proprio_input, hidden_dims, self.num_output)
        if zero_init_delta_f:
            last_lin = self.net[-1]
            assert isinstance(last_lin, nn.Linear) and last_lin.out_features == 6
            with torch.no_grad():
                last_lin.weight[3:6].zero_()
                last_lin.bias[3:6].zero_()

    def extract_latest_f_phys_obs(self, proprio_history_flat):
        """Extract latest frame's scaled F_phys_yaw * 0.02 (slice [-15:-12])."""
        return proprio_history_flat[:, -15:-12]

    def predict_components(self, proprio_history_flat, f_phys_obs=None):
        """Return (v_hat_obs, f_phys_obs, delta_f_obs, f_hat_obs) all in scaled obs units."""
        if f_phys_obs is None:
            f_phys_obs = self.extract_latest_f_phys_obs(proprio_history_flat)
        raw = self.net(proprio_history_flat)
        v_hat_obs = raw[:, :3]
        delta_f_obs = raw[:, 3:6]
        f_hat_obs = f_phys_obs + delta_f_obs
        return v_hat_obs, f_phys_obs, delta_f_obs, f_hat_obs

    def forward(self, proprio_history_flat, f_phys_obs=None):
        v_hat_obs, _fp, _df, f_hat_obs = self.predict_components(proprio_history_flat, f_phys_obs=f_phys_obs)
        return torch.cat((v_hat_obs, f_hat_obs), dim=-1)
