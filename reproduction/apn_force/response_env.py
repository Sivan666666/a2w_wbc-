"""Read-only simulator truth for labels. Not added to observation/Actor inputs."""
import torch
from .film_env import FiLMEnv
from force_control.isaac import term


class ResponseEnv(FiLMEnv):
    @torch.no_grad()
    def response_state(self):
        d = self.apn_robot.data
        ee = term(self).ee
        return torch.cat((d.root_lin_vel_w, d.root_quat_w,
                          d.body_pos_w[:, ee], d.body_quat_w[:, ee]), -1).clone()
