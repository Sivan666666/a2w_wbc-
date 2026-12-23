"""Reuse the complete Critic-terrain environment; expose the same scan to Actor."""
from isaaclab.utils import configclass
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg
from lc_a_terrain.config import make_cfg as critic_cfg, height_scan

PROFILE = 'lc_a_him_terrain_actor187_mlp32_world_rpy_filter_scanmean_v3'

@configclass
class ActorScanCfg(ObservationGroupCfg):
    terrain_heights = ObservationTermCfg(func=height_scan)
    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True
        self.history_length = 0

def make_cfg(device, num_envs, seed=42, **kwargs):
    cfg, audit = critic_cfg(device, num_envs, seed, **kwargs)
    cfg.observations.actor_scan = ActorScanCfg()
    audit.update(profile=PROFILE, version_name='LC-地形actor', critic_only_scan=False,
                 actor_scan_dimensions=187, scan_encoder=[187,128,64,32],
                 scan_encoder_activation='ELU/ELU/Tanh', scan_history=1,
                 wbc_history_dimensions=820, actor_network_input_dimensions=861)
    return cfg, audit
