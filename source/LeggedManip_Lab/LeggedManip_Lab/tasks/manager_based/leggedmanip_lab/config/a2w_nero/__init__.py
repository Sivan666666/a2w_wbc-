"""Opt-in seven-joint NERO task. Existing Z1 registrations are unchanged."""
import gymnasium as gym

for suffix, cfg in (("", "NeroEnvCfg"), ("-Play", "NeroPlayEnvCfg")):
    gym.register(
        id=f"A2W-NERO-WBC-WheelV2-Precision{suffix}",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.wbc_env_cfg:{cfg}",
            "rsl_rl_cfg_entry_point": f"{__name__}.wbc_env_cfg:NeroRunnerCfg",
        },
    )
