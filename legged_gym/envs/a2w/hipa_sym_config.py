"""Configuration for Isaac Gym engineering/physics fixes + thigh_calf_mirror + non-wheel collision (10K)."""
from legged_gym.envs.a2w.hipa_source_config import (
    A2WHipASourceCfg,
    A2WHipASourceTrainCfg,
    SOURCE_ACTIVE_JOINTS,
    SOURCE_ACTUATOR_GROUPS,
    SOURCE_ARMS,
    SOURCE_DEFAULTS,
    SOURCE_LEGS,
    SOURCE_POSITION_JOINTS,
    SOURCE_WHEELS,
)

__all__ = [
    'A2WHipASymCfg',
    'A2WHipASymTrainCfg',
    'SOURCE_ACTIVE_JOINTS',
    'SOURCE_ACTUATOR_GROUPS',
    'SOURCE_ARMS',
    'SOURCE_DEFAULTS',
    'SOURCE_LEGS',
    'SOURCE_POSITION_JOINTS',
    'SOURCE_WHEELS',
]


class A2WHipASymCfg(A2WHipASourceCfg):
    class asset(A2WHipASourceCfg.asset):
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/a2wz1/urdf/a2wz1_hipa_sym.urdf'
        name = 'a2wz1_hipa_sym'
        replace_cylinder_with_capsule = False
        self_collisions = 1
        # Aligned with upstream env.yaml:1531 (front/rear bumpers covered by non-wheel collision penalty & diagnostics)
        terminate_after_contacts_on = ['base_link']

    class sim(A2WHipASourceCfg.sim):
        class physx(A2WHipASourceCfg.sim.physx):
            num_threads = 2
            # Increased from 0 -> 2 to eliminate PhysX 4 static-friction DC micro-slip on parked wheels
            num_velocity_iterations = 2

    class rewards(A2WHipASourceCfg.rewards):
        collision_force_threshold = 1.0

        class scales(A2WHipASourceCfg.rewards.scales):
            # Exactly 2 minimal additions on top of 28 pure Hip-A terms (total = 30; base_height_floor strictly 0.0)
            thigh_calf_mirror = -0.2
            collision = -0.5
            base_height_floor = 0.0


class A2WHipASymTrainCfg(A2WHipASourceTrainCfg):
    class runner(A2WHipASourceTrainCfg.runner):
        experiment_name = 'a2wz1-hipa-gym-sym-contact-10k-20261202'
        num_steps_per_env = 24
        max_iterations = 10000
        save_interval = 500
