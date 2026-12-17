"""Configuration for full Isaac Gym physics/asset alignment + restored wrist mounts + turning smoothness (10K)."""
from legged_gym.envs.a2w.hipa_sym_config import (
    A2WHipASymCfg,
    A2WHipASymTrainCfg,
    SOURCE_ACTIVE_JOINTS,
    SOURCE_ACTUATOR_GROUPS,
    SOURCE_ARMS,
    SOURCE_DEFAULTS,
    SOURCE_LEGS,
    SOURCE_POSITION_JOINTS,
    SOURCE_WHEELS,
)

__all__ = [
    'A2WHipATurnCfg',
    'A2WHipATurnTrainCfg',
    'SOURCE_ACTIVE_JOINTS',
    'SOURCE_ACTUATOR_GROUPS',
    'SOURCE_ARMS',
    'SOURCE_DEFAULTS',
    'SOURCE_LEGS',
    'SOURCE_POSITION_JOINTS',
    'SOURCE_WHEELS',
]


class A2WHipATurnCfg(A2WHipASymCfg):
    class terrain(A2WHipASymCfg.terrain):
        # Compensate Isaac Gym eAVERAGE to reproduce upstream multiply effective friction [0.50, 1.20] & restitution [0.00, 0.10]
        static_friction = 0.5
        dynamic_friction = 0.5
        restitution = 0.0

    class asset(A2WHipASymCfg.asset):
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/a2wz1/urdf/a2wz1_hipa_turn.urdf'
        name = 'a2wz1_hipa_turn'
        # Aligned with upstream merge_fixed_joints=False, thickness=0.0, density=0.0
        collapse_fixed_joints = False
        replace_cylinder_with_capsule = False
        thickness = 0.0
        density = 0.0
        self_collisions = 1
        terminate_after_contacts_on = ['base_link']

    class domain_rand(A2WHipASymCfg.domain_rand):
        # Effective combined friction under eAVERAGE: (0.5 + [0.5, 1.9]) / 2 = [0.50, 1.20] (mean 0.85)
        friction_range = [0.5, 1.9]
        nominal_robot_friction = 1.2  # No-DR effective friction: (0.5 + 1.2) / 2 = 0.85
        # Effective combined restitution under eAVERAGE: (0.0 + [0.0, 0.2]) / 2 = [0.00, 0.10]
        restitution_range = [0.0, 0.2]
        nominal_robot_restitution = 0.0
        # Explicit PhysX 4 shape torsion/rolling friction (verified by pre-train dual contact probe)
        shape_torsion_friction = 0.0
        shape_rolling_friction = 0.0

    class sim(A2WHipASymCfg.sim):
        class physx(A2WHipASymCfg.sim.physx):
            num_threads = 2
            solver_type = 1  # TGS
            num_position_iterations = 4
            num_velocity_iterations = 2
            contact_offset = 0.01
            rest_offset = 0.0
            bounce_threshold_velocity = 0.5
            max_depenetration_velocity = 1.0


class A2WHipATurnTrainCfg(A2WHipASymTrainCfg):
    class runner(A2WHipASymTrainCfg.runner):
        experiment_name = 'a2wz1-hipa-gym-turn-smooth-10k-20261203'
        num_steps_per_env = 24
        max_iterations = 10000
        save_interval = 500
