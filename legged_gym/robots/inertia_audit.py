"""Read-only serialization of actual Gym API properties for inertia provenance."""
def dof_properties(props):
    return {k: props[k].tolist() for k in props.dtype.names}


def rigid_properties(props, names):
    result = []
    for name, p in zip(names, props):
        result.append(dict(name=name, mass=float(p.mass), inv_mass=float(p.invMass),
            com=[float(p.com.x), float(p.com.y), float(p.com.z)],
            inertia=[[float(getattr(getattr(p.inertia, row), col)) for col in ('x','y','z')]
                     for row in ('x','y','z')],
            inv_inertia=[[float(getattr(getattr(p.invInertia, row), col)) for col in ('x','y','z')]
                         for row in ('x','y','z')]))
    return result


def actor_properties(gym, env, actor):
    return dict(dof=dof_properties(gym.get_actor_dof_properties(env, actor)),
        rigid=rigid_properties(gym.get_actor_rigid_body_properties(env, actor),
                              gym.get_actor_rigid_body_names(env, actor)))


PROFILES = {
    'legacy': dict(asset_armature=.03, joint_armature=None),
    'none': dict(asset_armature=0., joint_armature=0.),
    'explicit003': dict(asset_armature=0., joint_armature=.03),
}
