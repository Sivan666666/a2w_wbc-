"""Suppress internal contacts only within immutable fixed-joint rigid assemblies."""
import xml.etree.ElementTree as ET
_PLANS={}


def fixed_groups(path,names):
    robot=ET.parse(path).getroot();parent={l.get('name'):l.get('name') for l in robot.findall('link')}
    def find(x):
        while parent[x]!=x:x=parent[x]
        return x
    for j in robot.findall('joint'):
        if j.get('type')=='fixed':parent[find(j.find('child').get('link'))]=find(j.find('parent').get('link'))
    groups={}
    for name in names:groups.setdefault(find(name),[]).append(name)
    return [v for v in groups.values() if len(v)>1]


def apply_fixed_filters(gym,env,actor,path,names):
    props=gym.get_actor_rigid_shape_properties(env,actor);ranges=gym.get_actor_rigid_body_shape_indices(env,actor)
    old=[int(p.filter) for p in props];used=0
    key=(str(path),tuple(names),tuple(old),tuple((r.start,r.count) for r in ranges))
    if key in _PLANS:
        plan=_PLANS[key]
        for prop,value in zip(props,plan['effective_filters']):prop.filter=value
        assert gym.set_actor_rigid_shape_properties(env,actor,props)
        assert [int(p.filter) for p in gym.get_actor_rigid_shape_properties(env,actor)]==plan['effective_filters']
        return plan
    for value in old:used|=value
    groups=fixed_groups(path,names);available=[1<<i for i in range(20,30) if not used&(1<<i)];assert len(groups)<=len(available)
    mapping={};records=[]
    for group,bit in zip(groups,available):
        indices=[]
        for name in group:
            span=ranges[names.index(name)];indices+=list(range(span.start,span.start+span.count))
        for i in indices:props[i].filter=int(props[i].filter)|bit;mapping[i]=bit
        records.append(dict(bodies=group,bit=bit,shape_indices=indices))
    new=[int(p.filter) for p in props]
    # Prove all contacts outside a fixed component retain their prior filter result.
    for i in range(len(props)):
        for j in range(i):
            if mapping.get(i,0) and mapping.get(i)==mapping.get(j):continue
            assert ((old[i]&old[j])==0)==((new[i]&new[j])==0)
    assert gym.set_actor_rigid_shape_properties(env,actor,props)
    actual=[int(p.filter) for p in gym.get_actor_rigid_shape_properties(env,actor)];assert actual==new
    result=dict(groups=records,original_filters=old,effective_filters=new,external_and_movable_pair_filter_results_unchanged=True)
    _PLANS[key]=result
    return result
