"""CPU checks of the exact frozen learner, reward formulas, and the baseline delta."""

import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
assert os.environ['CUDA_VISIBLE_DEVICES'] == ''

import isaacgym
import legged_gym.envs
import torch
from legged_gym.b2_gym_learn.ppo_cse_pf.on_policy_runner import OnPolicyRunner
from legged_gym.envs.a2w.full_task_config import A2WFullCfg, A2WFullPPO
from legged_gym.robots.a2wz1_support import (
    air_steps, base_ground_height, height_score, sustained_air_cost,
    wheel_gap_lower, wheel_vertex_table,
)
from legged_gym.utils import class_to_dict

from bootstrap.full_task_train import configure_variant, randomize_start_episode_age, sha, write
from bootstrap.full_task_utils import compare_exact, cpu_tree
from bootstrap.support10k_contract import AGE_POLICY, BASE_HEAD, RECIPES, START, validate_recipe, verified_parent
from legged_gym.robots.a2wz1_wheel_pose import AXLE_PAIRS, WHEEL_NAMES, pose_components, pose_gate, wheel_axles


class LearnerEnvironment:
    num_envs = 4
    num_obs = 3040
    num_privileged_obs = 528
    num_pred_obs = 12
    num_single_obs = 95
    num_actions = 22
    global_steps = 1
    common_step_counter = 1
    command_ranges = {}

    def reset(self):
        return None, None


def geometry_checks(rewards):
    terrain = SimpleNamespace(border_size=1.0, horizontal_scale=1.0, vertical_scale=0.1)
    heightfield = torch.tensor([[0, 1, 2], [2, 3, 4], [4, 5, 6]])
    pos = torch.tensor([[-0.5, -0.75], [0.5, 0.5]])
    torch.testing.assert_close(base_ground_height(heightfield, pos, terrain), torch.tensor([.125, .45]))

    flat = torch.zeros_like(heightfield)
    state = torch.zeros(2, 4, 13)
    state[..., 2] = .15
    state[..., 6] = 1.
    vertices = torch.tensor([[0., 0., -.10], [.12, 0., 0.], [-.12, 0., 0.]]).repeat(4, 1, 1)
    state[1, :, 4] = state[1, :, 6] = 2 ** -.5
    torch.testing.assert_close(wheel_gap_lower(flat, state, vertices, terrain),
                               torch.tensor([[.05] * 4, [.03] * 4]))
    urdf = CODE / 'resources/robots/a2wz1/urdf/a2wz1_stance.urdf'
    table = wheel_vertex_table(urdf, ['FL_wheel', 'FR_wheel', 'RL_wheel', 'RR_wheel'], 'cpu')
    actual_gap = wheel_gap_lower(flat, state, table, terrain)
    assert torch.isfinite(actual_gap).all() and table.shape[1] > 4

    height = torch.tensor([.20, .27, .38, .42, .45, .48, .52, .60])
    expected = torch.tensor([1 - .1 * ((float(z) - .45) / .06) ** 2
                             - (max(.42 - float(z), float(z) - .48, 0.) / .12) ** 2 for z in height])
    score = height_score(height, rewards)
    torch.testing.assert_close(score, expected)
    assert (score[1:5] > score[:4]).all() and (score[5:] < score[4:-1]).all()

    gap = torch.tensor([[.03, .025, -.01, .02], [.03, .03, -.01, .02]])
    elapsed = air_steps(torch.full((2, 4), 37), gap, torch.tensor([25, 1]), rewards.wheel_air_gap_m)
    torch.testing.assert_close(elapsed, torch.tensor([[38, 0, 0, 0], [1, 1, 0, 0]]))
    counts = torch.tensor([[12, 0, 0, 0], [13, 0, 0, 0], [25, 0, 0, 0], [38, 0, 0, 0],
                           [500, 500, 500, 500]])
    torch.testing.assert_close(sustained_air_cost(counts, .02, rewards),
                               torch.tensor([0., .005, .125, .25, 1.]))
    return {'urdf_hull_table_shape': list(table.shape), 'height_m': height.tolist(),
            'weighted_height_before_dt': (.65 * score).tolist()}


def wheel_pose_checks(rewards):
    import xml.etree.ElementTree as ET
    import math

    cfg = SimpleNamespace(**rewards.wheel_pose)
    pairs = torch.tensor(AXLE_PAIRS).T
    urdf = ET.parse(CODE/'resources/robots/a2wz1/urdf/a2wz1_stance.urdf').getroot()
    centers = []
    axes = []
    for name in WHEEL_NAMES:
        prefix = name[:2]
        origins = [urdf.find(f"joint[@name='{prefix}_{part}_joint']/origin")
                   for part in ('hip','thigh')]
        centers.append([sum(float(node.get('xyz').split()[axis]) for node in origins) for axis in (0,1)])
        wheel_joint = urdf.find(f"joint[@name='{name}_joint']")
        axes.append(wheel_joint.find('axis').get('xyz'))
    assert axes == ['0 1 0']*4
    assert all(abs(centers[i][1]-centers[i+1][1]-cfg.reference_width_m)<1e-9 for i in (0,2))
    values = torch.tensor([[x,y,z] for (x,y),z in zip(centers, (0., .15, -.1, .3))])[None]
    identity = torch.tensor([0.,0.,0.,1.]).repeat(1,4,1)
    assert not pose_components(values, identity, pairs, cfg).any()
    shifted = values.clone()
    shifted[:,2:,0] -= 1.
    assert not pose_components(shifted, identity, pairs, cfg).any()
    expected_axis = torch.tensor([0.,1.,0.]).repeat(1,4,1)
    spins = torch.tensor([.3,.7,1.5,3.1])
    identity[0,:,1] = torch.sin(spins)
    identity[0,:,3] = torch.cos(spins)
    torch.testing.assert_close(wheel_axles(identity), expected_axis)
    assert not pose_components(values, identity, pairs, cfg).any()
    perturbed = values.clone()
    perturbed[:,0,0] += .20
    perturbed[:,0,1],perturbed[:,1,1] = values[:,1,1],values[:,0,1]
    identity[0,0] = torch.tensor([math.sin(math.pi/8),0.,0.,math.cos(math.pi/8)])
    terms = pose_components(perturbed, identity, pairs, cfg)
    assert (terms>0.).all()
    assert pose_components(values, identity, pairs, cfg)[0,2] > 0
    cmd=torch.zeros(6,3); ground=torch.zeros(6,4); external=torch.zeros(6,3)
    force_cmd=torch.zeros(6,3); target=torch.zeros(6,3)
    cmd[1,2]=.35;cmd[2,1]=.35;ground[3,0]=.08;external[4,0]=60.;target[5,0]=.95
    torch.testing.assert_close(pose_gate(cmd,ground,external,force_cmd,target,cfg),
                               torch.tensor([1.,.25,.55,.60,.55,.70]))
    env=SimpleNamespace(episode_length_buf=torch.zeros(4096,dtype=torch.long),max_episode_length=1000,
                        global_steps=START*24+1,common_step_counter=START*24+1)
    torch.manual_seed(123)
    expected=torch.randint_like(env.episode_length_buf,high=1000)
    torch.manual_seed(123)
    randomize_start_episode_age(env)
    torch.testing.assert_close(env.episode_length_buf,expected)
    assert int(env.episode_length_buf.unique().numel())>900
    assert env.global_steps==env.common_step_counter==START*24+1
    return {'urdf_reference_xy_m':centers,'axis_local':'0 1 0','active_cost_components':terms.tolist(),
            'simultaneous_age_values':int(env.episode_length_buf.unique().numel())}


def main():
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    parent, binding = verified_parent(CODE.parent, sha)
    saved = torch.load(parent, map_location='cpu')
    cfg = A2WFullCfg()
    train_cfg = class_to_dict(A2WFullPPO())
    variants = {}
    for variant in RECIPES:
        current = A2WFullCfg()
        configure_variant(current, variant)
        preview = deepcopy(saved['recipe'])
        preview['baseline'] = BASE_HEAD
        preview['startup_episode_age'] = AGE_POLICY
        preview['variant'] = variant
        preview['env']['rewards'] = class_to_dict(current.rewards)
        preview['train'] = train_cfg
        validate_recipe(saved, preview, compare_exact)
        config = SimpleNamespace(**current.rewards.wheel_pose)
        pairs = torch.tensor(AXLE_PAIRS).T
        nominal = torch.tensor([[[.25,.202903,0.],[.25,-.202903,0.],[-.25,.202903,0.],[-.25,-.202903,0.]]])
        spin = torch.tensor([0.,0.,0.,1.]).repeat(1,4,1)
        front, rear = nominal.clone(), nominal.clone()
        front[:,0,1] += .1
        front[:,1,1] -= .1
        rear[:,2,1] += .1
        rear[:,3,1] -= .1
        front_cost = float(pose_components(front,spin,pairs,config)[0,1])
        rear_cost = float(pose_components(rear,spin,pairs,config)[0,1])
        assert abs(front_cost-rear_cost) < 1e-6 and front_cost > 0
        mirror_sample = nominal.clone()
        mirror_sample[:, 0, 0] += .20
        updated = pose_components(mirror_sample, spin, pairs, config)[0,0]
        config.position_scale_m = .15
        prior = pose_components(mirror_sample, spin, pairs, config)[0,0]
        assert updated > prior > 0
        config.position_scale_m = .10
        variants[variant] = {'front_width_scale_m': config.front_width_scale_m,
            'rear_width_scale_m': config.rear_width_scale_m, 'mirror_scale_m': config.position_scale_m,
            'front_test_cost': front_cost, 'rear_test_cost': rear_cost,
            'mirror_test_old_new': [float(prior),float(updated)],
            'effective_reward_weights': class_to_dict(current.rewards.scales)}
    for axis in ('front','rear'):
        assert len({v[axis+'_test_cost'] for v in variants.values()}) == 1
        assert all(v[axis+'_width_scale_m'] == .05 for v in variants.values())
    assert all(v['mirror_scale_m'] == .10 for v in variants.values())
    g, h, i = (variants[v]['effective_reward_weights'] for v in ('G','H','I'))
    assert {key for key in g if g[key] != h[key]} == {'sustained_wheel_air'}
    assert {key for key in g if g[key] != i[key]} == {'action_rate_wheel','wheel_acc'}
    assert g['action_rate'] == h['action_rate'] == i['action_rate'] == -.01
    immutable = (
        'legged_gym/b2_gym_learn/ppo_cse_pf/ppo.py',
        'legged_gym/b2_gym_learn/ppo_cse_pf/actor_critic.py',
        'legged_gym/b2_gym_learn/ppo_cse_pf/on_policy_runner.py',
        'legged_gym/envs/b2/legged_robot_b2z1_pos_force.py',
        'resources/robots/a2wz1/urdf/a2wz1_stance.urdf',
    )
    for name in immutable:
        assert (CODE / name).read_bytes() == subprocess.check_output(
            ['git', 'show', f'{BASE_HEAD}:{name}'], cwd=CODE), name
    runner = OnPolicyRunner(LearnerEnvironment(), train_cfg, log_dir=None, device='cpu')
    runner.load(str(parent))
    assert runner.current_learning_iteration == START and runner.resume_status == 'complete_training_state'
    compare_exact(saved['model_state_dict'], cpu_tree(runner.alg.actor_critic.state_dict()))
    compare_exact(saved['optimizer_state_dict'], cpu_tree(runner.alg.optimizer.state_dict()))
    compare_exact(saved['estimator_optimizer_state_dict'], cpu_tree(runner.alg.adaptation_module_optimizer.state_dict()))
    compare_exact(saved['training_state'], runner.training_state_dict())
    assert not torch.cuda.is_initialized()
    result = {'passed': True, 'parent': binding, 'old_recipe_sha256': saved['recipe_sha256'],
              'resume_state': runner.training_state_dict(), 'optimizer_lrs': [
                  [group['lr'] for group in optimizer.param_groups] for optimizer in
                  (runner.alg.optimizer, runner.alg.adaptation_module_optimizer)],
              'geometry_and_reward': geometry_checks(cfg.rewards),
              'wheel_pose_and_age': wheel_pose_checks(cfg.rewards),
              'variants': variants, 'unchanged_sources': list(immutable),
              'cuda_initialized': False, 'scope': 'CPU synthetic geometry and frozen learner load, no simulation'}
    write(out / 'result.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
