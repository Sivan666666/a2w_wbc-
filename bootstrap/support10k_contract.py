"""Frozen input binding and the authorized recipe delta for mirror, support and wheel-smoothing recipes."""

from copy import deepcopy
import json


PREFIX = 'a2wz1-support-ghi'
BASE = 'a2wz1-axle-def-20261126'
BASE_HEAD = '5bd796602cc462be4761d614be45b4a78ccbdb62'
INPUT_SHA = '7bc2cc09e6bb10e4b8a03bc3eb406bfde5ca45f9d2489c8110aaa0dae2d48fb3'
BASE_RECIPE_SHA = '12f1f65c256c62b7b03d29b1c3d30169931ec7ecd31ae100f3a135e06768c4a0'
START = 8000
END = 13000
CHECKPOINTS = (9000, 10000, 11000, 12000, 13000)
EVALUATION_GROUPS = 15
AGE_POLICY = 'torch.randint_like(episode_length_buf, high=int(max_episode_length)) before first training rollout'
MIRROR_SCALE = .10
E_WEIGHTS = {'wheel_pose': -3.0, 'base_height': 1.0, 'orientation': -1.5, 'sustained_wheel_air': -4.0}
RECIPES = {
    'G': (.05, .05, E_WEIGHTS),
    'H': (.05, .05, {**E_WEIGHTS, 'sustained_wheel_air': -6.0}),
    'I': (.05, .05, {**E_WEIGHTS, 'action_rate_wheel': -.015, 'wheel_acc': -3.75e-9}),
}


def arm_prefix(variant):
    assert variant in RECIPES
    return PREFIX + '-' + variant


def apply_reward_delta(env, variant):
    front_width, rear_width, scales = RECIPES[variant]
    rewards = env['rewards']
    rewards['wheel_pose']['front_width_scale_m'] = front_width
    rewards['wheel_pose']['rear_width_scale_m'] = rear_width
    rewards['wheel_pose']['position_scale_m'] = MIRROR_SCALE
    rewards['scales'].update(scales)


def verified_parent(root, sha):
    delivery = root / 'deliveries' / BASE
    receipt_path = delivery.with_name(BASE + '.receipt.json')
    receipt = json.loads(receipt_path.read_text())
    assert receipt['delivery_head'] == BASE_HEAD
    assert sha(delivery / 'INDEX.json') == receipt['index_sha256']
    manifest_path = delivery / 'MANIFEST.sha256'
    assert sha(manifest_path) == receipt['manifest_sha256']
    manifest = dict((name, digest) for digest, name in (
        line.split('  ', 1) for line in manifest_path.read_text().splitlines()))
    assert len(manifest) == receipt['payload_files']
    rel = 'models/E/model_8000.pt'
    assert manifest[rel] == INPUT_SHA == sha(delivery / rel)
    return (delivery / rel).resolve(), {
        'delivery': BASE, 'delivery_head': BASE_HEAD, 'receipt_sha256': sha(receipt_path),
        'manifest_sha256': receipt['manifest_sha256'], 'checkpoint_sha256': INPUT_SHA,
    }


def validate_recipe(saved, recipe, compare_exact):
    assert saved['recipe_sha256'] == BASE_RECIPE_SHA
    assert saved['checkpoint_version'] == 2 and saved['history_complete'] is True
    assert saved['iter'] == START and saved['recipe']['variant'] == 'E'
    state = saved['training_state']
    assert state['global_steps'] == START * 24 + 1
    assert state['tot_timesteps'] == START * 24 * 4096
    assert state['learning_rate'] > 0
    for key in ('optimizer_state_dict', 'estimator_optimizer_state_dict'):
        assert saved[key]['state'] and saved[key]['param_groups']
    expected = deepcopy(saved['recipe'])
    expected['baseline'] = BASE_HEAD
    expected['startup_episode_age'] = AGE_POLICY
    expected['variant'] = recipe['variant']
    apply_reward_delta(expected['env'], expected['variant'])
    def serializable(value):
        return json.loads(json.dumps(value, default=lambda item: item.tolist()))
    compare_exact(serializable(expected), serializable(recipe), 'authorized_recipe')
