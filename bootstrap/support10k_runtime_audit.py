"""Verify actual configs, checkpoint bindings and randomized actor readings."""

from copy import deepcopy
import json
import os
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
assert os.environ['CUDA_VISIBLE_DEVICES'] == ''

from bootstrap.full_task_train import sha, write
from bootstrap.full_task_utils import compare_exact
from bootstrap.support10k_contract import AGE_POLICY, BASE, BASE_HEAD, END, EVALUATION_GROUPS, START, apply_reward_delta, arm_prefix


def read(path):
    return json.loads(path.read_text())


def actor_audit(run, configuration, motor):
    actors = read(run/'randomization-samples.json')['samples']
    assert len(actors) == configuration['env']['num_envs'] == len(motor)
    assert [row['env_id'] for row in actors] == list(range(len(actors)))
    rand = configuration['domain_rand']
    maximum = dict(mass_kg=0., com_m=0., friction=0.)
    for row in actors:
        delta = row['requested_mass_delta_and_com']
        for idx, offset in ((row['base_index'], delta[0]), (row['gripper_index'], delta[4])):
            nominal = row['nominal_mass'][idx]
            actual = row['actual_mass'][idx]
            maximum['mass_kg'] = max(maximum['mass_kg'], abs(actual-(nominal+offset)))
            assert rand['mass_scale_range'][0]-1e-5 <= actual/nominal <= rand['mass_scale_range'][1]+1e-5
        shift = np.array(row['actual_base_com']) - row['nominal_base_com']
        maximum['com_m'] = max(maximum['com_m'], float(np.max(np.abs(shift-delta[1:4]))))
        for value, axis in zip(shift, 'xyz'):
            lb, ub = rand[f'added_com_range_{axis}']
            assert lb-1e-5 <= value <= ub+1e-5
        friction = row['requested_friction']
        assert rand['friction_range'][0]-1e-5 <= friction <= rand['friction_range'][1]+1e-5
        maximum['friction'] = max(maximum['friction'], float(np.max(np.abs(
            np.array(row['actual_shape_frictions'])-friction))))
    assert max(maximum.values()) < 1e-4, maximum
    for axes, name in ((slice(None,16), 'leg'), (slice(16,None), 'arm')):
        lower, upper = rand[f'{name}_motor_strength_range']
        assert motor[:,axes].min() >= lower-1e-6 and motor[:,axes].max() <= upper+1e-6
    return {'actors': len(actors), 'randomization_file_sha256': sha(run/'randomization-samples.json'),
            'max_actor_readback_errors': maximum, 'motor_min_max': [float(motor.min()),float(motor.max())]}


def main():
    variant, destination = sys.argv[1:]
    out = Path(destination)
    out.mkdir(exist_ok=False)
    root = CODE.parent
    runs = root/'runs'
    pipeline = read(runs/(arm_prefix(variant)+'-pipeline.json'))
    assert pipeline['completed']
    train = Path(pipeline['training_run'])
    runtime = read(train/'effective-config.json')
    parent_evidence = root/'deliveries'/BASE/'evidence'
    old = read(parent_evidence/'a2wz1-stance-abc-B-train-a01/effective-config.json')
    previous = deepcopy(old['recipe'])
    previous['baseline'] = BASE_HEAD
    previous['startup_episode_age'] = AGE_POLICY
    previous['variant'] = variant
    apply_reward_delta(previous['env'], variant)
    compare_exact(previous, runtime['recipe'], 'runtime_training_contract_with_authorized_reward_delta')
    assert runtime['recipe']['baseline'] == BASE_HEAD
    train_launch = read(train/'launch.json')
    assert train_launch['checkpoint_sha256'] == pipeline['input']['checkpoint_sha256']
    with np.load(train/'environment.npz') as data:
        training = actor_audit(train, runtime['recipe']['env'], data['motor_strength'])
    training['actor_records_match_reference'] = (
        read(train/'randomization-samples.json')['samples']
        == read(parent_evidence/'a2wz1-stance-abc-B-train-a01/randomization-samples.json')['samples'])
    assert training['actor_records_match_reference']
    training['effective_config_sha256'] = sha(train/'effective-config.json')
    training['optimizer_config_sha256_reference'] = old['recipe_sha256']
    checkpoint_digests = {}
    evaluations = []
    previous_runs = read(parent_evidence/'a2wz1-stance-abc-B-pipeline.json')['evaluations']
    key = lambda cfg: (cfg['model_iteration'], cfg['condition'], cfg['seed'], cfg['sequence'])
    old_config = {key(read(path/'effective-config.json')): path
                  for name in previous_runs for path in [parent_evidence/Path(name).name]}
    for name in pipeline['evaluations']:
        run = Path(name)
        cfg = read(run/'effective-config.json')
        expected = deepcopy(runtime['recipe']['env'])
        expected['env']['num_envs'] = 32 if cfg['sequence'] else 64
        expected['seed'] = cfg['seed']
        expected['domain_rand']['push_robots'] = False
        expected['commands']['zero_vel_cmd_prob'] = .3
        expected['env']['teleop_mode'] = cfg['sequence']
        compare_exact(expected, cfg['env'], run.name)
        assert cfg['variant'] == variant
        comparison_key = (9000, *key(cfg)[1:]) if cfg['model_iteration']==END else key(cfg)
        previous_run = old_config.get(comparison_key)
        if previous_run is not None:
            check_recipe = read(previous_run/'effective-config.json')['env']
            apply_reward_delta(check_recipe, variant)
            compare_exact(check_recipe, cfg['env'], 'matched_protocol_'+run.name)
        launch = read(run/'launch.json')
        iteration = cfg['model_iteration']
        checkpoint = train/'models'/f'model_{iteration}.pt'
        assert cfg['checkpoint'] == str(checkpoint) and iteration > START
        if iteration not in checkpoint_digests:
            checkpoint_digests[iteration] = sha(checkpoint)
        assert cfg['checkpoint_sha256'] == launch['checkpoint_sha256'] == checkpoint_digests[iteration]
        summary = read(run/'summary.json')
        assert summary['model_unchanged'] and summary['scored_rows'] == (cfg['steps']-cfg['warmup'])*expected['env']['num_envs']
        with np.load(run/'initialization.npz') as data:
            actor = actor_audit(run, cfg['env'], data['motor_strength'])
            init_comparison = {}
            if previous_run is not None:
                with np.load(previous_run/'initialization.npz') as prior:
                    init_comparison = {name: bool(np.array_equal(data[name], prior[name])) for name in (
                        'root_state','dof_state','initial_obs','initial_privileged','mass_parameters',
                        'friction','motor_strength','default_q','kp','kd')}
        evaluations.append({'run': run.name, 'checkpoint_iteration': iteration,
                            'checkpoint_sha256': cfg['checkpoint_sha256'], 'effective_config_sha256': sha(run/'effective-config.json'),
                            'initial_arrays_match_reference': init_comparison,
                            'reference_run': str(previous_run) if previous_run else None, **actor})
    assert len(evaluations) == EVALUATION_GROUPS
    write(out/'result.json', {'training': training, 'evaluation': evaluations,
                             'checkpoint_sha256': checkpoint_digests, 'scope': 'Effective configs, input and output SHA, all actor randomization records and frozen initialization comparison'})
    print('Verified training and', len(evaluations), 'evaluations; checkpoints:', checkpoint_digests)


if __name__ == '__main__':
    main()
