"""Recompute support evidence from new and read-only reference traces."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''

from bootstrap.full_task_analysis import matrix, support
from bootstrap.full_task_train import sha, write
from bootstrap.support10k_contract import BASE, CHECKPOINTS, END, EVALUATION_GROUPS, START, arm_prefix, verified_parent
from bootstrap.wheel_pose_metrics import geometry, reward_terms, summarize as wheel_summary

ROOT = CODE.parent
RUNS = ROOT / 'runs'
GROUND_GAP = .025


def read(path):
    return json.loads(path.read_text())


def ground_height(heightfield, pos, terrain):
    coords = np.clip((pos + terrain['border_size']) / terrain['horizontal_scale'],
                     0, np.asarray(heightfield.shape) - 1)
    index = np.minimum(coords.astype(np.int64), np.asarray(heightfield.shape) - 2)
    i, j = np.moveaxis(index, -1, 0)
    x, y = np.moveaxis(coords - index, -1, 0)
    return ((1-x)*(1-y)*heightfield[i, j] + x*(1-y)*heightfield[i+1, j]
            + (1-x)*y*heightfield[i, j+1] + x*y*heightfield[i+1, j+1]) * terrain['vertical_scale']


def episode_air_steps(mask, done):
    result = np.empty(mask.shape, dtype=np.int32)
    count = np.zeros(mask.shape[1:], dtype=np.int32)
    for i, active in enumerate(mask):
        if i:
            count[done[i-1]] = 0
        count = np.where(active, count + 1, 0)
        result[i] = count
    return result


def events(mask, done, steps, net_fz, gap, episode_steps, names, dt):
    durations = episode_air_steps(mask, done)
    ends = mask.copy()
    ends[:-1] &= ~mask[1:] | done[:-1, :, None]
    chosen = []
    for i, env, wheel in np.argwhere(ends & (durations * dt >= .25)):
        count = int(durations[i, env, wheel])
        begin = i - count + 1
        window = slice(begin, i+1)
        chosen.append({'environment': int(env), 'wheel': names[wheel],
                       'start_seconds': float(steps[begin] * dt), 'end_seconds_exclusive': float((steps[i]+1) * dt),
                       'duration_seconds': count * dt,
                       'episode_age_at_start_seconds': float(episode_steps[begin, env] * dt),
                       'max_gap_m': float(gap[window, env, wheel].max()),
                       'mean_net_fz_N': float(net_fz[window, env, wheel].mean())})
    chosen.sort(key=lambda row: row['duration_seconds'], reverse=True)
    return {'event_count_at_least_0p25_s': len(chosen), 'top_12': chosen[:12],
            'max_seconds': float(durations.max() * dt),
            'per_wheel_max_seconds': (durations.max(axis=(0, 1)) * dt).tolist()}


def group_key(cfg):
    return f"M{cfg['model_iteration']}-" + ('sequence' if cfg['sequence'] else f"{cfg['condition']}-s{cfg['seed']}")


def describe(run, detailed, verify_current=False):
    cfg = read(run / 'effective-config.json')
    with np.load(run/'initialization.npz') as data:
        names = data['wheel_body_names'].tolist()
        joint_indices = data['wheel_indices'].copy()
        dof_names = data['dof_names']
        policy_order = [str(dof_names[index])[:-6] for index in joint_indices]
    order = [policy_order.index(name) for name in ('FL_wheel','FR_wheel','RL_wheel','RR_wheel')]
    columns = ('step', 'root', 'done', 'timeout', 'roll_pitch', 'wheel_state', 'wheel_contact',
               'input_command', 'commands', 'episode_steps', 'force', 'force_cmd', 'base_force',
               'dq','wheel_target_rad_s','base_lin_vel','base_ang_vel','ee','target','offset_target',
               'ee_quat','target_quat','input_prediction_truth','input_prediction')
    if verify_current:
        columns += ('base_ground_height', 'base_relative_height', 'wheel_gap_lower', 'wheel_air_steps',
                    'wheel_pose_components', 'wheel_pose_gate', 'wheel_pose_ground_height',
                    'wheel_pose_target_sphere', 'wheel_contact_number_diagnostic', 'physical_episode_steps')
    traces = []
    files = sorted(run.glob('raw-*.npz'))
    for path in files:
        with np.load(path) as trace:
            traces.append({name: trace[name] for name in columns})
    raw = {name: np.concatenate([trace[name] for trace in traces]) for name in columns}
    assert np.array_equal(raw['step'], np.arange(cfg['steps']))
    assert all(np.isfinite(value).all() for value in raw.values())
    geom = geometry(raw['wheel_state'], raw['root'], names)
    with np.load(run / 'terrain.npz') as terrain:
        if verify_current:
            wheel_ground = ground_height(terrain['heightfield'], geom['wheel_world_xy'], cfg['env']['terrain'])
        estimated_ground = ground_height(terrain['heightfield'], raw['root'][..., :2], cfg['env']['terrain'])
        height = raw['root'][..., 2] - estimated_ground
        if detailed is not None:
            with np.load(detailed / 'contact-diagnostics.npz') as diagnostic:
                gap = diagnostic['support_gap_lower']
        else:
            gap, _, _ = support(raw, cfg, terrain, names)
    checks = {}
    if verify_current:
        if np.count_nonzero(raw['base_force']):
            raise ValueError(f'Unexpected explicit base force in {run.name}')
        active = np.linalg.norm(raw['force'], axis=-1) > 1e-6
        command_active = np.linalg.norm(raw['force_cmd'], axis=-1) > 1e-6
        if cfg['sequence']:
            assert not np.any(active[:2250]) and not np.any(command_active[:2250])
            assert np.any(active[2250:]) and np.any(command_active[2250:])
        elif cfg['condition'] == 'force':
            assert np.any(active) and np.any(command_active)
        else:
            assert not np.any(active) and not np.any(command_active)
        relative_diff = np.max(np.abs(raw['base_relative_height']-height))
        np.testing.assert_allclose(raw['base_relative_height'], height, rtol=0, atol=.00003)
        assert np.allclose(raw['base_ground_height'], estimated_ground, rtol=0, atol=.00003)
        active_gap = raw['wheel_gap_lower'] > GROUND_GAP
        counters = raw['wheel_air_steps']
        previous = np.where(raw['physical_episode_steps'][1:, :, None] > 1, counters[:-1], 0)
        expected = np.where(active_gap[1:], previous + 1, 0)
        assert np.array_equal(counters[1:], expected)
        assert np.array_equal(counters[0] > 0, active_gap[0])
        assert np.all(counters[0] <= raw['physical_episode_steps'][0, :, None])
        components, gate = reward_terms(geom, raw['commands'], raw['force'], raw['force_cmd'],
            raw['wheel_pose_target_sphere'], wheel_ground, cfg['env']['rewards']['wheel_pose'])
        np.testing.assert_allclose(raw['wheel_pose_components'],components,rtol=0,atol=.0003)
        np.testing.assert_allclose(raw['wheel_pose_gate'],gate,rtol=0,atol=.0005)
        np.testing.assert_allclose(raw['wheel_pose_ground_height'],wheel_ground,rtol=0,atol=.00003)
        np.testing.assert_array_equal(raw['wheel_contact_number_diagnostic'],
                                      (raw['wheel_contact'][...,2]>5.).mean(axis=-1))
        checks = {'max_relative_height_recompute_error_m': float(relative_diff),
                  'max_online_vs_offline_gap_difference_m': float(np.max(np.abs(raw['wheel_gap_lower']-gap))),
                  'online_vs_offline_gap_classification_difference_fraction':
                      float(((raw['wheel_gap_lower'] > GROUND_GAP) != (gap > GROUND_GAP)).mean()),
                  'max_pose_component_error':float(np.max(np.abs(raw['wheel_pose_components']-components))),
                  'max_pose_gate_error':float(np.max(np.abs(raw['wheel_pose_gate']-gate))),
                  'force_rows': int(active.sum()), 'force_command_rows': int(command_active.sum()),
                  'first_external_force_seconds': float(np.flatnonzero(active.any(axis=1))[0]*cfg['dt']) if active.any() else None}
    world_wheels = raw['wheel_state'][..., :3]
    root_xyz = raw['root'][..., :3]
    wheel_local = np.einsum('...ji,...kj->...ki', matrix(raw['root'][..., 3:7]),
                           world_wheels-root_xyz[..., None, :])
    scored = np.broadcast_to((raw['step'] >= cfg['warmup'])[:, None], height.shape)
    cmd = raw['input_command']
    stop = np.abs(cmd).max(-1) < .1
    turn = np.abs(cmd[..., 2]) > .2
    roll = (np.linalg.norm(cmd[..., :2], axis=-1) > .1) & ~turn
    straight = (np.abs(cmd[...,0])>.1) & (np.abs(cmd[...,1])<=.10) & (np.abs(cmd[...,2])<=.08)
    forced = np.linalg.norm(raw['force'], axis=-1)>1e-6
    movement = [('stand', stop), ('straight', straight), ('turn', turn), ('roll',roll)]
    groups = [('all', scored), ('no_external_force', scored & ~forced), ('with_external_force', scored & forced)]
    for label, mask in movement:
        groups += [(label, scored & mask), (label+'_with_external_force', scored & mask & forced),
                   (label+'_no_external_force', scored & mask & ~forced)]
    if cfg['sequence']:
        groups += [('noforce_segment', scored & (raw['step'] < 2250)[:, None]),
                   ('force_segment', scored & (raw['step'] >= 2250)[:, None])]
    net_fz = raw['wheel_contact'][..., 2]
    geometric = gap > GROUND_GAP
    dt = cfg['dt']
    actual_wheel = raw['dq'][..., joint_indices[order]]
    target_wheel = raw['wheel_target_rad_s'][..., order]
    actual_wheel_delta = np.diff(actual_wheel,axis=0)
    target_wheel_delta = np.diff(target_wheel,axis=0)
    wheel_tracking = actual_wheel-target_wheel
    ee_raw_error = raw['ee']-raw['target']
    ee_offset_error = raw['ee']-raw['offset_target']
    ee_angle = 2*np.arccos(np.clip(np.abs((raw['ee_quat']*raw['target_quat']).sum(-1)),0,1))
    force_error = (raw['input_prediction'][...,6:9]-raw['input_prediction_truth'][...,6:9])/.01
    force_label_nonzero = np.linalg.norm(raw['input_prediction_truth'][...,6:9],axis=-1)>1e-8
    xy_error = raw['base_lin_vel'][...,:2]-cmd[...,:2]
    yaw_error = raw['base_ang_vel'][...,2]-cmd[...,2]

    def vector_rms(value, mask):
        return float(np.sqrt(np.mean(np.sum(value[mask]**2,axis=-1)))) if mask.any() else None

    def scalar_rms(value, mask):
        return float(np.sqrt(np.mean(value[mask]**2))) if mask.any() else None

    result = {}
    for name, mask in groups:
        if not mask.any():
            result[name] = {'rows': 0}
            continue
        selected = height[mask]
        transitions = mask[1:] & mask[:-1] & ~raw['done'][:-1].astype(bool)
        result[name] = {
            'rows': int(mask.sum()), 'mean_height_m': float(selected.mean()),
            'height_p05_p25_p50_p75_p95_m': np.quantile(selected, [.05,.25,.5,.75,.95]).tolist(),
            'below_0p38_fraction': float((selected < .38).mean()),
            'below_band_fraction': float((selected < .42).mean()),
            'in_band_fraction': float(((selected >= .42) & (selected <= .48)).mean()),
            'above_band_fraction': float((selected > .48).mean()),
            'roll_pitch_rms_rad': np.sqrt((raw['roll_pitch'][mask]**2).mean(axis=0)).tolist(),
            'wheel_position_body_mean_m': wheel_local[mask].mean(axis=0).tolist(),
            'wheel_position_body_p05_p95_m': np.quantile(wheel_local[mask], [.05,.95], axis=0).tolist(),
            'per_wheel_geometric_air_fraction': geometric[mask].mean(axis=0).tolist(),
            'four_wheel_low_gap_fraction': float((~geometric[mask]).all(axis=1).mean()),
            'longest_geometric_air_in_group_s': float(episode_air_steps(
                geometric & (mask & (raw['episode_steps']*dt >= 1.))[...,None],raw['done']).max()*dt),
            'all_wheel_fz_gt_5_fraction': float((net_fz[mask] > 5).all(axis=1).mean()),
            'non_timeout_ends': int((raw['done'] & ~raw['timeout'] & mask).sum()),
            'all_ends': int((raw['done'] & mask).sum()),
            'wheel_pose': wheel_summary(geom, mask, raw.get('wheel_pose_gate')),
            'tracking': {'xy_RMSE_m_s': vector_rms(xy_error,mask), 'yaw_RMSE_rad_s': scalar_rms(yaw_error,mask),
                         'ee_raw_RMSE_m': vector_rms(ee_raw_error, mask),
                         'ee_offset_RMSE_m': vector_rms(ee_offset_error, mask),
                         'ee_orientation_RMSE_rad': scalar_rms(ee_angle,mask),
                         'force_estimation_RMSE_N': vector_rms(force_error,mask),
                         'force_nonzero_label_RMSE_N': vector_rms(force_error,mask & force_label_nonzero),
                         'force_zero_label_RMSE_N': vector_rms(force_error,mask & ~force_label_nonzero)},
            'wheel_motion': {'same_group_nonreset_pairs': int(transitions.sum()),
                             'target_delta_RMS_rad_s': scalar_rms(target_wheel_delta,transitions),
                             'actual_delta_RMS_rad_s': scalar_rms(actual_wheel_delta,transitions),
                             'velocity_tracking_RMSE_rad_s': scalar_rms(wheel_tracking,mask),
                             'velocity_tracking_per_wheel_RMSE_rad_s': np.sqrt(
                                 np.mean(wheel_tracking[mask]**2,axis=0)).tolist()},
        }
    age_filter = raw['episode_steps'] * dt >= 1.0
    result['long_geometric_air'] = events(geometric & (scored & age_filter)[..., None], raw['done'],
        raw['step'], net_fz, gap, raw['episode_steps'], names, dt)
    result['long_low_net_load'] = events((net_fz <= 5) & scored[..., None], raw['done'],
        raw['step'], net_fz, gap, raw['episode_steps'], names, dt)
    return {'run': str(run), 'key': group_key(cfg), 'wheel_order': names,
            'has_force_training': cfg['model_has_force_training'], 'stats': result, 'verification': checks,
            'raw_sha256': {path.name: sha(path) for path in files},
            'terrain_sha256': sha(run / 'terrain.npz'), 'config_sha256': sha(run / 'effective-config.json')}


def audit_training(train, complete):
    read_lines = lambda path: list(map(json.loads, path.read_text().splitlines())) if path.exists() else []
    ledger = read_lines(train / 'training.jsonl')
    result = read(train / 'result.json') if (train / 'result.json').exists() else {}
    resume = read(train / 'resume.json') if (train / 'resume.json').exists() else None
    if complete:
        assert result['passed'] and result['completed_updates'] == END
        assert [row['update'] for row in ledger] == list(range(START+1, END+1))
        assert all(row['samples'] == row['update'] * 24 * 4096 for row in ledger)
        assert all(row['global_steps'] == row['update'] * 24 + 1 for row in ledger)
        assert all(row['policy_steps'] == row['estimator_steps'] == 20 for row in ledger)
        assert resume['state']['global_steps'] == START * 24 + 1
    force_path = train / 'force-coverage.jsonl'
    count = 0
    first_force = first_cmd = None
    base_peak = 0.
    if force_path.exists():
        with force_path.open() as stream:
            for line in stream:
                row = json.loads(line)
                count += 1
                base_peak = max(base_peak, row['base_force_max'])
                if first_force is None and row['force_nonzero']:
                    first_force = row
                if first_cmd is None and row['force_command_nonzero']:
                    first_cmd = row
    if complete:
        assert count == (END-START)*24 and base_peak == 0
        assert first_force['update'] == first_cmd['update'] == 8001
    samples = 0
    names = ('base_height','sustained_wheel_air','wheel_pose','orientation','action_rate','action_rate_wheel','wheel_acc')
    error = np.zeros(len(names))
    order = read(train / 'reward-term-order.json') if (train / 'reward-term-order.json').exists() else []
    if order:
        indices = [order.index(name) for name in names]
        clock = read(train/'reward-physics-audit.json')
        dt, physics_dt = clock['control_dt'], clock['physics_dt']
        effective = read(train/'effective-config.json')
        env = effective['recipe']['env']
        weights = env['rewards']['scales']
        wheel_indices = effective['mappings']['wheels']
        with np.load(train / 'environment.npz') as data:
            terrain = data['terrain_heightfield']
        mapping = read(train/'effective-config.json')['mappings']['bodies']
        wheel_names = [name for name,_ in sorted(mapping.items(),key=lambda item:item[1]) if name.endswith('_wheel')]
        cfg = env['rewards']['wheel_pose']
        for path in sorted(train.glob('trace-*.npz')):
            with np.load(path) as data:
                h = data['root'][..., 2] - ground_height(terrain, data['root'][..., :2], env['terrain'])
                d = np.maximum(.42 - h, 0) + np.maximum(h - .48, 0)
                height_reward = weights['base_height']*(1 - .10*((h-.45)/.06)**2 - (d/.12)**2)*dt
                air_reward = weights['sustained_wheel_air']*np.clip((data['wheel_air_steps']*dt-.25)/.5, 0, 1).mean(axis=2)*dt
                geom = geometry(data['wheel_state'],data['root'],wheel_names)
                ground = ground_height(terrain,geom['wheel_world_xy'],env['terrain'])
                terms, gate = reward_terms(geom,data['commands'],data['force'],data['force_cmd'],
                                           data['wheel_pose_target_sphere'],ground,cfg)
                wheel_reward = weights['wheel_pose']*(terms*cfg['component_weights']).sum(-1)*gate*dt
                flat = weights['orientation']*(data['projected_gravity'][...,:2]**2).sum(-1)*dt
                delta = (data['last_actions']-data['actions'])**2
                leg_rate = weights['action_rate']*delta[...,:12].sum(-1)*dt
                wheel_rate = weights['action_rate_wheel']*delta[...,12:16].sum(-1)*dt
                wheel_acc = ((data['pre_substep_dq'][...,wheel_indices]-data['dq'][...,wheel_indices])/physics_dt)**2
                wheel_acc = weights['wheel_acc']*wheel_acc.sum(-1)*dt
                pair = np.stack((height_reward, air_reward, wheel_reward, flat, leg_rate, wheel_rate, wheel_acc), axis=-1)
                error = np.maximum(error, np.abs(pair-data['weighted_reward_terms'][..., indices]).max(axis=(0, 1)))
                samples += h.size
        if complete:
            assert samples == (END-START)*8 and error.max() < .00003
    ages = None
    if (train/'startup-episode-ages.npz').is_file():
        with np.load(train/'startup-episode-ages.npz') as data:
            randomized = data['episode_length']
            physical = data['physical_steps']
            limit = int(data['max_episode_length'])
            assert randomized.shape == physical.shape == (4096,)
            assert randomized.min() >= 0 and randomized.max() < limit and physical.max() <= 1
            assert np.unique(randomized).size == resume['first_rollout_unique_ages']
            ages = {'bounds': [int(randomized.min()),int(randomized.max())],
                    'physical_bounds':[int(physical.min()),int(physical.max())],
                    'unique_ages': int(np.unique(randomized).size), 'max_episode_length':limit,
                    'raw_sha256': sha(train/'startup-episode-ages.npz')}
    if complete:
        assert ages and ages['unique_ages']>1
    return {'completed_updates': result.get('completed_updates'), 'additional_ledger_updates': len(ledger),
            'new_online_samples': len(ledger)*24*4096, 'both_optimizer_calls_each': sum(row['policy_steps'] for row in ledger),
            'non_timeout_ends': sum(row['failed'] for row in ledger), 'all_ends': sum(row['ended'] for row in ledger),
            'force_control_steps': count, 'first_nonzero_external_force': first_force,
            'first_nonzero_force_command': first_cmd, 'max_explicit_base_force_N': base_peak,
            'reward_formula_samples': samples, 'max_weighted_reward_recompute_error': dict(zip(names,error.tolist())),
            'startup_episode_ages': ages, 'resume': resume,
            'stop': result.get('error'), 'wall_seconds': result.get('wall_seconds')}


def main():
    variant, destination = sys.argv[1:]
    out = Path(destination)
    out.mkdir(exist_ok=False)
    state = read(RUNS/(arm_prefix(variant)+'-pipeline.json'))
    assert state['variant'] == variant
    assert state['completed'] or state['phase'] == 'stopped_for_handback'
    _, parent = verified_parent(ROOT, sha)
    assert parent == state['input']
    baseline = ROOT / 'deliveries' / BASE
    old_pipeline = read(baseline / 'evidence' / 'a2wz1-stance-abc-B-pipeline.json')
    old_analysis = baseline / 'evidence' / 'a2wz1-stance-abc-B-analysis-01'
    old = {group_key(read(run/'effective-config.json')): run
           for name in old_pipeline['evaluations'] for run in [baseline/'evidence'/Path(name).name]}
    train_name = state.get('training_run') or next((entry['run'] for entry in state['attempts'] if entry['mode']=='train'), None)
    audit = audit_training(Path(train_name), state['completed']) if train_name else {}
    write(out/'training.json', audit)
    rows = []
    commands = []
    for name in state['evaluations']:
        run = Path(name)
        destination = out / run.name
        cmd = [sys.executable, '-B', str(CODE/'bootstrap/full_task_analysis.py'), str(run), str(destination)]
        commands.append(cmd)
        write(out/'analysis-commands.json', commands)
        with (out/(run.name+'.analysis.log')).open('xb') as log:
            subprocess.run(cmd, cwd=CODE, stdout=log, stderr=subprocess.STDOUT, check=True)
        current = describe(run, destination, verify_current=True)
        reference_key = current['key'].replace(f'M{END}-', 'M9000-', 1)
        previous = old.get(reference_key)
        row = {'variant':variant,'current':current, 'metrics':read(destination/'summary.json'),
               'reference':None, 'reference_metrics':None, 'reference_relation':None}
        if previous is not None:
            prior = describe(previous, old_analysis/previous.name)
            row.update(reference=prior,reference_metrics=read(old_analysis/previous.name/'summary.json'),
                       reference_relation=('same_iteration' if reference_key==current['key']
                                           else 'descriptive_parent_B_M9000_vs_candidate_M10000'))
        rows.append(row)
        write(out/'groups.json', rows)
    if state['completed']:
        assert len(rows) == EVALUATION_GROUPS
        assert {row['current']['key'] for row in rows} == (
            {f'M{update}-{condition}-s1' for update in CHECKPOINTS for condition in ('noforce','force')}
            | {f'M{END}-{condition}-s{seed}' for seed in (2,3) for condition in ('noforce','force')}
            | {f'M{END}-sequence'})
        verify_video = [sys.executable, '-B', str(CODE/'bootstrap/reward10k_video_qa.py'),
                        state['evaluations'][-1], str(out/'video-qa')]
        commands.append(verify_video)
        write(out/'analysis-commands.json', commands)
        with (out/'video-qa.log').open('xb') as log:
            subprocess.run(verify_video, cwd=CODE, stdout=log, stderr=subprocess.STDOUT, check=True)
    write(out/'result.json', {'groups': len(rows), 'complete_budget': state['completed'],
                              'source_sha256': sha(__file__), 'scope': 'Raw CPU recomputation and full video decode'})


if __name__ == '__main__':
    main()
