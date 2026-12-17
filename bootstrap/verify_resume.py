#!/usr/bin/env python3
"""CPU regression of real runner and PPO, and full-state GPU load verification."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import warnings

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))


def compare(a, b, atol=0.0, path='root'):
    import torch
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and a.shape == b.shape and a.dtype == b.dtype, path
        assert torch.allclose(a.cpu(), b.cpu(), rtol=0, atol=atol), path
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for k in a:
            compare(a[k], b[k], atol, path + '.' + str(k))
    elif isinstance(a, (list, tuple)):
        assert type(a) == type(b) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, atol, path + '.' + str(i))
    else:
        assert a == b, (path, a, b)


def snapshot(r):
    return copy.deepcopy({'model_state_dict': r.alg.actor_critic.state_dict(),
                          'optimizer_state_dict': r.alg.optimizer.state_dict(),
                          'estimator_optimizer_state_dict': r.alg.adaptation_module_optimizer.state_dict(),
                          'training_state': r.training_state_dict(),
                          'iter': r.current_learning_iteration})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu-runs', nargs=2, type=Path)
    args = parser.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    import torch
    torch.set_num_threads(2)
    from legged_gym.b2_gym_learn.ppo_cse_pf.on_policy_runner import OnPolicyRunner
    from legged_gym.b2_gym_learn.ppo_cse_pf.actor_critic import ActorCritic
    from legged_gym.b2_gym_learn.ppo_cse_pf.ppo import PPO
    args.output.mkdir(parents=True, exist_ok=False)
    report = {'tolerance': {'rtol': 0, 'atol': 1e-7}, 'checks': [], 'method':
              'Actual OnPolicyRunner.learn/save/load and PPO.update; fixed-input CPU environment; test restores RNG externally for controlled comparison only'}

    if args.gpu_runs:
        report['method'] = 'CPU inspection of actual GPU saved checkpoint and before/after state trees; no GPU initialization'
        report['tolerance'] = {'rtol': 0, 'atol': 0}
        first, second = args.gpu_runs
        checkpoint = next((first / 'train').glob('*/model_2.pt'))
        saved = torch.load(checkpoint, map_location='cpu')
        loaded = torch.load(second / 'training-state-before.pt', map_location='cpu')
        compare({k: saved[k] for k in loaded}, loaded)
        before = torch.load(first / 'training-state-before.pt', map_location='cpu')
        after = torch.load(second / 'training-state-after.pt', map_location='cpu')
        assert (before['iter'], saved['iter'], loaded['iter'], after['iter']) == (0, 2, 2, 4)
        assert [s['training_state']['global_steps'] for s in [before, saved, loaded, after]] == [1,49,49,97]
        for state in [saved, loaded, after]:
            assert len(state['optimizer_state_dict']['state']) > 0
            assert len(state['estimator_optimizer_state_dict']['state']) > 0
        final = next((second / 'train').glob('*/model_4.pt'))
        final_saved = torch.load(final, map_location='cpu')
        compare({k: final_saved[k] for k in after}, after)
        report.update(checks=['GPU entire model, both Adam state trees, counters and LR exactly equal at load',
                              'GPU completed update counts 0→2→2→4 and global_steps 1→49→49→97',
                              'GPU final checkpoint equals post-update snapshot'],
                      checkpoints=[{'file': str(p), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for p in [checkpoint, final]])
    else:
        class Env:
            num_envs = 4
            max_episode_length = 100
            def __init__(self):
                self.global_steps = 192000 - 24
                self.common_step_counter = 10
                self.command_ranges = {'lin_vel_x': [-.5, .5]}
                self.episode_length_buf = torch.zeros(4, dtype=torch.long)
                self.gates = []
            def get_observations(self):
                return {'obs': torch.linspace(-.5,.5,48).reshape(4,12),
                        'privileged_obs': torch.linspace(-.3,.3,36).reshape(4,9),
                        'obs_pred': torch.linspace(-.1,.1,48).reshape(4,12)}
            def step(self, actions):
                self.gates.append(self.global_steps > 8000*24)
                self.global_steps += 1
                self.common_step_counter += 1
                return self.get_observations(), torch.ones(4)*.1, torch.zeros(4,dtype=torch.long), {}
        def runner(name):
            r = OnPolicyRunner.__new__(OnPolicyRunner)
            r.device = 'cpu'
            r.env = Env()
            r.alg = PPO(ActorCritic(12,9,12,6,2,actor_hidden_dims=[8],critic_hidden_dims=[8]),
                        num_learning_epochs=2,num_mini_batches=2,device='cpu')
            r.alg.init_storage(4,24,[12],[9],[12],[2])
            r.num_steps_per_env=24
            r.save_interval=1
            r.log_dir=str(args.output/name)
            Path(r.log_dir).mkdir()
            r.writer=object()
            r.current_learning_iteration=0
            r.tot_timesteps=0
            r.tot_time=0
            r.log=lambda *a: None
            return r
        torch.manual_seed(1)
        continuous=runner('continuous')
        initial_rng=torch.get_rng_state()
        continuous.learn(4)
        torch.manual_seed(1)
        split=runner('split')
        compare(torch.get_rng_state(),initial_rng)
        split.learn(2)
        split_rng=torch.get_rng_state()
        restored=runner('restored')
        restored.load(str(Path(split.log_dir)/'model_2.pt'))
        compare(snapshot(split),snapshot(restored))
        torch.set_rng_state(split_rng)
        restored.learn(2)
        compare(snapshot(continuous),snapshot(restored),1e-7)
        assert continuous.env.gates == split.env.gates + restored.env.gates
        assert continuous.env.gates[24:27] == [False,True,True]
        checkpoints=[]
        for r,expected in [(continuous,[1,2,3,4]),(split,[1,2]),(restored,[3,4])]:
            for i in expected:
                p=Path(r.log_dir)/('model_%s.pt'%i)
                data=torch.load(p,map_location='cpu')
                assert data['iter']==i and data['training_state']['global_steps']==192000-24+24*i
                checkpoints.append({'file':str(p),'iter':data['iter'],'global_steps':data['training_state']['global_steps'],
                                    'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
        legacy=Path(args.output/'legacy.pt')
        new=torch.load(Path(split.log_dir)/'model_2.pt')
        torch.save({k:new[k] for k in ['model_state_dict','optimizer_state_dict','iter','infos']},legacy)
        target=runner('legacy')
        before=snapshot(target)
        try:
            target.load(str(legacy))
        except ValueError:
            pass
        else:
            raise AssertionError('Legacy accepted silently')
        compare(before,snapshot(target))
        target.load(str(legacy),load_optimizer=False)
        assert target.resume_status=='inference_only'
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            target.load(str(legacy),allow_incomplete=True)
            assert caught and target.resume_status=='incomplete_history'
        target.save(str(args.output/'incomplete-resaved.pt'))
        assert torch.load(args.output/'incomplete-resaved.pt')['history_complete'] is False
        try:
            restored.load(str(args.output/'incomplete-resaved.pt'))
        except ValueError:
            pass
        else:
            raise AssertionError('Incomplete history laundering')
        for key in ['global_steps','common_step_counter','command_ranges','learning_rate','tot_timesteps','tot_time']:
            corrupt=copy.deepcopy(new)
            del corrupt['training_state'][key]
            path=args.output/('missing-'+key+'.pt')
            torch.save(corrupt,path)
            try:
                restored.load(str(path))
            except ValueError:
                pass
            else:
                raise AssertionError(key)
        report.update(checks=['Full model and both complete optimizer trees round-trip exactly',
                              'Actual PPO continuous 4 vs 2+reload+2 fixed-input updates agree within atol=1e-7',
                              'Periodic and final checkpoints completed counts 1,2,3,4; additional update count correct',
                              'Force gate before/equal/after 192000 matches uninterrupted branch',
                              'Legacy inference works; strict resume rejects without mutation; explicit incomplete warns',
                              'Incomplete history remains marked after resave; missing training fields rejected'],
                      checkpoints=checkpoints,
                      force_gate={'at_191999':continuous.env.gates[23],'at_192000':continuous.env.gates[24],
                                  'at_192001':continuous.env.gates[25]})
    assert not torch.cuda.is_initialized()
    report['status']='PASS'
    (args.output/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    main()
