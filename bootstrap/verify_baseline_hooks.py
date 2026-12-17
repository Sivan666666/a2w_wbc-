#!/usr/bin/env python3
"""CPU check that audit forwarding preserves tensors/RNG and captures real API calls."""
import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch
CODE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    output=parser.parse_args().output
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    output.mkdir(exist_ok=False)
    (output/'effective-config.json').write_text('{}')
    import torch,swanlab
    from bootstrap.baseline_audit import install,finite_tree
    calls=[]
    class Gym:
        def apply_rigid_body_force_tensors(self,*args,**kwargs):
            calls.append(('apply',args,kwargs));return True
        def simulate(self,*args,**kwargs):
            calls.append(('simulate',args,kwargs))
    env=NS(num_envs=4096,global_steps=191999,common_step_counter=191999,
        cfg=NS(commands=NS(force_start_step=8000)),gym=Gym(),
        forces=torch.zeros(4096,2,3),commands=torch.zeros(4096,15),gripper_idx=0,robot_base_idx=1)
    model=torch.nn.Linear(2,1)
    alg=NS(actor_critic=model,optimizer=torch.optim.Adam(model.parameters()),
           adaptation_module_optimizer=torch.optim.Adam(model.parameters()),learning_rate=.001,
           update=lambda:(.1,.2,.3,{'fixture':.3}))
    r=NS(env=env,alg=alg,current_learning_iteration=0,num_steps_per_env=24,
         log_dir=str(output/'tensorboard'),save=lambda path,infos=None:torch.save({},path))
    r.log=lambda locs:r.writer.add_scalar('Loss/fixture',.1,0)
    tracking=NS(mode='cloud',id='fixture',public=NS(cloud=NS(experiment_url='fixture://no-network')))
    with patch.object(swanlab,'login',lambda **k:None),patch.object(swanlab,'init',lambda **k:tracking),\
         patch.object(swanlab,'log',lambda *a,**k:None),\
         patch.object(torch.cuda,'memory_allocated',lambda:0),patch.object(torch.cuda,'memory_reserved',lambda:0),\
         patch.object(torch.cuda,'max_memory_allocated',lambda:0):
        install(r,output)
        rng=torch.get_rng_state().clone()
        for step in [191999,192000,192001]:
            env.global_steps=step
            if step==192001:env.forces[0,0,0]=3.25
            before=env.forces.clone()
            assert env.gym.apply_rigid_body_force_tensors('sim',env.forces,None,'GLOBAL_SPACE') is True
            assert calls[-1][1][1] is env.forces
            env.gym.simulate('sim')
            assert torch.equal(before,env.forces)
        assert torch.equal(rng,torch.get_rng_state())
        assert finite_tree({'good':torch.ones(2),'nested':[.01]})
        assert not finite_tree({'bad':torch.tensor(float('nan'))})
        alg.update();r.log({'it':0});r.save(str(output/'fixture.pt'));r.writer.close()
    rows=[json.loads(line) for line in (output/'force-evidence/submissions.jsonl').read_text().splitlines()]
    assert [r['nonzero_body_vectors'] for r in rows]==[0,0,1]
    assert rows[-1]['max_force_norm']==3.25 and rows[-1]['simulate_returned_normally']
    assert not torch.cuda.is_initialized()
    report={'status':'PASS','method':'CPU mock PhysX and mocked cloud SDK; actual audit hooks, no simulator/network/GPU',
            'checks':['Exact Gym argument/tensor forwarding; no force mutation or RNG change',
                      'Before/equal/after threshold raw tensors and successful simulate records',
                      'Recursive nonfinite detection; metric and checkpoint hooks']}
    (output/'verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
if __name__=='__main__':main()
