"""Real original PPO and audit wrapper on synthetic CPU data, no simulation or policy result."""
import os,sys,json,tempfile
from pathlib import Path
CODE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(CODE))
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import isaacgym
import legged_gym.envs
import torch
from legged_gym.utils import class_to_dict
from legged_gym.envs.a2w.full_task_config import A2WFullPPO
from legged_gym.b2_gym_learn.ppo_cse_pf.on_policy_runner import OnPolicyRunner
from bootstrap.full_task_utils import UpdateAudit,cpu_tree,compare_exact
from bootstrap.verify_resume import snapshot

def main():
    out=Path(sys.argv[1]);out.mkdir(exist_ok=False);torch.set_num_threads(2);torch.manual_seed(1)
    class Env:
        num_envs=4;num_obs=3040;num_privileged_obs=528;num_pred_obs=12;num_single_obs=95;num_actions=22
        global_steps=1;common_step_counter=1;command_ranges={'lin_vel_x':[-.6,.6]}
        def reset(self):return None,None
    env=Env();r=OnPolicyRunner(env,class_to_dict(A2WFullPPO()),log_dir=None,device='cpu');r.completed_updates=0;r.audit_run=out
    audit=UpdateAudit(r)
    for j in range(24):
        with torch.no_grad():
            obs=torch.randn(4,3040)*.1;priv=torch.randn(4,528)*.1;pred=torch.randn(4,12)*.1
            r.alg.act(obs,priv,pred);r.alg.process_env_step(torch.ones(4)*.1,torch.zeros(4,dtype=torch.long),{})
    with torch.no_grad():r.alg.compute_returns(priv)
    audit.begin();losses=r.alg.update();result=audit.finish(losses)
    r.current_learning_iteration=1;env.global_steps=25;env.common_step_counter=25
    path=out/'synthetic-not-a-robot-checkpoint.pt';r.save(str(path));before=cpu_tree(snapshot(r));r.load(str(path));compare_exact(before,cpu_tree(snapshot(r)))
    assert not torch.cuda.is_initialized()
    result.update(passed=True,scope='CPU synthetic real-PPO/audit/save-load integration, not training experiment',updates=1,losses=losses,cuda_initialized=False)
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':main()
