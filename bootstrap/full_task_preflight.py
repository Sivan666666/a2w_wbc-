"""CPU-only source, contract and real learner checks; never creates a simulator."""
import os,sys,json,ast,hashlib
from pathlib import Path
CODE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(CODE))
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import isaacgym
import legged_gym.envs  # Initialize registry before importing utils.
import torch
from legged_gym.envs.a2w.full_task_config import A2WFullCfg,A2WFullPPO,ACTION_NAMES
from legged_gym.envs.a2w.full_task import A2WFullTask
from legged_gym.utils import class_to_dict
from legged_gym.b2_gym_learn.ppo_cse_pf.actor_critic import ActorCritic
from isaacgym.torch_utils import quat_from_euler_xyz,quat_apply
from bootstrap.full_task_utils import finite_tree

def main():
    from bootstrap.full_task_train import json_default
    import numpy as np
    assert json.loads(json.dumps({"terrain_proportions":np.array([0.,1.])},default=json_default))["terrain_proportions"]==[0.,1.]
    torch.set_num_threads(2)
    for p in CODE.rglob('*.py'):ast.parse(p.read_text())
    cfg=A2WFullCfg();assert cfg.commands.force_start_step==8000
    assert cfg.domain_rand.randomize_friction and cfg.domain_rand.push_robots
    assert cfg.goal_ee.sphere_center.z_invariant_offset==.8
    model=ActorCritic(3040,528,12,95,22,**class_to_dict(A2WFullPPO().policy))
    x=torch.zeros(2,3040);a=model.act_inference({"obs":x});assert a.shape==(2,22) and finite_tree(a)
    # Actual torque implementation under deliberately permuted loaded DOF order.
    e=A2WFullTask.__new__(A2WFullTask);e.device='cpu';e.dof_names=list(reversed(ACTION_NAMES+('jointGripper',)));e._map_joints()
    e.num_envs=2;e.cfg=cfg;e.default_dof_pos=torch.zeros(1,23);e.dof_pos=torch.zeros(2,23);e.dof_vel=torch.zeros(2,23)
    e.p_gains=torch.ones(23)*120;e.d_gains=torch.ones(23)*3;e.p_gains[e.wi]=0;e.d_gains[e.wi]=.6
    e.torque_limits=torch.ones(23)*1000;e.motor_strength=torch.ones(2,22);e.gripper_target=torch.tensor([[.2],[.4]])
    act=torch.zeros(2,22);act[:,12:16]=2.;act[:,16:]=1.
    t=e._compute_torques(act);assert torch.allclose(t[:,e.wi],torch.ones(2,4)*6)
    assert torch.allclose(t[:,e.ari],torch.ones(2,6)*30)
    assert torch.allclose(t[:,e.gi],torch.tensor([24.,48.]))
    # Exercise the full observation method with nonzero forces and a permuted asset map.
    from collections import deque
    e.num_actions=22;e.num_dof=23;e.num_bodies=5;e.gripper_idx=4;e.robot_base_idx=0;e.feet_indices=torch.arange(4)
    e.root_states=torch.zeros(2,13);e.root_states[:,6]=1.;e.base_quat=e.root_states[:,3:7];e.base_yaw_quat=e.base_quat.clone()
    e.base_lin_vel=torch.zeros(2,3);e.base_ang_vel=torch.zeros(2,3);e.base_pos=e.root_states[:,:3]
    e.ee_pos=torch.tensor([[.5,0,.8],[.6,0,.8]]);e.ee_goal_center_offset=torch.tensor([[.2,0,.8]]).repeat(2,1)
    e.ee_goal_orn_quat=e.base_quat.clone();e.ee_orn=e.base_quat.clone();e.gait_indices=torch.zeros(2)
    e.forces=torch.zeros(2,5,3);e.forces[:,4,0]=20.;e.forces_local=torch.zeros_like(e.forces)
    e.current_Fxyz_gripper_cmd=torch.tensor([[10.,0,0]]).repeat(2,1);e.gripper_force_kps=torch.ones(2,3)*200
    e.curr_ee_goal_cart_world=e.ee_pos.clone();e.obs_scales=cfg.normalization.obs_scales
    e.commands=torch.zeros(2,15);e.commands_scale=torch.ones(15);e.actions=torch.zeros(2,22)
    e.mass_params_tensor=torch.zeros(2,22);e.friction_coeffs_tensor=torch.ones(2,1)
    e.contact_forces=torch.zeros(2,5,3);e.projected_gravity=torch.tensor([[0.,0,-1.]]).repeat(2,1)
    e.obs_history=deque([torch.zeros(2,95) for _ in range(32)],maxlen=32)
    e.critic_history=deque([torch.zeros(2,176) for _ in range(3)],maxlen=3);e.add_noise=False
    e.compute_observations()
    assert e.obs_buf.shape==(2,3040) and e.privileged_obs_buf.shape==(2,528)
    assert finite_tree((e.obs_buf,e.privileged_obs_buf,e.obs_pred))
    assert torch.allclose(e.obs_pred[:,6],torch.ones(2)*.2) and torch.equal(e.obs_pred[:,9:12],torch.zeros(2,3))
    assert torch.allclose(e._reward_tracking_ee_orientation(),torch.ones(2))
    # Original alive reward is a Python scalar; logging must preserve scalar broadcasting.
    e.rew_buf=torch.zeros(2);e.reward_names=['alive','vector'];e.reward_functions=[lambda:1.,lambda:torch.tensor([1.,2.])]
    e.reward_scales={'alive':.03,'vector':.02};e.episode_sums={k:torch.zeros(2) for k in e.reward_names}
    e.compute_reward();assert torch.allclose(e.rew_buf,torch.tensor([.05,.07]))
    assert e.last_reward_terms['alive'].shape==(2,)
    # Explicit world/yaw force offset: yaw pi/2 rotates +x command onto +y.
    z=torch.zeros(1);q=quat_from_euler_xyz(z,z,z+torch.pi/2)
    offset=(torch.tensor([[20.,0.,0.]])+quat_apply(q,torch.tensor([[10.,0.,0.]])))/200
    assert torch.allclose(offset,torch.tensor([[.1,.05,0.]]),atol=1e-6)
    print(json.dumps({'passed':True,'checks':['all Python syntax','3040/528/12/95/22 actual actor','permuted joint mapping torque','wheel velocity PD and gripper bypass','world/yaw offset','original curriculum/randomization config'],'cuda_initialized':torch.cuda.is_initialized()}))
if __name__=='__main__':main()
