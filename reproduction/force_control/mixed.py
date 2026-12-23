"""World-fixed direct loads sampled in the initial heading frame; independent springs."""
import torch
from .core import spring_force,yaw_rotate,yaw_angle

PROFILE='mixed_55direct_20spring_25zero_v1'
SPEC=dict(profile=PROFILE,probabilities=dict(direct=.55,spring=.20,zero=.25),
          direct_magnitude_N=[0.,60.],direction="isotropic",
          direct_norm_cap_N=60,
          period_s=[2.,5.],ramp_s=.4,spring_axis_cap_world_N=70.,
          spring_anchor='independent',active_command=False)

class MixedLoads:
    def __init__(self,n,device):
        self.device=device
        self.left=torch.zeros(n,device=device,dtype=torch.long)
        self.duration=self.left.clone()
        self.kind=self.left.clone()
        self.direct=torch.zeros(n,3,device=device)
        self.gain=torch.zeros(n,1,device=device)
        self.target=torch.zeros_like(self.direct)
        self.count=torch.zeros(3,dtype=torch.long,device=device)

    def draw(self,ids,quat):
        n=len(ids)
        if not n:return
        self.duration[ids]=torch.randint(100,251,(n,),device=self.device)
        self.left[ids]=self.duration[ids]
        u=torch.rand(n,5,device=self.device)
        kind=(u[:,0]>=.25).long()+(u[:,0]>=.80).long()
        self.kind[ids]=kind
        self.count+=torch.stack([(kind==k).sum() for k in range(3)])
        mag=60.*u[:,1:2]
        direction=torch.nn.functional.normalize(torch.randn(n,3,device=self.device),dim=1)
        force=mag*direction
        self.direct[ids]=yaw_rotate(force,yaw_angle(quat[ids]))

    def advance(self,env):
        ids=torch.where((self.left<=0)|(env.episode_length_buf==0))[0]
        self.draw(ids,env.apn_robot.data.root_quat_w)
        self.gain=(torch.minimum(self.duration-self.left,self.left-1).clamp(0,20).float()/20.)[:,None]
        self.target=self.direct*self.gain*(self.kind==1)[:,None]
        self.left-=1

    def apply(self,cmd):
        d=cmd.robot.data
        state=cmd.state
        spring=spring_force(cmd.anchor_world(),d.body_pos_w[:,cmd.ee],d.body_lin_vel_w[:,cmd.ee],
                            state.kp,state.kd,self.kind==2,state.cfg.force_limit_n)
        return state._record(self.target+self.gain*spring,d.root_quat_w)
