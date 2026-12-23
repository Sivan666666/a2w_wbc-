"""Independent B' to G' variants of A. Actor inputs are the unchanged 957 policy features."""
import torch
from torch import nn
from force_control.learning import mlp

PROFILES = tuple('pose06_prime_'+v for v in 'bcdefg')
B,C,D,E,F,G = PROFILES
SPECS={
 B:dict(name='rational_joint',weight=[3.,5.],scales=[[.04,.14],[.01,.035]],kernel='1/(1+u)',frame='world'),
 C:dict(name='three_values',groups=['locomotion','position','orientation'],weights=[.50,.25,.25],arm_split=[.5,.5],normalize='per_group_once'),
 D:dict(name='fk_feedback',frame='link0',height='wheel support mean from joint encoders and projected gravity',feedback=[6,64,32],actor_dim=989),
 E:dict(name='base_intent',base=16,arm=6,context='detached same step base mean',arm_dim=973),
 F:dict(name='zero_force_delta',arm_bound_rad=.08,force='gated estimated yaw force /5',context='820D proprio history',nominal=957),
 G:dict(name='differential_wheel',radius_m=.09486,half_track_m=.252303,wheel_order=['FR','FL','RR','RL'],scale=5.),
}

def rational_joint(env,position_std,angle_std):
    from .precision_dynamic import ee_errors
    d,a,valid=ee_errors(env)
    return valid/(1.+(d/position_std).square()+(a/angle_std).square())

def quatmul(a:torch.Tensor,b:torch.Tensor)->torch.Tensor:
    w=a[:,:1]*b[:,:1]-(a[:,1:]*b[:,1:]).sum(-1,keepdim=True)
    xyz=a[:,:1]*b[:,1:]+b[:,:1]*a[:,1:]+torch.cross(a[:,1:],b[:,1:],dim=-1)
    return torch.cat((w,xyz),-1)

class FKFeedback(nn.Module):
    """Nominal Z1 encoder FK in link0. No terrain scan, actual EE pose or root height."""
    def __init__(self):
        super().__init__()
        self.encoder=mlp(6,[64],32)
        self.net=mlp(1019,[512,256,128],23)
        self.register_buffer('side',torch.tensor([-1.,1.,-1.,1.]))
        self.register_buffer('hip_x',torch.tensor([.25944,.25944,-.25944,-.25944]))
    def feedback(self,x:torch.Tensor)->torch.Tensor:
        # Last sample from each of the ten-frame term blocks.
        q=x[:,222:240]
        up=-x[:,57:60]
        up=up/torch.linalg.vector_norm(up,dim=-1,keepdim=True).clamp_min(1.e-6)
        legs=q[:,:12].reshape(-1,4,3)
        hip,thigh,calf=legs[:,:,0],legs[:,:,1]+.8,legs[:,:,2]-1.5
        wx=self.hip_x-.275*(thigh.sin()+(thigh+calf).sin())
        z=-.275*(thigh.cos()+(thigh+calf).cos())
        y=self.side*(.12779+.04940)
        wy=self.side*.075113+hip.cos()*y-hip.sin()*z
        wz=hip.sin()*y+hip.cos()*z
        wheel_h=wx*up[:,:1]+wy*up[:,1:2]+wz*up[:,2:3]
        z0=.09486-wheel_h.mean(-1)+.174*up[:,0]+.142*up[:,2]
        a,b,c,d,e,f=q[:,12:].unbind(-1)
        bc=b+c
        bcd=bc+d
        reach=.0492+.135
        # URDF translations precede each joint rotation. Joint 6 rotates about tool X.
        px=-.35*b.cos()+.218*bc.cos()+.057*bc.sin()+bcd.cos()*(.07+reach*e.cos())
        py=reach*e.sin()
        pz=.1035+.35*b.sin()-.218*bc.sin()+.057*bc.cos()-bcd.sin()*(.07+reach*e.cos())
        pos=torch.stack((a.cos()*px-a.sin()*py,a.sin()*px+a.cos()*py,pz),-1)
        cmd=x[:,773:780]
        uz=up[:,2]
        denom=torch.where(uz>=0.,uz.clamp_min(.10),uz.clamp_max(-.10))
        gz=(cmd[:,2]-z0-(cmd[:,:2]*up[:,:2]).sum(-1))/denom
        dp=torch.cat((cmd[:,:2],gz[:,None]),-1)-pos
        zero=torch.zeros_like(a)
        q1=torch.stack(((.5*a).cos(),zero,zero,(.5*a).sin()),-1)
        q2=torch.stack(((.5*bcd).cos(),zero,(.5*bcd).sin(),zero),-1)
        q3=torch.stack(((.5*e).cos(),zero,zero,(.5*e).sin()),-1)
        q4=torch.stack(((.5*f).cos(),(.5*f).sin(),zero,zero),-1)
        fk=quatmul(quatmul(q1,q2),quatmul(q3,q4))
        err=quatmul(cmd[:,3:7],torch.cat((fk[:,:1],-fk[:,1:]),-1))
        err=torch.where(err[:,:1]<0.,-err,err)
        size=torch.linalg.vector_norm(err[:,1:],dim=-1,keepdim=True).clamp_min(1.e-7)
        rot=err[:,1:]*(2.*torch.atan2(size,err[:,:1])/size)
        return torch.cat((dp,rot),-1)
    def forward(self,x:torch.Tensor)->torch.Tensor:
        return self.net(torch.cat((x,self.encoder(self.feedback(x))),-1))

class BaseIntent(nn.Module):
    def __init__(self):
        super().__init__()
        self.base=mlp(957,[512,256,128],16)
        self.arm=mlp(973,[512,256,128],6)
    def forward(self,x:torch.Tensor)->torch.Tensor:
        base=self.base(x)
        arm=self.arm(torch.cat((x,base.detach()),-1))
        return torch.cat((base[:,:12],arm,base[:,12:]),-1)

class ZeroForce(nn.Module):
    def __init__(self,nominal):
        super().__init__()
        self.nominal=nominal
        self.residual=mlp(823,[256,128],6)
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)
    def forward(self,x:torch.Tensor)->torch.Tensor:
        mean=self.nominal(x)
        h=x[:,:820]
        force=x[:,823:826]
        delta=self.residual(torch.cat((h,force),-1))-self.residual(torch.cat((h,torch.zeros_like(force)),-1))
        return torch.cat((mean[:,:12],mean[:,12:18]+(.08/.25)*torch.tanh(delta),mean[:,18:]),-1)

class DifferentialWheel(nn.Module):
    def __init__(self,nominal):
        super().__init__()
        self.nominal=nominal
        self.register_buffer('wheel_y',torch.tensor([-.252303,.252303,-.252303,.252303]))
    def forward(self,x:torch.Tensor)->torch.Tensor:
        # Mean of the PPO distribution includes feedforward, so the likelihood,
        # action history, H2, and actuator all use the same composite action.
        mu=self.nominal(x)
        ff=(x[:,707:708]-x[:,709:710]*self.wheel_y)/(.09486*5.)
        return torch.cat((mu[:,:18],mu[:,18:]+ff),-1)

DB,DC,DD=('double_b','double_c','double_d')
CD='nero_v13_n1_horizontal_nr1_nf9'
PROFILES+=(DB,DC,DD,CD)
BOT={k:dict(position_std=p,angle_std=a*3.141592653589793/180.,weight=w) for k,p,a,w in [('coord_10cm',.1,15,3.),('coord_3cm',.03,5,5.),('coord_1cm',.01,2,8.)]}
SPECS.update({DB:dict(name='difficulty',mix=.5,bins=[3,3,3],ema=.05,cap=.15,candidates=48),
 DC:dict(name='bottleneck',terms=BOT),DD:dict(name='state_reconstruction',latent=32,position_scale=.1,angle_scale=.2,weight=1.)})
SPECS[CD]=dict({'name': 'nero_v13_n1_horizontal_nr1_nf9', 'ca_response_h2': True, 'dynamics': True, 'ca': True, 'force_input': True, 'explicit_ee': False, 'velocity_source': 'fused', 'dynamic_default': True, 'velocity': {'xy': 1.5, 'yaw': 2.0, 'sigma': 0.25, 'activation': 0.2, 'progress': False, 'group': 'locomotion'}},terms=BOT,state=SPECS[DD])
def bottleneck(env,position_std,angle_std):
    from .precision_dynamic import ee_errors
    d,a,valid=ee_errors(env)
    return valid/(1.+torch.maximum(d/position_std,a/angle_std).square())

class StateActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=mlp(128,[64],32)
        self.net=mlp(1016,[512,256,128],23)
    def forward(self,x:torch.Tensor)->torch.Tensor:
        return self.net(torch.cat((x,self.encoder(x[:,-128:])),dim=-1))

def state_target(env):
    from .response import conjugate,yaw_quat,rotate,multiply,quat_to_rotvec
    from lc_a_terrain.config import ee_ground_height
    d=env.apn_robot.data
    ee=env.command_manager.get_term('ee_pose').body_idx
    inv=conjugate(yaw_quat(d.root_quat_w))
    p=rotate(inv,d.body_pos_w[:,ee]-d.root_pos_w)
    p[:,2]=d.body_pos_w[:,ee,2]-ee_ground_height(env)
    return torch.cat((p,quat_to_rotvec(multiply(inv,d.body_quat_w[:,ee]))),-1)

def dynamic_default(env,asset_cfg,hip=False):
    from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.mdp.rewards import hip_deviation_l1,joint_deviation_l1
    original=(hip_deviation_l1 if hip else joint_deviation_l1)(env,asset_cfg)
    height=env.command_manager.get_term('ee_pose').height_relative
    speed=env.command_manager.get_command('base_velocity')[:,:2].norm(dim=-1)
    h=((height-.20)/.25).clamp(0.,1.)
    v=((speed-.10)/.40).clamp(0.,1.)
    return original*(.5+h.square()*(3.-2.*h)*(1.-.5*v.square()*(3.-2.*v)))


def velocity_bonus(env):
    spec=SPECS[CD]['velocity']
    cmd=env.command_manager.get_command('base_velocity')
    robot=env.scene['robot'].data
    xy=robot.root_lin_vel_b[:,:2]
    w=robot.root_ang_vel_b[:,2]
    c=cmd[:,:2]
    yaw=cmd[:,2]
    a=(c.norm(dim=-1)/spec['activation']).clamp(max=1.)
    b=(yaw.abs()/spec['activation']).clamp(max=1.)
    s2=spec['sigma']**2
    score=spec['xy']*a/(1.+(xy-c).square().sum(-1)/s2)+spec['yaw']*b/(1.+(w-yaw).square()/s2)
    if spec['progress']:
        # Positive projection only. Stop paying for extra speed at the command.
        score=score+a*((xy*c).sum(-1)/c.square().sum(-1).clamp_min(1e-6)).clamp(0.,1.)
        score=score+b*((w*yaw)/yaw.square().clamp_min(1e-6)).clamp(0.,1.)
    return score
