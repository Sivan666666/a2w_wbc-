"""Batched nominal URDF Newton-Euler, in the instantaneous arm-base axes.

Inputs are MEASURED states, never target q/qd or randomized simulator inertias.
base_acc is inertial acceleration of link0 origin; gravity is in the same axes.
No absolute base velocity, foot forces, simulator inverse dynamics or external
force truth is required. Handles all fixed descendants, including gripper mass.
"""
import math
import xml.etree.ElementTree as ET
from pathlib import Path
import hashlib
import torch
from .benchopts import rollout_fast, async_solve
SOLVE_INFO = None


def vec(el, key, default='0 0 0'):
    return [float(x) for x in (el.get(key, default) if el is not None else default).split()]


def rpy_matrix(v):
    r,p,y=v; cr,sr,cp,sp,cy,sy=math.cos(r),math.sin(r),math.cos(p),math.sin(p),math.cos(y),math.sin(y)
    return [[cy*cp,cy*sp*sr-sy*cr,cy*sp*cr+sy*sr], [sy*cp,sy*sp*sr+cy*cr,sy*sp*cr-cy*sr],[-sp,cp*sr,cp*cr]]


def cross(a,b):return torch.cross(a,b,dim=-1)
def mv(R,v):return (R@v.unsqueeze(-1)).squeeze(-1)
def skew(v):
    x,y,z=v.unbind(-1);o=torch.zeros_like(x)
    return torch.stack((o,-z,y,z,o,-x,-y,x,o),-1).reshape(v.shape[:-1]+(3,3))


class NominalArm:
    def __init__(self, urdf, device='cpu', dtype=torch.float32, base='link0', ee='end_effector', armature=.01):
        self.urdf=str(urdf); self.sha256=hashlib.sha256(Path(urdf).read_bytes()).hexdigest()
        self.device=device;self.dtype=dtype;self.armature=armature;self.ee=ee
        root=ET.parse(urdf).getroot();links={l.get('name'):l for l in root.findall('link')}
        children={}
        for j in root.findall('joint'):children.setdefault(j.find('parent').get('link'),[]).append(j)
        self.nodes=[];self.names={base:-1};self.actuated=[]
        def tensor(x):return torch.tensor(x,device=device,dtype=dtype)
        def walk(name,parent):
            for j in children.get(name,[]):
                typ=j.get('type');jn=j.get('name');child=j.find('child').get('link')
                if typ not in ('fixed','revolute','continuous'):raise ValueError('Unsupported joint '+jn)
                k=-1 if typ=='fixed' else int(jn.removeprefix('joint'))-1
                if k>=7:raise ValueError('Expected seven arm joints')
                origin=j.find('origin');ie=links[child].find('inertial')
                if ie is None:m=0.;com=[0.,0.,0.];I=torch.zeros(3,3,device=device,dtype=dtype)
                else:
                    m=float(ie.find('mass').get('value'));com=vec(ie.find('origin'),'xyz');v=ie.find('inertia')
                    I=tensor([[float(v.get('i'+a+b)) if 'i'+a+b in v.attrib else float(v.get('i'+b+a)) for b in 'xyz'] for a in 'xyz'])
                    Ri=tensor(rpy_matrix(vec(ie.find('origin'),'rpy')));I=Ri@I@Ri.T
                axis=tensor(vec(j.find('axis'),'xyz','1 0 0'));axis=axis/axis.norm()
                i=len(self.nodes);self.nodes.append(dict(name=child,parent=parent,k=k,t=tensor(vec(origin,'xyz')),R=tensor(rpy_matrix(vec(origin,'rpy'))),axis=axis,m=m,com=tensor(com),I=I))
                self.names[child]=i
                if k>=0:self.actuated.append(i)
                walk(child,i)
        walk(base,-1)
        assert sorted(self.nodes[i]['k'] for i in self.actuated)==list(range(7))
        assert ee in self.names

    def _rotation(self,axis,angle):
        K=skew(axis);eye=torch.eye(3,device=angle.device,dtype=angle.dtype)
        return eye+angle.sin()[:,None,None]*K+(1-angle.cos())[:,None,None]*(K@K)

    def momentum_terms(self,q,qd,omega,alpha,acc,gravity,eps):
        """p=M(q)qd in relative coordinates. All moving-base terms stay in h.
        Evaluate h and three mass-vector products in one batched RNEA.
        The directional derivative varies configuration only, holding qd fixed.
        No measured joint acceleration or simulation dynamics are used.
        """
        zero=torch.zeros_like(qd)
        pad=omega.new_zeros((3*len(q),3))
        tq,j,_=self.compute(torch.cat((q,q,q+eps*qd,q-eps*qd)),
                            torch.cat((qd,zero,zero,zero)),
                            torch.cat((zero,qd,qd,qd)),
                            *(torch.cat((x,pad)) for x in (omega,alpha,acc,gravity)))
        h,p,plus,minus=tq.chunk(4)
        beta=h-(plus-minus)/(2*eps)
        return p,beta,j[:len(q)]

    def compute(self,q,qd,qdd,base_omega,base_alpha,base_acc,gravity,fixed_base=False):
        n=q.shape[0];eye=torch.eye(3,device=q.device,dtype=q.dtype).expand(n,3,3);zero=torch.zeros(n,3,device=q.device,dtype=q.dtype)
        rotations=[];positions=[];omegas=[];alphas=[];accs=[];forces=[];moments=[];axes=[]
        if fixed_base:base_omega=zero;base_alpha=zero;base_acc=zero
        for node in self.nodes:
            parent=node['parent'];k=node['k']
            Rp=eye if parent<0 else rotations[parent];pp=zero if parent<0 else positions[parent]
            wp=base_omega if parent<0 else omegas[parent];ap=base_alpha if parent<0 else alphas[parent]
            lp=base_acc-gravity if parent<0 else accs[parent]
            r=mv(Rp,node['t'].expand(n,3));Rj=Rp@node['R'];axis=mv(Rj,node['axis'].expand(n,3))
            R=Rj if k<0 else Rj@self._rotation(node['axis'],q[:,k]);pos=pp+r
            w=wp if k<0 else wp+axis*qd[:,k,None]
            a=ap if k<0 else ap+axis*qdd[:,k,None]+cross(wp,axis*qd[:,k,None])
            lin=lp+cross(ap,r)+cross(wp,cross(wp,r))
            c=mv(R,node['com'].expand(n,3));ac=lin+cross(a,c)+cross(w,cross(w,c))
            I=R@node['I']@R.transpose(-1,-2);f=node['m']*ac;moment=mv(I,a)+cross(w,mv(I,w))+cross(c,f)
            rotations.append(R);positions.append(pos);omegas.append(w);alphas.append(a);accs.append(lin);forces.append(f);moments.append(moment);axes.append(axis)
        tau=[None]*7
        for i in reversed(range(len(self.nodes))):
            node=self.nodes[i];k=node['k'];parent=node['parent']
            if k>=0:tau[k]=(axes[i]*moments[i]).sum(-1)+self.armature*qdd[:,k]
            if parent>=0:
                forces[parent]=forces[parent]+forces[i]
                moments[parent]=moments[parent]+moments[i]+cross(positions[i]-positions[parent],forces[i])
        ep=positions[self.names[self.ee]];cols=[None]*7
        for i in self.actuated:cols[self.nodes[i]['k']]=cross(axes[i],ep-positions[i])
        return torch.stack(tau,-1),torch.stack(cols,-1),ep


def estimate_force(jacobian, measured_tau, nominal_tau, damping=.03):
    """Environment-on-robot sign: tau_meas - tau_nom = -J.T Fext."""
    if damping<=0:raise ValueError('Positive DLS damping required')
    residual=measured_tau-nominal_tau
    A=jacobian@jacobian.transpose(-1,-2)+damping**2*torch.eye(3,device=jacobian.device,dtype=jacobian.dtype)
    if async_solve():
        global SOLVE_INFO
        answer,info=torch.linalg.solve_ex(A,mv(jacobian,residual),check_errors=False)
        current=info.abs().amax()
        SOLVE_INFO=current if SOLVE_INFO is None else torch.maximum(SOLVE_INFO,current)
        force=-answer
    else:
        force=-torch.linalg.solve(A,mv(jacobian,residual))
    sigma=jacobian.new_zeros((*jacobian.shape[:-2],1)) if rollout_fast() else torch.linalg.svdvals(jacobian)[...,-1:]
    return force,residual,sigma


def check_solver_status():
    """One synchronization per rollout, preserving the original solve failure check."""
    global SOLVE_INFO
    if SOLVE_INFO is not None:
        info=SOLVE_INFO;SOLVE_INFO=None
        if int(info)!=0:raise RuntimeError('DLS solve_ex failed')

def dls_map(J,damping):
    global SOLVE_INFO
    A=J@J.transpose(-1,-2)+damping**2*torch.eye(3,device=J.device,dtype=J.dtype)
    mat,info=torch.linalg.solve_ex(A,J,check_errors=False)
    level=info.abs().amax()
    SOLVE_INFO=level if SOLVE_INFO is None else torch.maximum(SOLVE_INFO,level)
    return mat
