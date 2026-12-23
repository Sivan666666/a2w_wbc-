"""Terrain actor extension: scan goes to actor, never to supervised force MLP."""
import copy
import torch
from torch import nn
from force_control.learning import mlp
from .model import Policy,Estimator
from .learning import Learner

class TerrainPolicy(Policy):
    def __init__(self,history_dim,critic_dim,action_dim,cfg):
        assert (history_dim,critic_dim,action_dim)==(1007,308,22)
        super().__init__(820,critic_dim,action_dim,cfg)
        self.history_dim=1007
        self.estimator=Estimator(820,cfg)
        self.scan_encoder=nn.Sequential(nn.Linear(187,128),nn.ELU(),nn.Linear(128,64),nn.ELU(),nn.Linear(64,32),nn.Tanh())
        self.actor=mlp(820+9+32,[512,256,128],22)
    def forward(self,h,x,phy,z,rotation):
        estimated=self.estimator.for_policy(h,x,phy,z,rotation)
        return self.actor(torch.cat((h[:,:820],estimated,self.scan_encoder(h[:,820:])),dim=-1))
    def value(self,h,c):return super().value(h[:,:820],c)

class TerrainExport(nn.Module):
    def __init__(self,model):
        super().__init__()
        self.estimator=copy.deepcopy(model.estimator).cpu()
        self.actor=copy.deepcopy(model.actor).cpu();self.scan_encoder=copy.deepcopy(model.scan_encoder).cpu()
    def forward(self,h,x,phy,z,rotation):
        return self.actor(torch.cat((h[:,:820],self.estimator.for_policy(h,x,phy,z,rotation),self.scan_encoder(h[:,820:])),dim=-1))
    @torch.jit.export
    def estimate(self,h,x,phy,z,rotation):return self.estimator(h,x,phy,z,rotation)

class TerrainLearner(Learner):
    def export(self,path):torch.jit.script(TerrainExport(self.model).eval()).save(str(path))
