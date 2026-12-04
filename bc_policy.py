"""A small clock-conditioned behavioral cloning trajectory policy.

This single-target baseline uses a normalized episode clock. The low-level servo
tracks joint targets with physical feedback, but the neural policy itself is
open loop. It is not a camera policy and makes no sim-to-real claim.
"""
import numpy as np
import torch
from torch import nn

class BCPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean',torch.zeros(19))
        self.register_buffer('scale',torch.ones(19))
        self.register_buffer('frequencies',torch.tensor([1.,2.,4.,8.,16.,32.,64.,128.]))
        self.net=nn.Sequential(nn.Linear(17,256),nn.ELU(),nn.Linear(256,256),nn.ELU(),
                               nn.Linear(256,256),nn.ELU(),nn.Linear(256,6))
    def forward(self,x):
        theta=x[:,-1:]*self.frequencies[None]*2*torch.pi
        f=torch.cat([x[:,-1:],torch.sin(theta),torch.cos(theta)],dim=-1)
        return self.net(f)
    @classmethod
    def load(cls,path,device='cpu'):
        p=cls().to(device);p.load_state_dict(torch.load(path,map_location=device,weights_only=True));p.eval();return p
    @torch.no_grad()
    def action(self,obs):
        x=torch.as_tensor(obs,dtype=torch.float32,device=self.mean.device)[None]
        return self(x)[0].cpu().numpy()
