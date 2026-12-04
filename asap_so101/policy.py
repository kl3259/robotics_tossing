"""PPO networks and clipped objective for motion tracking and delta actions."""
import torch
from torch import nn
from .config import OBS_DIM,DELTA_OBS_DIM
class ActorCritic(nn.Module):
    def __init__(self,obs_dim=OBS_DIM,log_std=-1.8):
        super().__init__();self.obs_dim=obs_dim
        def mlp(n):return nn.Sequential(nn.Linear(obs_dim,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh(),nn.Linear(128,n))
        self.actor=mlp(5);self.critic=mlp(1)
        for m in self.modules():
            if isinstance(m,nn.Linear):nn.init.orthogonal_(m.weight,1.);nn.init.zeros_(m.bias)
        nn.init.zeros_(self.actor[-1].weight)
        self.log_std=nn.Parameter(torch.full((5,),log_std))
    def dist(self,o):return torch.distributions.Normal(self.actor(o),self.log_std.clamp(-3.5,-1.).exp())
    @torch.no_grad()
    def act(self,o,deterministic=False):
        d=self.dist(o);z=d.mean if deterministic else d.sample()
        return z.tanh(),z,d.log_prob(z).sum(-1),self.critic(o).squeeze(-1)
    def forward(self,o):return self.actor(o).tanh()

def track_obs(q,qd,ref,refd,prev,phase):
    return torch.cat([q[:,:5]/2,qd[:,:5]/4,(ref-q)[:,:5],refd[:,:5]/4,(prev-q)[:,:5],
        torch.sin(phase[:,None]*6.2831853),torch.cos(phase[:,None]*6.2831853)],-1)
def delta_obs(q,qd,command,prev):
    return torch.cat([q[:,:5]/2,qd[:,:5]/4,(command-q)[:,:5],(prev-q)[:,:5]],-1)

def optimize(policy,optimizer,batch,epochs=4,lr=None):
    obs,z,old_logp,values,rewards=batch
    # Every rollout is a complete finite-horizon episode/window; terminal V=0.
    with torch.no_grad():
        adv=torch.zeros_like(rewards);last=torch.zeros_like(rewards[0]);next_v=torch.zeros_like(last)
        for t in reversed(range(len(rewards))):
            d=rewards[t]+.99*next_v-values[t];last=d+.99*.95*last;adv[t]=last;next_v=values[t]
        returns=adv+values
        adv=(adv-adv.mean())/(adv.std()+1e-8)
    flat=lambda x:x.flatten(0,1)
    obs,z,old_logp,returns,adv=map(flat,(obs,z,old_logp,returns,adv))
    metrics=[];stop=False
    for epoch in range(epochs):
        for ix in torch.randperm(len(obs),device=obs.device).split(2048):
            d=policy.dist(obs[ix]);lp=d.log_prob(z[ix]).sum(-1);ratio=(lp-old_logp[ix]).exp()
            actor=-torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix]).mean()
            value=(policy.critic(obs[ix]).squeeze(-1)-returns[ix]).square().mean()
            entropy=d.entropy().sum(-1).mean();loss=actor+.25*value-.002*entropy
            optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(policy.parameters(),1.);optimizer.step()
            kl=((ratio-1)-(lp-old_logp[ix])).mean().item();metrics.append((float(loss),kl))
            if kl>.04:stop=True;break
        if stop:break
    return {'loss':sum(m[0] for m in metrics)/len(metrics),'approx_kl':sum(m[1] for m in metrics)/len(metrics)}

def save(path,policy,optimizer,iteration,metadata):
    torch.save(dict(state_dict=policy.state_dict(),optimizer=optimizer.state_dict() if optimizer else None,
        obs_dim=policy.obs_dim,iteration=iteration,metadata=metadata),path)
def load(path,device='cuda:0'):
    d=torch.load(path,map_location=device,weights_only=True);p=ActorCritic(d['obs_dim']).to(device);p.load_state_dict(d['state_dict']);p.eval();return p,d
