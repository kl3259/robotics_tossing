"""PPO actor/critic with a tanh-squashed Gaussian macro-action distribution."""
import torch
from torch import nn
from ppo_config import normalize_context, config_dict

class PPOPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        def net(out): return nn.Sequential(nn.Linear(4,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,out))
        self.actor=net(6); self.critic=net(1)
        for layer in self.modules():
            if isinstance(layer,nn.Linear):
                nn.init.orthogonal_(layer.weight,1.);nn.init.zeros_(layer.bias)
        # The successful fixed-cup controller is the initial mean, not a fallback.
        nn.init.zeros_(self.actor[-1].weight)
        self.log_std=nn.Parameter(torch.full((6,),-1.15))

    def distribution(self,obs):
        return torch.distributions.Normal(self.actor(obs),self.log_std.clamp(-3.,.0).exp())

    def value(self,obs): return self.critic(obs).squeeze(-1)

    @torch.no_grad()
    def act(self,obs,deterministic=False):
        dist=self.distribution(obs)
        latent=dist.mean if deterministic else dist.sample()
        # Store latent log-probability. The tanh Jacobian cancels exactly in the
        # PPO likelihood ratio evaluated at the same stored action/latent pair.
        return latent.tanh(),latent,dist.log_prob(latent).sum(-1),self.value(obs)

    @torch.no_grad()
    def predict(self,contexts,device='cuda:0'):
        obs=torch.as_tensor(normalize_context(contexts),device=device)
        return self.act(obs,True)[0].cpu().numpy()

def save_policy(path,policy,iteration,extra=None):
    torch.save(dict(state_dict=policy.state_dict(),iteration=iteration,task_config=config_dict(),extra=extra or {}),path)

def load_policy(path,device='cuda:0'):
    checkpoint=torch.load(path,map_location=device,weights_only=True)
    if checkpoint['task_config'] != config_dict():
        raise ValueError('Checkpoint task configuration differs from the current source.')
    policy=PPOPolicy().to(device);policy.load_state_dict(checkpoint['state_dict']);policy.eval()
    return policy,checkpoint
