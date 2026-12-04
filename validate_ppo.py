"""Regression checks for PPO probability ratios and physical success scoring."""
import argparse,json
import numpy as np
import torch
from torch.distributions import Normal,TransformedDistribution,TanhTransform
from runtime import ROOT
from ppo_metrics import score_rollouts

def check_math():
    torch.manual_seed(6341)
    old=Normal(torch.randn(20,6)*.2,torch.full((20,6),.3))
    new=Normal(old.mean+.07,torch.full((20,6),.27))
    latent=old.sample();action=latent.tanh()
    latent_ratio=(new.log_prob(latent)-old.log_prob(latent)).sum(-1).exp()
    transformed_old=TransformedDistribution(old,[TanhTransform()])
    transformed_new=TransformedDistribution(new,[TanhTransform()])
    action_ratio=(transformed_new.log_prob(action)-transformed_old.log_prob(action)).sum(-1).exp()
    assert torch.allclose(latent_ratio,action_ratio,atol=1e-5,rtol=1e-5)
    # A positive-advantage sample above the upper clip must have zero gradient.
    log_ratio=torch.tensor(np.log(1.5),requires_grad=True)
    ratio=log_ratio.exp();loss=-torch.minimum(ratio,ratio.clamp(.8,1.2));loss.backward()
    assert abs(log_ratio.grad.item())<1e-8
    return dict(tanh_ratio_matches_change_of_variables=True,ppo_upper_clip_gradient_zero=True)

def check_demo(path):
    archive=np.load(path);data={k:archive[k].copy() for k in ('ball','tip','ball_velocity','contact_force')}
    context=archive['contexts'];actions=archive['macro_actions']
    from ppo_config import decode_action,SWING_START
    params=decode_action(actions);release=SWING_START+params[:,4]*params[:,5]
    original=score_rollouts(data,context,release)[0]
    assert original['success'],'Recorded demo must pass the original strict criteria'
    contacts={k:v.copy() for k,v in data.items()};contacts['contact_force'][:]=1.
    assert not score_rollouts(contacts,context,release)[0]['success']
    missed=context.copy();missed[:,2:4]+=.3
    assert not score_rollouts(data,missed,release)[0]['retained_2s']
    unlifted={k:v.copy() for k,v in data.items()};unlifted['ball'][200:270,:,2]=.02
    assert not score_rollouts(unlifted,context,release)[0]['grasp_success']
    shifted={k:v.copy() for k,v in data.items()};shifted['ball'][:,:,:2]+=[1.,-.5];shifted['tip'][:,:,:2]+=[1.,-.5]
    shifted_context=context.copy();shifted_context[:,:2]+=[1.,-.5];shifted_context[:,2:]+=[1.,-.5]
    assert score_rollouts(shifted,shifted_context,release)[0]['success']
    return dict(original_success=True,continuous_contact_rejected=True,wrong_cup_rejected=True,
        missing_lift_rejected=True,translation_invariance=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--demo',default=None);p.add_argument('--out',default='artifacts/ppo/validation_checks.json');a=p.parse_args()
    result=dict(ppo_math=check_math())
    if a.demo:result['physical_metrics']=check_demo(ROOT/a.demo)
    path=ROOT/a.out;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
