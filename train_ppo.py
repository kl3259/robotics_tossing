"""On-policy PPO-Clip for a one-macro-action contextual episodic task.

Each action executes an entire 8-second physical grasp/lift/toss/settle sequence.
There is one terminal reward per episode, so the return is R and A=R-V(s):
no bootstrapping, GAE, replay buffer, expert relabelling or supervised actor loss.
"""
import argparse,json,time,random
import numpy as np
from runtime import ROOT,launch
from ppo_config import sample_context,normalize_context,config_dict

def summarize(reports):
    return {key:float(np.mean([r[key] for r in reports])) for key in
            ('success','grasp_success','intentional_throw','retained_2s','reward','rim_distance_m')}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--num-envs',type=int,default=128);p.add_argument('--iterations',type=int,default=80)
    p.add_argument('--seed',type=int,default=6341);p.add_argument('--out',default='artifacts/ppo/run_001')
    p.add_argument('--validation-every',type=int,default=10)
    args=p.parse_args();out=ROOT/args.out
    if (out/'training.json').exists():raise FileExistsError(f'{out} already contains a run; choose another --out')
    out.mkdir(parents=True,exist_ok=True);(out/'checkpoints').mkdir(exist_ok=True)
    app=launch(False)
    import torch
    from ppo_env import PPOEnv
    from ppo_policy import PPOPolicy,save_policy
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    env=PPOEnv(args.num_envs);policy=PPOPolicy().to(env.device)
    actor_optim=torch.optim.Adam([*policy.actor.parameters(),policy.log_std],lr=.0015)
    critic_optim=torch.optim.Adam(policy.critic.parameters(),lr=.003)
    settings=dict(vars(args),algorithm='PPO-Clip',clip_ratio=.2,target_kl=.025,update_epochs=12,
        actor_lr=.0015,critic_lr=.003,max_grad_norm=.5,gamma=1.,entropy_bonus=0.,
        task=config_dict(),training_seed_start=1000000,validation_seed_start=40000,
        curriculum='XY range scale: 0.5 at first update, linearly increases to 1.0 by update 20',
        selection='highest validation success rate, then mean reward; validation seeds never used for gradients')
    (out/'config.json').write_text(json.dumps(settings,indent=2))
    save_policy(out/'initial.pt',policy,0)
    validation_context=sample_context(range(40000,40000+args.num_envs))
    start=time.monotonic();history=[];validations=[];best=(-1.,-1.);best_iteration=0
    def validate(iteration):
        nonlocal best,best_iteration
        reports,_=env.rollout(validation_context,policy.predict(validation_context))
        summary=summarize(reports)
        record=dict(iteration=iteration,summary=summary,reports=reports)
        validations.append(record)
        score=(summary['success'],summary['reward'])
        if score>best:
            best=score;best_iteration=iteration
            save_policy(out/'best.pt',policy,iteration,dict(validation=summary))
        (out/'validation.json').write_text(json.dumps(validations,indent=2))
        print('VALIDATION',iteration,json.dumps(summary),flush=True)
    validate(0)
    for iteration in range(1,args.iterations+1):
        scale=.5+.5*min((iteration-1)/19,1.)
        seed0=1000000+(iteration-1)*args.num_envs
        contexts=sample_context(range(seed0,seed0+args.num_envs),scale)
        obs=torch.as_tensor(normalize_context(contexts),device=env.device)
        with torch.no_grad():action,latent,old_logp,old_value=policy.act(obs)
        reports,_=env.rollout(contexts,action.cpu().numpy())
        returns=torch.as_tensor([r['reward'] for r in reports],dtype=torch.float32,device=env.device)
        advantage=returns-old_value;advantage=(advantage-advantage.mean())/(advantage.std(unbiased=False)+1e-8)
        for _ in range(30):
            v_loss=.5*(policy.value(obs)-returns).square().mean()
            critic_optim.zero_grad();v_loss.backward();torch.nn.utils.clip_grad_norm_(policy.critic.parameters(),.5);critic_optim.step()
        epochs=0
        for _ in range(12):
            logp=policy.distribution(obs).log_prob(latent).sum(-1)
            log_ratio=logp-old_logp;ratio=log_ratio.exp()
            kl=((ratio-1)-log_ratio).mean()
            if kl.item()>.025:break
            p_loss=-torch.min(ratio*advantage,ratio.clamp(.8,1.2)*advantage).mean()
            actor_optim.zero_grad();p_loss.backward()
            torch.nn.utils.clip_grad_norm_([*policy.actor.parameters(),policy.log_std],.5);actor_optim.step();epochs+=1
        with torch.no_grad():
            ratio=(policy.distribution(obs).log_prob(latent).sum(-1)-old_logp).exp()
            clip_fraction=((ratio-1).abs()>.2).float().mean().item()
        record=dict(iteration=iteration,episodes=iteration*args.num_envs,range_scale=scale,
            elapsed_seconds=time.monotonic()-start,**summarize(reports),
            policy_loss=float(p_loss.detach()),value_loss=float(v_loss.detach()),
            approx_kl=float(kl.detach()),clip_fraction=clip_fraction,actor_epochs=epochs,
            latent_std=policy.log_std.detach().exp().cpu().tolist(),seed_start=seed0)
        history.append(record)
        with (out/'progress.jsonl').open('a') as file:file.write(json.dumps(record)+'\n')
        save_policy(out/'latest.pt',policy,iteration)
        print('TRAIN',json.dumps(record),flush=True)
        if iteration%args.validation_every==0 or iteration==args.iterations:
            validate(iteration);save_policy(out/f'checkpoints/iteration_{iteration:04d}.pt',policy,iteration)
            torch.save(dict(actor_optimizer=actor_optim.state_dict(),critic_optimizer=critic_optim.state_dict(),
                torch_rng_state=torch.get_rng_state(),cuda_rng_state=torch.cuda.get_rng_state(),iteration=iteration),out/'optimizer.pt')
        (out/'training.json').write_text(json.dumps(dict(settings=settings,history=history,best_iteration=best_iteration,
            completed=iteration==args.iterations,total_training_episodes=iteration*args.num_envs,
            wall_seconds=time.monotonic()-start),indent=2))
    print('TRAINING_COMPLETE',str(out),'best_iteration',best_iteration,flush=True)
    app.close(skip_cleanup=True)

if __name__=='__main__':main()
