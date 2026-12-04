"""Frozen-policy evaluation on unseen position seeds, including all failures."""
import argparse,json,time,itertools
import numpy as np
from runtime import ROOT,launch
from ppo_config import sample_context,CONTEXT_CENTER,CONTEXT_SCALE,config_dict

def aggregate(reports):
    n=len(reports);k=sum(r['success'] for r in reports);rate=k/n
    # Wilson binomial 95% interval, descriptive for this sampled distribution.
    z=1.96;d=1+z*z/n;center=(rate+z*z/(2*n))/d
    half=z*np.sqrt(rate*(1-rate)/n+z*z/(4*n*n))/d
    return dict(episodes=n,successes=k,success_rate=rate,wilson_95_interval=[center-half,center+half],
        grasp_successes=sum(r['grasp_success'] for r in reports),
        intentional_throws=sum(r['intentional_throw'] for r in reports),
        retained_2s=sum(r['retained_2s'] for r in reports),mean_reward=float(np.mean([r['reward'] for r in reports])))

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',default='artifacts/ppo/run_001/best.pt')
    p.add_argument('--episodes',type=int,default=256);p.add_argument('--num-envs',type=int,default=128)
    p.add_argument('--seed-start',type=int,default=50000);p.add_argument('--baseline',action='store_true')
    p.add_argument('--corners',action='store_true');p.add_argument('--out',default='artifacts/ppo/evaluation')
    args=p.parse_args();out=ROOT/args.out;out.mkdir(parents=True,exist_ok=True)
    app=launch(False)
    from ppo_env import PPOEnv
    from ppo_policy import load_policy
    policy,checkpoint=load_policy(ROOT/args.checkpoint)
    if args.corners:
        contexts=np.array([CONTEXT_CENTER+CONTEXT_SCALE*np.array(signs) for signs in itertools.product((-1,1),repeat=4)],dtype=np.float32)
        seeds=[None]*len(contexts)
    else:
        seeds=list(range(args.seed_start,args.seed_start+args.episodes));contexts=sample_context(seeds)
    n=min(args.num_envs,len(contexts));env=PPOEnv(n);all_reports=[];baseline_reports=[];start=time.monotonic()
    for offset in range(0,len(contexts),n):
        batch=contexts[offset:offset+n];count=len(batch)
        if count<n:batch=np.concatenate([batch,np.repeat(batch[-1:],n-count,axis=0)])
        actions=policy.predict(batch)
        reports,data=env.rollout(batch,actions)
        for j,r in enumerate(reports[:count]):r.update(seed=seeds[offset+j],episode_index=offset+j,macro_action=actions[j].tolist())
        all_reports.extend(reports[:count])
        np.savez_compressed(out/f'rollouts_{offset:05d}.npz',contexts=batch[:count],macro_actions=actions[:count],
                            **{k:v[:,:count] for k,v in data.items()})
        if args.baseline:
            reports,_=env.rollout(batch,np.zeros((n,6)))
            for j,r in enumerate(reports[:count]):r.update(seed=seeds[offset+j],episode_index=offset+j)
            baseline_reports.extend(reports[:count])
        print('EVAL_BATCH',offset,aggregate(all_reports),flush=True)
    result=dict(checkpoint=str(ROOT/args.checkpoint),checkpoint_iteration=checkpoint['iteration'],task_config=config_dict(),
        split='16 extreme corners, stress test' if args.corners else 'held-out uniform XY positions; no training or checkpoint selection',
        seed_start=None if args.corners else args.seed_start,summary=aggregate(all_reports),episodes=all_reports,
        wall_seconds=time.monotonic()-start)
    if args.baseline:result['fixed_parameter_baseline']=dict(summary=aggregate(baseline_reports),episodes=baseline_reports)
    (out/'evaluation.json').write_text(json.dumps(result,indent=2))
    print('EVALUATION_COMPLETE',json.dumps(result['summary']),flush=True)
    app.close(skip_cleanup=True)

if __name__=='__main__':main()
