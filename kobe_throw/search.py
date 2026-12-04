"""Batch physical probes and cross-entropy trajectory-parameter training."""
import argparse,json,time
from pathlib import Path
import numpy as np
from runtime import launch
from .config import *

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['probe','train','test'],default='probe');p.add_argument('--num-envs',type=int,default=96);p.add_argument('--iterations',type=int,default=12);p.add_argument('--jitter',type=float,default=0.);p.add_argument('--out',type=Path,default=OUT);p.add_argument('--initial',type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);(a.out/'config.json').write_text(json.dumps(config(),indent=2))
    app=launch(False)
    try:
        import torch
        torch.set_num_threads(4)
        from .env import KobeThrowEnv
        env=KobeThrowEnv(a.num_envs);rng=np.random.default_rng(9421);start=time.time()
        history=[];best=None;mean=INITIAL.copy();sigma=np.array([.08,.08,.09,.025,.025,.035])
        if a.initial:
            initial=json.loads(a.initial.read_text());mean=np.array(initial['parameters'])
        if a.mode=='probe':
            params=np.tile(mean,(a.num_envs,1))
            params[:,1]=np.resize(np.repeat(np.linspace(.25,.75,8),12),a.num_envs)
            params[:,2]=np.resize(np.tile(np.linspace(0,.55,12),8),a.num_envs)
            reports,data=env.rollout(contexts(range(a.num_envs)),params)
            records=[dict(env=i,parameters=x.tolist(),**r) for i,(x,r) in enumerate(zip(params,reports))]
            records.sort(key=lambda r:r['reward'],reverse=True)
            (a.out/'probe.json').write_text(json.dumps(records,indent=2));np.savez_compressed(a.out/'probe.npz',parameters=params,**data)
            print('PROBE',json.dumps(records[:6]),flush=True)
        elif a.mode=='test':
            params=np.tile(mean,(a.num_envs,1));ctx=contexts(range(500000,500000+a.num_envs),a.jitter)
            reports,data=env.rollout(ctx,params)
            np.savez_compressed(a.out/'test.npz',parameters=params,contexts=ctx,**data)
            (a.out/'test.json').write_text(json.dumps({'jitter':a.jitter,'episodes':reports,'success_count':sum(r['success'] for r in reports),'attempts':len(reports)},indent=2))
            print('TEST',sum(r['success'] for r in reports),len(reports),flush=True)
        else:
            for it in range(a.iterations):
                params=np.clip(rng.normal(mean,sigma,(a.num_envs,6)),LOW,HIGH);params[0]=mean
                if best is not None:params[1]=best['parameters']
                ctx=contexts(range(10000+it*a.num_envs,10000+(it+1)*a.num_envs),a.jitter)
                reports,_=env.rollout(ctx,params);scores=np.array([r['reward'] for r in reports]);order=np.argsort(-scores)
                elite=params[order[:max(8,a.num_envs//8)]]
                mean=.25*mean+.75*elite.mean(0);sigma=np.maximum(.25*sigma+.75*elite.std(0),(HIGH-LOW)*.015)
                candidate=dict(iteration=it,parameters=params[order[0]].tolist(),**reports[order[0]])
                if best is None or candidate['reward']>best['reward']:
                    best=candidate;(a.out/'best.json').write_text(json.dumps(best,indent=2))
                record=dict(iteration=it,success_count=sum(r['success'] for r in reports),held_count=sum(r['held_in_shooting_pose'] for r in reports),
                    best=candidate,mean_reward=float(scores.mean()),mean=mean.tolist(),sigma=sigma.tolist(),elapsed_seconds=time.time()-start)
                history.append(record);(a.out/'training.json').write_text(json.dumps(history,indent=2))
                np.savez_compressed(a.out/f'population_{it:03d}.npz',parameters=params,contexts=ctx,reward=scores)
                print('TRAIN',json.dumps(record),flush=True)
        print('COMPLETE',a.mode,flush=True)
    finally:app.close(skip_cleanup=True)
if __name__=='__main__':main()
