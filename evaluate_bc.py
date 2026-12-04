import argparse
from runtime import ROOT,launch
parser=argparse.ArgumentParser();parser.add_argument('--video',action='store_true')
parser.add_argument('--episodes',type=int,default=10);parser.add_argument('--seed-start',type=int,default=1000)
args=parser.parse_args();app=launch(args.video)
import json
import numpy as np
import torch
import imageio.v2 as imageio
from toss_env import TossEnv
from expert import observation,metrics
from bc_policy import BCPolicy
torch.set_num_threads(1)
env=TossEnv(args.video);policy=BCPolicy.load(ROOT/'artifacts/policy/bc_policy.pt')
out=ROOT/'artifacts/policy_evaluation';out.mkdir(parents=True,exist_ok=True)
summary=[]
for episode in range(args.episodes):
    seed=args.seed_start+episode;env.reset(seed);rows=[]
    video=imageio.get_writer(str(out/f'rollout_{seed}.mp4'),fps=30,codec='libx264',quality=8,macro_block_size=1) if args.video else None
    for i in range(480):
        before=env.state();obs=observation(before);a=policy.action(obs);after=env.step(a)
        row={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in after.items()}
        row.update(action=a.tolist(),observation=obs.tolist());rows.append(row)
        if video is not None and i%2==0:video.append_data(env.frame())
    if video is not None:video.close()
    releases=[r['t']-1/60 for r in rows if r['t']>4.5 and r['action'][-1]>.7]
    m=metrics(rows,min(releases) if releases else 8.)
    summary.append(dict(seed=seed,metrics=m))
    (out/f'rollout_{seed}.json').write_text(json.dumps(rows))
    (out/('video_evaluation.json' if args.video else 'evaluation.json')).write_text(json.dumps(dict(episodes=summary,
        successes=sum(r['metrics']['success'] for r in summary),total=len(summary)),indent=2))
    print(json.dumps(summary[-1]),flush=True)
app.close(skip_cleanup=True)
