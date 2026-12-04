import argparse,json,time
from pathlib import Path
import numpy as np
from runtime import launch,ROOT
from ppo_config import sample_context
p=argparse.ArgumentParser();p.add_argument('--num-envs',type=int,default=16);p.add_argument('--scale',type=float,default=1.)
p.add_argument('--seed',type=int,default=3000);p.add_argument('--out',default='work/ppo_probe');args=p.parse_args()
app=launch(False)
from ppo_env import PPOEnv
env=PPOEnv(args.num_envs);out=ROOT/args.out;out.mkdir(exist_ok=True,parents=True)
contexts=sample_context(range(args.seed,args.seed+args.num_envs),args.scale)
start=time.monotonic();reports,data=env.rollout(contexts,np.zeros((args.num_envs,6)))
(out/'reports.json').write_text(json.dumps(reports,indent=2));np.savez_compressed(out/'rollouts.npz',contexts=contexts,**data)
print('PROBE',json.dumps(dict(seconds=time.monotonic()-start,success=sum(r['success'] for r in reports),
    grasp=sum(r['grasp_success'] for r in reports),thrown=sum(r['intentional_throw'] for r in reports),n=len(reports))),flush=True)
app.close(skip_cleanup=True)
