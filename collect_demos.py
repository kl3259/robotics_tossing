from runtime import ROOT,launch
app=launch(False)
import json
import numpy as np
from toss_env import TossEnv
from expert import Expert,run_episode,metrics
env=TossEnv(False)
params=json.loads((ROOT/'artifacts/expert_demo/params.json').read_text())
out=ROOT/'artifacts/demonstrations';out.mkdir(parents=True,exist_ok=True)
summary=[];n=0
for i in range(30):
    expert=Expert(env,params)
    rows=run_episode(env,expert,seed=100+i)
    m=metrics(rows,expert.release_time);summary.append(dict(attempt=i,seed=100+i,metrics=m))
    if m['success']:
        np.savez_compressed(out/f'episode_{n:03d}.npz',
            observation=np.array([r['observation'] for r in rows],dtype=np.float32),
            action=np.array([r['action'] for r in rows],dtype=np.float32),
            time=np.array([r['t'] for r in rows]),ball=np.array([r['ball'] for r in rows]),
            tip=np.array([r['tip'] for r in rows]),contact_force=np.array([r['contact_force'] for r in rows]))
        n+=1
    print(json.dumps(dict(attempt=i,accepted=n,metrics=m)),flush=True)
    (out/'collection.json').write_text(json.dumps(summary,indent=2))
    if n>=12:break
app.close(skip_cleanup=True)
