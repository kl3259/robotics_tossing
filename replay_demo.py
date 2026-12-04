"""Replay saved JOINT COMMANDS in physics; do not replay or overwrite ball states."""
from runtime import ROOT,launch
app=launch(True)
import json
import numpy as np
import imageio.v2 as imageio
from toss_env import TossEnv
from expert import metrics
source=ROOT/'artifacts/expert_demo'
saved=json.loads((source/'trajectory.json').read_text())
env=TossEnv(True);env.reset();rows=[]
out=ROOT/'artifacts/replay';out.mkdir(parents=True,exist_ok=True)
with imageio.get_writer(str(out/'replay.mp4'),fps=30,codec='libx264',quality=8,macro_block_size=1) as video:
    for i,record in enumerate(saved):
        a=np.asarray(record['action']);s=env.step(a)
        rows.append({k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in s.items()}|{'action':a.tolist()})
        if i%2==0:video.append_data(env.frame())
release=json.loads((source/'metrics.json').read_text())['release_command_time_s']
m=metrics(rows,release);(out/'metrics.json').write_text(json.dumps(m,indent=2))
print(json.dumps(m),flush=True)
app.close(skip_cleanup=True)
