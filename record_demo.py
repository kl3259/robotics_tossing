from runtime import ROOT,launch
app=launch(True)
import json
import imageio.v2 as imageio
from toss_env import TossEnv
from expert import Expert,run_episode,metrics
env=TossEnv(True)
out=ROOT/'artifacts/expert_demo';out.mkdir(parents=True,exist_ok=True)
params={'duration':.22,'release_fraction':.65,'shoulder':.35,'elbow':-.65,'wrist':1.2}
expert=Expert(env,params)
with imageio.get_writer(str(out/'demo.mp4'),fps=30,codec='libx264',quality=8,macro_block_size=1) as video:
    rows=run_episode(env,expert,video)
m=metrics(rows,expert.release_time)
(out/'metrics.json').write_text(json.dumps(m,indent=2))
(out/'trajectory.json').write_text(json.dumps(rows))
(out/'params.json').write_text(json.dumps(expert.p,indent=2))
imageio.imwrite(out/'final.png',env.frame())
print(json.dumps(m),flush=True)
app.close(skip_cleanup=True)
