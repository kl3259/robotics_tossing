from runtime import ROOT,launch
app=launch(False)
import json
from toss_env import TossEnv
from expert import Expert,run_episode,metrics
env=TossEnv(False)
out=ROOT/'work/search';out.mkdir(parents=True,exist_ok=True)
results=[]
for duration,frac in [(d,f) for d in [.3,.22,.4,.55] for f in [.45,.65,.85]]:
    p=dict(duration=duration,release_fraction=frac)
    expert=Expert(env,p);rows=run_episode(env,expert);m=metrics(rows,expert.release_time)
    result=dict(params=expert.p,metrics=m);results.append(result)
    print(json.dumps(result),flush=True)
    (out/'results.json').write_text(json.dumps(results,indent=2))
    (out/f'trial_{len(results):03d}.json').write_text(json.dumps(rows))
    if m['success']:
        (ROOT/'artifacts/expert_params.json').write_text(json.dumps(expert.p,indent=2))
        break
app.close(skip_cleanup=True)
