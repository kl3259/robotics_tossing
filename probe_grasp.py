from runtime import ROOT,launch
app=launch(True)
import json
import numpy as np
import imageio.v2 as imageio
from toss_env import TossEnv
env=TossEnv(render=True)
out=ROOT/'work/grasp';out.mkdir(parents=True,exist_ok=True)
writer=imageio.get_writer(str(out/'grasp.mp4'),fps=30,codec='libx264',quality=7,macro_block_size=1)
rows=[]
def segment(a,b,seconds,label):
    n=round(seconds*60)
    for i in range(n):
        x=(i+1)/n;alpha=x*x*(3-2*x)
        s=env.step(a+(b-a)*alpha)
        rows.append({k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in s.items()}|{'phase':label})
        if i%2==0:writer.append_data(env.frame())
    print(label, json.dumps(rows[-1]),flush=True)
q0=env.qhover.copy();q1=env.qpick.copy();q2=q1.copy();q2[-1]=-.15
segment(q0,q1,1.,'approach')
segment(q1,q2,.8,'close')
segment(q2,q2,.5,'grasp')
segment(q2,env.qlift,1.,'lift')
segment(env.qlift,env.qlift,1.2,'hold')
writer.close();(out/'trajectory.json').write_text(json.dumps(rows,indent=2))
imageio.imwrite(out/'final.png',env.frame())
app.close(skip_cleanup=True)
