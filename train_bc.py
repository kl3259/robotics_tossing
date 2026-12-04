from pathlib import Path
import json,time
import numpy as np
import torch
from bc_policy import BCPolicy
ROOT=Path(__file__).resolve().parent
torch.manual_seed(6341);np.random.seed(6341);torch.set_num_threads(4)
files=sorted((ROOT/'artifacts/demonstrations').glob('episode_*.npz'))
assert len(files)>=4,'Need at least four verified demonstrations.'
train=files[:-2];val=files[-2:]
def load(files):
    d=[np.load(f) for f in files]
    return [torch.tensor(np.concatenate([x[k] for x in d]),device='cuda') for k in ['observation','action']]
x,y=load(train);vx,vy=load(val)
model=BCPolicy().cuda();model.mean.copy_(x.mean(0));model.scale.copy_(x.std(0).clamp_min(.1))
optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-5)
weights=torch.tensor([1.,1.,1.,1.,1.,2.],device='cuda')
noise=torch.tensor([.008]*6+[.05]*6+[.002]*3+[0.]*4,device='cuda')
out=ROOT/'artifacts/policy';out.mkdir(parents=True,exist_ok=True)
history=[];best=float('inf');started=time.time()
for step in range(6001):
    ix=torch.randint(len(x),(1024,),device='cuda');xx=x[ix]
    pred=model(xx+torch.randn_like(xx)*noise)
    importance=torch.where((xx[:,-1]>.55)&(xx[:,-1]<.62),10.,1.)
    loss=(((pred-y[ix])*weights).square().mean(1)*importance).mean()
    optimizer.zero_grad();loss.backward();optimizer.step()
    if step==4000:
        for g in optimizer.param_groups:g['lr']=.0002
    if step%200==0:
        with torch.no_grad():
            err=(model(vx)-vy).abs();score=float((err.square()*weights).mean())
        row=dict(step=step,loss=float(loss),validation_mae_rad=float(err.mean()),validation_mse=score)
        history.append(row);print(json.dumps(row),flush=True)
        if score<best:
            best=score;torch.save(model.state_dict(),out/'bc_policy.pt')
(out/'training.json').write_text(json.dumps(dict(history=history,train_episodes=[f.name for f in train],
    validation_episodes=[f.name for f in val],seed=6341,seconds=time.time()-started,
    architecture='Episode clock + 16 Fourier features -> 3x256 ELU -> 6 joint position targets',
    limitations='Fixed cup, +/-2mm ball reset. Open-loop clock-conditioned neural trajectory with servo tracking. No visual policy, PPO, or real-hardware validation.'),indent=2))
print('TRAINING_COMPLETE',flush=True)
