"""Generate auditable training curves from saved logs, not reconstructed scores."""
import argparse,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from runtime import ROOT

p=argparse.ArgumentParser();p.add_argument('--run',default='artifacts/ppo/run_001');args=p.parse_args()
folder=ROOT/args.run;training=json.loads((folder/'training.json').read_text());h=training['history']
v=json.loads((folder/'validation.json').read_text())
fig,axes=plt.subplots(2,2,figsize=(12,7),constrained_layout=True)
x=np.array([r['episodes'] for r in h]);n=training['settings']['num_envs']
axes[0,0].plot(x,[r['reward'] for r in h],label='Training: sampled actions',alpha=.65)
axes[0,0].plot([r['iteration']*n for r in v],[r['summary']['reward'] for r in v],'o-',label='Validation: deterministic')
axes[0,0].set(ylabel='Mean episode reward');axes[0,0].legend()
axes[0,1].plot(x,np.array([r['success'] for r in h])*100,label='Training',alpha=.65)
axes[0,1].plot([r['iteration']*n for r in v],[r['summary']['success']*100 for r in v],'o-',label='Validation')
axes[0,1].set(ylabel='Strict success (%)',ylim=(0,105));axes[0,1].legend()
axes[1,0].plot(x,[r['range_scale'] for r in h],color='#157d9a');axes[1,0].set(ylabel='Randomization range scale',ylim=(0,1.05))
axes[1,1].plot(x,[r['approx_kl'] for r in h],label='Approx. KL')
axes[1,1].plot(x,[r['clip_fraction'] for r in h],label='Clipped fraction');axes[1,1].legend()
for ax in axes.flat:ax.set_xlabel('Training physical episodes');ax.grid(alpha=.2)
fig.suptitle('SO101 contextual PPO-Clip | scripted grasp + learned throw parameters',fontsize=14)
fig.savefig(folder/'training_curves.png',dpi=160)
print(folder/'training_curves.png')
