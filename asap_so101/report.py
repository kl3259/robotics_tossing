"""Summarize saved results and render training/test plots; no new training."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from runtime import ROOT
from .config import OUT

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=OUT);out=p.parse_args().out
    e=read(out/'evaluation.json');alignment=read(out/'delta_test.json');verify=read(out/'verification.json')
    retarget=read(ROOT/'assets/asap/retarget_report.json');n=np.load(out/'calibration_train.npz')['q'].shape[1]
    histories={s:read(out/f'{s}_history.json') for s in ('pretrain','delta','finetune')}
    training={s:{'updates':h[-1]['iteration'],'parallel_envs':n,
        'control_steps':h[-1]['iteration']*n*(60 if s=='delta' else 240),
        'wall_seconds':h[-1]['elapsed_seconds'],
        'best_validation':min((x for x in h if 'validation_rmse_deg' in x),key=lambda x:x['validation_rmse_deg'])}
        for s,h in histories.items()}
    result={'task':'SO101 Kobe right-arm pose tracking, ASAP sim-to-sim adaptation','scope':{
        'real_hardware':False,'ball_or_hoop':False,'human_standard_certification':False,'human_to_robot_retargeting_error_separate':True,
        'simulation_engine':'Isaac Sim 5.1 / Isaac Lab 2.3 / PhysX, both domains'},
        'training':training,'evaluation':e,'delta_independent_test':alignment,
        'retargeting':retarget,'verification':verify,
        'demos':read(out/'demos/metrics.json') if (out/'demos/metrics.json').exists() else [],
        'sources':['https://agile.human2humanoid.com/','https://github.com/LeCAR-Lab/ASAP/tree/'+retarget['upstream_commit']]}
    (out/'RESULTS.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
    fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for ax,stage,title in zip(axs.flat,('pretrain','delta','finetune'),('1. Source motion pretraining','2. Dynamics alignment (validation)','3. Fine-tuning with frozen delta')):
        h=[x for x in histories[stage] if 'validation_rmse_deg' in x]
        ax.plot([x['iteration'] for x in h],[x['validation_rmse_deg'] for x in h],color='#187f9e',marker='o',ms=3)
        ax.set(title=title,xlabel='PPO update',ylabel='Joint RMSE (degrees)');ax.grid(alpha=.2)
    names=['pretrain_source','pretrain_target','finetune_target','finetune_source'];labels=['Pretrain\nsource','Pretrain\ntarget','Adapted\ntarget','Adapted\nsource']
    ax=axs[1,1];bp=ax.boxplot([e[x]['rmse_deg'] for x in names],tick_labels=labels,patch_artist=True,showfliers=False)
    for patch,c in zip(bp['boxes'],['#97bac4','#d29d78','#45b89e','#b0a5cf']):patch.set_facecolor(c)
    ax.set(title=f'4. Independent test: {e["test_episodes"]} matched episodes',ylabel='Joint RMSE (degrees)');ax.grid(axis='y',alpha=.2)
    fig.suptitle('SO101 / Kobe right arm / ASAP workflow adapted to synthetic dynamics',fontsize=15)
    fig.savefig(out/'training_and_test.png',dpi=160);plt.close(fig)
    print(json.dumps({'training':training,'target_rmse_reduction':e['relative_target_rmse_reduction'],'alignment':alignment},indent=2))
if __name__=='__main__':main()
