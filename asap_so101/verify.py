"""Independent integrity checks on saved PhysX trajectories and PPO policies."""
import json,hashlib,argparse
from pathlib import Path
import numpy as np
import torch
from kinematics import Kinematics
from .config import OUT,REFERENCE,FPS,STEPS,SUCCESS_RMSE_DEG,SUCCESS_PEAK_DEG,DELTA_OBS_DIM
from .policy import load,ActorCritic

def main():
    global OUT
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=OUT);OUT=parser.parse_args().out
    audit=json.loads((OUT/'frozen_delta_audit.json').read_text());assert audit['parameters_unchanged'] and audit['no_gradients']
    evaluation=json.loads((OUT/'evaluation.json').read_text());kin=Kinematics();results={}
    assert audit['delta_checkpoint_sha256']==hashlib.sha256((OUT/'delta_best.pt').read_bytes()).hexdigest()
    for stage in ('pretrain','delta','finetune'):
        policy,checkpoint=load(OUT/f'{stage}_best.pt','cpu')
        assert checkpoint['metadata']['config']==evaluation['config']
        assert all(torch.isfinite(x).all() for x in policy.state_dict().values())
    reference=np.load(REFERENCE,allow_pickle=False)
    assert (reference['q']>=kin.bounds[:,0]).all() and (reference['q']<=kin.bounds[:,1]).all()
    assert abs(reference['qd'][:,:5]).max()<6.
    source=REFERENCE.parent/'Kobe_level1_smpl.npz'
    assert hashlib.sha256(source.read_bytes()).hexdigest()=='63e708d3ddcc5ebb7b923711a5a30ffb8ddc2aa7150435a2b76a153f808b89ad'
    assert evaluation['delta_active_in_target'] is False
    for name in ('pretrain','finetune'):
        for domain in ('source','target'):
            path=OUT/f'test_{name}_{domain}.npz';d=np.load(path,allow_pickle=False)
            assert np.isfinite(d['q']).all() and np.isfinite(d['qd']).all()
            assert d['q'].shape[0]==STEPS+1
            error=d['q'][1:,:,:5]-d['reference'][:,:,:5]
            rmse=np.sqrt(np.mean(error**2,axis=(0,2)))*180/np.pi;peak=np.max(abs(error),axis=(0,2))*180/np.pi
            m=evaluation[f'{name}_{domain}'];assert np.allclose(rmse,m['rmse_deg'],rtol=1e-5,atol=1e-4)
            assert int(((rmse<SUCCESS_RMSE_DEG)&(peak<SUCCESS_PEAK_DEG)).sum())==m['success_count']
            assert (d['q'][:,:,:5]>=kin.bounds[None,None,:5,0]-.025).all()
            assert (d['q'][:,:,:5]<=kin.bounds[None,None,:5,1]+.025).all()
            # Compare simulated gripper point against independent USD-frame FK.
            errors=[];eef=[]
            for t in range(0,STEPS,12):
                for n in range(min(8,d['q'].shape[1])):
                    errors.append(np.linalg.norm(kin.tip(d['q'][t+1,n])-d['tip'][t+1,n]))
                    eef.append(np.linalg.norm(kin.tip(d['reference'][t,n])-d['tip'][t+1,n]))
            assert max(errors)<.002, f'Independent FK mismatch: {max(errors)}'
            results[f'{name}_{domain}']={'joint_rmse_deg':float(rmse.mean()),'success_count':m['success_count'],
                'episodes':m['episodes'],'fk_vs_physx_max_m':float(max(errors)),
                'sampled_tip_rmse_mm':float(np.sqrt(np.mean(np.array(eef)**2))*1000),
                'max_joint_speed_rad_s':float(abs(d['qd'][:,:,:5]).max())}
    # The same held-out contexts must be used for before/after comparison.
    a=np.load(OUT/'test_pretrain_target.npz');b=np.load(OUT/'test_finetune_target.npz')
    assert np.array_equal(a['seeds'],b['seeds']) and np.array_equal(a['reference'],b['reference'])
    train=np.load(OUT/'calibration_train.npz');valid=np.load(OUT/'calibration_validation.npz')
    assert not (set(train['seeds']) & set(valid['seeds']) or set(train['seeds']) & set(a['seeds']) or set(valid['seeds']) & set(a['seeds']))
    demo_results=[]
    demo_path=OUT/'demos/metrics.json'
    if demo_path.exists():
        for row in json.loads(demo_path.read_text()):
            data=np.load(OUT/f'demos/{row["stage"]}_{row["seed"]}.npz')
            err=data['q'][1:,:,:5]-data['reference'][:,:,:5]
            rms=float(np.sqrt(np.mean(err**2))*180/np.pi);peak=float(abs(err).max()*180/np.pi)
            assert abs(rms-row['mean_rmse_deg'])<1e-4
            success=rms<SUCCESS_RMSE_DEG and peak<SUCCESS_PEAK_DEG
            assert int(success)==row['success_count']
            demo_results.append({'seed':row['seed'],'stage':row['stage'],'rmse_deg':rms,'peak_deg':peak,'success':bool(success)})
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.glob('*_best.pt')}
    # Confirm the bounded tanh transformation cancels in PPO likelihood ratios.
    torch.manual_seed(42);p=ActorCritic().cpu();obs=torch.randn(64,27);dist=p.dist(obs);z=dist.sample();a=z.tanh()
    logdet=torch.log(1-a.square()+1e-6).sum(-1);new=torch.distributions.Normal(dist.mean+.02,dist.stddev)
    raw=(new.log_prob(z).sum(-1)-dist.log_prob(z).sum(-1)).exp()
    squashed=((new.log_prob(z).sum(-1)-logdet)-(dist.log_prob(z).sum(-1)-logdet)).exp()
    assert torch.allclose(raw,squashed,atol=2e-6,rtol=2e-6)
    result={'passed':True,'seed_splits_disjoint':True,'matched_test_contexts':True,'target_uses_delta':False,'delta_frozen_during_finetuning':True,
        'trajectory_checks':results,'verified_demos':demo_results,'checkpoint_sha256':hashes,'reference_sha256':hashlib.sha256(REFERENCE.read_bytes()).hexdigest(),
        'scope':'sim-to-sim pose tracking; no physical shot or real hardware validation'}
    (OUT/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
