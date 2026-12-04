"""Reproducible SO101 ASAP adaptation, using PhysX rollouts for all PPO stages.

The target is a declared synthetic dynamics model. Fine-tuned target evaluation
uses the tracking policy alone: the delta action network is removed.
"""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
from runtime import launch,ROOT
from .config import *
from .policy import ActorCritic,track_obs,delta_obs,optimize,save,load

def dump(path,data):path.write_text(json.dumps(data,indent=2),encoding='utf-8')
def stack(batch):return [torch.stack(x) for x in batch]

def tracking(env,policy,seeds,delta=None,train=False,keep=False,video=None):
    reference,velocity,initial,contexts=env.references(seeds)
    env.reset_state(initial);prev=initial.clone();last_res=torch.zeros((env.n,5),device=env.device)
    batch=[[] for _ in range(5)];errors=[];rewards=[]
    hist={k:[] for k in ('q','qd','tip','action','reference','ref_velocity')}
    if keep:
        hist['q'].append(env.robot.data.joint_pos.clone());hist['qd'].append(env.robot.data.joint_vel.clone());hist['tip'].append(env.tip().clone())
    for t in range(STEPS):
        q=env.robot.data.joint_pos;qd=env.robot.data.joint_vel
        obs=track_obs(q,qd,reference[t+1],velocity[t+1],prev,torch.full((env.n,),t/STEPS,device=env.device))
        action,z,logp,value=policy.act(obs,deterministic=not train)
        command=reference[t+1].clone();command[:,:5]+=ACTION_SCALE*action
        command=torch.clamp(command,env.bounds[:,0]+.005,env.bounds[:,1]-.005)
        physics_command=command.clone()
        if delta is not None:
            with torch.no_grad():correction=delta(delta_obs(q,qd,command,prev))*DELTA_SCALE
            physics_command[:,:5]+=correction
        nq,nqd=env.step(physics_command)
        error=(nq-reference[t+1])[:,:5]
        reward=torch.exp(-error.square().mean(-1)/.06**2)+.2*torch.exp(-(nqd[:,:5]-velocity[t+1,:,:5]).square().mean(-1)/.7**2)
        reward-=.015*action.square().mean(-1)+.02*(action-last_res).square().mean(-1)
        if train:
            for dst,x in zip(batch,(obs,z,logp,value,reward)):dst.append(x.detach().clone())
        errors.append(error.detach());rewards.append(reward.detach())
        if keep:
            for key,x in zip(('q','qd','tip','action','reference','ref_velocity'),(nq,nqd,env.tip(),command,reference[t+1],velocity[t+1])):hist[key].append(x.detach().clone())
        if video is not None and t%2==0:video(t,env.frame(),nq[0].detach().cpu().numpy(),reference[t+1,0].cpu().numpy())
        prev=command;last_res=action
    errors=torch.stack(errors)
    rmse=torch.sqrt(errors.square().mean((0,2)))*180/np.pi;peak=errors.abs().amax((0,2))*180/np.pi
    metrics=dict(rmse_deg=rmse.cpu().tolist(),peak_deg=peak.cpu().tolist(),mean_rmse_deg=rmse.mean().item(),
        mean_reward=torch.stack(rewards).mean().item(),success_count=int(((rmse<SUCCESS_RMSE_DEG)&(peak<SUCCESS_PEAK_DEG)).sum()),episodes=env.n)
    data={k:torch.stack(v).cpu().numpy() for k,v in hist.items()} if keep else None
    if data is not None:data.update(seeds=np.array(seeds),contexts=contexts.cpu().numpy())
    return metrics,stack(batch) if train else None,data

def train_tracking(env,out,stage,iterations):
    torch.manual_seed(410 if stage=='pretrain' else 610)
    delta=None
    if stage=='pretrain':policy=ActorCritic().to(env.device)
    else:
        policy,_=load(out/'pretrain_best.pt');delta,_=load(out/'delta_best.pt')
        delta.requires_grad_(False);delta.eval()
        frozen_before={k:v.clone() for k,v in delta.state_dict().items()}
        with torch.no_grad():policy.log_std.fill_(-2.1)
    opt=torch.optim.Adam(policy.parameters(),lr=2e-4)
    best=float('inf');history=[];env.set_domain('source')
    # Selection is in the source domain (aligned source in the fine-tune stage).
    validation=list(range(30000,30000+env.n));start=time.time()
    for i in range(iterations+1):
        if i:
            seeds=list(range((1000 if stage=='pretrain' else 100000)+i*env.n,(1000 if stage=='pretrain' else 100000)+(i+1)*env.n))
            m,b,_=tracking(env,policy,seeds,delta,train=True);loss=optimize(policy,opt,b)
            row=dict(iteration=i,train_reward=m['mean_reward'],train_rmse_deg=m['mean_rmse_deg'],**loss)
        else:row=dict(iteration=0)
        if i%5==0 or i==iterations:
            m,_,_=tracking(env,policy,validation,delta)
            row['validation_rmse_deg']=m['mean_rmse_deg']
            if m['mean_rmse_deg']<best:
                best=m['mean_rmse_deg'];save(out/f'{stage}_best.pt',policy,opt,i,{'stage':stage,'config':config(),'validation_rmse_deg':best})
        row['elapsed_seconds']=time.time()-start;history.append(row)
        dump(out/f'{stage}_history.json',history)
        print(stage,json.dumps(row),flush=True)
    save(out/f'{stage}_last.pt',policy,opt,iterations,{'stage':stage,'config':config()})
    if delta is not None:
        unchanged=all(torch.equal(v,frozen_before[k]) for k,v in delta.state_dict().items())
        assert unchanged and all(p.grad is None for p in delta.parameters())
        dump(out/'frozen_delta_audit.json',{'parameters_unchanged':unchanged,'no_gradients':True,
            'delta_checkpoint_sha256':hashlib.sha256((out/'delta_best.pt').read_bytes()).hexdigest(),
            'target_deployment':'tracking policy alone; no delta action network'})

def collect(env,out):
    policy,_=load(out/'pretrain_best.pt');env.set_domain('target')
    # Kept separate from final testing and motion-policy validation.
    for label,start in [('train',200000),('validation',210000),('test',220000)]:
        metrics,_,data=tracking(env,policy,list(range(start,start+env.n)),keep=True)
        np.savez_compressed(out/f'calibration_{label}.npz',**data)
        dump(out/f'calibration_{label}_metrics.json',metrics)
        print('COLLECT',label,metrics['mean_rmse_deg'],flush=True)

def delta_rollout(env,policy,data,ids,starts,train=False,keep=False,length=60):
    ix=torch.as_tensor(ids,device=env.device,dtype=torch.long);s=torch.as_tensor(starts,device=env.device,dtype=torch.long)
    q0=data['q'][s,ix];v0=data['qd'][s,ix]
    previous=data['action'][(s-1).clamp(min=0),ix].clone();previous[s==0]=q0[s==0]
    env.reset_state(q0,v0,previous)
    batch=[[] for _ in range(5)];errors=[];raw=[];history=[]
    for t in range(length):
        command=data['action'][s+t,ix];targetq=data['q'][s+t+1,ix];targetv=data['qd'][s+t+1,ix]
        q=env.robot.data.joint_pos;qd=env.robot.data.joint_vel;obs=delta_obs(q,qd,command,previous)
        action,z,lp,value=policy.act(obs,deterministic=not train)
        physics_command=command.clone();physics_command[:,:5]+=DELTA_SCALE*action
        nq,nv=env.step(physics_command);error=(nq-targetq)[:,:5]
        reward=torch.exp(-error.square().mean(-1)/.035**2)+.2*torch.exp(-(nv[:,:5]-targetv[:,:5]).square().mean(-1)/.6**2)-.02*action.square().mean(-1)
        if train:
            for dst,x in zip(batch,(obs,z,lp,value,reward)):dst.append(x.detach().clone())
        errors.append(error);raw.append(reward)
        if keep:history.append(nq.clone())
        previous=command
    e=torch.stack(errors);m=dict(mean_rmse_deg=(e.square().mean((0,2)).sqrt().mean()*180/np.pi).item(),mean_reward=torch.stack(raw).mean().item())
    return m,stack(batch) if train else None,torch.stack(history).cpu().numpy() if keep else None

def data_tensor(env,path):
    d=np.load(path,allow_pickle=False);return {k:env.tensor(d[k]) for k in ('q','qd','action')}

def train_delta(env,out,iterations):
    torch.manual_seed(510);rng=np.random.default_rng(510)
    train=data_tensor(env,out/'calibration_train.npz');valid=data_tensor(env,out/'calibration_validation.npz')
    policy=ActorCritic(DELTA_OBS_DIM,log_std=-2.).to(env.device);opt=torch.optim.Adam(policy.parameters(),lr=3e-4)
    env.set_domain('source');best=float('inf');hist=[];start=time.time()
    ids=np.arange(env.n)%valid['action'].shape[1];starts=np.resize(np.array([0,45,90,135,180]),env.n)
    baseline,_,_=delta_rollout(env,policy,valid,ids,starts)
    dump(out/'delta_zero_baseline.json',baseline)
    for i in range(iterations+1):
        if i:
            ix=rng.integers(0,train['action'].shape[1],env.n);s=rng.integers(0,STEPS-60+1,env.n)
            m,b,_=delta_rollout(env,policy,train,ix,s,train=True);loss=optimize(policy,opt,b)
            row=dict(iteration=i,train_rmse_deg=m['mean_rmse_deg'],train_reward=m['mean_reward'],**loss)
        else:row=dict(iteration=0)
        if i%5==0 or i==iterations:
            m,_,_=delta_rollout(env,policy,valid,ids,starts);row['validation_rmse_deg']=m['mean_rmse_deg']
            if m['mean_rmse_deg']<best:
                best=m['mean_rmse_deg'];save(out/'delta_best.pt',policy,opt,i,{'stage':'delta','config':config(),'validation_rmse_deg':best})
        row['elapsed_seconds']=time.time()-start;hist.append(row);dump(out/'delta_history.json',hist);print('delta',json.dumps(row),flush=True)
    save(out/'delta_last.pt',policy,opt,iterations,{'stage':'delta','config':config()})
    bestp,_=load(out/'delta_best.pt');m,_,q=delta_rollout(env,bestp,valid,ids,starts,keep=True)
    np.savez_compressed(out/'delta_validation_rollout.npz',q=q,ids=ids,starts=starts)
    dump(out/'delta_validation.json',{'zero_delta':baseline,'learned_delta':m,'window_steps':60,'selection_split':'validation'})

def evaluate(env,out):
    result={'config':config(),'test_seed_start':500000,'test_episodes':env.n,'delta_active_in_target':False}
    for name in ('pretrain','finetune'):
        policy,checkpoint=load(out/f'{name}_best.pt')
        for domain in ('source','target'):
            env.set_domain(domain);metrics,_,data=tracking(env,policy,list(range(500000,500000+env.n)),keep=True)
            result[f'{name}_{domain}']=metrics
            np.savez_compressed(out/f'test_{name}_{domain}.npz',**data)
            print('TEST',name,domain,metrics['mean_rmse_deg'],metrics['success_count'],flush=True)
    result['relative_target_rmse_reduction']=(result['pretrain_target']['mean_rmse_deg']-result['finetune_target']['mean_rmse_deg'])/result['pretrain_target']['mean_rmse_deg']
    dump(out/'evaluation.json',result)
    # Independent dynamics-alignment test, never used for model selection.
    test=data_tensor(env,out/'calibration_test.npz');env.set_domain('source')
    ids=np.arange(env.n)%test['action'].shape[1];starts=np.resize(np.array([0,45,90,135,180]),env.n)
    zero=ActorCritic(DELTA_OBS_DIM).to(env.device);delta,_=load(out/'delta_best.pt')
    alignment={'target_trajectories':int(test['action'].shape[1]),'rollout_windows':env.n,'window_steps':60}
    for label,p in [('zero_delta',zero),('learned_delta',delta)]:
        m,_,q=delta_rollout(env,p,test,ids,starts,keep=True)
        alignment[label]=m;np.savez_compressed(out/f'delta_test_{label}.npz',q=q,ids=ids,starts=starts)
    dump(out/'delta_test.json',alignment)
    print('ALIGNMENT_TEST',json.dumps(alignment),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['probe','pretrain','collect','delta','finetune','evaluate'],required=True)
    parser.add_argument('--num-envs',type=int,default=64);parser.add_argument('--iterations',type=int,default=60);parser.add_argument('--out',type=Path,default=OUT)
    a=parser.parse_args();a.out.mkdir(parents=True,exist_ok=True);dump(a.out/'config.json',config());torch.set_num_threads(4)
    app=launch(render=False)
    try:
        from .env import PoseEnv
        env=PoseEnv(a.num_envs)
        if a.stage in ('pretrain','finetune'):train_tracking(env,a.out,a.stage,a.iterations)
        elif a.stage=='collect':collect(env,a.out)
        elif a.stage=='delta':train_delta(env,a.out,a.iterations)
        elif a.stage=='evaluate':evaluate(env,a.out)
        else:
            policy=ActorCritic().to(env.device)
            for domain in ('source','target'):
                env.set_domain(domain);m,_,d=tracking(env,policy,list(range(a.num_envs)),keep=True)
                dump(a.out/f'probe_{domain}.json',m);np.savez_compressed(a.out/f'probe_{domain}.npz',**d)
                print('PROBE',domain,m,flush=True)
        print('STAGE_COMPLETE',a.stage,flush=True)
    finally:app.close(skip_cleanup=True)
if __name__=='__main__':main()
