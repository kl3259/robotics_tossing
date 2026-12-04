"""Record deterministic trained-policy demonstrations and recheck each result."""
import argparse,json
import numpy as np
import imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageFont
from runtime import ROOT,launch
from ppo_config import sample_context,FPS,decode_action,config_dict

class LabelledVideo:
    def __init__(self,path,seed,context,iteration):
        self.writer=imageio.get_writer(path,fps=30,codec='libx264',quality=8,macro_block_size=1)
        self.seed=seed;self.context=context;self.iteration=iteration;self.frames=0
        try:self.font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)
        except OSError:self.font=ImageFont.load_default()
    def append_data(self,frame):
        im=Image.fromarray(frame);draw=ImageDraw.Draw(im)
        draw.rectangle((0,0,800,56),fill=(13,22,34))
        b=self.context[:2]*100;c=self.context[2:]*100;t=(2*self.frames+1)/FPS
        draw.text((12,8),f'SO101 | PPO throw policy | checkpoint {self.iteration} | seed {self.seed} | t={t:.2f}s',fill='white',font=self.font)
        draw.text((12,31),f'Ball XY=({b[0]:+.2f}, {b[1]:+.2f}) cm   Cup XY=({c[0]:+.2f}, {c[1]:+.2f}) cm',fill=(120,220,255),font=self.font)
        draw.rectangle((534,308,794,334),fill=(13,22,34))
        draw.text((541,312),'Cup view / same physics scene',fill='white',font=self.font)
        self.writer.append_data(np.asarray(im));self.frames+=1
    def close(self):self.writer.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',default='artifacts/ppo/run_001/best.pt')
    p.add_argument('--seeds',type=int,nargs='+',default=[50000,50001,50002])
    p.add_argument('--out',default='artifacts/ppo/demos');p.add_argument('--replay',default=None,
        help='Replay the recorded macro-action from a demo NPZ, without re-running the policy')
    args=p.parse_args();out=ROOT/args.out;out.mkdir(parents=True,exist_ok=True)
    app=launch(True)
    from ppo_env import PPOEnv
    from ppo_policy import load_policy
    policy,checkpoint=load_policy(ROOT/args.checkpoint);env=PPOEnv(1,render=True);results=[]
    for seed in args.seeds:
        context=sample_context([seed]);action=policy.predict(context)
        if args.replay:
            replay=np.load(ROOT/args.replay);context=replay['contexts'];action=replay['macro_actions']
        stem=f'ppo_seed_{seed}';video=LabelledVideo(out/f'{stem}.mp4',seed,context[0],checkpoint['iteration'])
        try:reports,data=env.rollout(context,action,video)
        finally:video.close()
        report=reports[0];report.update(seed=seed,checkpoint=str(ROOT/args.checkpoint),checkpoint_iteration=checkpoint['iteration'],
            macro_action=action[0].tolist(),throw_parameters=decode_action(action)[0].tolist(),
            replay_source=args.replay,video=f'{stem}.mp4',trajectory=f'{stem}.npz')
        # Independent acceleration check on long, contact-free sample sequences.
        force=data['contact_force'][:,0];v=data['ball_velocity'][:,0];t=(np.arange(len(force))+1)/FPS
        free=(force<1e-4)&(t>report['release_command_time_s'])&(data['ball'][:,0,2]>.035)
        consecutive=free[1:]&free[:-1]
        az=np.diff(v[:,2])*FPS
        report['free_flight_median_az_m_s2']=float(np.median(az[consecutive])) if consecutive.any() else None
        report['gravity_check_passed']=bool(consecutive.any() and abs(np.median(az[consecutive])+9.81)<.3)
        report['finite_states']=all(bool(np.isfinite(x).all()) for x in data.values())
        np.savez_compressed(out/f'{stem}.npz',contexts=context,macro_actions=action,**data)
        (out/f'{stem}.json').write_text(json.dumps(report,indent=2))
        Image.fromarray(env.frame()).save(out/f'{stem}_final.png')
        results.append(report);print('DEMO',json.dumps(report),flush=True)
        if args.replay:break
    (out/'demo_results.json').write_text(json.dumps(dict(task_config=config_dict(),episodes=results,
        success_count=sum(r['success'] for r in results),attempts=len(results)),indent=2))
    app.close(skip_cleanup=True)

if __name__=='__main__':main()
