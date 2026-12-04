import numpy as np
import torch
from isaaclab.utils.math import quat_apply
from ppo_env import PPOEnv
from .config import REFERENCE,FPS,STEPS,SWING_START
from .metrics import score

class KobeThrowEnv(PPOEnv):
    def __init__(self,num_envs=64,render=False):
        super().__init__(num_envs,render,table_size=(2.,1.4,.04),table_center=(.25,-.10,-.02),env_spacing=3.,camera_width=1280,camera_height=720)
        self.ref=self.tensor(np.load(REFERENCE,allow_pickle=False)['q'])
        if render:self.camera.set_world_poses_from_view(self.origins[:1]+self.tensor([[.95,-1.30,.88]]),self.origins[:1]+self.tensor([[.23,-.08,.20]]))
    def sample_ref(self,index,params):
        idx=index.clamp(0,240);lo=idx.long();hi=(lo+1).clamp(max=240);w=(idx-lo)[:,None]
        q=self.ref[lo]*(1-w)+self.ref[hi]*w
        q[:,0]+=params[:,0];q[:,1:4]+=params[:,3:6]
        q[:,5]=.10
        return q
    def action_at(self,t,params):
        n=self.n;idx=torch.full((n,),24.,device=self.device)
        if t<1.:q=self.hover+(self.pick-self.hover)*self.smooth(t)
        elif t<1.8:q=self.pick+(self.closed-self.pick)*self.smooth((t-1.)/.8)
        elif t<2.3:q=self.closed
        elif t<3.3:q=self.closed+(self.lift-self.closed)*self.smooth(t-2.3)
        elif t<4.5:q=self.lift
        elif t<6.5:q=self.lift+(self.sample_ref(idx,params)-self.lift)*self.smooth((t-4.5)/2.)
        elif t<7.3:q=self.sample_ref(idx+56*self.smooth((t-6.5)/.8),params)
        elif t<SWING_START:q=self.sample_ref(idx+56,params)
        else:
            progress=((t-SWING_START)/params[:,1]).clamp(0,1)
            q=self.sample_ref(80+136*progress,params)
            q[:,5]=torch.where(t>=SWING_START+params[:,1]*params[:,2],1.2,.10)
        return q.clamp(self.bounds[:,0],self.bounds[:,1])
    def rollout(self,contexts,params,video=None):
        self.reset(contexts);params_np=np.asarray(params);params=self.tensor(params_np)
        hist={k:[] for k in ['q','qd','ball','ball_velocity','tip','contact_force','action','reference']}
        for i in range(STEPS):
            ref=self.action_at(i/FPS,params);command=ref
            forces=torch.stack([self.physics(command) for _ in range(4)]).max(0).values
            tip=self.robot.data.body_pos_w[:,5]+quat_apply(self.robot.data.body_quat_w[:,5],self.tip_offset)-self.origins
            values=[self.robot.data.joint_pos,self.robot.data.joint_vel,self.ball.data.root_pos_w-self.origins,self.ball.data.root_lin_vel_w,tip,forces,command,ref]
            for k,v in zip(hist,values):hist[k].append(v.clone())
            if video is not None:video(i,self.frame())
        data={k:torch.stack(v).cpu().numpy() for k,v in hist.items()}
        return score(data,contexts,params_np),data

    def frame(self):
        for _ in range(2):self.sim.render()
        self.camera.update(1/FPS,force_recompute=True);self.cup_camera.update(1/FPS,force_recompute=True)
        frame=self.camera.data.output['rgb'][0,:,:,:3].cpu().numpy().copy()
        inset=self.cup_camera.data.output['rgb'][0,:,:,:3].cpu().numpy()
        frame[438:702,1000:1264]=[13,22,34];frame[442:698,1004:1260]=inset
        return frame
