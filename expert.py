"""Parameterized joint-space expert, used to collect demonstrations."""
import numpy as np
from task_config import CUP,CUP_RADIUS,CUP_HEIGHT

def smooth(x):
    x=np.clip(x,0.,1.);return x*x*(3-2*x)

class Expert:
    def __init__(self,env,params=None):
        self.p={'duration':.3,'release_fraction':.65,'shoulder':.35,'elbow':-.65,'wrist':1.2}
        if params:self.p.update(params)
        self.hover=env.qhover.copy();self.pick=env.qpick.copy()
        self.closed=self.pick.copy();self.closed[-1]=.10
        self.lift=env.qlift.copy()
        self.end=np.array([self.lift[0],self.p['shoulder'],self.p['elbow'],self.p['wrist'],0.,.10])
        self.swing_start=4.5
        self.release_time=self.swing_start+self.p['duration']*self.p['release_fraction']
    def action(self,t):
        if t<1.:return self.hover+(self.pick-self.hover)*smooth(t),'approach'
        if t<1.8:return self.pick+(self.closed-self.pick)*smooth((t-1.)/.8),'close'
        if t<2.3:return self.closed.copy(),'grasp'
        if t<3.3:return self.closed+(self.lift-self.closed)*smooth(t-2.3),'lift'
        if t<4.5:return self.lift.copy(),'hold'
        x=np.clip((t-self.swing_start)/self.p['duration'],0,1)
        q=self.lift+(self.end-self.lift)*smooth(x)
        if t>=self.release_time:q[-1]=1.2
        return q,('throw' if x<1 else 'flight_and_settle')

def run_episode(env,expert,video=None,seed=None):
    env.reset(seed);rows=[]
    for i in range(480):
        a,phase=expert.action(i/60)
        before=env.state();after=env.step(a)
        row={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in after.items()}
        row.update(action=a.tolist(),phase=phase,observation_q=before['q'].tolist())
        row['observation']=observation(before).tolist()
        rows.append(row)
        if video is not None and i%2==0:video.append_data(env.frame())
    return rows

def observation(state):
    return np.r_[state['q'],state['qd'],state['ball'],CUP,state['t']/8.].astype(np.float32)

def metrics(rows,release_time):
    b=np.array([x['ball'] for x in rows]);t=np.array([x['t'] for x in rows]);v=np.array([x['ball_velocity'] for x in rows])
    tip=np.array([x['tip'] for x in rows]);dist=np.linalg.norm(b[:,:2]-CUP[:2],axis=1)
    hold=(t>=3.35)&(t<4.5)
    grasp=bool(np.all(b[hold,2]>.0505) and np.all(np.linalg.norm(b[hold]-tip[hold],axis=1)<.045))
    # The cup is a 32-sided polygon, not a perfect circular wall. Test all actual
    # inner wall half-spaces; points near polygon corners can exceed the inradius.
    angles=np.arange(32)*2*np.pi/32
    projections=(b[:,:2]-CUP[:2])@np.array([np.cos(angles),np.sin(angles)])
    inside=(projections.max(axis=1)<=CUP_RADIUS-.02+.0002)&(b[:,2]>.020)&(b[:,2]<CUP_HEIGHT-.015)
    retained=bool(inside[-120:].all())
    forces=np.array([x.get('contact_force',float('nan')) for x in rows])
    airborne=(t>release_time)&(b[:,2]>.035)&(forces<1e-4)
    # Require one continuous contact-free interval, not disconnected samples.
    runs=[];start=None
    for i,free in enumerate(np.r_[airborne,False]):
        if free and start is None:start=i
        if not free and start is not None:runs.append((start,i));start=None
    longest=max(runs,key=lambda ab:ab[1]-ab[0],default=(0,0))
    lo,hi=longest
    travel=float(np.linalg.norm(b[hi-1,:2]-b[lo,:2])) if hi>lo else 0.
    intentional=bool(hi-lo>=3 and travel>.06)
    return dict(success=grasp and retained and intentional,grasp_success=grasp,retained_2s=retained,
        intentional_throw=intentional,free_flight_travel_m=travel,free_flight_duration_s=(hi-lo)/60,
        free_flight_start_s=float(t[lo]) if hi>lo else None,final_ball=b[-1].tolist(),
        min_target_xy_distance_m=float(dist[t>release_time].min()),
        max_ball_height_m=float(b[:,2].max()),release_command_time_s=release_time)
