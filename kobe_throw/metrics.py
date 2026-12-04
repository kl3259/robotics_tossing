"""Strict full-sequence scoring; no teleporting, attachment or release impulse."""
import numpy as np
from .config import FPS,SWING_START

def score(data,contexts,params):
    t=(np.arange(len(data['ball']))+1)/FPS;normals=np.array([np.cos(np.arange(32)*2*np.pi/32),np.sin(np.arange(32)*2*np.pi/32)])
    reports=[]
    for j,c in enumerate(contexts):
        b=data['ball'][:,j];tip=data['tip'][:,j];v=data['ball_velocity'][:,j];force=data['contact_force'][:,j]
        release=SWING_START+params[j,1]*params[j,2]
        lift=(t>=3.35)&(t<4.5);prep=(t>=7.3)&(t<7.6)
        near=np.linalg.norm(b-tip,axis=1)<.05
        picked=bool(((b[:,2]>.0505)&near)[lift].all())
        ready=bool(((b[:,2]>.28)&near)[prep].all())
        # First flight after command, before any rim/table impact. Require that
        # launch occurred while still close to the hand and above the table.
        free=(t>release)&(b[:,2]>.035)&(force<1e-4)
        runs=[];start=None
        for i,f in enumerate(np.r_[free,False]):
            if f and start is None:start=i
            if not f and start is not None:
                if i-start>=3:runs.append((start,i))
                start=None
        candidates=[(a,z) for a,z in runs if t[a]<release+.55 and b[a,2]>.25 and near[max(0,a-2):a+1].any()]
        qualifying=[(a,z) for a,z in candidates if z-a>=8 and np.linalg.norm(b[z-1,:2]-b[a,:2])>.20]
        lo,hi=qualifying[0] if qualifying else max(candidates,key=lambda x:x[1]-x[0],default=(0,0))
        travel=float(np.linalg.norm(b[hi-1,:2]-b[lo,:2])) if hi>lo else 0.
        flight=bool(hi-lo>=8 and travel>.20)
        launch_t=float(t[lo]) if hi>lo else None
        # A descending rim crossing must occur inside this same free-flight run.
        crossing=None
        if hi>lo:
            for idx in range(lo+1,min(hi+1,len(t))):
                if b[idx-1,2]>.12>=b[idx,2] and v[idx,2]<0:
                    w=(b[idx-1,2]-.12)/(b[idx-1,2]-b[idx,2]);crossing=b[idx-1,:2]*(1-w)+b[idx,:2]*w;break
        # Closest descending approach also provides reward before exact crossing.
        descend=(t>release)&(b[:,2]>.08)&(b[:,2]<.16)&(v[:,2]<0)
        dist=float(np.linalg.norm(crossing-c[2:])) if crossing is not None else float(np.linalg.norm(b[descend,:2]-c[2:],axis=1).min()) if descend.any() else 1.
        rim=bool(crossing is not None and np.max((crossing-c[2:])@normals)<.0552)
        inside=((b[:,:2]-c[2:])@normals).max(1)<=.0552
        inside&=(b[:,2]>.020)&(b[:,2]<.085)
        retained=bool(inside[-120:].all())
        success=picked and ready and flight and rim and retained
        consecutive=free[1:]&free[:-1];az=np.diff(v[:,2])*FPS
        median_az=float(np.median(az[consecutive])) if consecutive.any() else None
        reward=float(1.*picked+1.*ready+(3.*np.exp(-(dist/.16)**2)+.5*flight+2.*rim+3.*(retained and flight and rim)+5.*success)*(picked and ready))
        swing=(t>=SWING_START)&(t<SWING_START+params[j,1]+.3)
        style=float(np.degrees(np.sqrt(np.mean((data['q'][swing,j,:5]-data['reference'][swing,j,:5])**2))))
        reports.append(dict(success=success,pickup=picked,held_in_shooting_pose=ready,free_flight=flight,rim_entry=rim,retained_2s=retained,
            reward=reward,rim_distance_m=dist,release_command_s=release,flight_start_s=launch_t,flight_duration_s=(hi-lo)/FPS,
            flight_travel_m=travel,launch_position=b[lo].tolist() if hi>lo else None,launch_velocity=v[lo].tolist() if hi>lo else None,
            rim_crossing_xy=crossing.tolist() if crossing is not None else None,final_ball=b[-1].tolist(),
            max_ball_height_m=float(b[:,2].max()),gravity_median_az=median_az,gravity_check=bool(median_az is not None and abs(median_az+9.81)<.3),
            retargeted_reference_tracking_rmse_deg=style,ball_to_cup_xy_m=float(np.linalg.norm(c[2:]-c[:2]))))
    return reports
