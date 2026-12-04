"""Physical success criteria shared by training and held-out evaluation."""
import numpy as np
from ppo_config import FPS

def score_rollouts(data, contexts, release_times):
    # Shapes: [time, environments, ...]. No reward for merely placing the ball.
    reports = []
    t = (np.arange(len(data['ball'])) + 1) / FPS
    angles = np.arange(32) * 2*np.pi/32
    normals = np.array([np.cos(angles), np.sin(angles)])
    for j, context in enumerate(contexts):
        b, tip = data['ball'][:,j], data['tip'][:,j]
        force = data['contact_force'][:,j]
        cup = context[2:4]
        hold = (t >= 3.35) & (t < 4.5)
        lifted = (b[:,2] > .0505) & (np.linalg.norm(b-tip, axis=1) < .045)
        grasp = bool(lifted[hold].all())
        inside = (((b[:,:2]-cup) @ normals).max(axis=1) <= .0552) & (b[:,2]>.020) & (b[:,2]<.085)
        retained = bool(inside[-120:].all())
        airborne = (t > release_times[j]) & (b[:,2]>.035) & (force<1e-4)
        runs=[]; start=None
        for i, free in enumerate(np.r_[airborne, False]):
            if free and start is None: start=i
            if not free and start is not None: runs.append((start,i)); start=None
        lo,hi=max(runs,key=lambda ab:ab[1]-ab[0],default=(0,0))
        travel=float(np.linalg.norm(b[hi-1,:2]-b[lo,:2])) if hi>lo else 0.
        thrown=bool(hi-lo>=3 and travel>.06)
        # Shaping measures proximity while the ball is at rim height on descent.
        # This term helps exploration; it does not change the strict success test.
        vy=data['ball_velocity'][:,j,2]
        rim=(t>release_times[j]) & (b[:,2]>.08) & (b[:,2]<.15) & (vy<0)
        dist=np.linalg.norm(b[:,:2]-cup,axis=1)
        rim_distance=float(dist[rim].min()) if rim.any() else .4
        success=grasp and retained and thrown
        reward=float(1.*grasp + (2.*np.exp(-(rim_distance/.09)**2)+.5*thrown+2.*retained+3.*success)*grasp)
        reports.append(dict(success=success, grasp_success=grasp, retained_2s=retained,
            intentional_throw=thrown, reward=reward, rim_distance_m=rim_distance,
            free_flight_travel_m=travel, free_flight_duration_s=(hi-lo)/FPS,
            free_flight_start_s=float(t[lo]) if hi>lo else None,
            release_command_time_s=float(release_times[j]), final_ball=b[-1].tolist(),
            ball_start_xyz=[float(context[0]),float(context[1]),.0205],
            cup_xyz=[float(cup[0]),float(cup[1]),0.], max_ball_height_m=float(b[:,2].max())))
    return reports
