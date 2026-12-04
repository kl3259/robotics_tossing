"""Retarget the official ASAP Kobe SMPL right arm to the SO101 joint limits.

No SMPL body model or pickle execution is required. This uses local bone
directions (not a certified NBA form standard) and reports morphology error.
"""
import json,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from kinematics import Kinematics,TIP
from runtime import ROOT

OUT=ROOT/'assets/asap'
SOURCE=OUT/'Kobe_level1_smpl.npz'
COMMIT='df5320cc47dd8cad97961bdfabfe402dd62ad999'
START,END=77,95
FPS=60
DURATION=4.
STEPS=int(FPS*DURATION)
def axes(kin,q):
    body=kin.fk(q)
    centers=np.array([(body[i]@np.r_[j['p0'],1])[:3] for i,j in enumerate(kin.spec)])
    points=np.array([centers[1],centers[2],centers[3],kin.tip(q)])
    vectors=np.diff(points,axis=0)
    return points,vectors/np.linalg.norm(vectors,axis=-1,keepdims=True)

def main():
    motion=np.load(SOURCE,allow_pickle=False);poses=motion['poses'].reshape(-1,24,3)
    # SMPL right collar -> right shoulder -> elbow -> wrist, in torso frame.
    # SMPL X=lateral,Y=up,Z=forward; robot forward is world -Y.
    convert=np.array([[1,0,0],[0,0,-1],[0,1,0.]])
    upper=convert@Rotation.from_rotvec(poses[:,14]).as_matrix()@Rotation.from_rotvec(poses[:,17]).as_matrix()
    fore=upper@Rotation.from_rotvec(poses[:,19]).as_matrix()
    hand=fore@Rotation.from_rotvec(poses[:,21]).as_matrix()
    human=np.stack([m@np.array([-1.,0,0]) for m in (upper,fore,hand)],axis=1)
    kin=Kinematics();prev=np.array([.15,.5,-.5,-.5,0.,.35])
    lower=kin.bounds[:5,0]+.08;upper_lim=kin.bounds[:5,1]-.08
    # Select a fixed mounting heading, shared by every frame. The robot can
    # face any direction on the bench; do not mirror individual bone angles.
    heading_scores=[]
    for heading in np.linspace(-np.pi,np.pi,13)[:-1]:
        rot=Rotation.from_euler('z',heading).as_matrix()
        total=0.
        for target in human[[START,84,90,END]]@rot.T:
            def loss_heading(x):
                pts,dirs=axes(kin,np.r_[x,.35])
                return np.r_[((dirs-target)*np.array([1.,1.,.5])[:,None]).ravel(),np.minimum(pts[1:,2]-.065,0)*30]
            opts=[least_squares(loss_heading,seed,bounds=(lower,upper_lim),max_nfev=100)
                for seed in ([0,.3,-1.,-.5,0],[0,-.7,1.,.5,0])]
            total+=min(np.sum(o.fun**2) for o in opts)
        heading_scores.append((total,float(heading)))
    heading=min(heading_scores)[1]
    human=human@Rotation.from_euler('z',heading).as_matrix().T
    q=[];errors=[];points=[]
    for target in human[START:END+1]:
        def loss(x):
            candidate=np.r_[x,.35];pts,directions=axes(kin,candidate)
            return np.r_[((directions-target)*np.array([1.,1.,.5])[:,None]).ravel(),
                .08*(x-prev[:5]),np.minimum(pts[1:,2]-.065,0)*30,.03*x[4]]
        candidates=[least_squares(loss,seed,bounds=(lower,upper_lim),max_nfev=120)
                    for seed in (prev[:5],np.array([0.,-.7,1.,.5,0.]),np.array([0.,.3,-1.,-.5,0.]))]
        best=min(candidates,key=lambda x:np.linalg.norm(x.fun))
        prev=np.r_[best.x,.35];q.append(prev.copy())
    raw=np.array(q);raw=gaussian_filter1d(raw,sigma=.8,axis=0,mode='nearest')
    # Slow down the selected human gesture to 3.2 s, with 0.4 s holds.
    t=np.arange(STEPS+1)/FPS
    phase=np.clip((t-.4)/3.2,0,1)
    source_frames=START+phase*(END-START)
    reference=np.array([np.interp(source_frames,np.arange(START,END+1),raw[:,j]) for j in range(6)]).T
    human_resampled=np.array([[np.interp(source_frames,np.arange(len(human)),human[:,k,j])
        for j in range(3)] for k in range(3)]).transpose(2,0,1)
    human_resampled/=np.linalg.norm(human_resampled,axis=-1,keepdims=True)
    reference_points=[];angle_errors=[]
    for frame,target in zip(reference,human_resampled):
        pts,directions=axes(kin,frame);reference_points.append(pts)
        angle_errors.append(np.degrees(np.arccos(np.clip((directions*target).sum(-1),-1,1))))
    velocity=np.gradient(reference,1/FPS,axis=0);reference_points=np.array(reference_points)
    assert np.max(np.abs(velocity[:,:5]))<6.,'Reference exceeds simulation velocity limits'
    assert reference_points[:,:,2].min()>.04,'Retargeted link point intersects the table'
    np.savez_compressed(OUT/'kobe_so101_reference.npz',q=reference.astype(np.float32),qd=velocity.astype(np.float32),
        time=t.astype(np.float32),source_frame=source_frames.astype(np.float32),
        human_directions=human_resampled.astype(np.float32),reference_points=reference_points.astype(np.float32))
    report=dict(source_url=f'https://github.com/LeCAR-Lab/ASAP/blob/{COMMIT}/humanoidverse/data/motions/raw_tairantestbed_smpl/video_Kobe_level1_amass.npz',
        source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),upstream_commit=COMMIT,
        fixed_mounting_heading_deg=float(np.degrees(heading)),source_frames_total=len(poses),source_fps=int(motion['mocap_framerate']),selected_frames_inclusive=[START,END],
        output_seconds=DURATION,control_hz=FPS,body_part='right arm, relative to torso; root/legs/left arm omitted',
        method='bounded weighted bone-direction least squares, joint continuity and table clearance; temporal smoothing',
        morphology_angle_error_deg_mean=np.mean(angle_errors,axis=0).tolist(),
        morphology_angle_error_deg_max=np.max(angle_errors,axis=0).tolist(),
        peak_reference_velocity_rad_s=np.max(np.abs(velocity),axis=0).tolist(),
        joint_ranges_rad=np.stack([reference.min(0),reference.max(0)],axis=-1).tolist(),
        physical_ball_release=False,limitations='Pose tracking only. No ball, hoop, jump, or real-robot dynamics. Human wrist motion has reduced fidelity on this fixed-base arm.')
    (OUT/'retarget_report.json').write_text(json.dumps(report,indent=2))
    fig,ax=plt.subplots(2,1,figsize=(10,7),constrained_layout=True)
    names=['pan','shoulder','elbow','wrist flex','wrist roll']
    for j,name in enumerate(names):ax[0].plot(t,np.degrees(reference[:,j]),label=name)
    ax[0].set(ylabel='SO101 reference (degrees)',title='Official ASAP Kobe right arm: constrained SO101 retargeting')
    ax[0].legend(ncol=5)
    for j,name in enumerate(['upper arm','forearm','hand']):ax[1].plot(t,np.array(angle_errors)[:,j],label=name)
    ax[1].set(xlabel='Retimed motion (s)',ylabel='Human-to-robot direction error (deg)');ax[1].legend()
    for a in ax:a.grid(alpha=.2)
    fig.savefig(OUT/'retargeting.png',dpi=150)
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()

