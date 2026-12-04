"""Independent physical checks of stored tests and the final success video."""
import json,hashlib
import numpy as np
import imageio.v2 as imageio
from kinematics import Kinematics
from .config import OUT,FPS,REFERENCE,SWING_START

def inspect(data,reports):
    ball=data['ball'];q=data['q'];ref=data['reference'];tip=data['tip'];contact=data['contact_force'];params=data['parameters'];ctx=data['contexts']
    assert all(np.isfinite(data[k]).all() for k in ('ball','q','qd','ball_velocity','tip','contact_force','reference','action'))
    t=(np.arange(len(ball))+1)/FPS;n=ball.shape[1]
    normals=np.array([np.cos(np.arange(32)*2*np.pi/32),np.sin(np.arange(32)*2*np.pi/32)])
    kin=Kinematics();summary=[]
    for j,r in enumerate(reports):
        b=ball[:,j];near=np.linalg.norm(b-tip[:,j],axis=1)<.05
        pickup=((b[:,2]>.0505)&near)[(t>=3.35)&(t<4.5)].all()
        prepared=((b[:,2]>.28)&near)[(t>=7.3)&(t<7.6)].all()
        inside=((b[:,:2]-ctx[j,2:])@normals).max(1)<=.0552
        inside&=(b[:,2]>.020)&(b[:,2]<.085)
        retained=inside[-120:].all()
        assert bool(pickup)==r['pickup'] and bool(prepared)==r['held_in_shooting_pose'] and bool(retained)==r['retained_2s']
        if r['free_flight']:
            lo=round(r['flight_start_s']*FPS)-1;count=round(r['flight_duration_s']*FPS);hi=lo+count
            assert count>=8 and (contact[lo:hi,j]<1e-4).all()
            travel=np.linalg.norm(b[hi-1,:2]-b[lo,:2]);assert travel>.20 and abs(travel-r['flight_travel_m'])<1e-5
            times=np.arange(count)/FPS;poly=np.polynomial.polynomial.polyfit(times,b[lo:hi,2],2)
            g=2*poly[2];residual=np.sqrt(np.mean((np.polynomial.polynomial.polyval(times,poly)-b[lo:hi,2])**2))
            assert -10.2<g<-9.4 and residual<.003
        else:g=residual=None
        fk_error=max(np.linalg.norm(kin.tip(q[k,j])-tip[k,j]) for k in (200,430,465,480,700))
        assert fk_error<.002
        summary.append(dict(episode=j,success=r['success'],fitted_gravity=g,ballistic_fit_rmse_m=residual,fk_max_error_m=fk_error,
            launch_vertical_velocity=r['launch_velocity'][2] if r['launch_velocity'] else None))
    # Audit that the shot really commands the saved Kobe trajectory, with only
    # the documented timing and small aiming/posture adjustments.
    source=np.load(REFERENCE,allow_pickle=False)['q']
    for j in range(n):
        for k in range(456,511,7):
            time=k/FPS;phase=np.clip((time-SWING_START)/params[j,1],0,1);idx=80+136*phase
            expected=np.array([np.interp(idx,np.arange(241),source[:,a]) for a in range(6)])
            expected[0]+=params[j,0];expected[1:4]+=params[j,3:6]
            expected[5]=1.2 if time>=SWING_START+params[j,1]*params[j,2] else .10
            expected=np.clip(expected,kin.bounds[:,0],kin.bounds[:,1])
            assert np.allclose(expected,ref[k,j],atol=2e-5)
    return summary

def main():
    test=json.loads((OUT/'test.json').read_text());d=np.load(OUT/'test.npz',allow_pickle=False)
    test_checks=inspect(d,test['episodes']);assert sum(x['success'] for x in test_checks)==test['success_count']
    demos=json.loads((OUT/'demos/demo_results.json').read_text());demo_checks=[]
    for r in demos['episodes']:
        data=np.load(OUT/f'demos/episode_{r["seed"]}.npz',allow_pickle=False);checks=inspect(data,[r]);assert r['success'] and r['gravity_check']
        assert r['launch_velocity'][2]>.15 and r['max_ball_height_m']>r['launch_position'][2]+.01
        video=OUT/f'demos/Kobe_pickup_throw_cup_{r["seed"]}.mp4';reader=imageio.get_reader(video);meta=reader.get_meta_data();frames=reader.count_frames();reader.close()
        assert meta['size']==(1280,720) and meta['fps']==60 and frames>=720
        demo_checks.append({'seed':r['seed'],'physical_checks':checks,'video_frames':frames,'video_seconds':frames/60,'video_sha256':hashlib.sha256(video.read_bytes()).hexdigest()})
    result={'passed':True,'test_success_count':test['success_count'],'test_attempts':test['attempts'],'test_checks':test_checks,'demo_checks':demo_checks,
        'kobe_reference_commands_verified':True,'reference_sha256':hashlib.sha256(REFERENCE.read_bytes()).hexdigest(),
        'parameter_sha256':hashlib.sha256((OUT/'best.json').read_bytes()).hexdigest()}
    (OUT/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps({'passed':True,'test_success_count':test['success_count'],'demo_checks':demo_checks},indent=2))
if __name__=='__main__':main()
