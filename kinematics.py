"""SO101 kinematics read from the official USD joint frames, in meters/radians."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares

ROOT=Path(__file__).resolve().parent
TIP=np.array([.010,0.,-.090])

def transform(p,q):
    t=np.eye(4);t[:3,:3]=Rotation.from_quat([*q[1:],q[0]]).as_matrix();t[:3,3]=p
    return t

class Kinematics:
    def __init__(self):
        self.spec=json.loads((ROOT/'assets/so101_kinematics.json').read_text())['joints']
        self.frames=[(transform(j['p0'],j['q0']),np.linalg.inv(transform(j['p1'],j['q1']))) for j in self.spec]
        self.bounds=np.deg2rad([j['limits'] for j in self.spec])
    def fk(self,q):
        t=np.eye(4);t[2,3]=.001
        bodies=[t.copy()]
        for qi,(a,b) in zip(q,self.frames):
            z=np.eye(4);z[:3,:3]=Rotation.from_rotvec([0,0,qi]).as_matrix()
            t=t@a@z@b;bodies.append(t.copy())
        return bodies
    def tip(self,q):
        t=self.fk(q)[5]
        return t[:3,:3]@TIP+t[:3,3]
    def ik(self,point,down=True,seed=None):
        target=np.array(point)
        # local +Z points up: the fingers extend along local -Z toward the table.
        z=np.array([0.,0.,1.]) if down else np.array([0.,1.,0.])
        def loss(x):
            q=np.r_[x,0.];t=self.fk(q)[5]
            return np.r_[(self.tip(q)-target)*10,(t[:3,2]-z)*.6,x[4]*.1]
        best=None
        for x in ([0.,.6,-.6,1.3,0.], [0.,1.,.5,.7,0.], [0.,-.6,1.2,1.,0.]):
            r=least_squares(loss,np.array(seed[:5]) if seed is not None else x,
                bounds=(self.bounds[:5,0]+.01,self.bounds[:5,1]-.01),max_nfev=200)
            if best is None or np.linalg.norm(r.fun)<np.linalg.norm(best.fun):best=r
        return np.r_[best.x,1.0]

if __name__=='__main__':
    k=Kinematics()
    print('ZERO TIP',k.tip(np.zeros(6)))
    for p in [[.0025,-.22,.023],[.0025,-.22,.14],[.0025,-.23,.22],[.0025,-.20,.27]]:
        q=k.ik(p);print('TARGET',p,'Q',q,'TIP',k.tip(q),'AXIS',k.fk(q)[5][:3,2])
