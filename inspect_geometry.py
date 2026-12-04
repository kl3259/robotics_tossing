from runtime import ROOT, launch
app=launch(False)
from pxr import Usd, UsdGeom, UsdPhysics
import json
import numpy as np
s=Usd.Stage.Open(str(ROOT/'assets/robots/so101_follower.usd'))
record={'root':str(s.GetDefaultPrim().GetPath()),'joints':[],'bodies':{},'meshes':[]}
cache=UsdGeom.XformCache()
for p in s.Traverse():
    if p.IsA(UsdPhysics.Joint):
        j=UsdPhysics.Joint(p)
        def quat(q):return [float(q.GetReal()),*[float(x) for x in q.GetImaginary()]]
        record['joints'].append(dict(name=p.GetName(),type=p.GetTypeName(),
            parent=[str(x) for x in j.GetBody0Rel().GetTargets()],child=[str(x) for x in j.GetBody1Rel().GetTargets()],
            p0=list(j.GetLocalPos0Attr().Get()),p1=list(j.GetLocalPos1Attr().Get()),
            q0=quat(j.GetLocalRot0Attr().Get()),q1=quat(j.GetLocalRot1Attr().Get()),
            axis=p.GetAttribute('physics:axis').Get(),
            limits=[p.GetAttribute('physics:lowerLimit').Get(),p.GetAttribute('physics:upperLimit').Get()]))
    if p.HasAPI(UsdPhysics.RigidBodyAPI):
        record['bodies'][str(p.GetPath())]=[list(row) for row in cache.GetLocalToWorldTransform(p)]
    if ('gripper' in str(p.GetPath()) or 'jaw' in str(p.GetPath())) and p.IsA(UsdGeom.Mesh):
        b=UsdGeom.BBoxCache(0,['default','render']).ComputeWorldBound(p).ComputeAlignedRange()
        record['meshes'].append(dict(path=str(p.GetPath()),min=list(b.GetMin()),max=list(b.GetMax()),
            collision=p.HasAPI(UsdPhysics.CollisionAPI)))
        if str(p.GetPath()).startswith('/visuals/'):
            points=np.array(UsdGeom.Mesh(p).GetPointsAttr().Get())
            matrix=np.array(cache.GetLocalToWorldTransform(p))
            points=(np.c_[points,np.ones(len(points))]@matrix)[:,:3]
            np.save(ROOT/'work'/f'{p.GetParent().GetName()}_points.npy',points)
(ROOT/'work/geometry.json').write_text(json.dumps(record,indent=2))
(ROOT/'assets/so101_kinematics.json').write_text(json.dumps(record,indent=2))
print(json.dumps(record,indent=2),flush=True)
app.close(skip_cleanup=True)
