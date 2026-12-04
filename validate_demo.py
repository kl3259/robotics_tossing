"""Independent physical checks and negative controls for the saved expert demo."""
from pathlib import Path
import copy,json
import numpy as np
ROOT=Path(__file__).resolve().parent
rows=json.loads((ROOT/'artifacts/expert_demo/trajectory.json').read_text())
from expert import metrics
m=json.loads((ROOT/'artifacts/expert_demo/metrics.json').read_text())
ball=np.array([r['ball'] for r in rows]);vel=np.array([r['ball_velocity'] for r in rows])
force=np.array([r['contact_force'] for r in rows]);time=np.array([r['t'] for r in rows])
free=(force<1e-4)&(time>4.65)&(time<5.)
# Compare consecutive free-flight samples only; exclude collision impulses.
use=free[:-1]&free[1:]
acc=np.diff(vel,axis=0)[use]*60
assert len(acc)>=3,'No sustained measured free flight'
gravity=acc[:,2].mean()
assert abs(gravity+9.81)<.3,(gravity,'ball is not in ballistic flight')
assert m['success'] and m['grasp_success'] and m['retained_2s']
assert np.isfinite(ball).all()
assert metrics(rows,m['release_command_time_s'])['success']
negative=copy.deepcopy(rows)
for r in negative:r['contact_force']=1.
assert not metrics(negative,m['release_command_time_s'])['intentional_throw']
negative=copy.deepcopy(rows)
for r in negative[-120:]:r['ball']=[.3,-.43,.02]
assert not metrics(negative,m['release_command_time_s'])['retained_2s']
negative=copy.deepcopy(rows)
for r in negative:
    if 3.35<=r['t']<4.5:r['ball'][2]=.02
assert not metrics(negative,m['release_command_time_s'])['grasp_success']
report=dict(finite_state=True,free_flight_velocity_samples=int(len(acc)),
    mean_measured_vertical_acceleration_m_s2=float(gravity),
    expected_gravity_m_s2=-9.81,negative_controls=['contact throughout','ball outside cup','no stable lift'],passed=True,
    note='Contact forces and velocity differences independently verify actual ballistic motion.')
(ROOT/'artifacts/expert_demo/physics_validation.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
