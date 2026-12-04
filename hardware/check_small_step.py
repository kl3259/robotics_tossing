"""Diagnose an inward elbow step <=2.5 degrees, then restore the held goal."""
import json
import sys
import time
from pathlib import Path
from serial.tools import list_ports
from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus

p = Path(sys.argv[1])
snap = json.loads(p.read_text())
out = Path(sys.argv[2])
step = int(sys.argv[3]) if len(sys.argv) > 3 else 11
assert 1 <= step <= 28
names = list(snap['calibration'])
assert any(x.device == snap['port'] and x.serial_number == snap['usb_serial'] for x in list_ports.comports())
b = FeetechMotorsBus(snap['port'], {n: Motor(i+1,'sts3215',MotorNormMode.DEGREES) for i,n in enumerate(names)})
rows = []
try:
    b.connect(handshake=False); b.set_baudrate(1000000)
    assert b.broadcast_ping() == dict.fromkeys(range(1,7),777)
    current = b.read('Present_Position','elbow_flex',normalize=False)
    previous = b.read('Goal_Position','elbow_flex',normalize=False)
    assert abs(current-snap['registers']['Present_Position']['elbow_flex']) <= 8
    assert b.read('Torque_Enable','elbow_flex',normalize=False) == 1
    assert b.read('Goal_Velocity','elbow_flex',normalize=False) == 100
    target = current - step
    assert snap['calibration']['elbow_flex']['range_min']+10 < target < current
    for label, goal in [('small_step',target),('restore_held_goal',previous)]:
        b.write('Goal_Position','elbow_flex',goal,normalize=False)
        begin=time.perf_counter()
        for _ in range(30):
            state={f:b.read(f,'elbow_flex',normalize=False) for f in ['Present_Position','Present_Load','Present_Current','Present_Temperature','Status']}
            rows.append(dict(phase=label,time_s=time.perf_counter()-begin,goal=goal,**state))
            if state['Status'] or abs(state['Present_Load'])>650 or state['Present_Temperature']>=45:
                raise RuntimeError('Unhealthy servo')
            time.sleep(.1)
        print(label,goal,rows[-1],flush=True)
finally:
    if b.is_connected:
        actual=b.read('Present_Position','elbow_flex',normalize=False)
        b.write('Goal_Position','elbow_flex',actual,normalize=False)
        b.disconnect(disable_torque=False)
    out.write_text(json.dumps(rows,indent=2),encoding='utf-8')
