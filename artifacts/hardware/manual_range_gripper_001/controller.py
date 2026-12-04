"""One visible empty-gripper open/hold/return check. No arm motor is enabled."""
import argparse
import csv
import dataclasses
import datetime
import json
import math
import time
from pathlib import Path

TICKS_PER_DEG = 4096/360
NAMES = ['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper']

def samples(start, limits, closed=None, observed_open=None):
    closed = start if closed is None else closed
    end = closed + round(20*TICKS_PER_DEG) if observed_open is None else observed_open
    if not (limits['range_min']+2 <= start <= limits['range_max']-10 and
            limits['range_min']+2 <= closed < end <= limits['range_max']-10):
        raise ValueError('Requested opening is outside calibrated gripper limits')
    out, previous = [], start
    if observed_open is None:
        phases = [] if start == closed else [('close_initial',5,closed)]
        phases += [('open',5,end),('hold_open',8,end),('return',5,closed),('settle',2,closed)]
    else:
        # Stay within the opening range the user has just demonstrated manually.
        half = round((closed+end)/2)
        duration = max(3,math.ceil(abs(end-half)/TICKS_PER_DEG*1.5/4))
        phases = [] if start == end else [('open_to_observed_pose',max(3,math.ceil(abs(end-start)/TICKS_PER_DEG*1.5/4)),end)]
        phases += [('half_close',duration,half),('hold_half',5,half),('reopen',duration,end),('hold_open',8,end)]
    for label, duration, target in phases:
        for i in range(1,duration*25+1):
            u=i/(duration*25)
            out.append((label,round(previous+(target-previous)*u*u*(3-2*u))))
        previous=target
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshot',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--closed-position-raw',type=int)
    p.add_argument('--observed-open-raw',type=int)
    a=p.parse_args()
    snapshot=json.loads(a.snapshot.read_text(encoding='utf-8'))
    plan=samples(snapshot['registers']['Present_Position']['gripper'],snapshot['calibration']['gripper'],a.closed_position_raw,a.observed_open_raw)
    print(f'PLAN: gripper only; {"half-close and reopen within manually observed range" if a.observed_open_raw is not None else "20-degree opening"}; {len(plan)/25:.1f}s total',flush=True)
    if not a.execute: return
    from serial.tools import list_ports
    from lerobot.motors import Motor,MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus
    if not any(x.device==snapshot['port'] and x.serial_number==snapshot['usb_serial'] for x in list_ports.comports()):
        raise RuntimeError('Controller identity mismatch')
    a.output.mkdir(parents=True,exist_ok=True)
    if (a.output/'result.json').exists(): raise RuntimeError('Use a new output directory for each hardware run')
    bus=FeetechMotorsBus(snapshot['port'],{n:Motor(i+1,'sts3215',MotorNormMode.DEGREES) for i,n in enumerate(NAMES)})
    result={'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'operation':'visible_empty_gripper_check',
            'completed':False,'full_throw_completed':False,'max_tracking_error_deg':0.0}
    rows=[]; enabled=False; speed_changed=False; previous_speed=None
    try:
        bus.connect(handshake=False);bus.set_baudrate(1000000)
        if bus.broadcast_ping()!=dict.fromkeys(range(1,7),777): raise RuntimeError('Unexpected motor chain')
        if {k:dataclasses.asdict(v) for k,v in bus.read_calibration().items()}!=snapshot['calibration']:
            raise RuntimeError('Calibration changed')
        if any(bus.sync_read('Torque_Enable',normalize=False).values()): raise RuntimeError('Expected all torque off')
        if bus.read('Operating_Mode','gripper',normalize=False)!=0: raise RuntimeError('Gripper is not in position mode')
        if bus.read('Torque_Limit','gripper',normalize=False)>500: raise RuntimeError('Gripper torque limit exceeds 50%')
        start=bus.read('Present_Position','gripper',normalize=False)
        if abs(start-snapshot['registers']['Present_Position']['gripper'])>8: raise RuntimeError('Gripper pose changed')
        closed=start if a.closed_position_raw is None else a.closed_position_raw
        plan=samples(start,snapshot['calibration']['gripper'],closed,a.observed_open_raw)
        previous_speed=bus.read('Goal_Velocity','gripper',normalize=False)
        print('Starting in 10 seconds. Keep fingers away from the empty gripper.',flush=True)
        time.sleep(10)
        current=bus.read('Present_Position','gripper',normalize=False)
        if abs(current-start)>4: raise RuntimeError('Gripper moved during countdown')
        bus.write('Goal_Velocity','gripper',100,normalize=False);speed_changed=True
        bus.write('Goal_Position','gripper',current,normalize=False)
        if bus.read('Goal_Position','gripper',normalize=False)!=current: raise RuntimeError('Goal seed readback failed')
        enabled=True
        bus.write('Torque_Enable','gripper',1,normalize=False)
        if bus.read('Torque_Enable','gripper',normalize=False)!=1: raise RuntimeError('Torque enable readback failed')
        begin=time.perf_counter();due=begin;last_progress=begin;last_phase=None;goal=current
        i=0
        while i<len(plan):
            time.sleep(max(0,due-time.perf_counter()))
            if time.perf_counter()-due>.2: raise RuntimeError('Control deadline missed')
            if time.perf_counter()-begin>len(plan)/25+30: raise RuntimeError('Motion wall-clock limit exceeded')
            due+=.04
            actual=bus.read('Present_Position','gripper',normalize=False)
            error=abs(goal-actual)/TICKS_PER_DEG
            result['max_tracking_error_deg']=max(result['max_tracking_error_deg'],error)
            if error>3: raise RuntimeError('Gripper tracking error exceeds 3 degrees')
            state={f:bus.read(f,'gripper',normalize=False) for f in ['Status','Present_Load','Present_Temperature']}
            if state['Status'] or abs(state['Present_Load'])>400 or state['Present_Temperature']>=45:
                result['fault_state']={'actual_raw':actual,'goal_raw':goal,**state}
                rows.append({'time_s':time.perf_counter()-begin,'phase':'health_stop','goal_raw':goal,'actual_raw':actual,**state})
                raise RuntimeError(f'Gripper health guard triggered: {state}')
            phase,next_goal=plan[i]
            if abs(next_goal-actual)/TICKS_PER_DEG<=2.7:
                bus.write('Goal_Position','gripper',next_goal,normalize=False)
                goal=next_goal;i+=1;last_progress=time.perf_counter()
            elif time.perf_counter()-last_progress>5:
                raise RuntimeError('No gripper progress for 5 seconds')
            rows.append({'time_s':time.perf_counter()-begin,'phase':phase,'goal_raw':goal,'actual_raw':actual,**state})
            if phase!=last_phase: print('PHASE',phase,flush=True);last_phase=phase
        final=bus.read('Present_Position','gripper',normalize=False)
        expected_final=closed if a.observed_open_raw is None else a.observed_open_raw
        result['return_error_deg']=(final-expected_final)/TICKS_PER_DEG
        result['actual_excursion_deg']=(max(r['actual_raw'] for r in rows)-min(r['actual_raw'] for r in rows))/TICKS_PER_DEG
        if abs(result['return_error_deg'])>1.5: raise RuntimeError('Return error exceeds 1.5 degrees')
        if result['actual_excursion_deg']<15: raise RuntimeError('Expected visible gripper movement was not measured')
        result['completed']=True
    except BaseException as e:
        result['error']=f'{type(e).__name__}: {e}'
    finally:
        if bus.is_connected:
            try:
                if enabled:
                    bus.write('Torque_Enable','gripper',0,normalize=False)
                if speed_changed:
                    bus.write('Goal_Velocity','gripper',previous_speed,normalize=False)
                result['final_torque']=bus.sync_read('Torque_Enable',normalize=False)
                if any(result['final_torque'].values()):
                    result['completed']=False;result['cleanup_error']='Some motors still report torque enabled'
            except BaseException as e:
                result['completed']=False;result['cleanup_error']=str(e)
            bus.disconnect(disable_torque=False)
        if rows:
            result['actual_excursion_deg']=(max(r['actual_raw'] for r in rows)-min(r['actual_raw'] for r in rows))/TICKS_PER_DEG
            with (a.output/'joint_log.csv').open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        (a.output/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(json.dumps(result,indent=2),flush=True)
    if not result['completed']: raise SystemExit(1)

if __name__=='__main__': main()
