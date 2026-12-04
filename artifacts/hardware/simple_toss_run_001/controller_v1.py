"""One slow, EMPTY-GRIPPER SO101 toss-shaped cycle, relative to a verified rest pose.

Default: produce an offline plan only. --execute accesses hardware.
No simulation zero points, policies, EEPROM writes, or gripper release are used.
"""
import argparse
import csv
import dataclasses
import datetime
import json
import math
import time
from pathlib import Path

JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']
ARM = JOINTS[:5]
TICKS_PER_DEG = 4096 / 360
HZ = 25
SPEED_TICKS = 100  # STS position-mode steps/second, about 8.79 degrees/second.
TRACKING_LIMIT_DEG = 3.0
SEGMENTS = [
    ('unfold', 4.0, [0, 6, -10, 0, 0, 0]),
    ('windup', 3.0, [0, 10, -8, 3, 0, 0]),
    ('forward_sweep', 4.0, [0, 6, -20, -3, 0, 0]),
    ('return_to_rest', 5.0, [0, 0, 0, 0, 0, 0]),
    ('settle', 1.0, [0, 0, 0, 0, 0, 0]),
]

def build_plan(snapshot):
    start = snapshot['registers']['Present_Position']
    cal = snapshot['calibration']
    rows, previous, elapsed = [], [0] * 6, 0.0
    for phase, duration, target in SEGMENTS:
        # Analytical bound for cubic smoothstep: maximum derivative = 1.5.
        if max(abs(b-a) * 1.5 / duration for a, b in zip(previous, target)) > 6.01:
            raise ValueError('Trajectory speed exceeds 6 degrees/second')
        for i in range(round(duration * HZ) + 1):
            if rows and i == 0:
                continue
            u = i / (duration * HZ)
            blend = u*u*(3-2*u)
            goal = {n: round(start[n] + (a+(b-a)*blend) * TICKS_PER_DEG)
                    for n, a, b in zip(JOINTS, previous, target)}
            for n, q in goal.items():
                if not cal[n]['range_min'] + 2 <= q <= cal[n]['range_max'] - 2:
                    raise ValueError(f'{phase}: {n} would leave calibrated limits')
            rows.append({'time_s': round(elapsed+i/HZ, 6), 'phase': phase, 'goal': goal})
        elapsed += duration
        previous = target
    return rows

def check_health(registers):
    for n in JOINTS:
        if registers['Status'][n] != 0:
            raise RuntimeError(f'{n}: servo status {registers["Status"][n]}')
        if registers['Present_Temperature'][n] >= 45:
            raise RuntimeError(f'{n}: temperature >=45 C')
        if abs(registers['Present_Load'][n]) > 650:
            raise RuntimeError(f'{n}: excessive reported load')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshot', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--execute', action='store_true')
    p.add_argument('--onsite-ready-empty', action='store_true')
    a = p.parse_args()
    snapshot = json.loads(a.snapshot.read_text(encoding='utf-8'))
    plan = build_plan(snapshot)
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output/'plan.json').write_text(json.dumps({
        'empty_gripper': True, 'joint_order': JOINTS, 'segments': SEGMENTS,
        'control_hz': HZ, 'planned_speed_bound_deg_s': 6,
        'servo_speed_limit_ticks_s': SPEED_TICKS,
        'tracking_abort_deg': TRACKING_LIMIT_DEG, 'samples': plan,
    }, indent=2), encoding='utf-8')
    print(f'PLAN: {len(plan)} samples, {plan[-1]["time_s"]} seconds, empty gripper', flush=True)
    if not a.execute:
        return
    if not a.onsite_ready_empty:
        p.error('Execution requires verified fixed arm, empty gripper, clear workspace and onsite supervision')

    from serial.tools import list_ports
    from lerobot.motors import Motor, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus
    if not any(x.device == snapshot['port'] and x.serial_number == snapshot['usb_serial']
               for x in list_ports.comports()):
        raise RuntimeError('USB controller identity mismatch')
    bus = FeetechMotorsBus(snapshot['port'], {n: Motor(i+1, 'sts3215', MotorNormMode.DEGREES)
                                            for i, n in enumerate(JOINTS)})
    result = {'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'completed': False, 'empty_gripper': True, 'physical_ball_thrown': False,
              'port': snapshot['port'], 'usb_serial': snapshot['usb_serial'],
              'max_tracking_error_deg': 0.0, 'rows': 0}
    enabled, speed_changed, completed = False, False, False
    log = None
    start = snapshot['registers']['Present_Position']
    old_speed = snapshot['registers']['Goal_Velocity']
    latest = dict(start)
    try:
        bus.connect(handshake=False)
        bus.set_baudrate(1000000)
        if bus.broadcast_ping() != {i: bus.model_number_table['sts3215'] for i in range(1, 7)}:
            raise RuntimeError('Motor chain mismatch')
        if {k: dataclasses.asdict(v) for k, v in bus.read_calibration().items()} != snapshot['calibration']:
            raise RuntimeError('Calibration changed since inspection')
        read = lambda field: bus.sync_read(field, normalize=False, num_retry=0)
        latest = read('Present_Position')
        if max(abs(latest[n]-start[n]) for n in JOINTS) > 8:
            raise RuntimeError('Rest pose changed by more than 0.71 degrees; take a new snapshot')
        if any(read('Torque_Enable').values()):
            raise RuntimeError('Expected all motors initially torque-off at the inspected supported rest pose')
        if any(read('Operating_Mode').values()):
            raise RuntimeError('Expected position mode on every motor')
        health = {k: read(k) for k in ['Status', 'Present_Temperature', 'Present_Load']}
        check_health(health)
        result['before'] = {'positions_raw': latest, **health}
        # Seed ALL arm goals before enabling ANY motor, avoiding stale goal=0.
        for n in ARM:
            bus.write('Goal_Velocity', n, SPEED_TICKS, normalize=False)
            speed_changed = True
            bus.write('Goal_Position', n, latest[n], normalize=False)
            if bus.read('Goal_Position', n, normalize=False) != latest[n]:
                raise RuntimeError(f'{n}: initial goal readback mismatch')
            if bus.read('Goal_Velocity', n, normalize=False) != SPEED_TICKS:
                raise RuntimeError(f'{n}: speed limit readback mismatch')
        print('STARTING: slow empty-hand cycle; gripper remains untouched.', flush=True)
        enabled = True  # Ensure recovery even if enabling fails halfway through.
        for n in ARM:
            bus.write('Torque_Enable', n, 1, normalize=False)
        log = (a.output/'joint_log.csv').open('w', newline='', encoding='utf-8')
        writer = csv.writer(log)
        writer.writerow(['elapsed_s', 'planned_s', 'phase'] +
                        [f'{n}_{kind}_raw' for kind in ['goal','actual'] for n in JOINTS])
        begin = time.perf_counter()
        previous_goal = dict(latest)
        previous_phase = None
        for i, row in enumerate(plan):
            due = begin + row['time_s']
            time.sleep(max(0, due-time.perf_counter()))
            if time.perf_counter()-due > 0.2:
                raise RuntimeError('Control deadline missed by >200 ms')
            latest = read('Present_Position')
            err = max(abs(latest[n]-previous_goal[n])/TICKS_PER_DEG for n in ARM)
            result['max_tracking_error_deg'] = max(result['max_tracking_error_deg'], err)
            if err > TRACKING_LIMIT_DEG:
                raise RuntimeError(f'Tracking error {err:.2f} degrees exceeds limit')
            for n in ARM:
                c = snapshot['calibration'][n]
                if not c['range_min'] <= latest[n] <= c['range_max']:
                    raise RuntimeError(f'{n}: measured position outside calibrated range')
            if i % 5 == 0:
                health = {k: read(k) for k in ['Status', 'Present_Temperature', 'Present_Load']}
                check_health(health)
            # Also cap next goal's distance to current measured position.
            if max(abs(row['goal'][n]-latest[n])/TICKS_PER_DEG for n in ARM) > TRACKING_LIMIT_DEG:
                raise RuntimeError('Next goal too far from measured position')
            bus.sync_write('Goal_Position', {n: row['goal'][n] for n in ARM}, normalize=False)
            writer.writerow([time.perf_counter()-begin, row['time_s'], row['phase']] +
                            [row['goal'][n] for n in JOINTS] + [latest[n] for n in JOINTS])
            log.flush()
            result['rows'] += 1
            previous_goal = row['goal']
            if row['phase'] != previous_phase:
                print('PHASE', row['phase'], flush=True)
                previous_phase = row['phase']
        latest = read('Present_Position')
        result['return_error_deg'] = {n: (latest[n]-start[n])/TICKS_PER_DEG for n in JOINTS}
        if max(abs(result['return_error_deg'][n]) for n in ARM) > 1.5:
            raise RuntimeError('Arm did not settle within 1.5 degrees of the initial rest pose')
        result['final_health'] = {k: read(k) for k in ['Status', 'Present_Temperature', 'Present_Load']}
        check_health(result['final_health'])
        completed = True
        result['completed'] = True
    except BaseException as e:
        result['error'] = f'{type(e).__name__}: {e}'
        print('STOPPED', result['error'], flush=True)
    finally:
        if bus.is_connected:
            if enabled:
                # Never command an automatic return after a fault. Hold the current position.
                try:
                    latest = bus.sync_read('Present_Position', normalize=False)
                    for n in ARM:
                        bus.write('Goal_Position', n, latest[n], normalize=False)
                    at_rest = max(abs(latest[n]-start[n])/TICKS_PER_DEG for n in ARM) <= 1.5
                    if completed and at_rest:
                        for n in ARM:
                            bus.write('Torque_Enable', n, 0, normalize=False)
                        result['end_state'] = 'returned_to_initial_rest_and_torque_disabled'
                    else:
                        result['end_state'] = 'holding_position_torque_on_needs_onsite_attention'
                except BaseException as e:
                    result['cleanup_error'] = str(e)
                    result['end_state'] = 'connection_fault_motor_state_unconfirmed'
            if speed_changed and (not enabled or result.get('end_state') == 'returned_to_initial_rest_and_torque_disabled'):
                try:
                    for n in ARM:
                        bus.write('Goal_Velocity', n, old_speed[n], normalize=False)
                except BaseException as e:
                    result['speed_restore_error'] = str(e)
            bus.disconnect(disable_torque=False)
        if log:
            log.close()
        (a.output/'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(json.dumps(result, indent=2), flush=True)
    if not result['completed']:
        raise SystemExit(1)

if __name__ == '__main__':
    main()
