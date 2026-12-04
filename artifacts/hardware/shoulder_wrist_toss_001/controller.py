"""One slow, EMPTY-GRIPPER SO101 toss-shaped cycle, relative to a verified rest pose.

Default: produce an offline plan only. --execute accesses hardware.
No simulation zero points, policies, EEPROM writes, or gripper release are used.
"""
import argparse
import csv
import dataclasses
import datetime
import hashlib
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
ADVANCE_LIMIT_DEG = 2.7
SEGMENTS = [
    ('unfold', 8.0, [0, 6, -10, 0, 0, 0]),
    ('windup', 6.0, [0, 10, -8, 3, 0, 0]),
    ('forward_sweep', 8.0, [0, 6, -20, -3, 0, 0]),
    ('return_to_rest', 10.0, [0, 0, 0, 0, 0, 0]),
    ('settle', 2.0, [0, 0, 0, 0, 0, 0]),
]

def build_plan(snapshot, rest_positions=None, park_only=False, observe_cycles=0, shoulder_wrist=False):
    start = snapshot['registers']['Present_Position']
    cal = snapshot['calibration']
    rows, previous, elapsed = [], [0] * 6, 0.0
    segments = [] if park_only else list(SEGMENTS)
    if shoulder_wrist:
        if park_only or observe_cycles:
            raise ValueError('Shoulder/wrist profile cannot be combined with other motion profiles')
        segments = [
            ('windup', 5.0, [0, 8, 0, 5, 0, 0]),
            ('hold_windup', 1.0, [0, 8, 0, 5, 0, 0]),
            ('forward_sweep', 6.0, [0, -4, 0, -5, 0, 0]),
            ('follow_through', 2.0, [0, -4, 0, -5, 0, 0]),
            ('return_to_rest', 4.0, [0, 0, 0, 0, 0, 0]),
            ('settle', 2.0, [0, 0, 0, 0, 0, 0]),
        ]
    if observe_cycles:
        if park_only or observe_cycles not in (1, 2, 3):
            raise ValueError('Invalid observation cycle request')
        segments = []
        for cycle in range(1, observe_cycles+1):
            segments += [
                (f'cycle_{cycle}_extend', 4.0, [0, 3, -2.5, 0, 0, 0]),
                (f'cycle_{cycle}_observe', 2.0, [0, 3, -2.5, 0, 0, 0]),
                (f'cycle_{cycle}_return', 4.0, [0, 0, 0, 0, 0, 0]),
                (f'cycle_{cycle}_pause', 3.0, [0, 0, 0, 0, 0, 0]),
            ]
    if park_only and rest_positions is None:
        raise ValueError('Parking requires the original supported rest pose')
    if rest_positions is not None:
        offset = [(rest_positions[n]-start[n])/TICKS_PER_DEG for n in JOINTS]
        if max(abs(d) for d in offset) > (5 if park_only else 3):
            raise ValueError('Recovery rest pose is too far from the inspected hold pose')
        segments += [('recover_original_rest', 6.0, offset), ('rest_settle', 2.0, offset)]
    for phase, duration, target in segments:
        # Analytical bound for cubic smoothstep: maximum derivative = 1.5.
        if max(abs(b-a) * 1.5 / duration for a, b in zip(previous, target)) > 3.01:
            raise ValueError('Trajectory speed exceeds 3 degrees/second')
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
    p.add_argument('--resume-held', action='store_true')
    p.add_argument('--rest-snapshot', type=Path)
    p.add_argument('--park-only', action='store_true')
    p.add_argument('--observe-cycles', type=int, choices=[1, 2, 3], default=0)
    p.add_argument('--start-delay', type=float, default=0)
    p.add_argument('--shoulder-wrist', action='store_true')
    a = p.parse_args()
    if not 0 <= a.start_delay <= 30:
        p.error('--start-delay must be between 0 and 30 seconds')
    snapshot = json.loads(a.snapshot.read_text(encoding='utf-8'))
    rest_snapshot = json.loads(a.rest_snapshot.read_text(encoding='utf-8')) if a.rest_snapshot else snapshot
    rest = rest_snapshot['registers']['Present_Position']
    if a.resume_held and not a.rest_snapshot:
        p.error('--resume-held requires the original supported --rest-snapshot')
    if rest_snapshot['calibration'] != snapshot['calibration']:
        p.error('Rest-pose calibration differs from current calibration')
    plan = build_plan(snapshot, rest if a.rest_snapshot else None, a.park_only, a.observe_cycles, a.shoulder_wrist)
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output/'plan.json').write_text(json.dumps({
        'empty_gripper': True, 'joint_order': JOINTS, 'observe_cycles': a.observe_cycles,
        'shoulder_wrist_profile': a.shoulder_wrist,
        'control_hz': HZ, 'planned_speed_bound_deg_s': 3,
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
              'controller_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'completed': False, 'empty_gripper': True, 'physical_ball_thrown': False,
              'operation': 'park_only' if a.park_only else ('observation_cycles' if a.observe_cycles else 'empty_hand_toss_cycle'),
              'requested_observation_cycles': a.observe_cycles,
              'shoulder_wrist_profile': a.shoulder_wrist,
              'port': snapshot['port'], 'usb_serial': snapshot['usb_serial'],
              'max_tracking_error_deg': 0.0, 'rows': 0}
    enabled, speed_changed, completed = False, False, False
    log = None
    health = {}
    start = snapshot['registers']['Present_Position']
    old_speed = rest_snapshot['registers']['Goal_Velocity']
    latest = dict(start)
    try:
        bus.connect(handshake=False)
        bus.set_baudrate(1000000)
        if bus.broadcast_ping() != {i: bus.model_number_table['sts3215'] for i in range(1, 7)}:
            raise RuntimeError('Motor chain mismatch')
        if {k: dataclasses.asdict(v) for k, v in bus.read_calibration().items()} != snapshot['calibration']:
            raise RuntimeError('Calibration changed since inspection')
        read = lambda field: bus.sync_read(field, normalize=False, num_retry=2)
        latest = read('Present_Position')
        if max(abs(latest[n]-start[n]) for n in JOINTS) > 8:
            raise RuntimeError('Rest pose changed by more than 0.71 degrees; take a new snapshot')
        torque = read('Torque_Enable')
        if a.resume_held:
            if any(torque[n] != 1 for n in ARM) or torque['gripper'] != 0:
                raise RuntimeError('Resume requires the known arm-holding / gripper-off state')
        elif any(torque.values()):
            raise RuntimeError('Expected all motors initially torque-off at the inspected supported rest pose')
        if any(read('Operating_Mode').values()):
            raise RuntimeError('Expected position mode on every motor')
        health = {k: read(k) for k in ['Status', 'Present_Temperature', 'Present_Load']}
        check_health(health)
        result['before'] = {'positions_raw': latest, **health}
        if a.start_delay:
            print(f'STARTING IN {a.start_delay:g} SECONDS. Keep clear of the arm.', flush=True)
            time.sleep(a.start_delay)
            latest = read('Present_Position')
            if max(abs(latest[n]-start[n]) for n in JOINTS) > 8:
                raise RuntimeError('Pose changed during countdown; no torque enabled')
            expected_torque = {n: (1 if a.resume_held and n in ARM else 0) for n in JOINTS}
            if read('Torque_Enable') != expected_torque:
                raise RuntimeError('Torque state changed during countdown')
            health = {k: read(k) for k in ['Status', 'Present_Temperature', 'Present_Load']}
            check_health(health)
        # Seed ALL arm goals before enabling ANY motor, avoiding stale goal=0.
        for n in ARM:
            bus.write('Goal_Velocity', n, SPEED_TICKS, normalize=False, num_retry=2)
            speed_changed = True
            bus.write('Goal_Position', n, latest[n], normalize=False, num_retry=2)
            if bus.read('Goal_Position', n, normalize=False, num_retry=2) != latest[n]:
                raise RuntimeError(f'{n}: initial goal readback mismatch')
            if bus.read('Goal_Velocity', n, normalize=False, num_retry=2) != SPEED_TICKS:
                raise RuntimeError(f'{n}: speed limit readback mismatch')
        print('STARTING:', result['operation'], '; gripper remains untouched.', flush=True)
        enabled = True  # Ensure recovery even if enabling fails halfway through.
        for n in ARM:
            bus.write('Torque_Enable', n, 1, normalize=False, num_retry=2)
        enabled_readback = read('Torque_Enable')
        result['enabled_torque_readback'] = enabled_readback
        if any(enabled_readback[n] != 1 for n in ARM) or enabled_readback['gripper'] != 0:
            raise RuntimeError('Torque-enable readback mismatch; trajectory not started')
        log = (a.output/'joint_log.csv').open('w', newline='', encoding='utf-8')
        writer = csv.writer(log)
        writer.writerow(['elapsed_s', 'planned_s', 'phase'] +
                        [f'{n}_{kind}_raw' for kind in ['goal','actual'] for n in JOINTS])
        begin = time.perf_counter()
        previous_goal = dict(latest)
        previous_phase = None
        i, tick, last_advance = 0, 0, begin
        result['feedback_wait_samples'] = 0
        while i < len(plan):
            row = plan[i]
            due = begin + tick/HZ
            tick += 1
            time.sleep(max(0, due-time.perf_counter()))
            if time.perf_counter()-due > 0.2:
                raise RuntimeError('Control deadline missed by >200 ms')
            if time.perf_counter()-begin > 120:
                raise RuntimeError('Motion exceeded 120-second wall-clock limit')
            latest = read('Present_Position')
            err = max(abs(latest[n]-previous_goal[n])/TICKS_PER_DEG for n in ARM)
            result['max_tracking_error_deg'] = max(result['max_tracking_error_deg'], err)
            if err > TRACKING_LIMIT_DEG:
                raise RuntimeError(f'Tracking error {err:.2f} degrees exceeds limit')
            for n in ARM:
                c = snapshot['calibration'][n]
                if not c['range_min'] <= latest[n] <= c['range_max']:
                    raise RuntimeError(f'{n}: measured position outside calibrated range')
            if tick % 5 == 0:
                health = {k: read(k) for k in ['Status', 'Present_Temperature', 'Present_Load']}
                check_health(health)
            advance = max(abs(row['goal'][n]-latest[n])/TICKS_PER_DEG for n in ARM) <= ADVANCE_LIMIT_DEG
            if advance:
                bus.sync_write('Goal_Position', {n: row['goal'][n] for n in ARM}, normalize=False, num_retry=2)
                previous_goal = row['goal']
                last_advance = time.perf_counter()
                i += 1
            else:
                # Hold the existing target; do not reset the servo's motion profile.
                result['feedback_wait_samples'] += 1
                if time.perf_counter()-last_advance > 5:
                    raise RuntimeError('No trajectory progress for 5 seconds; possible stall')
            writer.writerow([time.perf_counter()-begin, row['time_s'], row['phase'] if advance else 'feedback_wait'] +
                            [previous_goal[n] for n in JOINTS] + [latest[n] for n in JOINTS])
            log.flush()
            result['rows'] += 1
            if row['phase'] != previous_phase:
                print('PHASE', row['phase'], flush=True)
                previous_phase = row['phase']
        latest = read('Present_Position')
        result['return_error_deg'] = {n: (latest[n]-rest[n])/TICKS_PER_DEG for n in JOINTS}
        result['duration_s'] = time.perf_counter()-begin
        if max(abs(result['return_error_deg'][n]) for n in ARM) > 1.5:
            raise RuntimeError('Arm did not settle within 1.5 degrees of the initial rest pose')
        result['final_health'] = {k: read(k) for k in ['Status', 'Present_Temperature', 'Present_Load']}
        check_health(result['final_health'])
        completed = True
        result['completed'] = True
    except BaseException as e:
        result['error'] = f'{type(e).__name__}: {e}'
        result['last_positions_raw'] = latest
        result['last_health'] = health
        print('STOPPED', result['error'], flush=True)
    finally:
        if bus.is_connected:
            if enabled:
                # Never command an automatic return after a fault. Hold the current position.
                try:
                    latest = bus.sync_read('Present_Position', normalize=False, num_retry=2)
                    for n in ARM:
                        bus.write('Goal_Position', n, latest[n], normalize=False, num_retry=2)
                    at_rest = max(abs(latest[n]-rest[n])/TICKS_PER_DEG for n in ARM) <= 1.5
                    if completed and at_rest:
                        for n in ARM:
                            bus.write('Torque_Enable', n, 0, normalize=False, num_retry=2)
                        result['final_torque'] = bus.sync_read('Torque_Enable', normalize=False, num_retry=2)
                        if any(result['final_torque'].values()):
                            raise RuntimeError('Torque-off readback failed')
                        result['end_state'] = 'returned_to_initial_rest_and_torque_disabled'
                    else:
                        result['end_state'] = 'holding_position_torque_on_needs_onsite_attention'
                except BaseException as e:
                    result['cleanup_error'] = str(e)
                    result['end_state'] = 'connection_fault_motor_state_unconfirmed'
                    result['completed'] = False
            if speed_changed and (not enabled or result.get('end_state') == 'returned_to_initial_rest_and_torque_disabled'):
                try:
                    for n in ARM:
                        bus.write('Goal_Velocity', n, old_speed[n], normalize=False, num_retry=2)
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
