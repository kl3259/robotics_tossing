"""SO-101: read six joints, return to a taught home, and throw a preloaded ball.

Commands: read (default), teach-home, plan, run. Only run actuates the arm.
Use read --snapshot to teach a forward endpoint with the gripper open.
Pass --throw-end to plan or run the throw from home toward that endpoint.
"""

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time


JOINTS = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper')
GRIPPER = 'gripper'
SWING_JOINTS = ('shoulder_lift', 'wrist_flex')
DEG_PER_TICK = 360 / 4096
PERIOD = 0.04
TRACK_LIMIT = 3.0
ADVANCE_LIMIT = 2.7
ARRIVAL_LIMIT = 1.5
ARM_RATE = 3.0
GRIPPER_RATE = 6.0
SERVO_SPEED = 100  # Encoder steps per second, about 8.8 degrees/s.
THROW_ARM_SPEED = 650  # About 57 degrees/s, with a slower commanded trajectory.
THROW_GRIPPER_SPEED = 1200
THROW_TRACK_LIMIT = 7.0
MIN_RELEASE_SPEED = 18.0  # Projected angular speed, degrees/s.
HOME_FILE = Path(__file__).with_name('so101_home.json')


@dataclass
class Stage:
    name: str
    target: dict[str, int]
    seconds: float
    require_arrival: bool = False


@dataclass(frozen=True)
class Release:
    open_raw: int
    progress: float
    lead_seconds: float


def max_error(a, b, names=JOINTS):
    return max(abs(a[name] - b[name]) for name in names) * DEG_PER_TICK


def in_range(positions, calibration):
    if set(positions) != set(JOINTS) or set(calibration) != set(JOINTS):
        raise ValueError('Position and calibration data must include all six joints')
    for name, value in positions.items():
        lower = calibration[name]['range_min']
        upper = calibration[name]['range_max']
        if type(value) is not int or not 0 <= lower <= value <= upper <= 4095 or lower == upper:
            raise ValueError(f'{name}: position {value} is outside calibrated limits [{lower}, {upper}]')


def taught_positions(snapshot, record, label):
    if (snapshot['usb_serial'], snapshot['calibration']) != (record['usb_serial'], record['calibration']):
        raise ValueError(f'{label} belongs to a different controller or calibration; teach it again')
    positions = record['registers']['Present_Position']
    in_range(positions, snapshot['calibration'])
    return positions


def build_plan(snapshot, home_record, throw_end=None, release_open_raw=None, release_progress=0.55, gripper_lag_ms=120):
    calibration = snapshot['calibration']
    start = snapshot['registers']['Present_Position']
    home = taught_positions(snapshot, home_record, 'Home')
    in_range(start, calibration)
    if max_error(start, home, JOINTS[:-1]) > 20:
        raise ValueError('Current arm pose is more than 20 degrees from taught home; direct return is not checked for collisions')

    release = None
    if throw_end is None:
        windup = home | {'shoulder_lift': home['shoulder_lift'] + round(8 / DEG_PER_TICK),
                         'wrist_flex': home['wrist_flex'] + round(5 / DEG_PER_TICK)}
        follow = home | {'shoulder_lift': home['shoulder_lift'] - round(4 / DEG_PER_TICK),
                         'wrist_flex': home['wrist_flex'] - round(5 / DEG_PER_TICK)}
        targets = [('return_home', home, 2.0, True), ('windup', windup, 5.0, False),
                   ('forward_sweep', follow, 6.0, True), ('follow_through', follow, 2.0, False),
                   ('finish_home', home, 4.0, True)]
    else:
        end = taught_positions(snapshot, throw_end, 'Throw endpoint')
        fixed = ('shoulder_pan', 'elbow_flex', 'wrist_roll')
        if max_error(end, home, fixed) > 3:
            raise ValueError('Teach the throw endpoint by moving shoulder lift and wrist flex only')
        swing = home | {name: end[name] for name in SWING_JOINTS}
        swing_size = max_error(swing, home, SWING_JOINTS)
        shoulder_swing = max_error(swing, home, ('shoulder_lift',))
        if shoulder_swing < 12 or swing_size > 30:
            raise ValueError('Teach a shoulder sweep of at least 12 degrees; keep each moving joint within 30 degrees of home')
        if max_error(start, home, (GRIPPER,)) > ARRIVAL_LIMIT:
            raise ValueError('Start with the ball seated at the gripper position taught in home')
        opening = end[GRIPPER] if release_open_raw is None else release_open_raw
        if (opening - home[GRIPPER]) * DEG_PER_TICK < 8:
            raise ValueError('Teach an open position that clears the ball, at least 8 degrees above the grip position')
        release = Release(opening, release_progress, gripper_lag_ms / 1000)
        swing[GRIPPER] = opening
        targets = [('return_home', home, 2.0, True),
                   ('throw_sweep', swing, max(0.45, 1.5 * swing_size / 45), True),
                   ('finish_home', home | {GRIPPER: opening}, 4.0, True)]

    stages = []
    previous = start
    for name, target, minimum, arrival in targets:
        in_range(target, calibration)
        if name != 'throw_sweep':
            # Cubic smoothstep peaks at 1.5 times average speed.
            arm_time = 1.5 * max_error(previous, target, JOINTS[:-1]) / ARM_RATE
            grip_time = 1.5 * max_error(previous, target, (GRIPPER,)) / GRIPPER_RATE
            minimum = max(minimum, arm_time, grip_time)
        stages.append(Stage(name, target, math.ceil(minimum / PERIOD) * PERIOD, arrival))
        previous = target
    return stages, release


def interpolate(start, stage, progress):
    blend = progress * progress * (3 - 2 * progress)
    return {name: round(start[name] + blend * (stage.target[name] - start[name])) for name in JOINTS}


def read_register(bus, field):
    return bus.sync_read(field, normalize=False, num_retry=2)


def read_individually(bus, field):
    return {name: bus.read(field, name, normalize=False, num_retry=2) for name in JOINTS}


def write_joint(bus, field, name, value):
    bus.write(field, name, value, normalize=False, num_retry=2)


def check_health(bus):
    status = read_register(bus, 'Status')
    temperature = read_register(bus, 'Present_Temperature')
    load = read_register(bus, 'Present_Load')
    for name in JOINTS:
        load_limit = 400 if name == GRIPPER else 650
        if status[name] or temperature[name] >= 45 or abs(load[name]) > load_limit:
            raise RuntimeError(f'{name}: status={status[name]}, temp={temperature[name]} C, load={load[name]}')


def capture(bus, port, usb_serial):
    return {
        'port': port,
        'usb_serial': usb_serial,
        'calibration': {name: asdict(value) for name, value in bus.read_calibration().items()},
        'registers': {field: read_individually(bus, field) for field in ('Present_Position', 'Torque_Enable')},
    }


def print_positions(snapshot):
    for index, name in enumerate(JOINTS, start=1):
        raw = snapshot['registers']['Present_Position'][name]
        torque = snapshot['registers']['Torque_Enable'][name]
        print(f'{index} {name:15} raw={raw:4d}  encoder_deg={(raw - 2047.5) * DEG_PER_TICK:+7.2f}  torque={torque}')


def set_swing_speed(bus, arm_speed, gripper_speed):
    speeds = dict.fromkeys(SWING_JOINTS, arm_speed) | {GRIPPER: gripper_speed}
    for name, speed in speeds.items():
        write_joint(bus, 'Goal_Velocity', name, speed)
        if bus.read('Goal_Velocity', name, normalize=False, num_retry=2) != speed:
            raise RuntimeError(f'{name}: speed limit readback failed')


def execute_throw_sweep(bus, calibration, origin, stage, release, writer, begin):
    """Stream the forward swing and send one opening target from fresh feedback."""
    delta = {name: stage.target[name] - origin[name] for name in SWING_JOINTS}
    length_squared = sum(value * value for value in delta.values())
    swing_length_deg = math.sqrt(length_squared) * DEG_PER_TICK
    count = round(stage.seconds / PERIOD)
    next_sample = previous_time = time.monotonic()
    deadline = previous_time + stage.seconds + 0.7
    previous_progress = 0.0
    last_goal = origin
    release_sent = False
    tick = 1
    while tick <= count:
        time.sleep(max(0, next_sample - time.monotonic()))
        actual = read_register(bus, 'Present_Position')
        sampled_at = time.monotonic()
        next_sample = sampled_at + PERIOD
        if sampled_at > deadline or sampled_at - previous_time > 0.12:
            raise RuntimeError('Throw interrupted: swing feedback arrived too late')
        in_range(actual, calibration)
        check_health(bus)
        if max_error(actual, last_goal, JOINTS[:-1]) > THROW_TRACK_LIMIT:
            raise RuntimeError('Throw interrupted: arm is not tracking its swing target')
        if not release_sent and max_error(actual, origin, (GRIPPER,)) > ARRIVAL_LIMIT:
            raise RuntimeError('Throw interrupted: gripper moved before release')

        progress = sum((actual[name] - origin[name]) * step for name, step in delta.items()) / length_squared
        cross_track = max(abs(actual[name] - origin[name] - progress * step) for name, step in delta.items()) * DEG_PER_TICK
        elapsed = sampled_at - previous_time
        progress_rate = (progress - previous_progress) / elapsed if elapsed >= 0.01 else 0.0
        previous_progress, previous_time = progress, sampled_at
        speed = progress_rate * swing_length_deg
        if not release_sent and progress > min(0.84, release.progress + 0.08):
            raise RuntimeError('Missed release window; gripper remains closed')

        next_goal = interpolate(origin, stage, tick / count)
        next_goal[GRIPPER] = last_goal[GRIPPER]
        advanced = max_error(next_goal, actual, JOINTS[:-1]) <= THROW_TRACK_LIMIT - 0.5
        if not advanced:
            next_goal = last_goal.copy()
        predicted_progress = progress + min(0.25, max(0.0, progress_rate) * release.lead_seconds)
        trigger = (not release_sent and advanced and cross_track <= TRACK_LIMIT and speed >= MIN_RELEASE_SPEED and
                   progress >= max(0.15, release.progress - 0.25) and predicted_progress >= release.progress)
        command_time = sampled_at
        if trigger:
            if time.monotonic() - sampled_at > 0.08:
                raise RuntimeError('Throw interrupted: release sample became stale')
            next_goal[GRIPPER] = release.open_raw
        if next_goal != last_goal:
            # Include the opening command in the same packet as the next arm setpoint.
            command_time = time.monotonic()
            bus.sync_write('Goal_Position', next_goal, normalize=False, num_retry=0)
            last_goal = next_goal
        if trigger:
            release_sent = True
            print(f'Opening commanded at {progress:.1%} measured progress, {speed:.1f} deg/s.', flush=True)
        writer.writerow([round((command_time if trigger else sampled_at) - begin, 4), stage.name, int(advanced), int(trigger),
                         round(progress, 4), round(speed, 2),
                         *(last_goal[name] for name in JOINTS), *(actual[name] for name in JOINTS)])
        if advanced:
            tick += 1
    if not release_sent:
        raise RuntimeError('Swing ended without valid release feedback; gripper remains closed')
    return last_goal


def motion_cycle(bus, snapshot, stages, log_path, release_torque, release):
    calibration = snapshot['calibration']
    start = snapshot['registers']['Present_Position']
    original_torque = snapshot['registers']['Torque_Enable']
    if len(set(original_torque.values())) != 1 or set(original_torque.values()) - {0, 1}:
        raise RuntimeError(f'Unexpected torque state: {original_torque}. Resolve it on site before running.')
    if any(read_individually(bus, 'Operating_Mode').values()):
        raise RuntimeError('Every joint must already be in position mode')
    if bus.read('Torque_Limit', GRIPPER, normalize=False, num_retry=2) > 500:
        raise RuntimeError('Gripper torque limit exceeds the 50% SO-101 setting')
    check_health(bus)
    print('Motion starts in 8 seconds. Keep the arm and gripper area clear.', flush=True)
    time.sleep(8)
    if (max_error(start, read_individually(bus, 'Present_Position')) > 0.5 or
            read_individually(bus, 'Torque_Enable') != original_torque):
        raise RuntimeError('Pose or torque state changed during the countdown')
    check_health(bus)
    previous_speed = read_individually(bus, 'Goal_Velocity')
    speed_touched = []
    # Seed each goal at the live position before enabling torque.
    actual = read_individually(bus, 'Present_Position')
    if max_error(start, actual) > 0.5:
        raise RuntimeError('Pose changed before setup')
    in_range(actual, calibration)
    with log_path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['time_s', 'stage', 'advanced', 'release_command', 'swing_progress', 'swing_speed_deg_s'] +
                        [f'{name}_{kind}_raw' for kind in ('goal', 'actual') for name in JOINTS])
        may_hold = bool(original_torque[JOINTS[0]])
        throw_speed_active = False
        last_goal = actual
        try:
            for name in JOINTS:
                speed_touched.append(name)
                write_joint(bus, 'Goal_Velocity', name, SERVO_SPEED)
                write_joint(bus, 'Goal_Position', name, actual[name])
            if read_individually(bus, 'Goal_Position') != actual:
                raise RuntimeError('Initial position target readback failed')
            if set(read_individually(bus, 'Goal_Velocity').values()) != {SERVO_SPEED}:
                raise RuntimeError('Servo speed limit readback failed')
            if not may_hold:
                # A failed write response can still mean a motor enabled.
                may_hold = True
                for name in JOINTS:
                    write_joint(bus, 'Torque_Enable', name, 1)
            if set(read_individually(bus, 'Torque_Enable').values()) != {1}:
                raise RuntimeError('Torque enable readback failed')

            begin = time.monotonic()
            for stage in stages:
                print(f'{stage.name}: {stage.seconds:.1f}s planned', flush=True)
                if stage.name == 'throw_sweep':
                    check_health(bus)
                    throw_speed_active = True
                    set_swing_speed(bus, THROW_ARM_SPEED, THROW_GRIPPER_SPEED)
                    last_goal = execute_throw_sweep(bus, calibration, last_goal, stage, release, writer, begin)
                    stream.flush()
                    wait_for_arrival(bus, calibration, stage, last_goal, opening=True)
                    print('Open position verified by the gripper encoder.', flush=True)
                    set_swing_speed(bus, SERVO_SPEED, SERVO_SPEED)
                    throw_speed_active = False
                    continue
                count = round(stage.seconds / PERIOD)
                origin = last_goal
                tick = 1
                last_progress = time.monotonic()
                next_sample = last_progress + PERIOD
                stage_deadline = next_sample + stage.seconds + 30
                while tick <= count:
                    now = time.monotonic()
                    if now > stage_deadline:
                        raise RuntimeError(f'{stage.name}: exceeded motion stage time limit')
                    time.sleep(max(0, next_sample - now))
                    next_sample = time.monotonic() + PERIOD
                    actual = read_register(bus, 'Present_Position')
                    in_range(actual, calibration)
                    if max_error(actual, last_goal) > TRACK_LIMIT:
                        raise RuntimeError(f'{stage.name}: tracking error exceeded {TRACK_LIMIT:g} degrees')
                    check_health(bus)
                    goal = interpolate(origin, stage, tick / count)
                    advanced = goal == last_goal or max_error(goal, actual) <= ADVANCE_LIMIT
                    if advanced:
                        if goal != last_goal:
                            bus.sync_write('Goal_Position', goal, normalize=False, num_retry=2)
                            last_goal = goal
                        tick += 1
                        last_progress = time.monotonic()
                    writer.writerow([round(time.monotonic() - begin, 4), stage.name, int(advanced), 0, '', '',
                                     *(last_goal[name] for name in JOINTS), *(actual[name] for name in JOINTS)])
                    stream.flush()
                    if time.monotonic() - last_progress > 5:
                        lagged = max(JOINTS, key=lambda name: abs(goal[name] - actual[name]))
                        raise RuntimeError(f'{stage.name}: no progress for 5 seconds (largest lag: {lagged})')
                if stage.require_arrival:
                    wait_for_arrival(bus, calibration, stage, last_goal)
                if stage.name == 'return_home':
                    print('Home verified at all six joints.', flush=True)

            if release_torque:
                for name in JOINTS:
                    write_joint(bus, 'Torque_Enable', name, 0)
                if any(read_individually(bus, 'Torque_Enable').values()):
                    raise RuntimeError('Torque-off readback failed')
                may_hold = False
            print('Cycle complete. Torque:', read_individually(bus, 'Torque_Enable'), flush=True)
        except (Exception, KeyboardInterrupt):
            if may_hold:
                try:
                    actual = read_individually(bus, 'Present_Position')
                    in_range(actual, calibration)
                    bus.sync_write('Goal_Position', actual, normalize=False, num_retry=2)
                    print('Motion stopped. Current position requested as hold target; check the arm on site.', file=sys.stderr)
                except Exception as stop_error:
                    print(f'Motor hold state could not be verified: {stop_error}', file=sys.stderr)
            raise
        finally:
            # Keep the reduced speed on a fault or while the arm is holding.
            if throw_speed_active:
                try:
                    set_swing_speed(bus, SERVO_SPEED, SERVO_SPEED)
                except Exception as speed_error:
                    print(f'Slow speed limit could not be restored: {speed_error}', file=sys.stderr)
            if not may_hold:
                for name in speed_touched:
                    write_joint(bus, 'Goal_Velocity', name, previous_speed[name])


def wait_for_arrival(bus, calibration, stage, last_goal, opening=False):
    deadline = time.monotonic() + 3
    settled_at = None
    while time.monotonic() < deadline:
        actual = read_individually(bus, 'Present_Position')
        in_range(actual, calibration)
        check_health(bus)
        names = JOINTS[:-1] if opening else JOINTS
        track_limit = THROW_TRACK_LIMIT if opening else TRACK_LIMIT
        if max_error(actual, last_goal, names) > track_limit:
            break
        if max_error(actual, stage.target) <= ARRIVAL_LIMIT:
            settled_at = settled_at or time.monotonic()
            if time.monotonic() - settled_at >= 0.3:
                return
        else:
            settled_at = None
        time.sleep(0.1)
    raise RuntimeError(f'{stage.name}: all six joints failed to settle within {ARRIVAL_LIMIT:g} degrees')


def open_bus(port, usb_serial):
    from serial.tools.list_ports import comports
    from lerobot.motors import Motor, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus

    if not any(entry.device.casefold() == port.casefold() and entry.serial_number == usb_serial for entry in comports()):
        raise RuntimeError(f'Expected USB controller ({usb_serial}) is not on {port}')
    motors = {name: Motor(index, 'sts3215', MotorNormMode.DEGREES)
              for index, name in enumerate(JOINTS, start=1)}
    return FeetechMotorsBus(port, motors)


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as output:
        json.dump(data, output, indent=2)
        output.write('\n')
    print(f'Saved {path.resolve()}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('read', 'teach-home', 'plan', 'run'), nargs='?', default='read')
    parser.add_argument('--port', default='COM3')
    parser.add_argument('--usb-serial', default='5A68012990')
    parser.add_argument('--home', type=Path, default=HOME_FILE, help='taught home JSON file')
    parser.add_argument('--snapshot', type=Path, help='read: save pose to this file; plan: use this pose offline')
    parser.add_argument('--throw-end', type=Path, help='forward endpoint snapshot, with gripper open')
    parser.add_argument('--release-open-raw', type=int, help='override the measured opening in --throw-end')
    parser.add_argument('--release-phase', type=float, help='intended separation progress, default 0.55')
    parser.add_argument('--gripper-lag-ms', type=int, help='estimated delay between opening command and ball separation, default 120')
    parser.add_argument('--disable-torque-at-end', action='store_true', help='only if home mechanically supports the arm')
    parser.add_argument('--log', type=Path, help='CSV output path for run')
    args = parser.parse_args()
    if args.snapshot and args.command not in ('read', 'plan'):
        parser.error('--snapshot is only valid with read or plan')
    if args.throw_end and args.command not in ('plan', 'run'):
        parser.error('--throw-end is only valid with plan or run')
    if any(value is not None for value in (args.release_open_raw, args.release_phase, args.gripper_lag_ms)) and not args.throw_end:
        parser.error('Release options require --throw-end')
    phase = 0.55 if args.release_phase is None else args.release_phase
    lag_ms = 120 if args.gripper_lag_ms is None else args.gripper_lag_ms
    if not 0.40 <= phase <= 0.70 or not 0 <= lag_ms <= 250:
        parser.error('--release-phase must be 0.40 to 0.70; --gripper-lag-ms must be 0 to 250')
    if (args.disable_torque_at_end or args.log) and args.command != 'run':
        parser.error('--disable-torque-at-end and --log are only valid with run')

    bus = None
    try:
        home = json.loads(args.home.read_text(encoding='utf-8')) if args.command in ('plan', 'run') else None
        throw_end = json.loads(args.throw_end.read_text(encoding='utf-8')) if args.throw_end else None
        if args.command == 'plan' and args.snapshot:
            snapshot = json.loads(args.snapshot.read_text(encoding='utf-8'))
        else:
            bus = open_bus(args.port, args.usb_serial)
            bus.connect(handshake=False)
            bus.set_baudrate(1_000_000)
            expected = {index: bus.model_number_table['sts3215'] for index in range(1, 7)}
            if bus.broadcast_ping() != expected:
                raise RuntimeError('Expected six STS3215 motor IDs (1 to 6)')
            snapshot = capture(bus, args.port, args.usb_serial)
        print_positions(snapshot)
        if args.command == 'read' and args.snapshot:
            save_json(args.snapshot, snapshot)
        if args.command == 'teach-home':
            in_range(snapshot['registers']['Present_Position'], snapshot['calibration'])
            save_json(args.home, snapshot)
        if args.command in ('plan', 'run'):
            stages, release = build_plan(snapshot, home, throw_end, args.release_open_raw, phase, lag_ms)
            print(json.dumps({'stages': [asdict(stage) for stage in stages],
                              'release': asdict(release) if release else None}, indent=2), flush=True)
        if args.command == 'run':
            stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            log_path = args.log or Path(__file__).with_name(f'so101_toss_{stamp}.csv')
            log_path.parent.mkdir(parents=True, exist_ok=True)
            print(f'Joint log: {log_path.resolve()}', flush=True)
            motion_cycle(bus, snapshot, stages, log_path, args.disable_torque_at_end, release)
        return 0
    except KeyboardInterrupt:
        print('Interrupted.', file=sys.stderr)
        return 130
    except (OSError, RuntimeError, ValueError, KeyError, ImportError) as error:
        print(f'Stopped: {error}', file=sys.stderr)
        return 1
    finally:
        if bus is not None and bus.is_connected:
            bus.disconnect(disable_torque=False)


if __name__ == '__main__':
    raise SystemExit(main())
