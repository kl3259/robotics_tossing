#!/usr/bin/env python3
"""SO-101 teach and replay: record a hand-guided throw, check it offline, play it back.

Commands
  auto     Guided pipeline: release torque -> record -> check -> replay at rising speeds.
  record   Torque must be off. Move the arm by hand; joints are sampled at 50 Hz.
  check    Offline only: trim, smooth and speed-check a recording. No hardware access.
  replay   Move slowly to the recording's first pose, play it back, then return slowly.
  release  Turn torque off on all six motors after you support the arm.

Safety model
  * Replay only visits poses you demonstrated (smoothed), plus slow straight-line
    approach/return moves between the current pose and the recording's start pose.
  * Every pose is also checked against the calibration stored in the motors, and the
    recording must come from the same USB controller and calibration.
  * Joint speed is capped (default 90 deg/s); the arm must track every target, and
    temperature/load/status are checked during motion. Any fault holds the current pose.
  * Torque stays ON after replay so the arm does not fall. Use `release` to turn it off.
"""

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import threading
import time

import numpy as np

from so101_home_and_toss import (
    DEG_PER_TICK, GRIPPER, JOINTS, SERVO_SPEED, TRACK_LIMIT, capture, in_range,
    max_error, open_bus, print_positions, read_individually, read_register, save_json, write_joint,
)

HERE = Path(__file__).resolve().parent
DEFAULT_PORT = '/dev/cu.usbmodem5A680129901'
DEFAULT_SERIAL = '5A68012990'

ARM = JOINTS[:-1]
G = JOINTS.index(GRIPPER)
TICKS_PER_DEG = 1 / DEG_PER_TICK
PERIOD = 0.02                 # 50 Hz recording and replay
MAX_RECORD_SECONDS = 30.0
IDLE_DEG = 0.5                # still segments at both ends are trimmed below this motion
PAD_SECONDS = 0.2             # stillness kept before and after the motion
SMOOTH_SAMPLES = 5            # moving-average window (odd), removes hand jitter
DEFAULT_MAX_ARM_SPEED = 90.0  # deg/s after speed scaling
HARD_MAX_ARM_SPEED = 240.0
MAX_GRIPPER_SPEED = 120.0
RELEASE_GRIPPER_SPEED = 100.0  # deg/s of an injected release opening, at full speed
SLOW_RATE = 4.0               # deg/s average for approach and return (smoothstep peaks at 1.5x)
MIN_MOVE_SECONDS = 1.0
MAX_START_OFFSET = 25.0       # deg: current pose must be this close to the recording start
ARRIVAL_ARM = 2.0
ARRIVAL_GRIPPER = 4.0
FINAL_SETTLE_ARM = 3.0
ADVANCE_LIMIT = 2.5           # deg: slow moves wait for the arm when it lags more than this
SLOW_TRACK_LIMIT = 4.0        # deg: slow moves stop if a joint is pushed this far from its held goal
NO_PROGRESS_SECONDS = 5.0     # slow moves stop if the arm cannot catch up for this long
# LeRobot sets P=16 (less jitter in teleoperation). Under gravity that leaves the elbow ~3 deg
# behind its goal before it can lift the forearm, so replay uses the Feetech factory value.
ARM_P_COEFFICIENT = 32
TRACK_BASE = 5.0              # deg tracking error allowed at low speed during replay (gravity sag, P=16)
TRACK_LAG = 0.12              # s: extra error allowed per deg/s of commanded speed
GRIPPER_TRACK = 25.0          # the gripper may legitimately be blocked by the ball
HEALTH_EVERY = 5              # health check every N control ticks
LATE_LIMIT = 0.1              # s: a control-loop gap longer than this stops the replay
SPEED_STEPS = (0.25, 0.5, 1.0)


# ---------------------------------------------------------------- hardware helpers

def connect(port, usb_serial):
    bus = open_bus(port, usb_serial)
    bus.connect(handshake=False)
    bus.set_baudrate(1_000_000)
    expected = {index: bus.model_number_table['sts3215'] for index in range(1, 7)}
    if bus.broadcast_ping() != expected:
        raise RuntimeError('Expected six STS3215 motor IDs (1 to 6)')
    return bus


def torque_on(bus):
    return any(read_individually(bus, 'Torque_Enable').values())


def release_torque(bus, confirm=True):
    if not torque_on(bus):
        print('Torque is already off.', flush=True)
        return
    if confirm:
        answer = input('Support the arm with your hand, then type off and press Enter: ')
        if answer.strip().lower() != 'off':
            print('Torque left ON.', flush=True)
            return
    for name in JOINTS:
        write_joint(bus, 'Torque_Enable', name, 0)
    if torque_on(bus):
        raise RuntimeError('Torque-off readback failed')
    print('Torque is OFF on all six motors. The arm can be moved by hand.', flush=True)


def set_speeds(bus, arm_ticks, gripper_ticks):
    speeds = dict.fromkeys(ARM, arm_ticks) | {GRIPPER: gripper_ticks}
    for name, value in speeds.items():
        write_joint(bus, 'Goal_Velocity', name, value)
    if read_individually(bus, 'Goal_Velocity') != speeds:
        raise RuntimeError('Speed limit readback failed')


HEALTH_FIELDS = ('Status', 'Present_Temperature', 'Present_Load')
MAX_TEMPERATURE = 45     # deg C, same limit as so101_home_and_toss.py
ARM_LOAD_LIMIT = 650     # of 1000; a stall/collision detector for ordinary moves
GRIPPER_LOAD_LIMIT = 400
# A fast throw needs short torque bursts above ARM_LOAD_LIMIT to accelerate (the elbow reached
# 668 at the start of a 50% swing). Plans may allow bursts up to 'burst_load_limit' as long as
# no joint stays above ARM_LOAD_LIMIT for longer than this; the servos' own overload protection
# (Overload_Torque 80%, Protection_Time 200 = 2 s) acts much later.
BURST_SECONDS = 0.4


def unhealthy(name, status, temperature, load, arm_limit=ARM_LOAD_LIMIT):
    limit = GRIPPER_LOAD_LIMIT if name == GRIPPER else arm_limit
    return bool(status) or temperature >= MAX_TEMPERATURE or abs(load) > limit


def check_health(bus, arm_limit=ARM_LOAD_LIMIT):
    """Stop on a fault that is confirmed by two individual re-reads; return the loads read.

    A single corrupted reply during fast replay once reported 59 C on a motor that read
    34 C a minute later; real temperature, load and status faults persist across re-reads.
    """
    values = {field: read_register(bus, field) for field in HEALTH_FIELDS}
    for name in JOINTS:
        first = [values[field][name] for field in HEALTH_FIELDS]
        if not unhealthy(name, *first, arm_limit=arm_limit):
            continue
        rereads = [[bus.read(field, name, normalize=False, num_retry=2) for field in HEALTH_FIELDS]
                   for _ in range(2)]
        if all(unhealthy(name, *reading, arm_limit=arm_limit) for reading in rereads):
            status, temperature, load = rereads[-1]
            raise RuntimeError(f'{name}: status={status}, temp={temperature} C, load={load}')
        print(f'Ignored an unconfirmed health reading on {name}: status/temp/load {first}, '
              f're-read {rereads}', file=sys.stderr, flush=True)
    return values['Present_Load']


def set_arm_gain(bus):
    """Set the arm joints' position P gain; call only after Goal_Position equals the pose."""
    changed = [name for name, value in read_individually(bus, 'P_Coefficient').items()
               if name in ARM and value != ARM_P_COEFFICIENT]
    for name in changed:
        write_joint(bus, 'P_Coefficient', name, ARM_P_COEFFICIENT)
    gains = read_individually(bus, 'P_Coefficient')
    if any(gains[name] != ARM_P_COEFFICIENT for name in ARM):
        raise RuntimeError(f'P gain readback failed: {gains}')
    if changed:
        print(f'Position gain P set to {ARM_P_COEFFICIENT} on {", ".join(changed)} (LeRobot uses 16).', flush=True)


def hold_here(bus, calibration):
    actual = read_individually(bus, 'Present_Position')
    in_range(actual, calibration)
    bus.sync_write('Goal_Position', actual, normalize=False, num_retry=2)


# ---------------------------------------------------------------- recording

def record(bus, port, usb_serial, stop=None):
    """Sample Present_Position with torque off until `stop` is set (Enter by default)."""
    snapshot = capture(bus, port, usb_serial)
    if any(snapshot['registers']['Torque_Enable'].values()):
        raise RuntimeError('Torque is on. Run the release command first.')
    print_positions(snapshot)
    if stop is None:
        input('\nHold the arm at the throw START pose (gripper closed on the ball), '
              'then press Enter to START recording...')
        stop = threading.Event()
        threading.Thread(target=lambda: (input(), stop.set()), daemon=True).start()
        print('Recording. Perform the throw by hand, then press Enter to STOP.', flush=True)
    times, rows = [], []
    begin = next_sample = time.monotonic()
    while not stop.is_set():
        if time.monotonic() - begin > MAX_RECORD_SECONDS:
            print(f'Reached {MAX_RECORD_SECONDS:g} s; recording stopped.', flush=True)
            break
        next_sample += PERIOD
        delay = next_sample - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        else:  # fell behind: restart the schedule instead of sampling in a burst
            next_sample = time.monotonic()
        positions = read_register(bus, 'Present_Position')
        times.append(round(time.monotonic() - begin, 4))
        rows.append([positions[name] for name in JOINTS])
    if len(rows) < 10:
        raise RuntimeError('Recording is too short')
    print(f'Recorded {len(rows)} samples over {times[-1]:.2f} s.', flush=True)
    return {
        'format': 'so101-teach-v1',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'port': port,
        'usb_serial': usb_serial,
        'calibration': snapshot['calibration'],
        'joints': list(JOINTS),
        't': times,
        'positions': rows,
    }


def default_recording_path():
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    return HERE / 'recordings' / f'throw_{stamp}.json'


# ---------------------------------------------------------------- offline processing

def process(recording, release_progress=None, release_open_raw=None):
    """Trim stillness, resample to PERIOD, smooth, optionally inject a gripper release."""
    if recording.get('joints') != list(JOINTS):
        raise ValueError('Recording joint order does not match this script')
    t = np.asarray(recording['t'], dtype=float)
    p = np.asarray(recording['positions'], dtype=float)
    keep = np.r_[True, np.diff(t) > 0]  # drop samples whose rounded timestamp repeats
    t, p = t[keep], p[keep]
    if len(t) < 10:
        raise ValueError('Recording has too few distinct samples')
    moved_from_start = np.abs(p - p[0]).max(axis=1) * DEG_PER_TICK
    moved_from_end = np.abs(p - p[-1]).max(axis=1) * DEG_PER_TICK
    if not np.any(moved_from_start > IDLE_DEG):
        raise ValueError('No motion found in the recording')
    first = int(np.flatnonzero(moved_from_start > IDLE_DEG)[0])
    last = int(np.flatnonzero(moved_from_end > IDLE_DEG)[-1])
    pad = round(PAD_SECONDS / float(np.median(np.diff(t))))
    i0, i1 = max(0, first - pad), min(len(t) - 1, last + pad)
    t, p = t[i0:i1 + 1] - t[i0], p[i0:i1 + 1]

    grid = np.arange(0.0, t[-1] + 1e-9, PERIOD)
    resampled = np.column_stack([np.interp(grid, t, p[:, j]) for j in range(len(JOINTS))])
    half = SMOOTH_SAMPLES // 2
    kernel = np.ones(SMOOTH_SAMPLES) / SMOOTH_SAMPLES
    path = np.column_stack([np.convolve(np.pad(resampled[:, j], half, mode='edge'), kernel, mode='valid')
                            for j in range(len(JOINTS))])

    if release_progress is not None:
        if not 0.1 <= release_progress <= 0.95:
            raise ValueError('--release-progress must be between 0.1 and 0.95')
        grip = path[0, G]
        opening = float(path[:, G].max() if release_open_raw is None else release_open_raw)
        if (opening - grip) * DEG_PER_TICK < 8:
            raise ValueError('Release opening must be at least 8 degrees above the start grip '
                             '(open the gripper during the demo, or pass --release-open-raw)')
        ramp = 1.5 * (opening - grip) * DEG_PER_TICK / RELEASE_GRIPPER_SPEED  # smoothstep peaks at 1.5x mean
        u = np.clip((grid - release_progress * grid[-1]) / ramp, 0.0, 1.0)
        path[:, G] = grip + (opening - grip) * u * u * (3 - 2 * u)

    velocity = np.gradient(path, PERIOD, axis=0) * DEG_PER_TICK  # deg/s in recorded time
    return {'t': grid, 'path': path, 'velocity': velocity, 'raw_seconds': float(recording['t'][-1])}


def make_plan(recording, speed, max_arm_speed=DEFAULT_MAX_ARM_SPEED, release_progress=None,
              release_open_raw=None, verbose=True, enforce_speed=True, burst_load_limit=None):
    if not 0 < speed <= 1:
        raise ValueError('Speed factor must be in (0, 1]')
    if not 0 < max_arm_speed <= HARD_MAX_ARM_SPEED:
        raise ValueError(f'--max-arm-speed must be in (0, {HARD_MAX_ARM_SPEED:g}]')
    data = process(recording, release_progress, release_open_raw)
    grid, path, velocity = data['t'], data['path'], data['velocity']
    peak = np.abs(velocity).max(axis=0)
    arm_peak = float(peak[:len(ARM)].max())
    fastest = ARM[int(peak[:len(ARM)].argmax())]
    limits = [1.0, max_arm_speed / arm_peak if arm_peak > 0 else 1.0]
    if peak[G] > 0:
        limits.append(MAX_GRIPPER_SPEED / float(peak[G]))
    max_factor = min(limits)

    duration = grid[-1] / speed
    count = math.ceil(duration / PERIOD) + 1
    replay_time = np.minimum(np.arange(count) * PERIOD * speed, grid[-1])
    targets, commanded = [], []
    for when in replay_time:
        targets.append({name: int(round(np.interp(when, grid, path[:, j]))) for j, name in enumerate(JOINTS)})
        commanded.append([float(np.interp(when, grid, velocity[:, j])) * speed for j in range(len(JOINTS))])
    for target in targets:
        in_range(target, recording['calibration'])

    if verbose:
        print(f'\nMotion: {grid[-1]:.2f} s after trimming (raw recording {data["raw_seconds"]:.2f} s). '
              f'Replay at {speed:.0%} speed takes {duration:.2f} s.')
        print(f'{"joint":14} {"start":>6} {"min":>6} {"max":>6} {"motion_deg":>11} {"peak_deg/s":>11}')
        for j, name in enumerate(JOINTS):
            column = path[:, j]
            print(f'{name:14} {int(round(column[0])):6d} {int(round(column.min())):6d} {int(round(column.max())):6d} '
                  f'{(column.max() - column.min()) * DEG_PER_TICK:11.1f} {peak[j]:11.1f}')
        print(f'Fastest arm joint: {fastest} at {arm_peak:.0f} deg/s (full speed). '
              f'Cap {max_arm_speed:g} deg/s -> highest allowed speed factor {max_factor:.2f}.')
        if release_progress is not None:
            print(f'Gripper release injected at {release_progress:.0%} of the motion.')
    if enforce_speed and speed > max_factor + 1e-9:
        raise ValueError(f'Speed factor {speed:g} is too fast for this recording; use at most {max_factor:.2f}')

    # 3000 ticks/s ~ 264 deg/s; 2400 (~211 deg/s) would cap a 206 deg/s swing with no margin.
    arm_ticks = min(3000, max(SERVO_SPEED, math.ceil(arm_peak * speed * TICKS_PER_DEG * 1.5) + 50))
    gripper_ticks = min(1500, max(SERVO_SPEED, math.ceil(float(peak[G]) * speed * TICKS_PER_DEG * 1.5) + 50))
    return {'targets': targets, 'commanded': commanded, 'speed': speed, 'max_factor': max_factor,
            'arm_ticks': arm_ticks, 'gripper_ticks': gripper_ticks, 'burst_load_limit': burst_load_limit}


# ---------------------------------------------------------------- replay

def write_row(writer, begin, phase, goal, actual):
    writer.writerow([round(time.monotonic() - begin, 4), phase,
                     *(goal[name] for name in JOINTS), *(actual[name] for name in JOINTS)])


def move_slow(bus, calibration, origin, target, phase, writer, begin, rate=None):
    """Smoothstep move at `rate` deg/s average (default SLOW_RATE) that waits for lagging joints.

    Above the default rate, both the wait threshold and the abort threshold grow with the peak
    speed by TRACK_LAG (the same lag allowance as replay), so normal servo lag is not a fault.
    """
    rate = rate or SLOW_RATE
    extra = TRACK_LAG * max(0.0, 1.5 * (rate - SLOW_RATE))
    advance_limit, track_limit = ADVANCE_LIMIT + extra, SLOW_TRACK_LIMIT + extra
    seconds = max(MIN_MOVE_SECONDS, 1.5 * max_error(origin, target, ARM) / rate,
                  1.5 * max_error(origin, target, (GRIPPER,)) / (2 * rate))
    count = math.ceil(seconds / PERIOD)
    print(f'{phase}: {seconds:.1f} s planned (waits for slow joints)', flush=True)
    last = dict(origin)
    next_sample = last_progress = time.monotonic()
    tick = loops = 0
    while tick < count:
        next_sample += PERIOD
        time.sleep(max(0.0, next_sample - time.monotonic()))
        loops += 1
        actual = read_register(bus, 'Present_Position')
        in_range(actual, calibration)
        # Abort only if a joint is pushed away from its held goal (collision, stall under load).
        if max_error(actual, last, ARM) > track_limit:
            raise RuntimeError(f'{phase}: tracking error exceeded {track_limit:.1f} degrees')
        if loops % HEALTH_EVERY == 0:
            check_health(bus)
        u = (tick + 1) / count
        blend = u * u * (3 - 2 * u)
        goal = {name: round(origin[name] + blend * (target[name] - origin[name])) for name in JOINTS}
        in_range(goal, calibration)
        # Advance only while the arm keeps up; otherwise hold the goal and let it catch up.
        if max_error(goal, actual, ARM) <= advance_limit:
            bus.sync_write('Goal_Position', goal, normalize=False, num_retry=2)
            last = goal
            tick += 1
            last_progress = time.monotonic()
        elif time.monotonic() - last_progress > NO_PROGRESS_SECONDS:
            lagging = max(ARM, key=lambda name: abs(actual[name] - goal[name]))
            lag = abs(actual[lagging] - goal[lagging]) * DEG_PER_TICK
            raise RuntimeError(f'{phase}: no progress for {NO_PROGRESS_SECONDS:g} s '
                               f'(largest lag: {lagging}, {lag:.1f} deg behind)')
        write_row(writer, begin, phase, last, actual)
    return last


def settle(bus, calibration, target, phase, arm_tolerance, gripper_tolerance, timeout=3.0,
           arm_limit=ARM_LOAD_LIMIT):
    deadline = time.monotonic() + timeout
    settled_at = None
    while time.monotonic() < deadline:
        actual = read_register(bus, 'Present_Position')
        in_range(actual, calibration)
        check_health(bus, arm_limit=arm_limit)
        if (max_error(actual, target, ARM) <= arm_tolerance and
                max_error(actual, target, (GRIPPER,)) <= gripper_tolerance):
            settled_at = settled_at or time.monotonic()
            if time.monotonic() - settled_at >= 0.3:
                return
        else:
            settled_at = None
        time.sleep(0.05)
    raise RuntimeError(f'{phase}: joints did not settle (arm {arm_tolerance:g} deg, gripper {gripper_tolerance:g} deg). '
                       'If the gripper holds a ball, record the demo with the ball in the gripper.')


def stream(bus, calibration, plan, writer, begin):
    targets, commanded = plan['targets'], plan['commanded']
    burst_limit = plan.get('burst_load_limit')
    last_index = len(targets) - 1
    last = targets[0]
    start = previous = time.monotonic()
    next_sample = start
    peak_load = dict.fromkeys(ARM, 0)
    above_since = {}
    while True:
        next_sample += PERIOD
        time.sleep(max(0.0, next_sample - time.monotonic()))
        now = time.monotonic()
        if now - previous > LATE_LIMIT:
            raise RuntimeError('Replay loop stalled; stopped for safety')
        previous = now
        actual = read_register(bus, 'Present_Position')
        in_range(actual, calibration)
        index = min(last_index, int((now - start) / PERIOD) + 1)
        speeds = commanded[max(0, index - 1)]
        for j, name in enumerate(ARM):
            limit = TRACK_BASE + TRACK_LAG * abs(speeds[j])
            error = abs(actual[name] - last[name]) * DEG_PER_TICK
            if error > limit:
                raise RuntimeError(f'Replay: {name} lagged {error:.1f} deg (limit {limit:.1f}); stopped')
        if abs(actual[GRIPPER] - last[GRIPPER]) * DEG_PER_TICK > GRIPPER_TRACK:
            raise RuntimeError('Replay: gripper is not following; stopped')
        if index % HEALTH_EVERY == 0:
            loads = check_health(bus, arm_limit=burst_limit or ARM_LOAD_LIMIT)
            for name in ARM:
                peak_load[name] = max(peak_load[name], abs(loads[name]))
                if abs(loads[name]) <= ARM_LOAD_LIMIT:
                    above_since.pop(name, None)
                elif now - above_since.setdefault(name, now) > BURST_SECONDS:
                    raise RuntimeError(f'{name}: load above {ARM_LOAD_LIMIT / 10:g}% for more than '
                                       f'{BURST_SECONDS:g} s (now {abs(loads[name]) / 10:g}%)')
        goal = targets[index]
        if goal != last:
            bus.sync_write('Goal_Position', goal, normalize=False, num_retry=0)
            last = goal
        write_row(writer, begin, 'replay', goal, actual)
        if index == last_index:
            if last_index > 1:  # a real trajectory, not a single-pose move
                print('Peak load: ' + ', '.join(f'{name} {value / 10:.0f}%' for name, value in peak_load.items()),
                      flush=True)
            return last


def replay(bus, port, usb_serial, recording, plan, log_path, return_to_start=True, countdown=5.0,
           max_start_offset=MAX_START_OFFSET, label=None, approach_rate=None, arrival_arm=ARRIVAL_ARM):
    snapshot = capture(bus, port, usb_serial)
    if (snapshot['usb_serial'], snapshot['calibration']) != (recording['usb_serial'], recording['calibration']):
        raise RuntimeError('Recording belongs to a different controller or calibration; record again')
    calibration = snapshot['calibration']
    start = snapshot['registers']['Present_Position']
    torque = snapshot['registers']['Torque_Enable']
    if len(set(torque.values())) != 1:
        raise RuntimeError(f'Mixed torque state {torque}; run release first')
    if any(read_individually(bus, 'Operating_Mode').values()):
        raise RuntimeError('Every joint must be in position mode')
    if bus.read('Torque_Limit', GRIPPER, normalize=False, num_retry=2) > 500:
        raise RuntimeError('Gripper torque limit exceeds the 50% SO-101 setting')
    in_range(start, calibration)
    first = plan['targets'][0]
    offset = max_error(start, first, ARM)
    if offset > max_start_offset:
        raise RuntimeError(f'Arm is {offset:.1f} deg from the recording start (limit {max_start_offset:g}); '
                           'move it closer to the start pose')
    check_health(bus)

    label = label or f'Replay at {plan["speed"]:.0%} speed'
    print(f'{label} starts in {countdown:g} s. Keep the area clear; Ctrl+C stops.', flush=True)
    time.sleep(countdown)
    actual = read_individually(bus, 'Present_Position')
    if max_error(start, actual) > 1.0 or read_individually(bus, 'Torque_Enable') != torque:
        raise RuntimeError('Pose or torque changed during the countdown; let the arm rest and try again')

    holding = bool(torque[JOINTS[0]])
    fast = False
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open('x', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['time_s', 'phase'] + [f'{name}_{kind}_raw' for kind in ('goal', 'actual') for name in JOINTS])
        try:
            set_speeds(bus, SERVO_SPEED, SERVO_SPEED)
            for name in JOINTS:
                write_joint(bus, 'Goal_Position', name, actual[name])
            if read_individually(bus, 'Goal_Position') != actual:
                raise RuntimeError('Initial position target readback failed')
            holding = True  # STS servos switch torque on when they receive a goal
            set_arm_gain(bus)
            if set(read_individually(bus, 'Torque_Enable').values()) != {1}:
                holding = True  # a failed write response can still mean a motor enabled
                for name in JOINTS:
                    write_joint(bus, 'Torque_Enable', name, 1)
            if set(read_individually(bus, 'Torque_Enable').values()) != {1}:
                raise RuntimeError('Torque enable readback failed')

            begin = time.monotonic()
            if approach_rate and approach_rate > SLOW_RATE:
                # Raise the servo speed limit so it does not cap the faster approach.
                ticks = min(2400, math.ceil(1.5 * approach_rate * TICKS_PER_DEG * 1.5) + 50)
                fast = True
                set_speeds(bus, ticks, min(1500, ticks))
            move_slow(bus, calibration, actual, first, 'approach', writer, begin, rate=approach_rate)
            settle(bus, calibration, first, 'approach', arrival_arm, ARRIVAL_GRIPPER)
            print('At the recording start pose.', flush=True)

            fast = True
            set_speeds(bus, plan['arm_ticks'], plan['gripper_ticks'])
            print(f'replay: {(len(plan["targets"]) - 1) * PERIOD:.2f} s', flush=True)
            end = stream(bus, calibration, plan, writer, begin)
            settle(bus, calibration, end, 'final pose', FINAL_SETTLE_ARM, GRIPPER_TRACK,
                   arm_limit=plan.get('burst_load_limit') or ARM_LOAD_LIMIT)  # still decelerating
            set_speeds(bus, SERVO_SPEED, SERVO_SPEED)
            fast = False

            if return_to_start:
                move_slow(bus, calibration, end, first, 'return', writer, begin)
                settle(bus, calibration, first, 'return', ARRIVAL_ARM, ARRIVAL_GRIPPER)
            handle.flush()
            print(f'Replay complete. Torque is ON and holding. Log: {log_path}', flush=True)
        except (Exception, KeyboardInterrupt):
            if holding:
                try:
                    hold_here(bus, calibration)
                    print('Motion stopped. Arm is holding its current pose; check it on site.', file=sys.stderr)
                except Exception as error:
                    print(f'Hold state could not be verified: {error}', file=sys.stderr)
            raise
        finally:
            if fast:
                try:
                    set_speeds(bus, SERVO_SPEED, SERVO_SPEED)
                except Exception as error:
                    print(f'Slow speed limit could not be restored: {error}', file=sys.stderr)


def default_log_path():
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    return HERE / 'logs' / f'replay_{stamp}.csv'


# ---------------------------------------------------------------- guided pipeline

def auto(args):
    bus = connect(args.port, args.usb_serial)
    try:
        print('\n=== Step 1/4: torque off ===')
        print_positions(capture(bus, args.port, args.usb_serial))
        release_torque(bus)
        if torque_on(bus):
            print('Torque must be off to record. Stopping.')
            return 1

        print('\n=== Step 2/4: record the throw by hand ===')
        print('Tip: start from a pose where the arm rests on its own; replay starts and ends there.')
        recording = record(bus, args.port, args.usb_serial)
        path = args.output or default_recording_path()
        save_json(path, recording)

        print('\n=== Step 3/4: offline check ===')
        max_factor = make_plan(recording, min(SPEED_STEPS), args.max_arm_speed, args.release_progress,
                               args.release_open_raw, enforce_speed=False)['max_factor']
        steps = [s for s in SPEED_STEPS if s <= max_factor + 1e-9]
        top = math.floor(max_factor * 100) / 100
        if top >= 0.05 and (not steps or steps[-1] < top - 0.05):
            steps.append(top)
        if not steps:
            print('Recording is too fast to replay safely. Record a slower throw.')
            return 1
        print('Replay speeds: ' + ' -> '.join(f'{s:.0%}' for s in steps))

        print('\n=== Step 4/4: replay ===')
        print('Put the arm back at the start pose and let it rest (it must stay still during the countdown).')
        index = 0
        while True:
            speed = steps[min(index, len(steps) - 1)]
            answer = input(f'\n[Enter] replay at {speed:.0%} | number 0-1 custom speed | '
                           'r release torque (reposition / load ball) | q quit: ').strip().lower()
            if answer == 'q':
                break
            if answer == 'r':
                release_torque(bus)
                continue
            if answer:
                try:
                    speed = float(answer)
                except ValueError:
                    print('Unrecognised input.')
                    continue
            try:
                plan = make_plan(recording, speed, args.max_arm_speed, args.release_progress,
                                 args.release_open_raw, verbose=False)
                replay(bus, args.port, args.usb_serial, recording, plan, default_log_path())
                if not answer:
                    index += 1
            except (RuntimeError, ValueError) as error:
                print(f'Stopped: {error}', file=sys.stderr)
        if torque_on(bus):
            print('\nThe arm is holding with torque ON.')
            release_torque(bus)
        print(f'Recording saved at {path}. Replay it later with: python teach_replay.py replay {path}')
        return 0
    finally:
        if bus.is_connected:
            bus.disconnect(disable_torque=False)


# ---------------------------------------------------------------- CLI

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('auto', 'record', 'check', 'replay', 'release'))
    parser.add_argument('recording', type=Path, nargs='?', help='recording JSON (check, replay)')
    parser.add_argument('--port', default=DEFAULT_PORT)
    parser.add_argument('--usb-serial', default=DEFAULT_SERIAL)
    parser.add_argument('--output', type=Path, help='record/auto: where to save the recording')
    parser.add_argument('--speed', type=float, default=0.25, help='check/replay: fraction of demonstrated speed')
    parser.add_argument('--max-arm-speed', type=float, default=DEFAULT_MAX_ARM_SPEED, help='deg/s joint speed cap')
    parser.add_argument('--release-progress', type=float,
                        help='replace the recorded gripper motion: closed until this fraction, then open')
    parser.add_argument('--release-open-raw', type=int, help='gripper raw position for the injected release')
    parser.add_argument('--no-return', action='store_true', help='replay: stay at the final pose')
    parser.add_argument('--log', type=Path, help='replay: CSV log path')
    args = parser.parse_args()
    if args.command in ('check', 'replay') and args.recording is None:
        parser.error(f'{args.command} needs a recording JSON path')
    if args.release_open_raw is not None and args.release_progress is None:
        parser.error('--release-open-raw requires --release-progress')

    try:
        if args.command == 'auto':
            return auto(args)
        if args.command == 'check':
            recording = json.loads(args.recording.read_text(encoding='utf-8'))
            make_plan(recording, args.speed, args.max_arm_speed, args.release_progress, args.release_open_raw)
            print('Check passed. No hardware was accessed.')
            return 0
        bus = connect(args.port, args.usb_serial)
        try:
            if args.command == 'release':
                print_positions(capture(bus, args.port, args.usb_serial))
                release_torque(bus)
            elif args.command == 'record':
                save_json(args.output or default_recording_path(), record(bus, args.port, args.usb_serial))
            elif args.command == 'replay':
                recording = json.loads(args.recording.read_text(encoding='utf-8'))
                plan = make_plan(recording, args.speed, args.max_arm_speed, args.release_progress,
                                 args.release_open_raw)
                replay(bus, args.port, args.usb_serial, recording, plan, args.log or default_log_path(),
                       return_to_start=not args.no_return)
        finally:
            if bus.is_connected:
                bus.disconnect(disable_torque=False)
        return 0
    except KeyboardInterrupt:
        print('Interrupted.', file=sys.stderr)
        return 130
    except (OSError, RuntimeError, ValueError, KeyError, ImportError) as error:
        print(f'Stopped: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
