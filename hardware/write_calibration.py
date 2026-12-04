#!/usr/bin/env python3
"""Safely write a LeRobot calibration JSON into the six SO-101 motors.

`lerobot-calibrate` + Enter writes the file while torque is ON (configure() re-enables it),
so a changed homing offset can make joints jump. This script instead:
  1. shows the current and new calibration, and what the joints will read afterwards;
  2. (--write only) turns torque off, writes homing offsets and limits, reads them back;
  3. sets every Goal_Position to the new Present_Position, so a later torque-on holds still,
     then turns torque off again (STS servos enable torque when a goal is written).
Without --write it is read-only.
"""
import argparse
import dataclasses
import json
from pathlib import Path
import sys

from so101_home_and_toss import DEG_PER_TICK, JOINTS, read_individually, write_joint
from teach_replay import DEFAULT_PORT, DEFAULT_SERIAL, connect

FIELDS = ('id', 'drive_mode', 'homing_offset', 'range_min', 'range_max')


def load_target(path):
    target = json.loads(Path(path).read_text(encoding='utf-8'))
    if set(target) != set(JOINTS):
        raise ValueError(f'Calibration must contain exactly {JOINTS}')
    for index, name in enumerate(JOINTS, start=1):
        entry = target[name]
        if set(entry) != set(FIELDS) or not all(type(entry[key]) is int for key in FIELDS):
            raise ValueError(f'{name}: expected integer fields {FIELDS}')
        if entry['id'] != index or entry['drive_mode'] != 0:
            raise ValueError(f'{name}: expected id {index} and drive_mode 0')
        if not 0 <= entry['range_min'] < entry['range_max'] <= 4095 or abs(entry['homing_offset']) > 2047:
            raise ValueError(f'{name}: limits or homing offset out of range')
    return target


def predicted_present(present, current, target):
    # Feetech: Present_Position = Actual_Position - Homing_Offset (mod 4096).
    return {name: (present[name] + current[name]['homing_offset'] - target[name]['homing_offset']) % 4096
            for name in JOINTS}


def show(current, target, present, after):
    print(f'{"joint":14} {"offset now->new":>17} {"range now":>12} {"range new":>12} '
          f'{"reads now":>9} {"reads after":>11} {"deg from 2047":>13}')
    for name in JOINTS:
        c, t = current[name], target[name]
        print(f'{name:14} {c["homing_offset"]:7d} -> {t["homing_offset"]:6d} '
              f'{c["range_min"]:5d}-{c["range_max"]:<5d}  {t["range_min"]:5d}-{t["range_max"]:<5d} '
              f'{present[name]:9d} {after[name]:11d} {(after[name] - 2047) * DEG_PER_TICK:+13.1f}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('calibration', type=Path, help='LeRobot calibration JSON to write')
    parser.add_argument('--port', default=DEFAULT_PORT)
    parser.add_argument('--usb-serial', default=DEFAULT_SERIAL)
    parser.add_argument('--write', action='store_true', help='actually write (default: read-only preview)')
    args = parser.parse_args()
    try:
        target = load_target(args.calibration)
        bus = connect(args.port, args.usb_serial)
        try:
            current = {name: dataclasses.asdict(value) for name, value in bus.read_calibration().items()}
            present = read_individually(bus, 'Present_Position')
            torque = read_individually(bus, 'Torque_Enable')
            show(current, target, present, predicted_present(present, current, target))
            print(f'Torque now: {torque}')
            if current == target:
                print('The motors already hold this calibration. Nothing to do.')
                return 0
            if not args.write:
                print('\nRead-only preview: nothing was written. Re-run with --write to apply.')
                return 0

            if any(torque.values()):
                if input('\nTorque is ON. Support the arm, then type off and press Enter: ').strip().lower() != 'off':
                    print('Cancelled; nothing was written.')
                    return 1
            bus.disable_torque()  # also clears the EEPROM lock
            if any(read_individually(bus, 'Torque_Enable').values()):
                raise RuntimeError('Torque-off readback failed; nothing was written')

            from lerobot.motors import MotorCalibration
            bus.write_calibration({name: MotorCalibration(**target[name]) for name in JOINTS}, cache=False)
            readback = {name: dataclasses.asdict(value) for name, value in bus.read_calibration().items()}
            if readback != target:
                raise RuntimeError(f'Calibration readback does not match the file: {readback}')

            present = read_individually(bus, 'Present_Position')
            for name in JOINTS:
                write_joint(bus, 'Goal_Position', name, present[name])
            if read_individually(bus, 'Goal_Position') != present:
                raise RuntimeError('Goal_Position readback failed; do not enable torque before checking')
            # STS servos switch torque on when they receive a goal; the goal equals the pose, so
            # nothing moved. Turn torque off again so the arm is left as it was found.
            bus.disable_torque()
            if any(read_individually(bus, 'Torque_Enable').values()):
                raise RuntimeError('Torque is still on after writing; support the arm and run teach_replay.py release')
            print(f'\nWritten and verified. Torque is OFF. Joints now read: {present}')
            return 0
        finally:
            if bus.is_connected:
                bus.disconnect(disable_torque=False)
    except (OSError, RuntimeError, ValueError, KeyError, ImportError) as error:
        print(f'Stopped: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
