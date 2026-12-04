"""Offline checks for teach_replay.py: a simulated servo bus, no serial port is opened."""
import contextlib
import dataclasses
import io
import json
import math
import tempfile
import threading
import time
import unittest
from pathlib import Path

import teach_replay as tr

JOINTS = tr.JOINTS


@dataclasses.dataclass
class Cal:
    id: int
    drive_mode: int
    homing_offset: int
    range_min: int
    range_max: int


CALIBRATION = {name: Cal(i + 1, 0, 0, 700, 3400) for i, name in enumerate(JOINTS)}
CALIBRATION['wrist_roll'] = Cal(5, 0, 0, 0, 4095)
CALIBRATION['gripper'] = Cal(6, 0, 0, 2040, 3450)
HOME = {'shoulder_pan': 2031, 'shoulder_lift': 2076, 'elbow_flex': 2049,
        'wrist_flex': 1999, 'wrist_roll': 2067, 'gripper': 2463}


def smooth(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def hand_throw(elapsed):
    """Still 0.5 s, swing 0.8 s, still afterwards; gripper opens during the swing."""
    swing = smooth((elapsed - 0.5) / 0.8)
    grip = smooth((elapsed - 0.9) / 0.3)
    return HOME | {'shoulder_lift': HOME['shoulder_lift'] - 200 * swing,
                   'wrist_flex': HOME['wrist_flex'] - 150 * swing,
                   'gripper': HOME['gripper'] + 190 * grip}


class FakeBus:
    """Servo model: with torque on, each joint moves toward its goal at Goal_Velocity."""

    def __init__(self, start=HOME, stall_joint=None, stall_after=None, slow=None):
        self.slow = slow or {}  # joint -> fraction of Goal_Velocity it can reach (gravity-loaded joint)
        self.pos = {k: float(v) for k, v in start.items()}
        self.reg = {
            'Goal_Position': dict(start), 'Torque_Enable': dict.fromkeys(JOINTS, 0),
            'Goal_Velocity': dict.fromkeys(JOINTS, 100), 'Operating_Mode': dict.fromkeys(JOINTS, 0),
            'Torque_Limit': dict.fromkeys(JOINTS, 500), 'Status': dict.fromkeys(JOINTS, 0),
            'Present_Temperature': dict.fromkeys(JOINTS, 30), 'Present_Load': dict.fromkeys(JOINTS, 0),
            'P_Coefficient': dict.fromkeys(JOINTS, 16),
        }
        self.hand = None
        self.hand_start = None
        self.clock = time.monotonic()
        self.stall_joint, self.stall_after, self.goal_writes = stall_joint, stall_after, 0
        self.is_connected = True
        self.model_number_table = {'sts3215': 777}
        self.temp_glitches = 0
        self.load_schedule = []  # (from goal write, to goal write, joint, load) while replaying

    def _update(self):
        now = time.monotonic()
        dt, self.clock = now - self.clock, now
        if self.hand and not any(self.reg['Torque_Enable'].values()):
            self.pos = {k: float(v) for k, v in self.hand(now - self.hand_start).items()}
            return
        for name in JOINTS:
            if not self.reg['Torque_Enable'][name]:
                continue
            if name == self.stall_joint and self.stall_after is not None and self.goal_writes > self.stall_after:
                continue
            step = self.reg['Goal_Velocity'][name] * dt * self.slow.get(name, 1.0)
            delta = self.reg['Goal_Position'][name] - self.pos[name]
            self.pos[name] += max(-step, min(step, delta))

    def _value(self, field, name):
        if field == 'Present_Load':
            for first, last, joint, load in self.load_schedule:
                if joint == name and first <= self.goal_writes < last:
                    return load
        return round(self.pos[name]) if field == 'Present_Position' else self.reg[field][name]

    def read(self, field, name, **kw):
        self._update()
        return self._value(field, name)

    def sync_read(self, field, **kw):
        self._update()
        values = {name: self._value(field, name) for name in JOINTS}
        if field == 'Present_Temperature' and self.temp_glitches > 0:  # one corrupted reply
            self.temp_glitches -= 1
            values['wrist_flex'] = 59
        return values

    def write(self, field, name, value, **kw):
        self._update()
        self.reg[field][name] = value
        if field == 'Goal_Velocity':
            self.velocity_writes = getattr(self, 'velocity_writes', []) + [value]
        if field == 'Goal_Position':  # STS servos enable torque when they receive a goal
            self.reg['Torque_Enable'][name] = 1

    def sync_write(self, field, values, **kw):
        self._update()
        self.reg[field].update(values)
        if field == 'Goal_Position':
            self.goal_writes += 1

    def read_calibration(self):
        return CALIBRATION

    def disconnect(self, disable_torque):
        self.is_connected = False


def make_recording(bus):
    bus.hand, bus.hand_start = hand_throw, time.monotonic()
    stop = threading.Event()
    threading.Timer(2.0, stop.set).start()
    return tr.record(bus, 'PORT', 'SERIAL', stop=stop)


class TeachReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tr.SLOW_RATE = 30.0     # keep the simulated approach/return short
        tr.SERVO_SPEED = 1500   # simulated servo follows the faster slow-moves
        cls.recording = json.loads(json.dumps(make_recording(FakeBus())))  # JSON round trip like a saved file
        cls.tmp = tempfile.TemporaryDirectory()

    def log(self, name):
        return Path(self.tmp.name) / f'{name}.csv'

    def test_recording_and_plan(self):
        rec = self.recording
        self.assertEqual(rec['calibration']['gripper']['range_min'], 2040)
        self.assertGreater(len(rec['t']), 60)
        plan = tr.make_plan(rec, 1.0, verbose=False)
        first, last = plan['targets'][0], plan['targets'][-1]
        self.assertLessEqual(tr.max_error(first, HOME), 1.0)          # trimmed start is the still pose
        self.assertAlmostEqual(last['shoulder_lift'], HOME['shoulder_lift'] - 200, delta=3)
        self.assertLess(len(plan['targets']) * tr.PERIOD, 1.9)         # stillness trimmed
        self.assertEqual(plan['max_factor'], 1.0)

    def test_speed_cap(self):
        with self.assertRaisesRegex(ValueError, 'too fast'):
            tr.make_plan(self.recording, 1.0, max_arm_speed=10, verbose=False)
        plan = tr.make_plan(self.recording, 0.25, max_arm_speed=10, verbose=False, enforce_speed=False)
        self.assertLess(plan['max_factor'], 0.5)

    def test_release_injection(self):
        plan = tr.make_plan(self.recording, 1.0, release_progress=0.6, verbose=False)
        grip = [t['gripper'] for t in plan['targets']]
        n = len(grip)
        self.assertTrue(all(abs(g - grip[0]) <= 1 for g in grip[: int(0.55 * n)]))  # closed before release
        self.assertGreater(grip[-1] - grip[0], 150)
        with self.assertRaisesRegex(ValueError, '8 degrees'):
            tr.make_plan(self.recording, 1.0, release_progress=0.6, release_open_raw=grip[0] + 20, verbose=False)

    def test_replay_full_speed_and_return(self):
        bus = FakeBus(start=HOME | {'shoulder_lift': HOME['shoulder_lift'] + 60})  # ~5 deg off the start
        plan = tr.make_plan(self.recording, 1.0, verbose=False)
        tr.replay(bus, 'PORT', 'SERIAL', self.recording, plan, self.log('full'), countdown=0.1)
        self.assertEqual(set(bus.reg['Torque_Enable'].values()), {1})
        self.assertLessEqual(tr.max_error({k: round(v) for k, v in bus.pos.items()}, plan['targets'][0]), 1.5)
        self.assertEqual(set(bus.reg['Goal_Velocity'].values()), {tr.SERVO_SPEED})  # slow limit restored
        self.assertEqual({bus.reg['P_Coefficient'][n] for n in tr.ARM}, {tr.ARM_P_COEFFICIENT})
        self.assertEqual(bus.reg['P_Coefficient']['gripper'], 16)  # gripper squeeze unchanged
        rows = self.log('full').read_text().splitlines()
        phases = {row.split(',')[1] for row in rows[1:]}
        self.assertEqual(phases, {'approach', 'replay', 'return'})

    def test_replay_no_return_holds_final_pose(self):
        bus = FakeBus()
        plan = tr.make_plan(self.recording, 0.5, verbose=False)
        tr.replay(bus, 'PORT', 'SERIAL', self.recording, plan, self.log('noreturn'),
                  return_to_start=False, countdown=0.1)
        self.assertLessEqual(tr.max_error({k: round(v) for k, v in bus.pos.items()}, plan['targets'][-1],
                                          tr.ARM), tr.FINAL_SETTLE_ARM)

    def test_stall_stops_and_holds(self):
        bus = FakeBus(stall_joint='shoulder_lift', stall_after=60)
        plan = tr.make_plan(self.recording, 1.0, verbose=False)
        with self.assertRaisesRegex(RuntimeError, 'lagged|tracking'):
            tr.replay(bus, 'PORT', 'SERIAL', self.recording, plan, self.log('stall'), countdown=0.1)
        held = bus.reg['Goal_Position']
        self.assertLessEqual(abs(held['shoulder_lift'] - round(bus.pos['shoulder_lift'])), 2)
        self.assertEqual(set(bus.reg['Goal_Velocity'].values()), {tr.SERVO_SPEED})

    def test_refuses_far_start_and_other_calibration(self):
        plan = tr.make_plan(self.recording, 0.5, verbose=False)
        far = FakeBus(start=HOME | {'elbow_flex': HOME['elbow_flex'] + 400})
        with self.assertRaisesRegex(RuntimeError, 'from the recording start'):
            tr.replay(far, 'PORT', 'SERIAL', self.recording, plan, self.log('far'), countdown=0.1)
        self.assertEqual(set(far.reg['Torque_Enable'].values()), {0})
        other = json.loads(json.dumps(self.recording))
        other['calibration']['elbow_flex']['homing_offset'] = 5
        with self.assertRaisesRegex(RuntimeError, 'different controller or calibration'):
            tr.replay(FakeBus(), 'PORT', 'SERIAL', other, plan, self.log('cal'), countdown=0.1)

    def test_slow_joint_waits_instead_of_aborting(self):
        # Elbow reaches only 5% of the commanded servo speed: the approach must pause and finish.
        bus = FakeBus(start=HOME | {'elbow_flex': HOME['elbow_flex'] + 200}, slow={'elbow_flex': 0.05})
        plan = tr.make_plan(self.recording, 0.5, verbose=False)
        tr.replay(bus, 'PORT', 'SERIAL', self.recording, plan, self.log('slow'), countdown=0.1,
                  return_to_start=False)
        rows = [r.split(',') for r in self.log('slow').read_text().splitlines()[1:]]
        approach = [r for r in rows if r[1] == 'approach']
        self.assertGreater(len(approach), 60)  # took longer than the 1 s plan because it waited

    def test_frozen_joint_reports_no_progress(self):
        saved = tr.NO_PROGRESS_SECONDS
        tr.NO_PROGRESS_SECONDS = 0.5
        try:
            bus = FakeBus(start=HOME | {'elbow_flex': HOME['elbow_flex'] + 200},
                          stall_joint='elbow_flex', stall_after=0)
            plan = tr.make_plan(self.recording, 0.5, verbose=False)
            with self.assertRaisesRegex(RuntimeError, 'no progress.*elbow_flex'):
                tr.replay(bus, 'PORT', 'SERIAL', self.recording, plan, self.log('frozen'), countdown=0.1)
            self.assertEqual(bus.reg['Goal_Position']['elbow_flex'], round(bus.pos['elbow_flex']))  # holds here
        finally:
            tr.NO_PROGRESS_SECONDS = saved

    def test_single_bad_temperature_is_ignored(self):
        bus = FakeBus()
        bus.temp_glitches = 1
        plan = tr.make_plan(self.recording, 1.0, verbose=False)
        tr.replay(bus, 'PORT', 'SERIAL', self.recording, plan, self.log('glitch'), countdown=0.1)
        self.assertEqual(bus.temp_glitches, 0)  # the bad reading happened and was ignored

    def test_confirmed_overheat_stops(self):
        bus = FakeBus()
        plan = tr.make_plan(self.recording, 1.0, verbose=False)
        bus.reg['Present_Temperature']['wrist_flex'] = 59
        with self.assertRaisesRegex(RuntimeError, 'wrist_flex: status=0, temp=59'):
            tr.replay(bus, 'PORT', 'SERIAL', self.recording, plan, self.log('hot'), countdown=0.1)

    def test_faster_approach_raises_then_restores_servo_speed(self):
        bus = FakeBus(start=HOME | {'shoulder_pan': HOME['shoulder_pan'] + 200})
        plan = tr.make_plan(self.recording, 0.5, verbose=False)
        rate = 2 * tr.SLOW_RATE
        started = time.monotonic()
        tr.replay(bus, 'PORT', 'SERIAL', self.recording, plan, self.log('fast_approach'), countdown=0.1,
                  return_to_start=False, approach_rate=rate)
        expected = min(2400, math.ceil(1.5 * rate * tr.TICKS_PER_DEG * 1.5) + 50)
        self.assertIn(expected, bus.velocity_writes)                         # raised for the approach
        self.assertEqual(set(bus.reg['Goal_Velocity'].values()), {tr.SERVO_SPEED})  # restored afterwards
        self.assertLess(time.monotonic() - started, 6)

    def load_test(self, burst, schedule, name):
        bus = FakeBus()
        plan = tr.make_plan(self.recording, 1.0, verbose=False, burst_load_limit=burst)
        approach_writes = 1 + math.ceil(tr.MIN_MOVE_SECONDS / tr.PERIOD)  # the approach is a 1 s move here
        bus.load_schedule = [(approach_writes + a, approach_writes + b, 'elbow_flex', load) for a, b, load in schedule]
        tr.replay(bus, 'PORT', 'SERIAL', self.recording, plan, self.log(name), countdown=0.1, return_to_start=False)
        return bus

    def test_short_throw_burst_is_allowed_and_reported(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.load_test(950, [(3, 10, 700)], 'burst_ok')  # ~0.15 s at 70%
        self.assertIn('elbow_flex 70%', output.getvalue())

    def test_sustained_high_load_stops_even_with_burst_allowance(self):
        with self.assertRaisesRegex(RuntimeError, 'elbow_flex: load above 65% for more than 0.4 s'):
            self.load_test(950, [(3, 500, 700)], 'burst_sustained')

    def test_normal_moves_keep_the_65_percent_limit(self):
        with self.assertRaisesRegex(RuntimeError, 'elbow_flex: status=0, temp=30 C, load=700'):
            self.load_test(None, [(3, 10, 700)], 'no_burst')

    def test_record_refuses_torque_on(self):
        bus = FakeBus()
        bus.reg['Torque_Enable'] = dict.fromkeys(JOINTS, 1)
        with self.assertRaisesRegex(RuntimeError, 'Torque is on'):
            tr.record(bus, 'PORT', 'SERIAL', stop=threading.Event())


if __name__ == '__main__':
    unittest.main(verbosity=2)
