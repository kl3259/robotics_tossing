"""Offline checks for sim_deploy.py on a simulated servo bus; no serial port is opened."""
import dataclasses
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import sim_deploy as sd
import teach_replay as tr
from test_teach_replay import CALIBRATION, FakeBus

CAL = {name: dataclasses.asdict(value) for name, value in CALIBRATION.items()}
CLOSED = 2300


class SimDeployTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tr.SLOW_RATE, tr.SERVO_SPEED, sd.COUNTDOWN = 40.0, 2000, 0.1
        cls.tmp = tempfile.TemporaryDirectory()
        sd.HERE = Path(cls.tmp.name)  # logs go to a temporary folder
        cls.mapping = sd.load_mapping()
        cls.times, cls.raw, cls.meta = sd.convert(sd.DEFAULT_EPISODE, CAL, cls.mapping, CLOSED)
        cls.recs = sd.segment_recordings(cls.times, cls.raw, CAL, 'SERIAL', 'PORT', cls.meta, 'episode')
        cls.poses = sd.named_poses(cls.times, cls.raw, cls.mapping)

    def test_mapping_of_known_sim_poses(self):
        # sim t=1.5 s pick pose: shoulder_lift ~13.3 deg, wrist_flex ~49.9 deg (from episode q).
        pick = self.poses['pick']
        self.assertAlmostEqual(pick['shoulder_lift'], 2047 + 13.3 * 4096 / 360, delta=12)
        self.assertAlmostEqual(pick['wrist_flex'], 2047 + 49.9 * 4096 / 360, delta=12)
        self.assertEqual({self.poses['zero'][n] for n in sd.ARM}, {2047})

    def test_gripper_holds_then_ramps_open(self):
        grip = self.raw[:, -1]
        hold = grip[int(2.3 * 60):int(7.6 * 60)]
        self.assertTrue(np.all(hold == CLOSED))
        self.assertEqual(grip[-1], self.meta['gripper_open_raw'])
        self.assertLessEqual(np.abs(np.diff(grip)).max(), sd.GRIPPER_RATE * sd.TICKS_PER_DEG / 60 + 1)

    def test_segments_are_continuous_and_in_range(self):
        names = [name for name, _, _ in sd.SEGMENTS]
        for a, b in zip(names, names[1:]):
            self.assertEqual(self.recs[a]['positions'][-1], self.recs[b]['positions'][0])
        total = sum(len(r['t']) for r in self.recs.values()) - (len(names) - 1)
        self.assertEqual(total, len(self.raw))

    def test_swing_speed_limited(self):
        plan = tr.make_plan(self.recs['swing'], 0.25, verbose=False, enforce_speed=False)
        self.assertLess(plan['max_factor'], 0.4)
        with self.assertRaisesRegex(ValueError, 'too fast'):
            tr.make_plan(self.recs['swing'], 1.0, verbose=False)

    def test_bad_calibration_and_mapping_rejected(self):
        wrapped = {n: dict(v) for n, v in CAL.items()}
        wrapped['elbow_flex'].update(range_min=2, range_max=4094)
        self.assertTrue(any('full turn' in p for p in sd.check_calibration(wrapped)))
        self.assertEqual(sd.check_calibration(CAL), [])
        path = Path(self.tmp.name) / 'map.json'
        path.write_text('{"offset_deg": {"elbow_flex": 45}}')
        with self.assertRaisesRegex(ValueError, 'recalibrate'):
            sd.load_mapping(path)

    def test_measure_grip(self):
        bus = FakeBus(start=self.poses['zero'] | {'gripper': 2500})
        closed = sd.measure_grip(bus, 'PORT', 'SERIAL', CAL, ask=lambda message: '')
        self.assertEqual(closed, 2500 - round(sd.GRIP_SQUEEZE_DEG * sd.TICKS_PER_DEG))

    def test_full_guided_sequence(self):
        bus = FakeBus(start=self.poses['zero'] | {'shoulder_lift': 2047 - 300})  # ~26 deg off zero
        args = SimpleNamespace(port='PORT', usb_serial='SERIAL', pickup_speed=0.5, swing_speed=0.25,
                               max_arm_speed=tr.DEFAULT_MAX_ARM_SPEED)
        answers = iter(['y', '', '', '', 'z'])
        code = sd.run_sequence(bus, args, CAL, self.recs, self.poses, ask=lambda message: next(answers))
        self.assertEqual(code, 0)
        final = {k: round(v) for k, v in bus.pos.items()}
        self.assertLessEqual(tr.max_error(final, self.poses['zero'], sd.ARM), 1.5)
        self.assertEqual(set(bus.reg['Torque_Enable'].values()), {1})
        logs = sorted(p.name.split('_')[1] for p in (Path(self.tmp.name) / 'logs').glob('sim_*.csv'))
        self.assertEqual(logs.count('pose'), 3)
        self.assertTrue({'pickup', 'prepare', 'swing'} <= set(logs))

    def test_resume_from_prepare_with_ball_held(self):
        mid_lift = dict(zip(sd.JOINTS, self.recs['pickup']['positions'][-40])) | {'gripper': CLOSED + 27}
        bus = FakeBus(start=mid_lift)
        bus.reg['Torque_Enable'] = dict.fromkeys(sd.JOINTS, 1)
        args = SimpleNamespace(port='PORT', usb_serial='SERIAL', pickup_speed=0.5, swing_speed=0.25,
                               max_arm_speed=tr.DEFAULT_MAX_ARM_SPEED, start='prepare')
        before = set((Path(self.tmp.name) / 'logs').glob('sim_*.csv'))
        answers = iter(['', '', ''])
        self.assertEqual(sd.run_sequence(bus, args, CAL, self.recs, self.poses, ask=lambda m: next(answers)), 0)
        new = sorted(p.name.split('_')[1] for p in set((Path(self.tmp.name) / 'logs').glob('sim_*.csv')) - before)
        self.assertEqual(new, ['prepare', 'swing'])
        end = dict(zip(sd.JOINTS, self.recs['swing']['positions'][-1]))
        self.assertLessEqual(tr.max_error({k: round(v) for k, v in bus.pos.items()}, end, sd.ARM), 3.0)

    def test_operator_can_stop(self):
        bus = FakeBus(start=self.poses['zero'])
        args = SimpleNamespace(port='PORT', usb_serial='SERIAL', pickup_speed=0.5, swing_speed=0.25,
                               max_arm_speed=tr.DEFAULT_MAX_ARM_SPEED)
        with self.assertRaises(KeyboardInterrupt):
            sd.run_sequence(bus, args, CAL, self.recs, self.poses, ask=lambda message: 'q')
        self.assertEqual(set(bus.reg['Torque_Enable'].values()), {1})  # holding, not dropped


if __name__ == '__main__':
    unittest.main(verbosity=2)
