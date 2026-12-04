"""Offline checks of the vision pipeline in sim_deploy.py.

A pinhole camera is mounted on the simulated gripper with an offset and tilt that the code
does not know; a simulated ball blocks the fingers when the gripper closes around it.
"""
import dataclasses
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

import sim_deploy as sd
import teach_replay as tr
from test_teach_replay import CALIBRATION, FakeBus

CAL = {name: dataclasses.asdict(value) for name, value in CALIBRATION.items()}
CLOSED, CONTACT = 2409, 2443
CUP_HEIGHT, CUP_RIM_RADIUS = 0.12, 0.045  # the red cup: rim ~9 cm, 12 cm tall


def joints_from(bus):
    return [math.radians((round(bus.pos[name]) - sd.CENTER) / sd.TICKS_PER_DEG) for name in sd.ARM]


class BallBus(FakeBus):
    """Fingers stop on the ball when they close around it; the ball leaves when they open."""

    def __init__(self, ball, **kw):
        super().__init__(**kw)
        self.ball = None if ball is None else np.asarray(ball, dtype=float)
        self.holding, self.grasped_at = False, None

    def _update(self):
        super()._update()
        if self.ball is None:
            return
        tip = sd.tip_position(joints_from(self))
        near = np.linalg.norm(tip[:2] - self.ball) < 0.012 and abs(tip[2] - sd.BALL_Z) < 0.02
        if (near or self.holding) and self.reg['Goal_Position']['gripper'] < CONTACT:
            if not self.holding:
                self.grasped_at = tip[:2].copy()
            self.holding = True
            self.pos['gripper'] = max(self.pos['gripper'], CONTACT)
        elif self.reg['Goal_Position']['gripper'] > CONTACT + 50:
            self.holding = False


class PadBus(FakeBus):
    """Gripper with soft pads: it stops at EMPTY when empty and at BALL with a ball between the pads;
    the load grows with how far the command is pushed past that stop."""
    EMPTY, BALL = 2428, 2470

    def __init__(self, **kw):
        super().__init__(**kw)
        self.ball_in_hand = False

    def stop_raw(self):
        return self.BALL if self.ball_in_hand else self.EMPTY

    def _update(self):
        super()._update()
        self.pos['gripper'] = max(self.pos['gripper'], float(self.stop_raw()))

    def _value(self, field, name):
        if field == 'Present_Load' and name == 'gripper':
            return int(min(500, max(0, self.stop_raw() - self.reg['Goal_Position']['gripper']) * 6))
        return super()._value(field, name)


class HeldBallCamera:
    """Sees the held ball at a fixed place in the picture, and nothing else."""
    size, debug_dir = (640, 480), None

    def __init__(self, bus):
        self.bus = bus

    def detect(self, expected_radius=None, tag='', kind='ball'):
        return (310.0, 400.0, 95.0) if kind == 'ball' and self.bus.ball_in_hand else None

    def close(self):
        pass


class FakeCamera:
    size = (640, 480)
    debug_dir = None

    def __init__(self, bus, mount=(0.0, 0.04, 0.03), tilt_deg=12.0, focal=420.0, noise=0.5, seed=0):
        self.bus, self.mount, self.focal, self.noise = bus, np.array(mount), focal, noise
        t = math.radians(tilt_deg)
        self.tilt = np.array([[1, 0, 0], [0, math.cos(t), -math.sin(t)], [0, math.sin(t), math.cos(t)]])
        self.rng = np.random.default_rng(seed)
        self.views = 0

    def close(self):
        pass

    cup = None  # xy of a red cup (rim centre at CUP_HEIGHT), or None

    def detect(self, expected_radius=None, tag='', kind='ball'):
        self.views += 1
        if kind in ('cup', 'cup_wall'):
            if self.cup is None:
                return None
            target, size = np.r_[self.cup, CUP_HEIGHT], CUP_RIM_RADIUS
        else:
            if self.bus.ball is None or self.bus.holding:
                return None
            target, size = np.r_[self.bus.ball, sd.BALL_Z], 0.02
        frame = sd.gripper_frame(joints_from(self.bus))
        rotation = frame[:3, :3] @ self.tilt
        z_axis, x_axis = -rotation[:, 2], rotation[:, 0]
        y_axis = np.cross(z_axis, x_axis)
        rel = target - (frame[:3, 3] + frame[:3, :3] @ self.mount)
        depth = rel @ z_axis
        if depth < 0.03:
            return None
        u = 320 + self.focal * (rel @ x_axis) / depth + self.rng.normal(0, self.noise)
        v = 240 + self.focal * (rel @ y_axis) / depth + self.rng.normal(0, self.noise)
        radius = self.focal * size / depth
        if kind in ('cup', 'cup_wall'):  # the cup blob is found as long as its centre is in the picture
            return (u, v, radius) if 0 <= u <= 640 and 0 <= v <= 480 else None
        if not (radius <= u <= 640 - radius and radius <= v <= 480 - radius):
            return None
        return (u, v, radius)


def make_args():
    return SimpleNamespace(port='PORT', usb_serial='SERIAL', episode=sd.DEFAULT_EPISODE, mapping=None,
                           arm_source='q', camera=0, width=640, height=480, color='orange',
                           grip_closed_raw=CLOSED, pickup_speed=0.5, swing_speed=0.25,
                           max_arm_speed=tr.DEFAULT_MAX_ARM_SPEED)


class DetectionTests(unittest.TestCase):
    def test_finds_round_ball_not_orange_block(self):
        image = np.full((480, 640, 3), 90, np.uint8)
        cv2.rectangle(image, (40, 40), (200, 90), (0, 140, 255), -1)       # orange block (distractor)
        cv2.circle(image, (412, 263), 30, (0, 140, 255), -1)               # orange ball (BGR)
        hit = sd.detect_ball(image, 'orange')
        self.assertIsNotNone(hit)
        self.assertAlmostEqual(hit[0], 412, delta=2)
        self.assertAlmostEqual(hit[1], 263, delta=2)
        self.assertAlmostEqual(hit[2], 30, delta=3)
        self.assertIsNone(sd.detect_ball(image, 'orange', expected_radius=80))  # wrong size rejected

    def test_ball_on_lit_rubber_band(self):
        # Real hover frame: the ball sits on a rubber band lit orange by the ball and a finger covers
        # part of its edge; the thin spur stretched the hull so no circle fitted ("Lost the ball").
        image = cv2.imread(str(Path(__file__).parent / 'test_data' / 'ball_on_rubber_band.jpg'))
        hit = sd.detect_ball(image, 'orange', expected_radius=114)
        self.assertIsNotNone(hit)
        self.assertLess(math.hypot(hit[0] - 261, hit[1] - 209), 8)
        self.assertAlmostEqual(hit[2], 119, delta=10)

    def test_white_ball(self):
        image = np.full((480, 640, 3), 60, np.uint8)
        cv2.circle(image, (100, 380), 22, (245, 245, 245), -1)
        hit = sd.detect_ball(image, 'white')
        self.assertAlmostEqual(hit[0], 100, delta=2)
        self.assertAlmostEqual(hit[1], 380, delta=2)


class VisionPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tr.SLOW_RATE, tr.SERVO_SPEED, tr.MIN_MOVE_SECONDS = 60.0, 3000, 0.2
        sd.COUNTDOWN, sd.VISION_COUNTDOWN, sd.IMAGE_SETTLE = 0.05, 0.05, 0.0
        cls.tmp = tempfile.TemporaryDirectory()
        sd.HERE = Path(cls.tmp.name)
        sd.VISION_DIR = Path(cls.tmp.name) / 'vision'
        sd.VISION_FILE = sd.VISION_DIR / 'vision_calibration.json'
        zero = {name: sd.CENTER for name in sd.JOINTS} | {'gripper': 2800}
        bus = BallBus(sd.SIM_BALL, start=zero)
        cls.vision = sd.vision_calibrate(bus, make_args(), ask=lambda message: '', camera=FakeCamera(bus))

    def run_with_ball(self, xy):
        start = {name: sd.CENTER for name in sd.JOINTS} | {'gripper': 2800}
        bus = BallBus(xy, start=start)
        camera = FakeCamera(bus)
        code = sd.autonomous_pick_and_throw(bus, make_args(), vision=self.vision, camera=camera)
        return code, bus, camera

    def test_calibration_saved(self):
        self.assertTrue(sd.VISION_FILE.exists())
        for level in ('hover', 'search'):
            jacobian = np.array(self.vision['references'][level]['jacobian'])
            self.assertGreater(np.linalg.svd(jacobian, compute_uv=False).min(), 100)

    def test_picks_ball_away_from_sim_position_and_throws(self):
        target = sd.PAN_AXIS + 0.16 * sd.radial(math.radians(28))   # 16 cm out, 28 deg to the side
        code, bus, camera = self.run_with_ball(target)
        self.assertEqual(code, 0)
        self.assertIsNotNone(bus.grasped_at)
        self.assertLess(np.linalg.norm(bus.grasped_at - target), 0.008)  # fingertips within 8 mm
        self.assertFalse(bus.holding)                                     # released during the swing
        final = {k: round(v) for k, v in bus.pos.items()}
        self.assertLessEqual(tr.max_error(final, {n: sd.CENTER for n in sd.JOINTS}, sd.ARM), 2.5)  # parked

    def test_no_ball_parks_and_reports(self):
        start = {name: sd.CENTER for name in sd.JOINTS} | {'gripper': 2800}
        bus = BallBus(None, start=start)
        code = sd.autonomous_pick_and_throw(bus, make_args(), vision=self.vision, camera=FakeCamera(bus))
        self.assertEqual(code, 2)
        self.assertEqual(set(bus.reg['Torque_Enable'].values()), {1})

    def test_calibration_shrinks_test_moves_that_are_out_of_reach(self):
        saved = dict(sd.CAL_STEPS)
        sd.CAL_STEPS['search'] = 0.08  # +8 cm radial from the viewing pose is beyond the arm's reach
        try:
            zero = {name: sd.CENTER for name in sd.JOINTS} | {'gripper': 2800}
            bus = BallBus(sd.SIM_BALL, start=zero)
            data = sd.vision_calibrate(bus, make_args(), ask=lambda message: '', camera=FakeCamera(bus))
            self.assertIn('search', data['references'])
        finally:
            sd.CAL_STEPS.clear()
            sd.CAL_STEPS.update(saved)
            sd.VISION_FILE.write_text(__import__('json').dumps(self.vision))

    def test_ball_out_of_reach_is_reported_not_grabbed(self):
        code, bus, _ = self.run_with_ball(sd.PAN_AXIS + 0.275 * sd.radial(0.0))
        self.assertEqual(code, 2)
        self.assertIsNone(bus.grasped_at)

    def test_taught_grasp_offset_is_learned_and_applied(self):
        mapping = sd.load_mapping()
        seed = np.load(sd.DEFAULT_EPISODE)['q'][90, 0, :5].astype(float)
        true_offset, true_depth = np.array([0.006, -0.004]), -0.007
        ball = sd.PAN_AXIS + 0.18 * sd.radial(math.radians(-15))
        start = {name: sd.CENTER for name in sd.JOINTS} | {'gripper': 2800}
        bus = BallBus(ball, start=start)

        def operator(message):
            if message.lstrip().startswith('Without moving'):  # the operator guides the open fingers
                target = ball + sd.polar_offset(true_offset, sd.angle_of(ball))
                q = sd.ik_down(np.r_[target, sd.BALL_Z + true_depth], sd.seed_towards(seed, target))
                for name, value in sd.arm_to_raw(q, mapping).items():
                    bus.pos[name] = value
            return ''

        try:
            taught = sd.grasp_calibrate(bus, make_args(), ask=operator, camera=FakeCamera(bus))['grasp']
            self.assertLess(np.linalg.norm(np.array(taught['offset_m']) - true_offset), 0.002)
            self.assertAlmostEqual(taught['depth_m'], true_depth, delta=0.001)

            vision = __import__('json').loads(sd.VISION_FILE.read_text())
            other = sd.PAN_AXIS + 0.21 * sd.radial(math.radians(20))
            bus = BallBus(other, start=start)
            code = sd.autonomous_pick_and_throw(bus, make_args(), vision=vision, camera=FakeCamera(bus))
            self.assertEqual(code, 0)
            expected = other + sd.polar_offset(true_offset, sd.angle_of(other))
            self.assertLess(np.linalg.norm(bus.grasped_at - expected), 0.004)
        finally:
            sd.VISION_FILE.write_text(__import__('json').dumps(self.vision))

    def test_command_line_path_loads_file_and_opens_camera(self):
        # Same call as `python sim_deploy.py vision`: no vision dict and no camera passed in.
        start = {name: sd.CENTER for name in sd.JOINTS} | {'gripper': 2800}
        bus = BallBus(sd.PAN_AXIS + 0.19 * sd.radial(0.0), start=start)
        opened = []

        def camera_factory(index, width, height, color, debug_dir=None, **kw):
            opened.append((index, width, height, color))
            return FakeCamera(bus)

        saved = sd.Camera
        sd.Camera = camera_factory
        try:
            code = sd.autonomous_pick_and_throw(bus, make_args())
        finally:
            sd.Camera = saved
        self.assertEqual(opened, [(self.vision['camera'], self.vision['width'], self.vision['height'],
                                   self.vision['color'])])
        self.assertEqual(code, 0)

    def test_cup_calibration_then_direction_and_distance(self):
        start = {name: sd.CENTER for name in sd.JOINTS} | {'gripper': 2800}
        bus = BallBus(None, start=start)
        camera = FakeCamera(bus)
        camera.cup = sd.PAN_AXIS + 0.30 * sd.radial(0.0)  # straight ahead, 30 cm, as the operator types
        try:
            vision = sd.cup_calibrate(bus, make_args(), ask=lambda message: '30', camera=camera)
            self.assertIn('cup', vision)
            ctx = sd.vision_session(bus, make_args(), vision)
            for distance, angle in ((0.27, 25.0), (0.33, -30.0)):
                camera.cup = sd.PAN_AXIS + distance * sd.radial(math.radians(angle))
                found = sd.find_cup(bus, ctx, camera, sd.CUP_SEARCH_SECTORS['front'])
                self.assertIsNotNone(found)
                self.assertLess(np.linalg.norm(found - camera.cup), 0.01)
                self.assertAlmostEqual(math.degrees(sd.angle_of(found)), angle, delta=2.0)
        finally:
            sd.VISION_FILE.write_text(__import__('json').dumps(self.vision))

    def aim_context(self):
        times, raw, meta = sd.convert(sd.DEFAULT_EPISODE, CAL, sd.load_mapping(), CLOSED)
        return SimpleNamespace(calibration=CAL, mapping=sd.load_mapping(),
                               recordings=sd.segment_recordings(times, raw, CAL, 'S', 'P', meta, 'e'))

    def test_aim_rotates_the_kept_throw_onto_the_cup(self):
        ctx = self.aim_context()
        cup = sd.PAN_AXIS + 0.25 * sd.radial(math.radians(-80))
        args = make_args()
        args.aim_mode = 'distance'
        aim = sd.aim_throw(ctx, cup, args)
        self.assertLess(np.linalg.norm(aim['landing'] - cup), 0.001)
        self.assertGreater(aim['entry_deg'], 60)
        segments = sd.rotated_segments(ctx, aim['delta_deg'])
        pan = sd.JOINTS.index('shoulder_pan')
        ticks = aim['delta_deg'] * sd.TICKS_PER_DEG
        for before, after in zip(ctx.recordings['swing']['positions'], segments['swing']['positions']):
            self.assertAlmostEqual(after[pan] - before[pan], ticks, delta=0.6)
        prepare_before, prepare_after = ctx.recordings['prepare']['positions'], segments['prepare']['positions']
        self.assertEqual(prepare_after[0][pan], prepare_before[0][pan])            # starts where it did
        self.assertAlmostEqual(prepare_after[-1][pan] - prepare_before[-1][pan], ticks, delta=0.6)  # ends rotated
        with self.assertRaisesRegex(RuntimeError, 'only lands from'):
            sd.aim_throw(ctx, sd.PAN_AXIS + 0.25 * sd.radial(math.radians(27)), args)  # front right

    def test_direction_aim_keeps_the_swing_speed_for_far_cups(self):
        # Real throws at swing speed 0.6 go 50+ cm: the default aim only turns the throw to the cup.
        ctx = self.aim_context()
        args = make_args()
        args.swing_speed = 0.6
        for distance, angle in ((0.55, -85.0), (0.32, -80.0), (0.70, -95.0)):
            cup = sd.PAN_AXIS + distance * sd.radial(math.radians(angle))
            aim = sd.aim_throw(ctx, cup, args)
            self.assertEqual(aim['speed'], 0.6)
            self.assertAlmostEqual(math.degrees(sd.angle_of(aim['landing'])), angle, delta=0.1)
        with self.assertRaisesRegex(RuntimeError, 'only lands from'):  # the direction is still checked
            sd.aim_throw(ctx, sd.PAN_AXIS + 0.5 * sd.radial(math.radians(27)), args)
        args.aim_mode = 'distance'
        with self.assertRaisesRegex(RuntimeError, 'throw reaches'):
            sd.aim_throw(ctx, sd.PAN_AXIS + 0.55 * sd.radial(math.radians(-85)), args)

    def test_cup_throw_pipeline_aims_and_avoids_the_cup(self):
        start = {name: sd.CENTER for name in sd.JOINTS} | {'gripper': 2800}
        bus = BallBus(sd.PAN_AXIS + 0.18 * sd.radial(math.radians(10)), start=start)
        camera = FakeCamera(bus)
        camera.cup = sd.PAN_AXIS + 0.30 * sd.radial(0.0)
        played, search_views = [], []
        original_play, original_look = sd.play_segment, sd.look_from

        def spy_play(bus_, port, serial, recording, speed, cap, **kw):
            played.append((recording['segment'], speed, [row[0] for row in recording['positions']]))
            return original_play(bus_, port, serial, recording, speed, cap, **kw)

        def spy_look(bus_, ctx, camera_, level, tip_xy, tag, **kw):
            if level == 'search':
                search_views.append(np.asarray(tip_xy))
            return original_look(bus_, ctx, camera_, level, tip_xy, tag, **kw)

        try:
            vision = sd.cup_calibrate(bus, make_args(), ask=lambda message: '30', camera=camera)
            cup = sd.PAN_AXIS + 0.24 * sd.radial(math.radians(-66))
            camera.cup = cup
            sd.play_segment, sd.look_from = spy_play, spy_look
            args = make_args()
            args.aim_cup = True
            code = sd.autonomous_pick_and_throw(bus, args, vision=vision, camera=camera)
        finally:
            sd.play_segment, sd.look_from = original_play, original_look
            sd.VISION_FILE.write_text(__import__('json').dumps(self.vision))
        self.assertEqual(code, 0)
        ctx = self.aim_context()
        aim = sd.aim_throw(ctx, cup, make_args())
        swing = [entry for entry in played if entry[0] == 'swing'][0]
        self.assertAlmostEqual(swing[1], aim['speed'], delta=0.01)
        original = [row[0] for row in ctx.recordings['swing']['positions']]
        self.assertAlmostEqual(swing[2][0] - original[0], aim['delta_deg'] * sd.TICKS_PER_DEG, delta=25)
        self.assertTrue(search_views)
        self.assertGreaterEqual(min(np.linalg.norm(v - cup) for v in search_views), sd.CUP_KEEP_OUT)

    def test_cup_out_of_range_parks_without_picking_the_ball(self):
        # The 23:30 real run: cup found 35.2 cm away, 83 deg left -> beyond the simulated throw's reach.
        start = {name: sd.CENTER for name in sd.JOINTS} | {'gripper': 2800}
        bus = BallBus(sd.PAN_AXIS + 0.18 * sd.radial(0.0), start=start)
        far_cup = sd.PAN_AXIS + 0.352 * sd.radial(math.radians(-83.2))
        original = sd.find_cup
        sd.find_cup = lambda *a, **k: far_cup
        try:
            args = make_args()
            args.aim_cup = True
            args.aim_mode = 'distance'
            code = sd.autonomous_pick_and_throw(bus, args, vision=self.vision, camera=FakeCamera(bus))
        finally:
            sd.find_cup = original
        self.assertEqual(code, 2)
        self.assertIsNone(bus.grasped_at)  # the ball was left alone
        final = {k: round(v) for k, v in bus.pos.items()}
        self.assertLessEqual(tr.max_error(final, {n: sd.CENTER for n in sd.JOINTS}, sd.ARM), 2.5)  # parked

    def test_grip_calibration_with_soft_pads_and_camera_held_check(self):
        start = {name: sd.CENTER for name in sd.JOINTS} | {'gripper': 2800}
        bus = PadBus(start=start)
        camera = HeldBallCamera(bus)

        def operator(message):
            if message.lstrip().startswith('Hold the ball'):
                bus.ball_in_hand = True
            return ''

        try:
            vision = sd.grip_calibrate(bus, make_args(), ask=operator, camera=camera)
            grip = vision['grip']
            self.assertAlmostEqual(grip['empty_raw'], PadBus.EMPTY, delta=2)
            self.assertAlmostEqual(grip['contact_raw'], PadBus.BALL, delta=8)
            self.assertGreaterEqual(grip['load'], sd.GRIP_TARGET_LOAD)  # firm, measured with the ball held
            self.assertLess(grip['load'], 250)                          # below the servo's overload trip
            self.assertEqual(vision['grip_closed_raw'], grip['command_raw'])
            self.assertEqual(grip['held_pixel'], [310.0, 400.0])

            ctx = sd.vision_session(bus, make_args(), vision)
            sd.write_joint(bus, 'Goal_Position', 'gripper', grip['command_raw'])
            bus.ball_in_hand = True
            self.assertTrue(sd.ball_held(bus, ctx, camera))
            bus.ball_in_hand = False  # dropped: the pads close to the empty stop and the camera sees nothing
            self.assertFalse(sd.ball_held(bus, ctx, camera))
            self.assertFalse(sd.ball_held(bus, ctx))  # without a camera the position check also says empty
        finally:
            sd.VISION_FILE.write_text(__import__('json').dumps(self.vision))

    def test_held_check_trusts_gripper_position_when_clearly_separated(self):
        # Real pads after grip-calibrate: empty closes to 2052, the ball stops it at 2423. The held
        # ball sits at the top edge of the wrist picture, so the camera often misses it.
        grip = {'empty_raw': 2052, 'contact_raw': 2423, 'held_pixel': [216.0, 50.0], 'held_radius_px': 152.0}
        ctx = SimpleNamespace(vision={'grip': grip}, closed=2367)
        blind = HeldBallCamera(PadBus())  # never sees a ball
        bus = FakeBus(start={name: sd.CENTER for name in sd.JOINTS} | {'gripper': 2409})
        self.assertTrue(sd.ball_held(bus, ctx, blind))    # 2409: squeezing the ball
        bus.pos['gripper'] = 2060.0
        self.assertFalse(sd.ball_held(bus, ctx, blind))   # closed almost fully: empty

    def test_cup_calibration_on_the_left_then_find_on_the_left(self):
        start = {name: sd.CENTER for name in sd.JOINTS} | {'gripper': 2800}
        bus = BallBus(None, start=start)
        camera = FakeCamera(bus)
        camera.cup = sd.PAN_AXIS + 0.25 * sd.radial(math.radians(-90))  # 25 cm, 90 deg left
        args = make_args()
        args.calibrate_angle_deg = -90.0
        try:
            vision = sd.cup_calibrate(bus, args, ask=lambda message: '25', camera=camera)
            self.assertLess(np.linalg.norm(np.array(vision['cup']['reference_xy']) - camera.cup), 1e-6)
            ctx = sd.vision_session(bus, make_args(), vision)
            camera.cup = sd.PAN_AXIS + 0.23 * sd.radial(math.radians(-80))
            found = sd.find_cup(bus, ctx, camera)  # default search: the throwable sides
            self.assertIsNotNone(found)
            self.assertLess(np.linalg.norm(found - camera.cup), 0.01)
        finally:
            sd.VISION_FILE.write_text(__import__('json').dumps(self.vision))

    def test_far_cup_view_finds_cups_beyond_the_near_view(self):
        start = {name: sd.CENTER for name in sd.JOINTS} | {'gripper': 2800}
        bus = BallBus(None, start=start)
        camera = FakeCamera(bus)
        args = make_args()
        args.calibrate_angle_deg = -90.0
        try:
            camera.cup = sd.PAN_AXIS + 0.25 * sd.radial(math.radians(-90))
            sd.cup_calibrate(bus, args, ask=lambda message: '25', camera=camera)           # near view
            camera.cup = sd.PAN_AXIS + 0.50 * sd.radial(math.radians(-90))
            args.cup_view = 'far'
            vision = sd.cup_calibrate(bus, args, ask=lambda message: '50', camera=camera)  # far view
            self.assertIn('cup', vision)
            self.assertIn('cup_far', vision)
            self.assertGreater(vision['cup_far']['offset_m'][0], vision['cup']['offset_m'][0])  # looks further
            ctx = sd.vision_session(bus, make_args(), vision)
            camera.cup = sd.PAN_AXIS + 0.52 * sd.radial(math.radians(-80))
            found = sd.find_cup(bus, ctx, camera)
            self.assertIsNotNone(found)
            self.assertLess(np.linalg.norm(found - camera.cup), 0.015)

            # 70 cm, beyond the furthest centred far view: still found; the base stays in the left sector.
            looked, original = [], sd.look_from
            def spy(bus_, ctx_, camera_, reference, tip, tag, loose=False):
                looked.append(math.degrees(sd.angle_of(tip)))
                return original(bus_, ctx_, camera_, reference, tip, tag, loose=loose)
            sd.look_from = spy
            try:
                camera.cup = sd.PAN_AXIS + 0.70 * sd.radial(math.radians(-95))
                found = sd.find_cup(bus, ctx, camera)
            finally:
                sd.look_from = original
            self.assertIsNotNone(found)
            self.assertLess(np.linalg.norm(found - camera.cup), 0.04)
            self.assertTrue(all(-107 <= angle <= -58 for angle in looked), looked)
        finally:
            sd.VISION_FILE.write_text(__import__('json').dumps(self.vision))

    def test_red_cup_mask_ignores_orange_ball(self):
        image = np.full((480, 640, 3), 90, np.uint8)
        cv2.circle(image, (200, 240), 30, (0, 140, 255), -1)     # orange ball (H ~16)
        cv2.rectangle(image, (380, 150), (500, 330), (25, 25, 150), -1)  # red cup wall (H ~0, V 150; real walls V 104-133)
        cup = sd.detect_cup(image)
        self.assertAlmostEqual(cup[0], 440, delta=2)
        self.assertAlmostEqual(cup[1], 240, delta=2)
        self.assertIsNotNone(sd.detect_ball(image, 'orange'))

    def test_refuses_changed_calibration(self):
        other = dict(self.vision) | {'calibration': {**self.vision['calibration'],
                                                     'gripper': {**CAL['gripper'], 'range_max': 3300}}}
        bus = BallBus(sd.SIM_BALL)
        with self.assertRaisesRegex(RuntimeError, 'changed since vision-calibrate'):
            sd.autonomous_pick_and_throw(bus, make_args(), vision=other, camera=FakeCamera(bus))


if __name__ == '__main__':
    unittest.main(verbosity=2)
