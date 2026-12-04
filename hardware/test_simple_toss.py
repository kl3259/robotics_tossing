"""Offline hardware-runner checks: no serial connection is opened."""
import contextlib
import dataclasses
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from lerobot.motors import MotorCalibration
import simple_toss as runner

class FakeBus:
    snapshot = None
    inject_fault = False
    last = None

    def __init__(self, port, motors):
        FakeBus.last = self
        self.reg = json.loads(json.dumps(self.snapshot['registers']))
        self.is_connected = False
        self.model_number_table = {'sts3215': 777}
        self.calls = []
        self.read_count = 0

    def connect(self, **kw): self.is_connected = True
    def disconnect(self, disable_torque):
        assert disable_torque is False
        self.is_connected = False
    def set_baudrate(self, baud): assert baud == 1000000
    def broadcast_ping(self): return dict.fromkeys(range(1,7),777)
    def read_calibration(self):
        return {k: MotorCalibration(**v) for k,v in self.snapshot['calibration'].items()}
    def read(self, field, n, **kw): return self.reg[field][n]
    def sync_read(self, field, **kw):
        self.read_count += 1
        value = self.reg[field].copy()
        if self.inject_fault and self.read_count > 180 and field == 'Status':
            value['elbow_flex'] = 32
        return value
    def write(self, field, n, value, **kw):
        assert field in ['Goal_Position','Goal_Velocity','Torque_Enable']
        assert n != 'gripper'
        if field == 'Torque_Enable' and value:
            assert all(self.reg['Goal_Position'][j] == self.reg['Present_Position'][j] for j in runner.ARM)
        self.calls.append((field,n,value))
        self.reg[field][n] = value
        if field == 'Goal_Position': self.reg['Present_Position'][n] = value
    def sync_write(self, field, values, **kw):
        for n,v in values.items(): self.write(field,n,v,**kw)

class Clock:
    now = 0.0
    def sleep(self,t): self.now += t
    def perf_counter(self): return self.now

class RunnerChecks(unittest.TestCase):
    def exercise(self, inject, shoulder_wrist=False):
        FakeBus.snapshot = json.loads(Path(sys.argv_snapshot).read_text())
        FakeBus.inject_fault = inject
        clock = Clock()
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp, \
             patch('lerobot.motors.feetech.FeetechMotorsBus', FakeBus), \
             patch('serial.tools.list_ports.comports', return_value=[SimpleNamespace(device='COM3',serial_number='5A68012990')]), \
             patch.object(runner.time,'sleep',clock.sleep), \
             patch.object(runner.time,'perf_counter',clock.perf_counter), \
             patch.object(sys,'argv',['simple_toss.py','--snapshot',sys.argv_snapshot,'--output',tmp,'--execute','--onsite-ready-empty'] + (['--shoulder-wrist'] if shoulder_wrist else [])), \
             contextlib.redirect_stdout(io.StringIO()):
            if inject:
                with self.assertRaises(SystemExit): runner.main()
            else:
                runner.main()
            result = json.loads((Path(tmp)/'result.json').read_text())
            if inject:
                self.assertFalse(result['completed'])
                self.assertEqual(result['end_state'],'holding_position_torque_on_needs_onsite_attention')
                self.assertTrue(all(FakeBus.last.reg['Torque_Enable'][j] == 1 for j in runner.ARM))
                self.assertLess(result['rows'],851)
            else:
                self.assertTrue(result['completed'])
                self.assertEqual(result['rows'],501 if shoulder_wrist else 851)
                self.assertEqual(result['end_state'],'returned_to_initial_rest_and_torque_disabled')
                self.assertFalse(any(FakeBus.last.reg['Torque_Enable'].values()))

    def test_success_restores_torque(self): self.exercise(False)
    def test_servo_fault_stops_and_holds(self): self.exercise(True)
    def test_shoulder_wrist_cycle(self): self.exercise(False, True)

if __name__ == '__main__':
    sys.argv_snapshot = sys.argv.pop(1)
    unittest.main()
