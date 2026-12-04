"""Read-only SO101 inspection. Never changes torque, goals, IDs, or calibration."""
import argparse
import dataclasses
import datetime
import json
from pathlib import Path

from serial.tools import list_ports
from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus

JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port', default='COM3')
    p.add_argument('--usb-serial', default='5A68012990')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    ports = list(list_ports.comports())
    if not any(x.device == a.port and x.serial_number == a.usb_serial for x in ports):
        raise RuntimeError('Expected USB controller is not connected')
    bus = FeetechMotorsBus(a.port, {n: Motor(i + 1, 'sts3215', MotorNormMode.DEGREES) for i, n in enumerate(JOINTS)})
    report = {'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'port': a.port, 'usb_serial': a.usb_serial, 'read_only': True}
    try:
        bus.connect(handshake=False)
        bus.set_baudrate(1000000)
        report['responders'] = bus.broadcast_ping()
        print('RESPONDERS', report['responders'], flush=True)
        expected = {i: bus.model_number_table['sts3215'] for i in range(1, 7)}
        if report['responders'] != expected:
            raise RuntimeError('Expected exactly six STS3215 motors with IDs 1 through 6')
        report['calibration'] = {k: dataclasses.asdict(v) for k, v in bus.read_calibration().items()}
        fields = ['Present_Position', 'Goal_Position', 'Present_Velocity', 'Present_Load',
                  'Present_Voltage', 'Present_Temperature', 'Present_Current', 'Torque_Enable',
                  'Operating_Mode', 'Status', 'Goal_Velocity', 'Acceleration', 'Torque_Limit',
                  'Max_Torque_Limit', 'Phase', 'Lock', 'Min_Voltage_Limit', 'Max_Voltage_Limit']
        report['registers'] = {f: {n: bus.read(f, n, normalize=False, num_retry=1) for n in JOINTS} for f in fields}
        print(json.dumps(report, indent=2), flush=True)
    except Exception as e:
        report['error'] = str(e)
        raise
    finally:
        if bus.is_connected:
            bus.disconnect(disable_torque=False)
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
        print('REPORT', a.output, flush=True)

if __name__ == '__main__':
    main()
