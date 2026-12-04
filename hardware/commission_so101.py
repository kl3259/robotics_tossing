"""Commission one physically isolated SO101 motor; no motion commands.

Default is read-only. Never run --assign while a daisy chain is connected.
Run with the existing Python environment containing lerobot[feetech].
"""
import argparse,json,time
from pathlib import Path
from serial.tools import list_ports
from lerobot.motors import Motor,MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus

JOINT_IDS={'shoulder_pan':1,'shoulder_lift':2,'elbow_flex':3,'wrist_flex':4,'wrist_roll':5,'gripper':6}
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port',default='COM3');p.add_argument('--usb-serial',default='5A68012990')
    p.add_argument('--joint',required=True,choices=JOINT_IDS)
    p.add_argument('--assign',action='store_true')
    p.add_argument('--confirmed-single-motor',action='store_true')
    a=p.parse_args()
    if a.assign and not a.confirmed_single_motor:
        p.error('--assign requires physical confirmation that ONLY the named motor is connected')
    if not any(x.device==a.port and x.serial_number==a.usb_serial for x in list_ports.comports()):
        raise RuntimeError('USB controller identity does not match')
    bus=FeetechMotorsBus(a.port,{a.joint:Motor(JOINT_IDS[a.joint],'sts3215',MotorNormMode.DEGREES)})
    report=dict(port=a.port,usb_serial=a.usb_serial,joint=a.joint,target_id=JOINT_IDS[a.joint],
        timestamp=time.time(),assignment_requested=a.assign,scans=[],assigned=False)
    out=ROOT/'artifacts/hardware';out.mkdir(exist_ok=True,parents=True)
    try:
        bus.connect(handshake=False)
        found=None
        # Native broadcast ping is a read-only discovery instruction. It does not
        # distinguish multiple motors that share an ID: physical isolation is essential.
        for baud in [1000000,500000,250000,128000,115200,57600,38400,19200]:
            bus.set_baudrate(baud);time.sleep(.1)
            responders=bus.broadcast_ping()
            report['scans'].append(dict(baudrate=baud,responders=responders))
            print('SCAN',baud,responders,flush=True)
            if responders:
                if len(responders)!=1:raise RuntimeError('More than one motor detected; disconnect the chain')
                initial_id,model=next(iter(responders.items()))
                if model!=bus.model_number_table['sts3215']:
                    raise RuntimeError(f'Unexpected servo model {model}; refusing to configure')
                found=(baud,initial_id);break
        if found is None:raise RuntimeError('No single servo replied; check controller mode and bus cable')
        report['discovered_baudrate'],report['discovered_id']=found
        if a.assign:
            bus.setup_motor(a.joint,initial_baudrate=found[0],initial_id=found[1])
            model=bus.ping(a.joint,num_retry=2,raise_on_error=True)
            if model!=bus.model_number_table['sts3215']:raise RuntimeError('ID verification failed')
            bus.write('Lock',a.joint,1)
            report['assigned']=True
            report['readback']={key:bus.read(key,a.joint,normalize=False,num_retry=1) for key in
                ['ID','Baud_Rate','Torque_Enable','Operating_Mode','Present_Position','Present_Voltage','Present_Temperature']}
    except Exception as exc:
        report['error']=str(exc)
        raise
    finally:
        if bus.is_connected:bus.disconnect(disable_torque=False)
        path=out/f'{a.joint}_{time.time_ns()}.json'
        path.write_text(json.dumps(report,indent=2))
        print('REPORT',path,flush=True)
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
