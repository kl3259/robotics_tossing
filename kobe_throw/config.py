"""Full physical pickup and a retimed Kobe shooting trajectory to a distant cup."""
import numpy as np
from runtime import ROOT
BALL=np.array([.0025,-.22,.0205])
CUP=np.array([.52,-.05,0.])
CENTER=np.r_[BALL[:2],CUP[:2]]
FPS=60
STEPS=720
SWING_START=7.6
OUT=ROOT/'artifacts/kobe_throw/run_001'
# Direct physical macro parameters, not arbitrary replacement poses.
NAMES=['pan_offset_rad','shoot_duration_s','release_fraction','shoulder_bias_rad','elbow_bias_rad','wrist_bias_rad']
LOW=np.array([-.22,.22,.00,-.15,-.15,-.18])
HIGH=np.array([.22,.85,.65,.15,.15,.18])
INITIAL=np.array([0.,.4,.22,0.,0.,0.])
REFERENCE=ROOT/'assets/asap/kobe_so101_reference.npz'

def contexts(seeds,jitter=0.):
    return np.array([CENTER+np.random.default_rng(int(seed)).uniform(-1,1,4)*np.array([.003,.003,.01,.01])*jitter for seed in seeds],dtype=np.float32)

def config():return dict(ball=BALL.tolist(),cup=CUP.tolist(),ball_to_cup_xy_m=float(np.linalg.norm(CUP[:2]-BALL[:2])),
    control_hz=FPS,physics_hz=240,seconds=STEPS/FPS,swing_start_s=SWING_START,parameter_names=NAMES,
    lower=LOW.tolist(),upper=HIGH.tolist(),motion_source=str(REFERENCE),source_frames='Kobe 77-95, retargeted; backswing index 24-80, shooting index 80-216',
    ball_state_written_only_at_reset=True,learned_grasp=False,method='Physical parameter optimization of a retimed official Kobe arm reference; fixed IK pickup')
