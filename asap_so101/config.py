"""SO101-specific ASAP sim-to-sim experiment settings (radians, SI units)."""
from pathlib import Path
from runtime import ROOT
REFERENCE=ROOT/'assets/asap/kobe_so101_reference.npz'
OUT=ROOT/'artifacts/asap/run_001'
FPS=60
STEPS=240
ARM_NAMES=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll']
SOURCE={'kp':17.8,'kd':.6,'delay_steps':0,'effort_limit':2.5,'velocity_limit':6.}
TARGET={'kp':8.9,'kd':.9,'delay_steps':1,'effort_limit':2.5,'velocity_limit':6.}
ACTION_SCALE=.35
DELTA_SCALE=.4
OBS_DIM=27
DELTA_OBS_DIM=20
# Fixed before training and test; these are robot-reference tracking criteria,
# not a metric or certification for human basketball technique.
SUCCESS_RMSE_DEG=5.
SUCCESS_PEAK_DEG=15.

def config():
    return dict(control_hz=FPS,physics_hz=240,episode_steps=STEPS,
        source=SOURCE,target=TARGET,tracking_action_scale_rad=ACTION_SCALE,
        delta_scale_rad=DELTA_SCALE,tracking_success_rmse_deg=SUCCESS_RMSE_DEG,
        tracking_success_peak_deg=SUCCESS_PEAK_DEG,pose_only=True,
        target_is_synthetic=True,real_hardware_used=False)
