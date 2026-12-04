"""Shared, versioned task/algorithm settings; positions are in metres."""
import numpy as np

BALL_CENTER = np.array([.0025, -.22, .0205])
CUP_CENTER = np.array([.0025, -.43, 0.])
BALL_XY_RANGE = np.array([.015, .015])
CUP_XY_RANGE = np.array([.040, .040])
CONTEXT_CENTER = np.r_[BALL_CENTER[:2], CUP_CENTER[:2]]
CONTEXT_SCALE = np.r_[BALL_XY_RANGE, CUP_XY_RANGE]
ACTION_NAMES = ['pan_offset_rad', 'shoulder_rad', 'elbow_rad', 'wrist_rad',
                'swing_duration_s', 'release_fraction']
ACTION_CENTER = np.array([0., .35, -.65, 1.2, .22, .65])
ACTION_SCALE = np.array([.30, .22, .28, .24, .08, .18])
SWING_START = 4.5
STEPS = 480
FPS = 60

def sample_context(seeds, scale=1.):
    return np.array([CONTEXT_CENTER + np.random.default_rng(int(s)).uniform(-1, 1, 4)
                     * CONTEXT_SCALE * scale for s in seeds], dtype=np.float32)

def normalize_context(context):
    return ((context - CONTEXT_CENTER) / CONTEXT_SCALE).astype(np.float32)

def decode_action(action):
    return ACTION_CENTER + np.clip(action, -1., 1.) * ACTION_SCALE

def config_dict():
    return dict(ball_center=BALL_CENTER.tolist(), cup_center=CUP_CENTER.tolist(),
                ball_xy_half_range_m=BALL_XY_RANGE.tolist(), cup_xy_half_range_m=CUP_XY_RANGE.tolist(),
                action_names=ACTION_NAMES, action_center=ACTION_CENTER.tolist(), action_scale=ACTION_SCALE.tolist(),
                physics_hz=240, control_hz=FPS, episode_seconds=STEPS/FPS,
                policy_type='contextual PPO-Clip, one bounded throw macro-action per full physical episode',
                observation='initial ball XY and target cup XY, normalized; simulator ground truth',
                grasp_controller='scripted inverse kinematics; no learned grasp or vision')
