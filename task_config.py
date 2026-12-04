"""SI units. One fixed target; training reset jitter is only +/- 2 mm in XY."""
import numpy as np
DT=1/240
CONTROL_DT=1/60
BALL_RADIUS=.02
BALL_START=np.array([.0025,-.22,.0205])
CUP=np.array([.0025,-.43,0.])
CUP_RADIUS=.075
CUP_HEIGHT=.10
EPISODE_SECONDS=8.
