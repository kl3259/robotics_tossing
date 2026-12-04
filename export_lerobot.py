"""Run with LeRobot 0.6.2; export verified state demonstrations without uploading."""
from pathlib import Path
import argparse,json,os
import numpy as np

ROOT=Path(__file__).resolve().parent
os.environ.setdefault('HF_DATASETS_CACHE','work/hf')
from lerobot.datasets.lerobot_dataset import LeRobotDataset
parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=ROOT/'artifacts/lerobot_dataset')
args=parser.parse_args()
names=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper']
state_names=[f'{x}.pos' for x in names]+[f'{x}.vel' for x in names]+['ball.x','ball.y','ball.z',
    'cup.x','cup.y','cup.z','episode_clock_normalized']
features={'observation.state':{'dtype':'float32','shape':(19,),'names':state_names},
          'action':{'dtype':'float32','shape':(6,),'names':[f'{x}.pos' for x in names]}}
dataset=LeRobotDataset.create(repo_id='local/mambaback-so101-short-toss',fps=60,root=args.output,
    robot_type='so101_sim',features=features,use_videos=False)
files=sorted((ROOT/'artifacts/demonstrations').glob('episode_*.npz'))
for f in files:
    d=np.load(f)
    for obs,action in zip(d['observation'],d['action']):
        dataset.add_frame({'observation.state':obs.astype(np.float32),'action':action.astype(np.float32),
            'task':'Grasp the ping-pong ball, lift it, and make an underhand short toss into the fixed blue cup.'})
    dataset.save_episode()
    print('EXPORTED',f.name,flush=True)
if hasattr(dataset,'finalize'):dataset.finalize()
print('LEROBOT_EXPORT_COMPLETE',len(files),args.output,flush=True)
