"""Smoke test the pinned Isaac runtime and inspect the official SO101 asset."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent
os.environ['OMNI_KIT_ACCEPT_EULA'] = 'YES'
os.environ['LEISAAC_ASSETS_ROOT'] = str(ROOT / 'assets')

from isaaclab.app import AppLauncher
launcher = AppLauncher(headless=True, enable_cameras=True, device='cuda:0',
    kit_args='--/app/vulkan=false --/renderer/multiGpu/enabled=false --/crashreporter/enabled=false')
app = launcher.app

import json
import torch
import isaaclab.sim as sim
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.sensors import Camera, CameraCfg
from PIL import Image

ctx = sim.SimulationContext(sim.SimulationCfg(dt=1/240, device='cuda:0'))
sim.CuboidCfg(size=(1.5,1.2,0.05), collision_props=sim.CollisionPropertiesCfg(),
    visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.22,.27,.32))).func(
    '/World/Table', sim.CuboidCfg(size=(1.5,1.2,0.05), collision_props=sim.CollisionPropertiesCfg(),
    visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.22,.27,.32))), translation=(0,0,-.025))
light = sim.DomeLightCfg(intensity=1800, color=(1.,1.,1.))
light.func('/World/Light', light)
cfg = ArticulationCfg(
    prim_path='/World/Robot',
    spawn=sim.UsdFileCfg(usd_path=str(ROOT/'assets/robots/so101_follower.usd'),
        articulation_props=sim.ArticulationRootPropertiesCfg(fix_root_link=True, enabled_self_collisions=True,
            solver_position_iteration_count=16, solver_velocity_iteration_count=4)),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.,0.,0.001), joint_pos={'.*':0.}),
    actuators={'arm':ImplicitActuatorCfg(joint_names_expr=['.*'],stiffness=17.8,damping=.6,
                                       effort_limit_sim=10.,velocity_limit_sim=10.)})
robot=Articulation(cfg)
camera=Camera(CameraCfg(prim_path='/World/Camera',height=600,width=800,data_types=['rgb'],
    spawn=sim.PinholeCameraCfg(focal_length=22.,horizontal_aperture=36.,clipping_range=(.01,10.))))
ctx.reset()
camera.set_world_poses_from_view(torch.tensor([[.65,-.85,.65]],device=ctx.device),
                                torch.tensor([[0.,0.,.18]],device=ctx.device))
print('JOINT_NAMES',robot.joint_names,flush=True)
print('BODY_NAMES',robot.body_names,flush=True)
print('JOINT_LIMITS',robot.data.soft_joint_pos_limits.cpu().tolist(),flush=True)
print('INITIAL_BODIES',robot.data.body_pos_w.cpu().tolist(),flush=True)
for _ in range(100):
    robot.set_joint_position_target(robot.data.default_joint_pos)
    robot.write_data_to_sim()
    ctx.step()
    robot.update(ctx.get_physics_dt())
    camera.update(ctx.get_physics_dt())
out=ROOT/'work/scene-inspection';out.mkdir(parents=True,exist_ok=True)
Image.fromarray(camera.data.output['rgb'][0,:,:,:3].cpu().numpy()).save(out/'scene.png')
(out/'robot.json').write_text(json.dumps({'joints':robot.joint_names,'bodies':robot.body_names,
    'body_positions':robot.data.body_pos_w.cpu().tolist(),
    'body_quaternions':robot.data.body_quat_w.cpu().tolist(),
    'limits':robot.data.soft_joint_pos_limits.cpu().tolist()},indent=2))
print('SMOKE_OK',flush=True)
app.close()
