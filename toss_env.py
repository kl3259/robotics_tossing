"""One SO101, one free rigid-body ping-pong ball, one hollow cup.

Only reset() writes simulator state. All episode motion uses bounded joint targets;
the ball is never attached, teleported, or assigned a launch velocity.
"""
import math
import numpy as np
import torch
import isaaclab.sim as sim
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.sensors import Camera, CameraCfg, ContactSensor, ContactSensorCfg
from isaaclab.utils.math import quat_apply
from runtime import ROOT
from kinematics import Kinematics, TIP

from task_config import DT,CONTROL_DT,BALL_RADIUS,BALL_START,CUP,CUP_RADIUS,CUP_HEIGHT

class TossEnv:
    def __init__(self,render=False):
        self.render_enabled=render
        self.kin=Kinematics()
        self.sim=sim.SimulationContext(sim.SimulationCfg(dt=DT,device='cuda:0',
            physx=sim.PhysxCfg(solver_type=1,min_position_iteration_count=16,
                              min_velocity_iteration_count=4)))
        self.device=self.sim.device
        mat=sim.RigidBodyMaterialCfg(static_friction=.7,dynamic_friction=.6,restitution=.35)
        table=sim.CuboidCfg(size=(1.2,1.25,.04),collision_props=sim.CollisionPropertiesCfg(contact_offset=.001,rest_offset=0.),
            physics_material=mat,visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.16,.22,.28),roughness=.8))
        table.func('/World/Table',table,translation=(0.,-.25,-.02))
        light=sim.DomeLightCfg(intensity=700,color=(.95,.97,1.));light.func('/World/Light',light)
        cupmat=sim.RigidBodyMaterialCfg(static_friction=.6,dynamic_friction=.5,restitution=.15)
        bottom=sim.CylinderCfg(radius=CUP_RADIUS,height=.008,collision_props=sim.CollisionPropertiesCfg(contact_offset=.001),
            physics_material=cupmat,visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.04,.45,.67),roughness=.6))
        bottom.func('/World/CupBottom',bottom,translation=tuple(CUP+np.array([0,0,.004])))
        for i in range(32):
            a=2*math.pi*i/32;r=CUP_RADIUS+.003
            wall=sim.CuboidCfg(size=(.006,2*r*math.tan(math.pi/32)+.001,CUP_HEIGHT),
                collision_props=sim.CollisionPropertiesCfg(contact_offset=.001),physics_material=cupmat,
                visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.05,.55,.72),roughness=.6))
            wall.func(f'/World/CupWall{i}',wall,translation=(CUP[0]+r*math.cos(a),CUP[1]+r*math.sin(a),CUP_HEIGHT/2),
                orientation=(math.cos(a/2),0.,0.,math.sin(a/2)))
        cfg=ArticulationCfg(prim_path='/World/Robot',
            spawn=sim.UsdFileCfg(usd_path=str(ROOT/'assets/robots/so101_follower.usd'),
                rigid_props=sim.RigidBodyPropertiesCfg(),
                articulation_props=sim.ArticulationRootPropertiesCfg(fix_root_link=True,enabled_self_collisions=True,
                    solver_position_iteration_count=16,solver_velocity_iteration_count=4)),
            init_state=ArticulationCfg.InitialStateCfg(pos=(0.,0.,.001),joint_pos={'.*':0.}),
            actuators={'arm':ImplicitActuatorCfg(joint_names_expr=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll'],
                stiffness=17.8,damping=.6,effort_limit_sim=2.5,velocity_limit_sim=6.),
                'gripper':ImplicitActuatorCfg(joint_names_expr=['gripper'],stiffness=2.,damping=.1,
                    effort_limit_sim=.03,velocity_limit_sim=6.)})
        self.robot=Articulation(cfg)
        self.ball=RigidObject(RigidObjectCfg(prim_path='/World/Ball',
            spawn=sim.SphereCfg(radius=BALL_RADIUS,
                rigid_props=sim.RigidBodyPropertiesCfg(linear_damping=.02,angular_damping=.02,
                    solver_position_iteration_count=16,solver_velocity_iteration_count=4,max_depenetration_velocity=1.),
                mass_props=sim.MassPropertiesCfg(mass=.0027),
                collision_props=sim.CollisionPropertiesCfg(contact_offset=.001,rest_offset=0.),
                physics_material=mat,visual_material=sim.PreviewSurfaceCfg(diffuse_color=(1.,.55,.08),roughness=.6)),
            init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(BALL_START))))
        sim.activate_contact_sensors('/World/Ball',stage=self.sim.stage)
        self.contact=ContactSensor(ContactSensorCfg(prim_path='/World/Ball',update_period=0.))
        if render:
            self.camera=Camera(CameraCfg(prim_path='/World/Camera',height=600,width=800,data_types=['rgb'],
                spawn=sim.PinholeCameraCfg(focal_length=26.,horizontal_aperture=36.,clipping_range=(.01,10.))))
        self.sim.reset()
        if render:
            self.camera.set_world_poses_from_view(torch.tensor([[.65,-.92,.59]],device=self.device),
                torch.tensor([[0.,-.24,.13]],device=self.device))
        self.qhover=self.kin.ik(BALL_START+[0,0,.08]);self.qhover[-1]=.8
        self.qpick=self.kin.ik(BALL_START);self.qpick[-1]=.8
        self.qlift=self.kin.ik(BALL_START+[0,0,.065]);self.qlift[-1]=.10
        self.bounds=self.robot.data.soft_joint_pos_limits[0].cpu().numpy()
        self.reset()
    def reset(self,seed=None):
        self.t=0.;self.step_count=0;self.contact_force=0.
        q=torch.tensor(self.qhover,dtype=torch.float32,device=self.device)[None]
        self.robot.write_joint_state_to_sim(q,torch.zeros_like(q));self.robot.set_joint_position_target(q)
        start=BALL_START.copy()
        if seed is not None:start[:2]+=np.random.default_rng(seed).uniform(-.002,.002,2)
        b=self.ball.data.default_root_state.clone();b[:,:3]=torch.tensor(start,device=self.device)
        b[:,7:]=0.;self.ball.write_root_state_to_sim(b)
        self.robot.reset();self.ball.reset();self.contact.reset()
        self.last_action=self.qhover.copy()
        for _ in range(120):self._physics(self.qhover)
        self.t=0.;self.step_count=0
        return self.state()
    def _physics(self,action):
        target=torch.as_tensor(action,dtype=torch.float32,device=self.device)[None]
        self.robot.set_joint_position_target(target);self.robot.write_data_to_sim()
        self.ball.write_data_to_sim();self.sim.step(render=False)
        self.robot.update(DT);self.ball.update(DT)
        self.contact.update(DT,force_recompute=True)
        return float(torch.linalg.vector_norm(self.contact.data.net_forces_w).item())
    def step(self,action):
        action=np.clip(action,self.bounds[:,0],self.bounds[:,1])
        self.contact_force=max(self._physics(action) for _ in range(4))
        self.t+=CONTROL_DT;self.step_count+=1;self.last_action=action.copy()
        return self.state()
    def state(self):
        return dict(t=self.t,q=self.robot.data.joint_pos[0].cpu().numpy().copy(),
            qd=self.robot.data.joint_vel[0].cpu().numpy().copy(),
            ball=self.ball.data.root_pos_w[0].cpu().numpy().copy(),
            ball_velocity=self.ball.data.root_lin_vel_w[0].cpu().numpy().copy(),
            tip=self.tip(),contact_force=self.contact_force)
    def tip(self):
        q=self.robot.data.body_quat_w[:,5]
        off=torch.tensor(TIP,dtype=torch.float32,device=self.device)[None]
        return (self.robot.data.body_pos_w[:,5]+quat_apply(q,off))[0].cpu().numpy().copy()
    def frame(self):
        for _ in range(2):self.sim.render()
        self.camera.update(CONTROL_DT,force_recompute=True)
        return self.camera.data.output['rgb'][0,:,:,:3].cpu().numpy().copy()
