"""Parallel Isaac Lab SO101 episodes, with PPO selecting a throw macro-action.

Launch runtime.launch() before importing this module. Ball state is written only
at reset; grasp, swing, release, flight and settling are all PhysX dynamics.
"""
import math
import numpy as np
import torch
from scipy.optimize import least_squares
from pxr import UsdGeom, UsdPhysics
import isaaclab.sim as sim
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.sensors import Camera, CameraCfg, ContactSensor, ContactSensorCfg
from isaaclab.utils.math import quat_apply
from runtime import ROOT
from kinematics import Kinematics, TIP
from ppo_config import BALL_CENTER, CUP_CENTER, STEPS, FPS, SWING_START, decode_action
from ppo_metrics import score_rollouts

class PPOEnv:
    def __init__(self, num_envs=32, render=False, table_size=(1.2,1.25,.04), table_center=(0.,-.25,-.02), env_spacing=2., camera_width=800, camera_height=600):
        self.n=num_envs; self.render_enabled=render; self.kin=Kinematics()
        self.sim=sim.SimulationContext(sim.SimulationCfg(dt=1/240,device='cuda:0',
            physx=sim.PhysxCfg(solver_type=1,min_position_iteration_count=16,min_velocity_iteration_count=4)))
        self.device=self.sim.device
        self.scene=InteractiveScene(InteractiveSceneCfg(num_envs=num_envs,env_spacing=env_spacing,replicate_physics=True))
        p='/World/envs/env_0'; regex='/World/envs/env_.*/'
        mat=sim.RigidBodyMaterialCfg(static_friction=.7,dynamic_friction=.6,restitution=.35)
        table=sim.CuboidCfg(size=table_size,collision_props=sim.CollisionPropertiesCfg(contact_offset=.001,rest_offset=0.),
            physics_material=mat,visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.16,.22,.28),roughness=.8))
        table.func(p+'/Table',table,translation=table_center)
        light=sim.DomeLightCfg(intensity=700,color=(.95,.97,1.));light.func('/World/Light',light)
        # One kinematic compound rigid body: moving its pose at reset moves every
        # collision wall and the floor together, rather than only visual geometry.
        prim=UsdGeom.Xform.Define(self.sim.stage,p+'/Cup').GetPrim()
        rigid=UsdPhysics.RigidBodyAPI.Apply(prim);rigid.CreateKinematicEnabledAttr(True)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(1.)
        cupmat=sim.RigidBodyMaterialCfg(static_friction=.6,dynamic_friction=.5,restitution=.15)
        bottom=sim.CylinderCfg(radius=.075,height=.008,collision_props=sim.CollisionPropertiesCfg(contact_offset=.001),
            physics_material=cupmat,visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.04,.45,.67),roughness=.6))
        bottom.func(p+'/Cup/Bottom',bottom,translation=(0.,0.,.004))
        for i in range(32):
            a=2*math.pi*i/32; r=.078
            wall=sim.CuboidCfg(size=(.006,2*r*math.tan(math.pi/32)+.001,.10),
                collision_props=sim.CollisionPropertiesCfg(contact_offset=.001),physics_material=cupmat,
                visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.05,.55,.72),roughness=.6))
            wall.func(p+f'/Cup/Wall{i}',wall,translation=(r*math.cos(a),r*math.sin(a),.05),
                orientation=(math.cos(a/2),0.,0.,math.sin(a/2)))
        self.robot=Articulation(ArticulationCfg(prim_path=regex+'Robot',
            spawn=sim.UsdFileCfg(usd_path=str(ROOT/'assets/robots/so101_follower.usd'),
                rigid_props=sim.RigidBodyPropertiesCfg(),
                articulation_props=sim.ArticulationRootPropertiesCfg(fix_root_link=True,enabled_self_collisions=True,
                    solver_position_iteration_count=16,solver_velocity_iteration_count=4)),
            init_state=ArticulationCfg.InitialStateCfg(pos=(0.,0.,.001),joint_pos={'.*':0.}),
            actuators={'arm':ImplicitActuatorCfg(joint_names_expr=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll'],
                stiffness=17.8,damping=.6,effort_limit_sim=2.5,velocity_limit_sim=6.),
                'gripper':ImplicitActuatorCfg(joint_names_expr=['gripper'],stiffness=2.,damping=.1,
                    effort_limit_sim=.03,velocity_limit_sim=6.)}))
        self.ball=RigidObject(RigidObjectCfg(prim_path=regex+'Ball',
            spawn=sim.SphereCfg(radius=.02,
                rigid_props=sim.RigidBodyPropertiesCfg(linear_damping=.02,angular_damping=.02,
                    solver_position_iteration_count=16,solver_velocity_iteration_count=4,max_depenetration_velocity=1.),
                mass_props=sim.MassPropertiesCfg(mass=.0027),
                collision_props=sim.CollisionPropertiesCfg(contact_offset=.001,rest_offset=0.),
                physics_material=mat,visual_material=sim.PreviewSurfaceCfg(diffuse_color=(1.,.55,.08),roughness=.6)),
            init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(BALL_CENTER))))
        sim.activate_contact_sensors(p+'/Ball',stage=self.sim.stage)
        self.scene.clone_environments(copy_from_source=False)
        self.origins=self.scene.env_origins
        self.cup=RigidObject(RigidObjectCfg(prim_path=regex+'Cup',spawn=None,
            init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(CUP_CENTER))))
        self.contact=ContactSensor(ContactSensorCfg(prim_path=regex+'Ball',update_period=0.))
        if render:
            self.camera=Camera(CameraCfg(prim_path='/World/Camera',height=camera_height,width=camera_width,data_types=['rgb'],
                spawn=sim.PinholeCameraCfg(focal_length=26.,horizontal_aperture=36.,clipping_range=(.01,100.))))
            self.cup_camera=Camera(CameraCfg(prim_path='/World/CupCamera',height=256,width=256,data_types=['rgb'],
                spawn=sim.PinholeCameraCfg(focal_length=28.,horizontal_aperture=36.,clipping_range=(.01,100.))))
        self.sim.reset()
        if render:
            origin=self.origins[:1]
            self.camera.set_world_poses_from_view(origin+self.tensor([[.55,-.85,.85]]),
                origin+self.tensor([[0.,-.24,.13]]))
        self.bounds=self.robot.data.soft_joint_pos_limits[0]
        self.tip_offset=self.tensor(TIP)[None].expand(num_envs,-1)
        self.ik_seeds=[self.kin.ik(BALL_CENTER+[0,0,z]) for z in (.08,0.,.065)]

    def tensor(self,x): return torch.as_tensor(x,dtype=torch.float32,device=self.device)

    def fast_ik(self,point,seed):
        def loss(x):
            q=np.r_[x,0.]; tf=self.kin.fk(q)[5]
            return np.r_[(tf[:3,:3]@TIP+tf[:3,3]-point)*10,(tf[:3,2]-[0,0,1])*.6,x[4]*.1]
        result=least_squares(loss,seed[:5],bounds=(self.kin.bounds[:5,0]+.01,self.kin.bounds[:5,1]-.01),max_nfev=50)
        return np.r_[result.x,.8]

    def reset(self,contexts):
        self.contexts=np.asarray(contexts)
        plans=[]
        for z,seed in zip((.08,0.,.065),self.ik_seeds):
            plans.append(self.tensor(np.array([self.fast_ik(np.r_[c[:2],.0205+z],seed) for c in contexts])))
        self.hover,self.pick,self.lift=plans
        self.closed=self.pick.clone(); self.closed[:,-1]=.10; self.lift[:,-1]=.10
        q=self.hover
        self.robot.write_joint_state_to_sim(q,torch.zeros_like(q));self.robot.set_joint_position_target(q)
        ball=self.ball.data.default_root_state.clone();ball[:,:3]=self.origins+self.tensor(np.c_[contexts[:,:2],np.full(self.n,.0205)])
        ball[:,7:]=0.;self.ball.write_root_state_to_sim(ball)
        cup=self.cup.data.default_root_state.clone();cup[:,:3]=self.origins+self.tensor(np.c_[contexts[:,2:],np.zeros(self.n)])
        cup[:,7:]=0.;self.cup.write_root_state_to_sim(cup)
        if self.render_enabled:
            center=cup[:1,:3]
            self.cup_camera.set_world_poses_from_view(center+self.tensor([[.001,-.005,.30]]),
                center+self.tensor([[0.,0.,.025]]))
        self.robot.reset();self.ball.reset();self.cup.reset();self.contact.reset()
        for _ in range(120):self.physics(q)
        expected_cup=self.origins+self.tensor(np.c_[contexts[:,2:],np.zeros(self.n)])
        if not torch.allclose(self.cup.data.root_pos_w,expected_cup,atol=1e-5,rtol=0.):
            raise RuntimeError('Cup collision body failed to reach the randomized reset pose.')

    def physics(self,q):
        self.robot.set_joint_position_target(q);self.robot.write_data_to_sim()
        self.sim.step(render=False)
        self.robot.update(1/240);self.ball.update(1/240);self.cup.update(1/240)
        self.contact.update(1/240,force_recompute=True)
        return torch.linalg.vector_norm(self.contact.data.net_forces_w[:,0],dim=-1)

    @staticmethod
    def smooth(x):
        x=np.clip(x,0.,1.);return x*x*(3-2*x)

    def action_at(self,t,params):
        if t<1.:q=self.hover+(self.pick-self.hover)*self.smooth(t)
        elif t<1.8:q=self.pick+(self.closed-self.pick)*self.smooth((t-1.)/.8)
        elif t<2.3:q=self.closed
        elif t<3.3:q=self.closed+(self.lift-self.closed)*self.smooth(t-2.3)
        elif t<SWING_START:q=self.lift
        else:
            end=self.lift.clone();end[:,0]+=params[:,0];end[:,1:4]=params[:,1:4]
            end[:,4]=0.;end[:,5]=.10
            x=((t-SWING_START)/params[:,4]).clamp(0,1); blend=x*x*(3-2*x)
            q=self.lift+(end-self.lift)*blend[:,None]
            q[:,5]=torch.where(t>=SWING_START+params[:,4]*params[:,5],1.2,.10)
        return torch.clamp(q,self.bounds[:,0],self.bounds[:,1])

    def rollout(self,contexts,actions,video=None):
        self.reset(contexts)
        params_np=decode_action(actions);params=self.tensor(params_np)
        keys=['q','qd','ball','ball_velocity','tip','contact_force','action']
        history={k:[] for k in keys}
        for i in range(STEPS):
            q=self.action_at(i/FPS,params)
            forces=torch.stack([self.physics(q) for _ in range(4)]).max(dim=0).values
            tip=self.robot.data.body_pos_w[:,5]+quat_apply(self.robot.data.body_quat_w[:,5],self.tip_offset)-self.origins
            values=[self.robot.data.joint_pos,self.robot.data.joint_vel,self.ball.data.root_pos_w-self.origins,
                    self.ball.data.root_lin_vel_w,tip,forces,q]
            for k,v in zip(keys,values):history[k].append(v.clone())
            if video is not None and i%2==0:video.append_data(self.frame())
        data={k:torch.stack(v).cpu().numpy() for k,v in history.items()}
        releases=SWING_START+params_np[:,4]*params_np[:,5]
        reports=score_rollouts(data,contexts,releases)
        return reports,data

    def frame(self):
        for _ in range(2):self.sim.render()
        self.camera.update(1/FPS,force_recompute=True)
        self.cup_camera.update(1/FPS,force_recompute=True)
        frame=self.camera.data.output['rgb'][0,:,:,:3].cpu().numpy().copy()
        inset=self.cup_camera.data.output['rgb'][0,:,:,:3].cpu().numpy()
        frame[333:593,534:794]=[13,22,34]
        frame[335:591,536:792]=inset
        return frame
