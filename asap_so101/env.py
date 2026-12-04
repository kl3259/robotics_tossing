"""Actual PhysX SO101 articulation. State writes occur only on episode reset."""
import numpy as np
import torch
import isaaclab.sim as sim
from isaaclab.scene import InteractiveScene,InteractiveSceneCfg
from isaaclab.assets import Articulation,ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.sensors import Camera,CameraCfg
from isaaclab.utils.math import quat_apply
from kinematics import TIP
from runtime import ROOT
from .config import SOURCE,TARGET,REFERENCE,FPS,STEPS,ARM_NAMES

class PoseEnv:
    def __init__(self,n=64,render=False):
        self.n=n;self.render_enabled=render
        self.sim=sim.SimulationContext(sim.SimulationCfg(dt=1/240,device='cuda:0',
            physx=sim.PhysxCfg(solver_type=1,min_position_iteration_count=16,min_velocity_iteration_count=4)))
        self.device=self.sim.device
        self.scene=InteractiveScene(InteractiveSceneCfg(num_envs=n,env_spacing=2.,replicate_physics=True))
        p='/World/envs/env_0'
        table=sim.CuboidCfg(size=(1.2,1.2,.04),collision_props=sim.CollisionPropertiesCfg(contact_offset=.001),
            visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.12,.17,.22),roughness=.8))
        table.func(p+'/Table',table,translation=(0.,0.,-.02))
        light=sim.DomeLightCfg(intensity=850,color=(.95,.97,1.));light.func('/World/Light',light)
        self.robot=Articulation(ArticulationCfg(prim_path='/World/envs/env_.*/Robot',
            spawn=sim.UsdFileCfg(usd_path=str(ROOT/'assets/robots/so101_follower.usd'),
                articulation_props=sim.ArticulationRootPropertiesCfg(fix_root_link=True,enabled_self_collisions=True,
                    solver_position_iteration_count=16,solver_velocity_iteration_count=4)),
            init_state=ArticulationCfg.InitialStateCfg(pos=(0.,0.,.001),joint_pos={'.*':0.}),
            actuators={'arm':ImplicitActuatorCfg(joint_names_expr=ARM_NAMES,stiffness=SOURCE['kp'],damping=SOURCE['kd'],
                effort_limit_sim=2.5,velocity_limit_sim=6.),
                'gripper':ImplicitActuatorCfg(joint_names_expr=['gripper'],stiffness=2.,damping=.1,effort_limit_sim=.03,velocity_limit_sim=6.)}))
        self.scene.clone_environments(copy_from_source=False);self.origins=self.scene.env_origins
        if render:
            self.camera=Camera(CameraCfg(prim_path='/World/Camera',height=600,width=800,data_types=['rgb'],
                spawn=sim.PinholeCameraCfg(focal_length=30.,horizontal_aperture=36.,clipping_range=(.01,100.))))
        self.sim.reset()
        if self.robot.joint_names != ARM_NAMES+['gripper']:
            raise RuntimeError(f'Unexpected joint ordering: {self.robot.joint_names}')
        self.bounds=self.robot.data.soft_joint_pos_limits[0].clone()
        ref=np.load(REFERENCE,allow_pickle=False)
        self.ref=self.tensor(ref['q']);self.refd=self.tensor(ref['qd'])
        self.tip_offset=self.tensor(TIP)[None].expand(n,-1)
        self.delay_steps=0;self.prev=self.ref[0].expand(n,-1).clone()
        if render:self.camera.set_world_poses_from_view(self.origins[:1]+self.tensor([[-.65,-.70,.55]]),self.origins[:1]+self.tensor([[.03,0.,.20]]))

    def tensor(self,x):return torch.as_tensor(x,device=self.device,dtype=torch.float32)
    def set_domain(self,name):
        cfg=SOURCE if name=='source' else TARGET
        kp=self.tensor([[cfg['kp']]*5+[2.]]).expand(self.n,-1).clone()
        kd=self.tensor([[cfg['kd']]*5+[.1]]).expand(self.n,-1).clone()
        self.robot.write_joint_stiffness_to_sim(kp);self.robot.write_joint_damping_to_sim(kd)
        self.delay_steps=cfg['delay_steps'];self.domain=name
    def reset_state(self,q,qd=None,prev=None):
        if qd is None:qd=torch.zeros_like(q)
        self.robot.write_joint_state_to_sim(q,qd);self.robot.set_joint_position_target(q)
        self.robot.reset();self.prev=q.clone() if prev is None else prev.clone()
        self.robot.update(1/240)
    def step(self,command):
        command=torch.clamp(command,self.bounds[:,0],self.bounds[:,1])
        applied=self.prev if self.delay_steps else command
        self.prev=command.clone()
        self.robot.set_joint_position_target(applied);self.robot.write_data_to_sim()
        for _ in range(4):
            self.sim.step(render=False);self.robot.update(1/240)
        return self.robot.data.joint_pos.clone(),self.robot.data.joint_vel.clone()
    def tip(self):
        return self.robot.data.body_pos_w[:,5]+quat_apply(self.robot.data.body_quat_w[:,5],self.tip_offset)-self.origins
    def references(self,seeds):
        # Disjoint deterministic seeds for train/validation/test. The robot
        # mounting heading varies by +/-0.025 rad; tempo/amplitude by +/-8/4%.
        ctx=[]
        for seed in seeds:
            r=np.random.default_rng(int(seed));ctx.append([r.uniform(.92,1.08),r.uniform(.96,1.04),r.uniform(-.025,.025),*r.uniform(-.035,.035,5)])
        ctx=self.tensor(ctx);idx=torch.arange(STEPS+1,device=self.device)[:,None]*ctx[:,0]
        idx=idx.clamp(0,STEPS);lo=idx.long();hi=(lo+1).clamp(max=STEPS);w=(idx-lo)[...,None]
        q=(self.ref[lo]*(1-w)+self.ref[hi]*w)
        center=self.ref.mean(0);q=center+(q-center)*ctx[None,:,1,None];q[:,:,0]+=ctx[None,:,2]
        q=torch.clamp(q,self.bounds[:,0]+.04,self.bounds[:,1]-.04)
        qd=torch.gradient(q,spacing=(1/FPS,),dim=(0,))[0]
        initial=q[0].clone();initial[:,:5]+=ctx[:,3:]
        return q,qd,initial,ctx
    def frame(self):
        for _ in range(2):self.sim.render()
        self.camera.update(1/FPS,force_recompute=True)
        return self.camera.data.output['rgb'][0,:,:,:3].cpu().numpy().copy()
