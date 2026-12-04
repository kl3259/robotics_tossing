# MambaBack：SO101 单杯短抛仿真

项目目录：`C:\Users\jiayu\Desktop\courses\robotics\mambaback-sim`

本地流程包含两个阶段：固定杯位的时序 BC 基线，以及随机球位、杯位下的分层 PPO。两者都通过完整的物理抓取、抬升、投掷、自由飞行、杯内停留来评估，并保存模型、逐帧轨迹和视频。

## Kobe：抓球后投进远杯

已完成球杯水平距离 54.5 cm 的完整物理流程，独立扰动测试 63/64 成功，并保存带杯子近景和慢动作回放的视频。详见 [完整投杯任务说明](kobe_throw/README.md)。入口：`run_kobe_throw.ps1`。

## ASAP：Kobe 右臂姿态仿真

新增 SO101 动作预训练、delta 动作模型和冻结 delta 后微调流程。方法、范围、复现命令见 [ASAP 模块说明](asap_so101/README.md)，实际结果见 `artifacts/asap/run_001/RESULTS.json`。入口：`run_asap.ps1`。

## PPO：随机球位与杯位

本轮完成 80 次更新、10,240 个物理回合，训练约 21 分钟。按固定验证集选择第 30 轮模型（128/128 成功）。随后冻结模型，在 seed 50000–50255 的独立随机测试中 **256/256 成功**；相同位置上的原固定投掷参数为 **213/256（83.2%）**。PPO 样本成功率的 Wilson 95% 区间为约 98.52%–100%，不能据此保证任意新场景都成功。额外的 16 个范围角点组合中，PPO 为 **16/16**，固定参数为 **3/16**。

PPO 使用 128 个并行 Isaac Lab 场景。球的初始 X/Y 各在中心值 ±1.5 cm 内均匀随机，杯的 X/Y 各在中心值 ±4 cm 内均匀随机；四个坐标独立采样。球位范围相比旧 BC 数据的 ±2 mm 扩大 7.5 倍，杯位从固定改为随机。训练前 20 轮逐步将范围从 50% 扩展到 100%。

这是**分层、参数化动作的 PPO**：根据初始球 XY、目标杯 XY 的 4 维观测，一次预测 6 个有界投掷参数（水平转动、肩/肘/腕目标、挥臂时长、松爪时刻比例），再由固定的轨迹控制器在 60 Hz 下执行。抓取、抬升由逆运动学和阶段控制器完成。每个 PPO 动作对应一个 8 秒物理回合，不是每帧关节反馈策略，也不使用相机识别结果。任务状态从仿真读取。

Actor/Critic 分别为两层 64 单元 Tanh 网络。Actor 输出 tanh 压缩的高斯动作，初始均值对应原短抛参数；后续仅由真实 rollout 奖励和 PPO-Clip 更新，没有 BC 监督项或专家替换失败动作。一个回合只有一个高层决策，因此回报为终局奖励，优势为 `R - V(context)`，不需要 GAE 或下一状态 bootstrap。概率比在压缩前的同一采样点计算，固定 tanh 变换的雅可比在比值中抵消；`validate_ppo.py` 对此进行了数值核验。

奖励包含成功抬升、下降到杯口高度时的目标距离、真实飞行、最终停留和完整成功奖励；后四项由成功抓取门控。距离奖励帮助探索，不能替代下面的严格成功标准。球状态只在 reset 写入，回合内没有吸附、绑定、传送或指定发射速度。杯子是可在 reset 移动的整体运动学刚体，其底部和 32 段真实碰撞壁一起移动。

保存位置：

- `artifacts/ppo/run_001/initial.pt`、`best.pt`、`latest.pt`：初始、验证集最佳和最后的网络权重。
- `artifacts/ppo/run_001/checkpoints/`、`optimizer.pt`：中间模型及优化器状态。
- `artifacts/ppo/run_001/config.json`、`training.json`、`progress.jsonl`：超参数、每轮奖励、成功率、KL、探索标准差和随机种子。
- `artifacts/ppo/run_001/validation.json`、`training_curves.png`：固定验证集与训练曲线。验证集仅选模型，不产生梯度。
- `artifacts/ppo/evaluation/`：独立测试全部成功/失败记录、逐步物理轨迹，以及在相同位置运行固定投掷参数的基线对比。
- `artifacts/ppo/corner_evaluation/`：随机范围 16 个角点的额外压力测试。
- `artifacts/ppo/demos/`：确定性 PPO 演示 MP4、NPZ 轨迹、位置、动作参数、严格判定与自由落体加速度检查。
- `artifacts/ppo/RESULTS.json`：本轮训练和测试的汇总；请以该文件中的实际计数为准。

```powershell
Set-Location C:\Users\jiayu\Desktop\courses\robotics\mambaback-sim

# 新开一轮训练：新目录避免覆盖已有实验
.\run.ps1 -Mode ppo-train -RunDir artifacts/ppo/run_002 -Iterations 80 -NumEnvs 128

# 评估已保存的最佳模型，使用独立位置样本，并与原固定参数对比
.\run.ps1 -Mode ppo-evaluate -Episodes 256 -SeedStart 50000

# 录制一个指定位置样本；是否成功会单独判定，不保证任意 seed 都成功
.\run.ps1 -Mode ppo-video -SeedStart 50000

# 画训练曲线 / 检查 PPO 概率比
.\run.ps1 -Mode ppo-plot
.\run.ps1 -Mode ppo-validate

# 16 个极端组合位置的压力测试
.\.venv\Scripts\python.exe evaluate_ppo.py --corners --num-envs 16 --baseline --out artifacts/ppo/corner_evaluation

# 从保存的高层参数重做物理回合，检查重现性
.\.venv\Scripts\python.exe record_ppo.py --seeds 50000 --replay artifacts/ppo/demos/ppo_seed_50000.npz --out artifacts/ppo/replay
```

训练、验证、测试的位置种子分别从 1000000、40000、50000 开始。训练不使用测试样本；模型按验证集成功率、再按平均奖励选择。视频属于从测试成功样本中挑选的展示，不能替代完整测试成功率。改变并行环境数量可能改变 PhysX 浮点细节，录制和重放都重新执行成功检查。

## 已保存的内容

- `artifacts/expert_demo/demo.mp4`：参数化专家控制器的成功示范，8 秒，800×600，30 fps。
- `artifacts/expert_demo/trajectory.json`：60 Hz 的关节状态、关节目标、球位、球速、接触力和阶段。
- `artifacts/expert_demo/metrics.json`：抓取、自由飞行、杯内停留检查结果。
- `artifacts/expert_demo/physics_validation.json`：根据实测球速差分验证重力，并检查失败案例能被判定器拒绝。
- `artifacts/demonstrations/episode_*.npz`：12 条成功示范，初始球位 XY 各在 ±2 mm 内变化。
- `artifacts/lerobot_dataset/`：LeRobotDataset v3，本地数据，不上传；12 个 episode，共 5,760 帧，60 Hz。
- `artifacts/policy/bc_policy.pt`：PyTorch 时序 BC 网络权重。
- `artifacts/policy/training.json`：训练日志及按 episode 划分的训练/验证集。
- `artifacts/policy_evaluation/evaluation.json`：新的 10 次仿真测试，包含全部成功和失败。
- 这组测试使用 seed 2000–2009，结果 **10/10 成功**，仅适用于上述固定杯位和 ±2 mm 球位变化。
- `artifacts/policy_evaluation/video_evaluation.json`：录制模型演示时的独立检查。
- `artifacts/policy_evaluation/rollout_2000.mp4`：训练后模型的成功演示。
- `artifacts/replay/replay.mp4`：保存的专家关节指令在物理引擎中的重放，已再次通过成功检查。
- `artifacts/environment-versions.json`：实际安装的依赖版本。

## 运行

已有隔离环境可直接使用，不需要改动旁边的 `lerobot` 项目或已有 Conda 环境。

```powershell
Set-Location C:\Users\jiayu\Desktop\courses\robotics\mambaback-sim

# 重新生成专家示范视频
.\run.ps1 -Mode demo

# 从已保存的关节指令重放：仍由物理引擎计算球运动
.\run.ps1 -Mode replay

# 运行已训练模型，并保存视频
.\run.ps1 -Mode video -SeedStart 1000

# 运行新的 10 次模型测试
.\run.ps1 -Mode evaluate -Episodes 10 -SeedStart 2000

# 独立核验成功示范及失败判定
.\run.ps1 -Mode validate
```

视频和日志写入 `artifacts/`、`work/`。重复执行同一命令会更新相应结果；如果需要保留多轮实验，请先备份对应目录。模型运行使用 `evaluate_bc.py`，不会调用专家控制器替它决定动作。

重新采集、训练：

```powershell
.\run.ps1 -Mode collect
.\run.ps1 -Mode train
```

重新导出 LeRobot 数据时，请使用一个尚不存在的目录：

```powershell
& C:\Users\jiayu\miniconda3\envs\lerobot\python.exe export_lerobot.py --output artifacts\lerobot_dataset_new
```

现有 LeRobot 环境为 0.6.2。数据不含图像列；演示视频独立保存。读取本地数据时，在项目目录运行并指定短缓存路径，可避免 Windows 的长路径锁文件错误：

```python
import os
os.environ['HF_DATASETS_CACHE'] = 'work/hf'
os.environ['HF_HUB_OFFLINE'] = '1'
from lerobot.datasets.lerobot_dataset import LeRobotDataset
dataset = LeRobotDataset(
    'local/mambaback-so101-short-toss',
    root='artifacts/lerobot_dataset',
    video_backend='pyav',
)
print(dataset.num_episodes, len(dataset))
```

新环境安装使用 `setup.ps1`。核心版本：Python 3.11、Isaac Sim 5.1.0、Isaac Lab 2.3.0、PyTorch 2.7.0 CUDA 12.8、LeIsaac 0.4.0。当前机器是 Windows 11、RTX 3090、驱动 610.88。`runtime.py` 显式设置 `--/app/vulkan=false` 使用 DirectX 12，已解决这台机器上的 Vulkan 启动崩溃。使用 `app.close(skip_cleanup=True)` 避免该运行时退出清理阶段挂起，所有产物在退出前写完。

## 场景与物理

- 使用 LeIsaac 官方 SO101 USD 模型，不用几何示意机械臂。
- 球直径 40 mm、质量 2.7 g；球由自由刚体和接触物理驱动。
- 杯子内切半径 75 mm、高度 100 mm，32 段壁面加底面构成真实中空碰撞几何。
- BC 场景杯位固定为 `(0.0025, -0.43, 0)` m，默认球位为 `(0.0025, -0.22, 0.0205)` m；PPO 在这些中心值附近按上述范围随机采样。
- 物理频率 240 Hz、控制频率 60 Hz、视频 30 fps。
- 机械臂输入为 6 个关节位置目标，单位弧度；关节限位、速度和力矩限制由仿真执行。
- 球只在 episode reset 时设置初始状态。episode 内不绑定球、不改写球位置、不赋予球发射速度。
- 夹爪控制力矩经过针对轻球的仿真调试；尚未依据真机电机、摩擦和释放延迟做系统辨识。

成功必须同时满足：

1. 球底部高于桌面 3 cm，且在夹爪附近持续保持超过 1 秒。
2. 松爪后出现连续无接触飞行，至少 3 个控制采样，水平位移超过 6 cm。
3. 最后连续 2 秒球都在杯壁实际多边形内部、低于杯口。使用球半径检查净空，仅保留 0.2 mm 数值容差。

默认专家示范的连续无接触飞行为约 0.167 秒、水平位移约 0.131 m；实测自由飞行竖直加速度约 -9.80 m/s²，与设定重力 -9.81 m/s² 一致。

## 模型范围

旧的 **固定目标、时序条件 BC 基线**保留不变：归一化动作时钟 + Fourier 特征 → 三层 256 单元 ELU 网络 → 六个关节目标。神经网络本身开环，底层关节伺服根据物理状态跟踪目标。训练使用 10 条示范，另 2 条仅用于离线验证。它不是 ACT；使用 `evaluate_bc.py` 运行。新增 PPO 使用 `evaluate_ppo.py`，两类权重都不能直接传给 `lerobot-rollout`。

数据集保存了 19 维观测（6 个关节位置、6 个速度、3 维球位、3 维目标杯位、1 个归一化时钟），便于后续改为状态反馈策略或加入相机数据。当前模型实际只使用时钟。初版直接使用状态和时钟的 BC 在仿真评估中只有 1/10 成功，失败日志和旧权重保存在 `work/state_bc_pilot/`，没有将离线误差低当作任务成功。

当前 PPO 的泛化范围是一个杯子在给定平面范围内的位置变化，仍使用同一种抓取/短抛技能。没有完成四杯任务、视觉定位、端到端关节 PPO、实时反馈纠偏、ASAP 残差动作模型或真机迁移。学习到的参数与当前仿真摩擦、夹爪力度和释放延迟有关，上真机前还需辨识与校准。

## 来源与复现

- LeIsaac：<https://github.com/LightwheelAI/leisaac>，本地版本提交 `24d3bcd3f1e4585740fc79921782c41617237812`；上游代码及许可证位于 `third_party/leisaac/`。
- SO101 资产：<https://huggingface.co/LightwheelAI/leisaac_env/blob/main/assets/robots/so101_follower.usd>。
- USD SHA256：`64a877c3b82cdc4a48ab8a1f321a2dd3ef7c55d4b10bce222b58c530d978ae58`。
- 安装兼容性：<https://lightwheelai.github.io/leisaac/docs/getting_started/installation/>。
- PPO-Clip 目标函数：<https://spinningup.openai.com/en/latest/algorithms/ppo.html>。
- Isaac Lab 并行场景 API：<https://isaac-sim.github.io/IsaacLab/v2.3.0/source/api/lab/isaaclab.scene.html>。

`task_config.py` 是尺寸、频率和杯位的入口；`toss_env.py` 定义物理场景；`expert.py` 定义示范动作及成功判定；`inspect_geometry.py` 从官方 USD 导出关节结构，用于运动学计算。

PPO 相关代码独立于旧 BC：`ppo_config.py` 定义随机范围和动作边界，`ppo_env.py` 定义并行物理回合，`ppo_policy.py` 定义概率策略，`train_ppo.py` 执行 PPO 更新，`ppo_metrics.py` 定义奖励与成功检查。
