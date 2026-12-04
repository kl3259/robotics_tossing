# 抓球 → Kobe 右臂动作 → 远杯入球

项目：`C:\Users\jiayu\Desktop\courses\robotics\mambaback-sim`。本轮完成真实 PhysX 抓球、持球举臂、松爪、自由飞行、杯壁碰撞及杯内停留，并保存视频。

## 已完成的结果

- 桌面球中心初值 `(0.0025, -0.22, 0.0205) m`，杯心 `(0.52, -0.05, 0) m`，两者水平距离 **54.47 cm**。杯子内半径约 7.5 cm、高 10 cm；球半径 2 cm、质量 2.7 g。
- 主演示完整成功。球约在 **7.75 s** 脱离夹爪，从约 **52.2 cm** 高处，以 `(1.50, -0.061, 0.825) m/s` 的速度发射；连续无接触飞行约 **0.417 s / 59.9 cm**，进入杯子后稳定停留至少 2 秒。
- 独立测试 **63/64 成功（98.44%）**：球 X/Y 各扰动 ±3 mm，杯 X/Y 各扰动 ±1 cm，seed 500000–500063。唯一失败 seed 500050 已完成抓取、举球、飞行、入杯，但未满足杯内保持两秒。这个测试率只适用于该小范围和声明的仿真配置。
- 主视频 `artifacts/kobe_throw/run_001/demos/Kobe_pickup_throw_cup_500000.mp4`：**1280×720、60 fps、17.67 秒**，包含 12 秒完整流程及出手至入杯的 0.25× 回放。杯子近景来自同一物理场景的第二台相机。
- 自由飞行位置拟合得到重力加速度约 **-9.786 m/s²**，竖直抛物线拟合 RMSE 约 **0.044 mm**。逐帧状态、关节指令和参数均已保存。

## 如何连接 Kobe 动作

动作参考沿用上一轮由 [ASAP 官方 Kobe 数据](https://github.com/LeCAR-Lab/ASAP/blob/df5320cc47dd8cad97961bdfabfe402dd62ad999/humanoidverse/data/motions/raw_tairantestbed_smpl/video_Kobe_level1_amass.npz) 映射出的 `assets/asap/kobe_so101_reference.npz`。用户选择的是固定基座 SO101 的右臂部分。

本轮使用分阶段控制：

1. 0–4.5 s：逆运动学靠近球，物理闭爪、抓取、抬升并稳定持球。
2. 4.5–6.5 s：持球从抬升位过渡到 Kobe 参考准备位。
3. 6.5–7.6 s：执行参考轨迹的准备段，并短暂保持。
4. 7.6 s 起：加速执行参考轨迹中的伸臂段；按优化参数松爪，继续随挥。
5. 之后由球的真实动力学产生飞行、碰撞和停留。

为实现远投，本轮重新优化了时间尺度、瞄准 pan 偏置、松爪时机及小幅肩/肘/腕姿态偏置。使用 **CEM（交叉熵参数搜索）**，12 轮、每轮 96 个完整物理回合，共 **1,152 个优化回合**；另有 96 个初始探测回合和 64 个独立测试。最优参数见 `best.json`，每轮参数分布、奖励和成功数量见 `training.json` 与 `population_*.npz`。

该完整任务以 Kobe 参考轨迹驱动 PD 控制器，未在本轮训练新 PPO 网络或直接运行上一轮的慢动作跟踪网络。原 BC、PPO 和 ASAP 模型保持在各自目录。本轮快速出手时的关节参考跟踪 RMSE 约 **20.9°**，包含快速时间缩放产生的动态滞后，不能与上一轮 4 秒慢动作的 1.05° 指标混用。视频展示的是受 SO101 形态和速度约束适配的 Kobe 手臂动作，不涉及跳跃、全身后仰或 NBA 标准姿态认证。

## 物理与成功判定

Isaac Sim 5.1 / Isaac Lab 2.3；物理 240 Hz、控制 60 Hz。机器人带自碰撞、关节限位和隐式 PD（Kp=17.8、Kd=0.6、仿真力矩上限 2.5 Nm、速度上限 6 rad/s）；夹爪及球沿用原抓球环境。以上是仿真设置，不是实测硬件标定。

球的根状态只在 reset 设置。回合中没有把球固定到夹爪、传送到杯中或指定球的发射速度。杯底和 32 段杯壁均有真实碰撞。较大的桌面只为覆盖更远的杯位。

一次完整成功必须同时满足：稳定抓起球；持球到达高于桌面 28 cm 的准备位；出手后的同一连续无接触飞行不少于 8 个控制步、水平移动超过 20 cm；该飞行在下降穿过杯口时球心位于扣除球半径后的杯内区域；最后两秒始终留在杯内。主演示额外核对向上的发射速度和离手后上升，避免把单纯下落当作投射。初始探测曾出现短暂离手后再接触手部的情况，最终检查从所有候选区间中选择满足完整条件的连续飞行段，不合并多个接触间隔。

`verify.py` 独立重算抓球、持球和停留判定，检查连续无接触飞行、抛物线重力拟合、USD 正运动学与 PhysX 末端位置，以及保存的关节指令确实来自声明的 Kobe 参考轨迹。

## 保存内容与复现

- `artifacts/kobe_throw/run_001/best.json`：优化后的六个动作参数。
- `training.json`、`population_*.npz`、`probe.json`、`probe.npz`：完整搜索记录；初始 probe 使用早期诊断判定，正式结果以 `test.json` 和 `verification.json` 为准。
- `test.json`、`test.npz`：64 个测试，包括失败回合。
- `demos/episode_500000.json`、`.npz`：成功演示的全部状态、动作和指标。
- `demos/raw_500000.mp4`：无文字叠层的原始仿真视频。
- `verification.json`、`RESULTS.json`：核验结果与汇总。

```powershell
Set-Location C:\Users\jiayu\Desktop\courses\robotics\mambaback-sim
.\run_kobe_throw.ps1 -Stage video
.\run_kobe_throw.ps1 -Stage verify
.\run_kobe_throw.ps1 -Stage test
.\run_kobe_throw.ps1 -Stage report
```

重新优化时使用新目录：

```powershell
.\.venv\Scripts\python.exe -m kobe_throw.search --mode train --num-envs 96 --iterations 12 --initial artifacts/kobe_throw/run_001/initial.json --out artifacts/kobe_throw/run_002
```

这是仿真结果，真实 SO101 的抓取摩擦、夹爪形状、延迟和电机参数仍需独立标定。没有运行实体机械臂。
