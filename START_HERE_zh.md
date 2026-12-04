# MambaBack · SO-101 项目交接

> 本文保留原始交接记录，描述的是 2026-11-30 的离线包。当前真机操作请以 [README.md](README.md) 为准；原仿真说明见 [SIMULATION.md](SIMULATION.md)。Git 版本按原 `.gitignore` 不包含 `third_party/`、`work/`、日志与机器人 USD，原文中的这些路径需要自行安装或重新生成。`MANIFEST.sha256` 已更新为本次提交的子目录文件清单。

这份包保存了固定杯位模仿学习、随机球位和杯位的 PPO、ASAP 投篮手臂动作适配，以及抓球后投进远杯的仿真结果。要看最终效果，可以直接播放 `artifacts/english_videos/SO101_Kobe_pickup_throw_far_cup_EN.mp4`。同目录的 `SO101_ASAP_Kobe_comparison_EN.mp4` 展示动作适配前后的对比。

## 从哪里找文件

| 任务 | 训练入口 | 已训练模型和参数 | 测试与回放 |
| --- | --- | --- | --- |
| 固定杯位模仿学习 | `collect_demos.py`、`train_bc.py` | `artifacts/policy/bc_policy.pt` | `artifacts/policy_evaluation/`、`artifacts/expert_demo/`、`artifacts/replay/` |
| 随机位置 PPO | `train_ppo.py` | `artifacts/ppo/run_001/`，含最优、最终权重、优化器及中间检查点 | `artifacts/ppo/evaluation/`、`corner_evaluation/`、`demos/`，后两者也在 `artifacts/ppo/` 下 |
| ASAP 姿态适配 | `run_asap.ps1`、`asap_so101/` | `artifacts/asap/run_001/` 中的 `pretrain_best.pt`、`delta_best.pt`、`finetune_best.pt` | 同目录的 `evaluation.json`、测试轨迹和 `demos/` |
| 抓球 → Kobe 抬臂前摆 → 远杯 | `kobe_throw/search.py`、`run_kobe_throw.ps1` | `artifacts/kobe_throw/run_001/best.json` 与 `assets/asap/kobe_so101_reference.npz` | 同一实验目录中的 `test.json`、`test.npz`、`verification.json`、`demos/` |

`artifacts/demonstrations/` 保存了原始示教轨迹。导出的 `artifacts/lerobot_dataset/` 包含 12 段、5,760 帧的状态和动作数据，视频单独保存。`assets/` 含 SO-101 USD、运动学参数、原始 Kobe 动作和映射后的关节轨迹。`work/` 保留实验日志及中间结果。`demo_videos/` 汇集原工程上层目录中的四个成片。历史记录中出现的绝对路径指向原实验电脑。

## 在 Windows 上复核仿真

将整个 ZIP 解压到较短的路径，在解压后的 `mambaback-sim` 目录打开 PowerShell。首次重建需要可用的 Python、网络和支持项目所用 Isaac Sim 的 NVIDIA GPU 环境。

```powershell
.\setup.ps1
.\run.ps1 -Mode validate
.\.venv\Scripts\python.exe validate_ppo.py --demo artifacts/ppo/demos/ppo_seed_50000.npz
.\run_asap.ps1 -Stage verify
.\run_kobe_throw.ps1 -Stage verify
```

`setup.ps1` 按项目约束重建 Python 3.11 仿真环境，安装 Isaac Sim 5.1.0、Isaac Lab 2.3.0 和 PyTorch 2.7.0（CUDA 12.8 构建），并核对机器人 USD 的 SHA-256。原始安装版本在 `artifacts/environment-versions.json`。最后四条命令从保存的轨迹或权重重新计算校验结果；它们会在解压目录写入报告。重新训练、采样和录制的命令见 `README.md`，请把新实验保存在新的运行目录或项目副本中。

## 准备连接真机

`hardware/so101_home_and_toss.py` 提供关节读取、示教、规划和按关节轨迹执行的入口。它使用现场示教姿态及编码器反馈。要在 SO-101 上运行学习到的策略，还需要实现与训练一致的观测构造、关节顺序和单位转换，以及策略输出到受限关节指令的映射。仿真里的整套远杯动作使用动作参考与搜索出的参数。已有真机记录在 `artifacts/hardware/`，目前可以确认夹爪往返经过现场观察，带球投掷入杯仍待真机验证。

包内的 `third_party/lerobot/` 是原电脑用于真机的 LeRobot 0.6.2 本地源码快照。仿真和真机分别使用 Python 3.11 和 3.12。换电脑时，可从项目根目录按下面方式单独建立真机环境。使用已有的 `lerobot` 环境时可以跳过创建和安装。

```powershell
conda create -n so101-hardware python=3.12 -y
conda activate so101-hardware
python -m pip install -e ".\third_party\lerobot[feetech]"
python -m serial.tools.list_ports -v
```

枚举端口后，将下一条命令中的两个占位值替换为**现场控制板**的串口和 USB 序列号。`read` 读取六轴寄存器并把结果保存为新的 JSON 文件。请使用尚未存在的输出文件名。

```powershell
python .\hardware\so101_home_and_toss.py read --port <COM端口> --usb-serial <USB序列号> --snapshot .\current_pose.json
```

`hardware/so101_throw_end.json` 是原设备的历史示教终点。打包时项目里没有 `hardware/so101_ball_home.json`。部署时需要在本机校准并示教合适的起始姿态，再核对关节方向、限位和可见运动。`plan --snapshot` 可用已保存的当前姿态和相应示教文件离线检查轨迹。单独的 `plan` 会连接控制板读取当前状态。

## 文件完整性与依赖

压缩包旁边的 `.sha256` 用于核对传输后的 ZIP。从 ZIP 所在目录运行 `Get-FileHash .\MambaBack_SO101_Project_20261130.zip -Algorithm SHA256`，和 `.sha256` 中的值比较。包内 `MANIFEST.sha256` 列出各文件的 SHA-256。`hardware-environment.json` 记录原 LeRobot 环境中的包版本和源码提交。

包内保留了 LeIsaac、LeRobot 源码和随附许可证。Python 虚拟环境、可重新下载的安装缓存、Hugging Face 派生缓存和 Git 元数据已排除。首次环境安装会下载依赖。
