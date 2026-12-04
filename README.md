# MambaBack：SO101 抓球与投杯

本指南按 `run.sh` 操作笔记整理为「电机校准 → 可选 home 示教 → 轨迹部署 → 球/夹爪校准 → 杯校准 → 投掷」。下面保留本组已用参数；按步骤分段运行，中间包含手动摆位和交互输入。仓库不提供把所有动作连续执行的一键 `run.sh`。

## 0. 环境与设备

使用已安装 LeRobot（Feetech）、NumPy 和 OpenCV 的 Python 3.12 环境；真机操作不需要 Isaac Sim。首次使用先克隆本仓库，在项目根目录安装：

```bash
git clone https://github.com/kl3259/robotics_tossing.git
cd robotics_tossing
python3.12 -m venv .venv-arm
source .venv-arm/bin/activate
python -m pip install -r requirements-arm.txt
cd hardware

PORT=/dev/cu.usbmodem5A680129901
USB_SERIAL=5A68012990
CALIBRATION="$HOME/.cache/huggingface/lerobot/calibration/robots/so_follower/group9_follower.json"
```

依赖固定到原项目记录的 LeRobot 源码版本，见 [requirements-arm.txt](requirements-arm.txt)。已配置环境直接进入本仓库的 `hardware/` 并设置以上变量。后续命令均在该目录执行。`sim_deploy.py`、`teach_replay.py` 默认串口和序列号与上面相同；更换设备时给这些命令加上 `--port "$PORT" --usb-serial "$USB_SERIAL"`。

<details>
<summary>Intel Mac：使用 Conda 安装 CPU 版 PyTorch</summary>

在仓库根目录执行以下步骤，替代上面的虚拟环境创建和依赖安装；随后进入 `hardware/` 并设置端口变量。

```bash
conda create -n so101-arm --override-channels -c conda-forge python=3.12 pytorch=2.10.0 torchvision=0.25.0 'numpy>=2,<2.3' pip
conda activate so101-arm
python -m pip install -c constraints-macos-intel.txt -r requirements-arm.txt
```

</details>

## 1. 电机校准（首次或重新装配后）

```bash
lerobot-calibrate \
  --robot.type=so101_follower \
  --robot.port=/dev/tty.usbmodem5A680129901 \
  --robot.id=group9_follower
```

校准保存到 `$CALIBRATION`。用于仿真映射的中位姿态应为：上臂竖直、前臂水平向前、手腕伸直、夹爪向前、底座朝前。

## 2. Home 与端点示教（可选，独立基础测试）

此步骤用于 `so101_home_and_toss.py`；后面的 `sim_deploy.py` 使用保存的仿真轨迹，不依赖这组示教文件。先托住机械臂并释放力矩，再手动摆好持球 home。快照采用新建模式，不覆盖旧文件，因此每次重新示教使用新目录。

```bash
python teach_replay.py release
POSE_DIR="poses/session_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$POSE_DIR"
# 手动摆好 home 后保存
python so101_home_and_toss.py teach-home --port "$PORT" --usb-serial "$USB_SERIAL" --home "$POSE_DIR/home.json"
python so101_home_and_toss.py read --port "$PORT" --usb-serial "$USB_SERIAL" --snapshot "$POSE_DIR/start.json"
python so101_home_and_toss.py plan --home "$POSE_DIR/home.json" --snapshot "$POSE_DIR/start.json"
python so101_home_and_toss.py run --port "$PORT" --usb-serial "$USB_SERIAL" --home "$POSE_DIR/home.json"
```

`run` 会执行回 home、摆臂、返回 home 的完整动作。若要示教带释放的投掷终点：托住机械臂、释放力矩，只改变肩抬升和腕俯仰并打开夹爪；肩摆至少 12°，两个运动关节各距 home 不超过 30°。

```bash
python teach_replay.py release
# 手动摆好终点，夹爪打开
python so101_home_and_toss.py read --port "$PORT" --usb-serial "$USB_SERIAL" --snapshot "$POSE_DIR/throw_end.json"
# 手动回 home、恢复持球姿态，然后记录新的起点
python so101_home_and_toss.py read --port "$PORT" --usb-serial "$USB_SERIAL" --snapshot "$POSE_DIR/throw_start.json"
python so101_home_and_toss.py plan --home "$POSE_DIR/home.json" --snapshot "$POSE_DIR/throw_start.json" --throw-end "$POSE_DIR/throw_end.json"
python so101_home_and_toss.py run --port "$PORT" --usb-serial "$USB_SERIAL" --home "$POSE_DIR/home.json" --throw-end "$POSE_DIR/throw_end.json"
```

`read` 只记录姿态，不会把机械臂移回 home；`plan --snapshot` 只做离线检查，不保存执行计划，所以 `run` 也要传入相同的 `--home` 和 `--throw-end`。

## 3. 部署仿真轨迹

```bash
python sim_deploy.py convert --calibration "$CALIBRATION"
python sim_deploy.py run
```

`convert` 离线转换并检查轨迹；`run` 按提示逐段执行抓取、准备和挥臂。默认输入为 `../artifacts/kobe_throw/run_001/demos/episode_500000.npz`。这里显式指定 `group9_follower.json`，因为脚本原默认文件名为 `group9.json`。

## 4. 球视觉与夹爪校准

按提示把球放到夹爪正下方，校准期间保持球不动。`2409` 是本组夹住球时的编码器值，换夹爪配置需重新测量。

```bash
python sim_deploy.py vision-calibrate --camera 0 --grip-closed-raw 2409
# 托住机械臂后释放力矩
python teach_replay.py release
python sim_deploy.py grip-calibrate --grip-load 200

# 试跑：找球、抓球、按固定方向投掷
python sim_deploy.py vision --swing-speed 0.5 --pick-depth-mm 15
# 可选：提高挥臂速度
python sim_deploy.py vision --swing-speed 0.6 --pick-depth-mm 15
```

`vision` 不搜索杯子。`--pick-depth-mm 15` 是夹取时指尖相对球心的高度（mm）。视觉校准保存在 `vision/vision_calibration.json`；相机安装、电机校准或关节映射变化后，重新做本节及杯校准。

## 5. 杯识别与近/远视角校准

默认识别橙色球、红色杯。杯放在机械臂左侧（−90°），交互提示时输入从底座旋转轴到杯中心的距离，单位 cm。

```bash
python sim_deploy.py camera-check --camera 0
# 近杯：提示距离时输入 30
python sim_deploy.py cup-calibrate --calibrate-angle-deg -90
# 远杯：提示距离时输入 65
python sim_deploy.py cup-calibrate --cup-view far --calibrate-angle-deg -90

python sim_deploy.py find-cup
# 可选：仅使用远杯视角
python sim_deploy.py find-cup --cup-views far
```

## 6. 日常操作：找杯 → 抓球 → 投掷

完成校准且设备配置未变时，直接运行：

```bash
python sim_deploy.py cup-throw --pick-depth-mm 15
# 可选：瞄准方向向右修正 2°
python sim_deploy.py cup-throw --pick-depth-mm 15 --aim-angle-offset-deg 2

# 操作结束，托住机械臂后释放力矩
python teach_replay.py release
```

`cup-throw` 默认挥臂速度为 `0.6`，只根据杯位置调整方向；默认不会按杯距自动改变速度。运行后力矩保持开启，释放前需要托住机械臂。

## 仿真与项目资料

上传内容遵循源项目 `.gitignore`，不包含 `third_party/`、`work/`、运行日志和机器人 USD。需要重新运行仿真时，在支持的 Windows/NVIDIA 环境运行 `setup.ps1` 获取依赖和机器人资产；详细步骤见下方仿真说明。

- [原始仿真说明、训练与评估](SIMULATION.md)
- [Kobe 投杯任务](kobe_throw/README.md) · [ASAP 模块](asap_so101/README.md)
- [原真机环境版本记录](hardware-environment.json)
