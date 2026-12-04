# MambaBack: SO101 Ball Pickup and Cup Tossing

This guide follows the original `run.sh` workflow notes: motor calibration → optional home teaching → trajectory deployment → ball/gripper calibration → cup calibration → tossing. The examples retain the team's working parameters. Run each step separately, allowing time for manual positioning and interactive prompts. The repository does not include a one-shot `run.sh` that executes every motion in sequence.

## 0. Environment and Hardware

Use Python 3.12 with LeRobot (Feetech), NumPy, and OpenCV. Real-hardware operation does not require Isaac Sim. For a fresh setup, clone this repository and install from its root:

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

The LeRobot dependency is pinned to the revision recorded in the original project; see [requirements-arm.txt](requirements-arm.txt). If your environment is already configured, enter this repository's `hardware/` directory and set the variables above. Run all subsequent hardware commands from that directory. The default port and serial number in `sim_deploy.py` and `teach_replay.py` match these values. When using another controller, add `--port "$PORT" --usb-serial "$USB_SERIAL"` to those commands.

<details>
<summary>Intel Mac: install CPU PyTorch with Conda</summary>

From the repository root, use these commands instead of the virtual-environment creation and dependency installation above. Then enter `hardware/` and set the port variables.

```bash
conda create -n so101-arm --override-channels -c conda-forge python=3.12 pytorch=2.10.0 torchvision=0.25.0 'numpy>=2,<2.3' pip
conda activate so101-arm
python -m pip install -c constraints-macos-intel.txt -r requirements-arm.txt
```

</details>

## 1. Motor Calibration (First Setup or After Reassembly)

```bash
lerobot-calibrate \
  --robot.type=so101_follower \
  --robot.port=/dev/tty.usbmodem5A680129901 \
  --robot.id=group9_follower
```

Calibration is saved to `$CALIBRATION`. For the simulation-to-hardware mapping, the calibration middle pose should have the upper arm vertical, forearm horizontal and pointing forward, wrist straight, gripper pointing forward, and base facing forward.

## 2. Teach Home and a Throw Endpoint (Optional Standalone Test)

This step uses `so101_home_and_toss.py`. The later `sim_deploy.py` workflow uses a saved simulation trajectory and does not depend on these taught poses. Support the arm, release torque, and manually place it in the ball-holding home pose. Snapshot files are created without overwriting existing files, so use a new directory for each teaching session.

```bash
python teach_replay.py release
POSE_DIR="poses/session_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$POSE_DIR"
# Manually position the arm at home, then save the pose.
python so101_home_and_toss.py teach-home --port "$PORT" --usb-serial "$USB_SERIAL" --home "$POSE_DIR/home.json"
python so101_home_and_toss.py read --port "$PORT" --usb-serial "$USB_SERIAL" --snapshot "$POSE_DIR/start.json"
python so101_home_and_toss.py plan --home "$POSE_DIR/home.json" --snapshot "$POSE_DIR/start.json"
python so101_home_and_toss.py run --port "$PORT" --usb-serial "$USB_SERIAL" --home "$POSE_DIR/home.json"
```

`run` executes the full sequence: move to home, swing, and return home. To teach a throw endpoint with release, support the arm and release torque, then change only shoulder lift and wrist flexion and open the gripper. The shoulder movement must be at least 12°, and each of the two moving joints must remain within 30° of home.

```bash
python teach_replay.py release
# Manually position the arm at the throw endpoint with the gripper open.
python so101_home_and_toss.py read --port "$PORT" --usb-serial "$USB_SERIAL" --snapshot "$POSE_DIR/throw_end.json"
# Manually return home, restore the ball-holding pose, and capture a new start pose.
python so101_home_and_toss.py read --port "$PORT" --usb-serial "$USB_SERIAL" --snapshot "$POSE_DIR/throw_start.json"
python so101_home_and_toss.py plan --home "$POSE_DIR/home.json" --snapshot "$POSE_DIR/throw_start.json" --throw-end "$POSE_DIR/throw_end.json"
python so101_home_and_toss.py run --port "$PORT" --usb-serial "$USB_SERIAL" --home "$POSE_DIR/home.json" --throw-end "$POSE_DIR/throw_end.json"
```

`read` only records the pose; it does not move the arm home. `plan --snapshot` performs an offline check without saving an execution plan, so pass the same `--home` and `--throw-end` arguments to `run`.

## 3. Deploy the Simulation Trajectory

```bash
python sim_deploy.py convert --calibration "$CALIBRATION"
python sim_deploy.py run
```

`convert` converts and checks the trajectory offline. `run` prompts you through pickup, preparation, and swing. The default input is `../artifacts/kobe_throw/run_001/demos/episode_500000.npz`. Specify `group9_follower.json` explicitly because the script's default calibration filename is `group9.json`.

## 4. Ball Vision and Gripper Calibration

When prompted, place the ball directly beneath the gripper and keep it still during calibration. `2409` is the team's gripper encoder value for holding the ball; measure it again if the gripper configuration changes.

```bash
python sim_deploy.py vision-calibrate --camera 0 --grip-closed-raw 2409
# Support the arm before releasing torque.
python teach_replay.py release
python sim_deploy.py grip-calibrate --grip-load 200

# Trial: find the ball, pick it up, and throw in a fixed direction.
python sim_deploy.py vision --swing-speed 0.5 --pick-depth-mm 15
# Optional: increase swing speed.
python sim_deploy.py vision --swing-speed 0.6 --pick-depth-mm 15
```

`vision` does not search for the cup. `--pick-depth-mm 15` sets the fingertips' height relative to the ball center during pickup, in millimeters. Vision calibration is stored in `vision/vision_calibration.json`. Repeat this section and cup calibration after changing the camera mount, motor calibration, or joint mapping.

## 5. Cup Detection and Near/Far View Calibration

The default colors are an orange ball and a red cup. Place the cup to the arm's left (−90°). When prompted, enter the distance from the base rotation axis to the cup center in centimeters.

```bash
python sim_deploy.py camera-check --camera 0
# Near cup: enter 30 when prompted for the distance.
python sim_deploy.py cup-calibrate --calibrate-angle-deg -90
# Far cup: enter 65 when prompted for the distance.
python sim_deploy.py cup-calibrate --cup-view far --calibrate-angle-deg -90

python sim_deploy.py find-cup
# Optional: search using only the far view.
python sim_deploy.py find-cup --cup-views far
```

## 6. Daily Operation: Find the Cup → Pick Up the Ball → Throw

Once calibration is complete and the hardware configuration is unchanged, run:

```bash
python sim_deploy.py cup-throw --pick-depth-mm 15
# Optional: adjust the aiming direction 2° to the right.
python sim_deploy.py cup-throw --pick-depth-mm 15 --aim-angle-offset-deg 2

# When finished, support the arm before releasing torque.
python teach_replay.py release
```

By default, `cup-throw` uses a swing speed of `0.6` and adjusts only the direction based on the cup position. It does not automatically adjust speed for cup distance. Torque remains enabled after the throw; support the arm before releasing it.

## Simulation and Project References

This repository follows the original project's `.gitignore`: `third_party/`, `work/`, runtime logs, and the robot USD asset are excluded. To rerun the simulation, use `setup.ps1` on a supported Windows/NVIDIA system to obtain dependencies and robot assets. See the original simulation documentation below for details.

- [Original simulation, training, and evaluation guide (Chinese)](SIMULATION.md)
- [Kobe cup-tossing task (Chinese)](kobe_throw/README.md) · [ASAP module (Chinese)](asap_so101/README.md)
- [Original hardware environment versions](hardware-environment.json)
