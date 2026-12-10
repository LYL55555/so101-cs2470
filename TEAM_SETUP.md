# SO-101 setup

Run these commands from the repository root after installing the environments described in the [project README](../README.md).

## Camera mapping

Mount the fixed camera so the ball, gripper, and basket stay in view. Mount the wrist camera so you can see the fingertips. The red-ball checkpoint uses these image inputs.

| Physical view | Recording key | Checkpoint input |
| --- | --- | --- |
| Fixed | `camera1` | `observation.images.left_wrist_0_rgb` |
| Wrist | `camera2` | `observation.images.base_0_rgb` |

The third image input is masked. List the connected cameras and make a local copy of the configuration template.

```bash
bash scripts/with_smolvla.sh python scripts/macos_camera_devices.py
mkdir -p .local
cp -n configs/so101_cameras_macos.json .local/cameras.json
export SO101_CAMERA_CONFIG="$PWD/.local/cameras.json"
```

Enter the corresponding `unique_id` for each camera in the local copy. To confirm the mapping visually, open the preview, cover one lens at a time, and check which view changes. Close the preview before recording.

```bash
swiftc -module-cache-path .local/swift-cache scripts/preview_usb_cameras.swift -o .local/camera-preview
.local/camera-preview
```

## Calibration checks

For assembly, servo setup, and first-time calibration, use the guide for your hardware. This project uses the Hiwonder HX-30HM fork. [Hiwonder SO-ARM101 manual](https://wiki.hiwonder.com/projects/LeRobot/en/latest/docs/1_SO_ARM101_Open_Source_6_Axis_Robotic_Arm_User_Manual.html) · [Original SO-101 hardware project](https://github.com/TheRobotStudio/SO-ARM100) · [LeRobot SO-101 guide](https://huggingface.co/docs/lerobot/so101)

Calibrate the arms with the IDs `leader` and `follower`. The following check reads the two local calibration files and validates the joint names, motor IDs 1–6 and encoder ranges. It uses `$HF_LEROBOT_CALIBRATION` when set and otherwise reads `~/.cache/huggingface/lerobot/calibration`.

```bash
python3.12 scripts/shared_rig.py check
bash scripts/with_smolvla.sh python -m serial.tools.list_ports -v
```

Identify each arm by connecting one USB adapter at a time. Replace the example values with their serial numbers, then connect both arms. Support the follower and run the read-only preflight with torque off. It compares the saved calibration to the motor registers and checks torque and operating mode.

```bash
export SO101_LEADER_SERIAL="your-leader-serial"
export SO101_FOLLOWER_SERIAL="your-follower-serial"
bash scripts/with_smolvla.sh python scripts/verify_so101_teleop.py
```

For toy-basket collection and SmolVLA deployment, see [SO-101 daily commands](../SO101_DAILY_COMMANDS.md). To run one π0.5 prediction with torque off, use the [red-ball checkpoint instructions](../SO101_DAILY_COMMANDS.md#run-the-red-ball-checkpoint).

## Checkpoint import

If you already have the project's full step 9000 Pi0.5 checkpoint, pass its `pretrained_model` directory to the importer. It reads `config.json`, `model.safetensors`, `norm_stats.json`, and `red_ball_contract.json`, verifies the weights and normalization statistics, and installs them locally under `sandboxes/pi05-ball/outputs/colab-import/step-009000/pretrained_model`.

```bash
python3.12 scripts/shared_rig.py import-model --checkpoint /path/to/pretrained_model
```

To check compatibility with a calibrated follower, run the calibration check with the imported checkpoint. For the matching tokenizer, sign in to Hugging Face with access to the PaliGemma tokenizer and run the download helper.

```bash
python3.12 scripts/shared_rig.py check --checkpoint sandboxes/pi05-ball/outputs/colab-import/step-009000/pretrained_model
bash sandboxes/pi05/with_pi05.sh python scripts/download_shared_tokenizer.py
```

The [Pi0.5 training entry point](../sandboxes/pi05-ball/colab/train.py) expects a prepared dataset at `sandboxes/pi05-ball/datasets/red_ball_v1` and the converted base weights at `sandboxes/pi05-ball/models/converted`. Its `--resume` option also needs the training backup with optimizer and scheduler state. Supply these assets locally for training.
