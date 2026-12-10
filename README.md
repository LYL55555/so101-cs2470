# SO-101 Forge

Hiwonder SO-101 Leader/Follower experiments for Brown University CSCI 2470, Fall 2026.

Uses the Hiwonder LeRobot fork pinned in `upstream_commit.txt` for HX-30HM servos. Local environments, datasets, models, and calibration caches are excluded from Git. Each robot uses its own calibration files and USB device bindings.

## Red-ball pick-and-place

[![Sped-up preview of the red-ball pick-and-place from both cameras and the 3D arm view](media/red-ball-pick-and-place.webp)](https://lyl55555.github.io/so101-cs2470/)

[**Open the interactive 40-second viewer**](https://lyl55555.github.io/so101-cs2470/) to watch both camera views, rotate the 3D arm and explore the six joint traces.

On December 9, the SO-101 picked up the red ball and placed it in the basket. The ball stayed in the basket as the arm withdrew. Each of the 654 task steps includes fixed and wrist camera images, measured joint positions, and the requested and issued targets for all six joints. [Capture summary and keyframes](outputs/red-ball-pick-and-place-20261209/README.md)

## Configure the robot and cameras

For hardware assembly, see [TheRobotStudio’s SO-101 hardware guide](https://github.com/TheRobotStudio/SO-ARM100). For motor setup and calibration, see [Hugging Face’s LeRobot SO-101 guide](https://huggingface.co/docs/lerobot/so101).

Follow [team setup](docs/TEAM_SETUP.md). On an Apple Silicon Mac with Homebrew:

```bash
bash scripts/setup_shared_rig_macos.sh
```

This installs the software environments. Follow the guide to map your cameras, check your calibration, and import a separately supplied checkpoint. Run the operator-controlled read-only checks before enabling following or policy motion.

## Initial installation — Apple Silicon macOS

```bash
brew install python@3.12
bash scripts/setup_macos.sh
bash scripts/setup_smolvla_macos.sh
```

These commands install robot control and SmolVLA. For π0.5, use the full environment installer above.

| Model | How to run it |
| --- | --- |
| SmolVLA | Use `.venv-vla` for the [toy-basket policy](SO101_DAILY_COMMANDS.md#run-smolvla-on-the-follower). |
| π0.5 | Use `sandboxes/pi05/.venv` for the [red-ball policy](SO101_DAILY_COMMANDS.md#run-the-red-ball-checkpoint). The step 9000 checkpoint and tokenizer are required separately. |

## Recording training demonstrations

See [SO-101 daily commands](SO101_DAILY_COMMANDS.md#record-a-toy-basket-demonstration) for the toy-basket recording workflow.

Check the powered, supported setup and SmolVLA inference with torque off:

```bash
bash scripts/check_setup.sh
```

Terminal 1: launch following and previews (enables Follower torque; no recording yet):

```bash
bash scripts/record_toy_basket.sh
```

Terminal 2: start recording, then move Leader through the task:

```bash
bash scripts/control_recording.sh start
```

After supporting Follower, finish and save from Terminal 2:

```bash
bash scripts/control_recording.sh finish
```

Use `bash scripts/control_recording.sh discard` for a failed attempt, or `status` to inspect state. Wait for saving/discard, camera release, and torque-off confirmation before disconnecting. The unified task is **Pick up the toy and place it in the basket.**
