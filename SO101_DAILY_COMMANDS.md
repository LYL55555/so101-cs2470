# SO-101 daily commands

Run commands from the repository root. Use [team setup](docs/TEAM_SETUP.md) to bind your USB devices and verify calibration.

| What do you want to do? | Start here |
| --- | --- |
| Set up the hardware for either model | [Preview the cameras](#preview-the-cameras) and [check leader–follower teleoperation](#check-teleoperation). These steps use the SO-101 hardware directly. |
| Use SmolVLA with the toy-basket task | [Fine-tune SmolVLA](#fine-tune-smolvla) or [run SmolVLA on the follower](#run-smolvla-on-the-follower) in `.venv-vla`. |
| Use the red-ball π0.5 model | [Run the red-ball checkpoint](#run-the-red-ball-checkpoint) in `sandboxes/pi05/.venv`. Supply the step 9000 checkpoint and matching tokenizer separately. |

## Check the setup with SmolVLA

This combined check includes the hardware, dataset decoding, and SmolVLA inference. For a π0.5 model check, use the red-ball command below.

Power both arms, support the Follower, remove camera caps, and close previews and other control processes.

```bash
bash scripts/check_setup.sh
```

Checks software, all 12 motors, saved calibration, Fixed/Wrist capture at 15 FPS, dataset decoding, and offline CPU/MPS inference. Motors remain torque off. Results: `outputs/readiness/latest.json` → run-specific `report.json` and logs.

Calibration is checked every setup. Recalibrate only after mechanical/motor changes, lost calibration, or confirmed physical misalignment.

## Preview the cameras

Use the local bindings in `$SO101_CAMERA_CONFIG` (`camera1` = Fixed, `camera2` = Wrist).

```bash
swiftc -module-cache-path /private/tmp/so101-swift-module-cache scripts/preview_usb_cameras.swift -o /private/tmp/so101-camera-preview
/private/tmp/so101-camera-preview
```

Close both preview windows before checking or recording. If USB ports changed and a camera is missing, list devices and update the JSON using the confirmed physical camera identities:

```bash
bash scripts/with_smolvla.sh python scripts/macos_camera_devices.py
```

## Check teleoperation

Support the Follower and clear the movement area. This command **enables Follower torque and synchronizes it to the Leader**; no prescribed starting angles or pre-grasp pose are required:

```bash
bash scripts/with_smolvla.sh python scripts/verify_so101_teleop.py --run
```

Check small movements: base (ID 1), shoulder (ID 2), elbow (ID 3), wrist pitch (ID 4), wrist roll (ID 5), gripper (ID 6). Confirm direction and alignment. Support the Follower before Ctrl+C; verify torque-off output. Repeat before each collection session or after reconnecting, not every episode.

## Record a toy-basket demonstration

Use two terminals in this repository. No predefined starting angles or pre-grasp pose are required. At launch, Follower synchronizes to Leader and continues following; keep the synchronization path clear and support Follower during startup. Recording begins only on your manual `start` command.

This launcher records the SmolVLA toy-basket task, **Pick up the toy and place it in the basket.** The π0.5 red-ball [dataset preparation script](sandboxes/pi05-ball/colab/prepare_data.py) expects accepted red-ball episodes with their collection metadata.

**Terminal 1 — launch following and camera previews; no recording yet:**

```bash
bash scripts/record_toy_basket.sh
```

Keep Terminal 1 running. The previews show `FOLLOWING / NOT RECORDING`. `record_toy_hold.sh` and `record_blue_toy.sh` are compatibility aliases for this same basket task.

**Terminal 2 — start the demonstration from your chosen starting pose:**

```bash
bash scripts/control_recording.sh start
```

Wait for `RECORDING`, then operate Leader: approach the toy, close the gripper (ID 6) gradually until it holds, lift, move into the basket, and release. A timed hold is no longer part of the task. The full movement from the starting pose is recorded. There is no automatic duration limit; calibrated boundaries and servo protections remain enforced, with no added speed cap.

**Terminal 2 — success:** support Follower, then finish, save, and exit:

```bash
bash scripts/control_recording.sh finish
```

This stops following/capture, verifies Follower torque off, closes previews, and finishes video encoding. Wait for `SAVED`, `resources_released: true`, and six `verified_off: true` readbacks before disconnecting. Opening a new terminal does not stop Terminal 1. `bash scripts/finish_recording.sh` remains a save/exit shortcut for an active recording.

**Terminal 2 — failed attempt, or stop following before recording:** support Follower, then discard and exit:

```bash
bash scripts/control_recording.sh discard
```

Wait for `DISCARDED` and cleanup confirmation. The failed episode is not saved as a demonstration. Ctrl+C in Terminal 1 also discards the current uncommitted episode; do not interrupt `SAVING`.

Inspect the live state from Terminal 2:

```bash
bash scripts/control_recording.sh status
```

Each launch captures one episode. For the next episode, reset the scene and relaunch Terminal 1, then use `start` again. New data is saved under `datasets/so101_toy_basket_*`. Historical `so101_toy_pick_hold_*` records retain their original labels; reviewed training copies use the basket instruction. Helpers identify the live process and dataset automatically; do not reuse timestamped marker paths.

## Fine-tune SmolVLA

Reviewed data: `datasets/so101_toy_basket_train_20261027_v1` (two episodes, 653 frames at 15 FPS). Source clips and corrected labels are recorded in its `training_provenance.json`; raw recordings are preserved. This is a small fixed-scene pilot; offline fit does not establish autonomous success or generalization.

Train offline into a fresh output directory; the original base checkpoint is retained:

```bash
SO101_TRAIN_RUN="outputs/train/toy_basket_$(date +%Y%m%d_%H%M%S)"
bash scripts/with_smolvla.sh python scripts/train_smolvla.py --dataset datasets/so101_toy_basket_train_20261027_v1 --output "$SO101_TRAIN_RUN" --steps 2000 --batch-size 2
bash scripts/with_smolvla.sh python scripts/evaluate_smolvla_demo.py --dataset datasets/so101_toy_basket_train_20261027_v1 --checkpoint "$SO101_TRAIN_RUN/checkpoints/last/pretrained_model" --output "$SO101_TRAIN_RUN/demo-fit.json"
```

The checkpoint includes its processors and `training_contract.json` (native coordinates, statistics, camera order, calibration snapshot, and task). The deployment commands below refer to the retained `outputs/train/toy_basket_native_2000` run.

## Gripper contact reference for both models

Both follower runtimes read `outputs/policy-tests/gripper-contact-reference.json`. It stores the minimum opening for the calibrated gripper, measured with the empty fingertips lightly touching plus two encoder counts toward open. It narrows position targets without changing calibration, servo protections, or speed. If the reference is missing or calibration changes, stop control, support the Follower, verify torque off, place the empty fingertips at light contact without pressing, and capture it read-only:

```bash
bash scripts/with_smolvla.sh python scripts/inspect_so101_status.py --role follower --output outputs/policy-tests/contact-status.json --capture-gripper-contact --summary
```

## Run SmolVLA on the follower

Reconnect only the Follower and both cameras. The new fine-tuned policy uses `dataset` coordinates, Fixed=`camera1`, Wrist=`camera2`, and its training statistics. Do not pass the frozen-base `legacy-pr777`, `source-bank`, or `swap-policy-views` options. The runtime rejects incompatible settings. First physical task acceptance remains pending; do not treat model loading or training loss as a successful grasp.

Read-only proposed actions from live cameras (no motor writes):

```bash
bash scripts/with_smolvla.sh python scripts/run_smolvla.py --checkpoint outputs/train/toy_basket_native_2000/checkpoints/last/pretrained_model --stats-dataset datasets/so101_toy_basket_train_20261027_v1 --coordinate-mode dataset --replan-every 5 --steps 15
```

After reviewing targets, prepare support and clear movement space. Start a supervised single-action test; it opens previews and **waits with torque off**:

```bash
bash scripts/with_smolvla.sh python scripts/run_smolvla.py --checkpoint outputs/train/toy_basket_native_2000/checkpoints/last/pretrained_model --stats-dataset datasets/so101_toy_basket_train_20261027_v1 --coordinate-mode dataset --replan-every 5 --execute --steps 1
```

Keep supporting the Follower. From another terminal, enable current-pose holding; the model remains paused:

```bash
bash scripts/control_smolvla.sh arm
```

After confirming stable holding and clearing hands and cables, start model actions:

```bash
bash scripts/control_smolvla.sh start
```

The single-action test verifies command dispatch and torque off on exit, not target arrival; keep the Follower supported. For a continuous supervised task attempt, launch the same command and omit `--steps 1`, then use `arm` followed by `start`. No Leader, pose matching, added speed limit, or automatic episode time limit is required. Calibrated target boundaries and servo fault checks remain enforced.

Pause model actions while retaining current-pose holding; `start` resumes:

```bash
bash scripts/control_smolvla.sh pause
```

After supporting the Follower, end the active policy (the helper waits for torque-off confirmation):

```bash
bash scripts/control_smolvla.sh stop
# Or mark an operator-confirmed successful task and stop:
bash scripts/control_smolvla.sh finish
```

Ctrl+C in the original policy terminal also stops and verifies torque off. Policy run reports, proposed/bounded/sent actions, and camera snapshots are saved under `outputs/policy-tests/`; these are not training demonstrations.

## Test SmolVLA offline

Policy inference uses only the Follower and cameras; no Leader connection or matching starting pose is required. Checkpoint action means are diagnostic statistics, not startup pose thresholds. The Follower's calibrated motor limits and servo protections are separate from Leader/Follower pose matching.

Offline inference without opening hardware:

```bash
bash scripts/with_smolvla.sh python scripts/verify_smolvla_offline.py
```

Audit the loaded normalization statistics and compare unchanged outputs against a known-statistics control (no hardware opened):

```bash
bash scripts/with_smolvla.sh python scripts/audit_smolvla_actions.py
```

Initial installation/model download only:

```bash
bash scripts/setup_smolvla_macos.sh
```

The pretrained base checkpoint is verified for offline inference. Physical policy control requires validated coordinate/processor mapping and supervised task acceptance; fine-tuning is a separate option if deployment adaptation is insufficient. Target-episode statistics alone do not establish the pretrained model's physical coordinate frame. Keep camera names and preprocessing consistent; this fork accepts the two-camera subset. Never train on `datasets/diagnostic-*`.

## Run the red-ball checkpoint

The red-ball π0.5 policy runs in its own Apple Silicon environment. The full [environment installer](scripts/setup_shared_rig_macos.sh) sets up the runtime. The [checkpoint import guide](docs/TEAM_SETUP.md#checkpoint-import) covers the project’s step 9000 weights, normalization statistics, training configuration, and PaliGemma tokenizer. The public repository contains the code. You need to supply the checkpoint to run the model.

For a **read-only inference check**, connect the follower and both cameras. The runtime checks the camera bindings and follower calibration against the checkpoint. It also reads the locally measured [gripper contact reference](#gripper-contact-reference-for-both-models). With torque off, this command reads the sensors, computes one proposed action, and exits.

```bash
bash sandboxes/pi05/with_pi05.sh python sandboxes/pi05/run_follower.py \
  --red-ball-native \
  --checkpoint sandboxes/pi05-ball/outputs/colab-import/step-009000/pretrained_model \
  --steps 1
```

The runner prints the run directory. Open `model-outputs.jsonl` there to inspect the prediction. For **training**, the [π0.5 trainer](sandboxes/pi05-ball/colab/train.py) starts from converted base weights and a prepared red-ball dataset on a CUDA GPU. Continuing a previous training run with `--resume` also requires its training backup.
