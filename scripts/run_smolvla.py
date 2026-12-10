#!/usr/bin/env python3
"""Follower-only SmolVLA: default read-only; execution uses arm-hold then start."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('HF_LEROBOT_CALIBRATION', str(Path.home() / '.cache/huggingface/lerobot/calibration'))
for key in ('HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE', 'TRANSFORMERS_OFFLINE'):
    os.environ[key] = '1'

import cv2
import numpy as np
import torch
from lerobot.cameras.configs import Cv2Backends
from lerobot.cameras.opencv.camera_opencv import OpenCVCamera
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig
from lerobot.robots.so_follower.so_follower import SOFollower
from lerobot.utils.constants import HF_LEROBOT_CALIBRATION
from check_setup import validate_camera_config
from macos_camera_devices import camera_devices, resolve_camera_bindings
from record_so101 import disable_torque_verified, require_healthy_torque, startup_hold_targets
from smolvla_runtime import (NAMES, action_dict, load_dataset_stats, make_bound_processors, observe_post_stop,
                            load_gripper_contact, apply_gripper_contact_floor, load_legacy_stats, sampling_noise,
                            validate_training_contract)
from policy_coordinates import official_pr777_frame, to_source, from_source
from verify_so101_teleop import EventReporter, bound_follower_action, install_position_read_retry, packet_guard, port_for


class CancelledBeforeTorque(Exception):
    pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'models/smolvla_base')
    parser.add_argument('--stats-dataset', type=Path, required=True)
    parser.add_argument('--task', default=None)
    parser.add_argument('--execute', action='store_true', help='arm holds current pose; start separately enables model actions')
    parser.add_argument('--steps', type=int, default=0, help='0 = until finish/stop/Ctrl+C; positive = explicit test length')
    parser.add_argument('--no-preview', action='store_true')
    parser.add_argument('--coordinate-mode', choices=('dataset', 'legacy-pr777'), default='dataset')
    parser.add_argument('--source-bank', choices=('so100', 'so100-blue', 'so100-red'), default='so100')
    parser.add_argument('--swap-policy-views', action='store_true', help='Swap model image slots only; camera role bindings remain unchanged')
    parser.add_argument('--replan-every', type=int, default=1, help='Number of queued actions before fresh observation-conditioned generation')
    parser.add_argument('--noise-mode', choices=('consistent', 'independent'), default='consistent')
    parser.add_argument('--seed', type=int, default=2470)
    parser.add_argument('--gripper-state', choices=('policy', 'open'), default='policy')
    parser.add_argument('--gripper-open-percent', type=float, default=80.)
    parser.add_argument('--gripper-contact-profile', type=Path,
                        default=ROOT / 'outputs/policy-tests/gripper-contact-reference.json')
    args = parser.parse_args()
    task_was_provided = args.task is not None
    args.task = args.task or 'Pick up the toy in the lower left and place it in the basket.'
    if args.steps < 0:
        parser.error('steps must be nonnegative')
    if not 0 <= args.gripper_open_percent <= 100:
        parser.error('gripper-open-percent must be within calibrated0..100percent')
    if not args.execute and not args.steps:
        args.steps = 55
    base = ROOT / 'outputs/policy-tests'
    base.mkdir(parents=True, exist_ok=True)
    lock = (base / '.runtime.lock').open('w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('Another policy runtime is active')
    # Other entry points predate the lock. Do not contend for their serial/cameras.
    process_lines = subprocess.check_output(['ps', '-axo', 'pid=,command='], text=True).splitlines()
    busy = [line for line in process_lines if any(token in line for token in (
        'record_so101.py', 'inspect_so101_grip_hold.py', 'so101-camera-preview',
        'test_smolvla_live.py', 'verify_so101_dataset.py', 'verify_so101_cameras.py',
        'check_setup.py', 'inspect_so101_status.py',
        'lerobot-record ', 'lerobot-teleoperate ')) or ('verify_so101_teleop.py' in line and '--run' in line)]
    if busy:
        raise SystemExit('Stop other camera/control processes first:\n' + '\n'.join(busy))
    out = base / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + f'-{os.getpid()}')
    out.mkdir()
    report = {'status': 'IN_PROGRESS', 'pid': os.getpid(), 'execute': args.execute,
        'task': args.task, 'leader_required': False, 'frames': 0,
        'extra_speed_limit': False, 'task_completion': 'NOT_EVALUATED', 'checkpoint': str(args.checkpoint.resolve()),
        'output_dir': str(out), 'started_utc': datetime.now(timezone.utc).isoformat()}
    report['process_start'] = subprocess.check_output(
        ['ps', '-p', str(os.getpid()), '-o', 'lstart='], text=True).strip()
    arm, cameras, torque_may_be_on = None, {}, False
    events = EventReporter(out / 'events.jsonl')

    def save():
        temporary = out / 'report.tmp'
        temporary.write_text(json.dumps(report, indent=2) + '\n')
        temporary.replace(out / 'report.json')

    def interrupt(signum, frame):
        raise KeyboardInterrupt(f'Signal {signum}')

    signal.signal(signal.SIGTERM, interrupt)
    print(f'POLICY_RUN={out}\nMODE={"EXECUTE: WAIT FOR ARM, THEN START" if args.execute else "READ ONLY"}', flush=True)
    save()
    try:
        stats, provenance = load_dataset_stats(args.stats_dataset)
        report['reference_dataset'] = provenance
        coordinate_frame = None
        if args.coordinate_mode == 'legacy-pr777':
            stats, provenance = load_legacy_stats(args.checkpoint, args.source_bank)
            coordinate_frame = official_pr777_frame()
        report['normalization'] = provenance
        report['coordinate_frame'] = coordinate_frame
        report['policy_views_swapped'] = args.swap_policy_views
        report['initial_task'] = args.task
        report['noise_mode'] = args.noise_mode
        report['noise_seed'] = args.seed
        report['gripper_state'] = args.gripper_state
        report['gripper_open_percent'] = args.gripper_open_percent
        cfg = json.loads(Path(os.environ.get('SO101_CAMERA_CONFIG', ROOT / 'configs/so101_cameras_macos.json')).read_text())
        validate_camera_config(cfg)
        contract = validate_training_contract(args.checkpoint, args.stats_dataset, args.coordinate_mode,
                                              args.swap_policy_views, cfg['recording_fps'])
        if contract is not None:
            report['training_contract'] = contract
            report['normalization']['experimental_base_model'] = False
            if not task_was_provided and len(contract['task_instructions']) == 1:
                args.task = contract['task_instructions'][0]
                report['task'] = report['initial_task'] = args.task
        config = PreTrainedConfig.from_pretrained(args.checkpoint, local_files_only=True)
        config.device = 'mps'
        if not 1 <= args.replan_every <= config.chunk_size:
            raise ValueError('replan-every must be between1 and checkpoint chunk size')
        config.n_action_steps = args.replan_every
        report['replan_every'] = args.replan_every
        if not torch.backends.mps.is_available():
            raise RuntimeError('MPS unavailable')
        policy = SmolVLAPolicy.from_pretrained(args.checkpoint, config=config, local_files_only=True, strict=True).eval()
        report['parameters'] = sum(p.numel() for p in policy.parameters())
        pre, post = make_bound_processors(config, args.checkpoint, stats, 'mps')
        arm = SOFollower(SO101FollowerConfig(port=port_for('follower'), id='follower',
            calibration_dir=HF_LEROBOT_CALIBRATION / 'robots/so_follower'))
        if contract and contract.get('calibration_snapshot') != {n: asdict(c) for n, c in arm.calibration.items()}:
            raise RuntimeError('Current calibration differs from the fine-tuned checkpoint snapshot')
        packet_guard(arm.bus, allow_motion=args.execute)
        install_position_read_retry(arm.bus, 'follower', events)
        arm.bus.connect()  # Never call configure(): preserve servo settings.
        if arm.bus.read_calibration() != arm.calibration:
            raise RuntimeError('Calibration mismatch; no automatic calibration permitted')
        report['calibration'] = {n: asdict(c) for n, c in arm.calibration.items()}
        contact = load_gripper_contact(args.gripper_contact_profile, arm.bus)
        report['gripper_contact_reference'] = contact

        def check_idle():
            for name in NAMES:
                if arm.bus.read('Torque_Enable', name, normalize=False) != 0:
                    raise RuntimeError(f'{name}: torque must be off before startup')
                if arm.bus.read('Operating_Mode', name, normalize=False) != 0:
                    raise RuntimeError(f'{name}: position mode required')

        check_idle()
        devices = resolve_camera_bindings(cfg['cameras'], camera_devices())
        report['cameras'] = {}
        for key, binding in cfg['cameras'].items():
            device = devices[key]
            report['cameras'][key] = device
            camera = OpenCVCamera(OpenCVCameraConfig(index_or_path=device['index'], width=cfg['width'],
                height=cfg['height'], fps=cfg['fps'], backend=Cv2Backends.AVFOUNDATION, warmup_s=1))
            cameras[key] = camera
            camera.connect()

        snapshot_times = {}
        task_version = None
        gripper_version = None

        def update_task():
            nonlocal task_version, gripper_version
            grip_marker = out / 'gripper.json'
            if grip_marker.exists() and grip_marker.stat().st_mtime_ns != gripper_version:
                payload = json.loads(grip_marker.read_text())
                if payload['state'] not in ('policy', 'open'):
                    raise ValueError('Invalid gripper state update')
                args.gripper_state = payload['state']
                report['gripper_state'] = args.gripper_state
                gripper_version = grip_marker.stat().st_mtime_ns
                policy.reset(); pre.reset(); post.reset()
                events.emit('gripper_control_state_changed', state=args.gripper_state)
                save()
            marker = out / 'task.json'
            if not marker.exists() or marker.stat().st_mtime_ns == task_version:
                return
            payload = json.loads(marker.read_text())
            text = payload['task']
            if not isinstance(text, str) or not text.strip() or len(text) > 512:
                raise ValueError('Invalid task update')
            previous = args.task
            args.task = text.strip()
            report['task'] = args.task
            task_version = marker.stat().st_mtime_ns
            policy.reset(); pre.reset(); post.reset()
            events.emit('policy_instruction_changed', previous=previous, task=args.task)
            save()

        def observe():
            pose = arm.bus.sync_read('Present_Position')
            raw = {'observation.state': torch.tensor([pose[n] for n in NAMES], dtype=torch.float32), 'task': args.task}
            pictures = []
            for key, camera in cameras.items():
                image = camera.async_read(timeout_ms=1000).copy()
                snapshot = out / f'first-observation-{key}.jpg'
                if not snapshot.exists() or (report['status'].startswith('RUNNING') and report['frames'] == 0):
                    if not cv2.imwrite(str(snapshot), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
                        raise RuntimeError(f'Cannot save camera verification image: {snapshot}')
                if time.monotonic() - snapshot_times.get(key, 0) >= .5:
                    temporary = out / f'.latest-{key}.jpg'
                    if cv2.imwrite(str(temporary), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
                        temporary.replace(out / f'latest-{key}.jpg')
                        snapshot_times[key] = time.monotonic()
                raw[f'observation.images.{key}'] = torch.from_numpy(image).permute(2, 0, 1).float() / 255
                if not args.no_preview:
                    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                    cv2.putText(bgr, f'{cfg["cameras"][key]["role"]} | {report["status"]}', (12, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 0), 2)
                    pictures.append(bgr)
            if pictures:
                cv2.imshow('SO101 policy | Fixed + Wrist', np.hstack(pictures))
                if cv2.waitKey(1) & 0xff == ord('q'):
                    (out / 'stop').touch()
            return raw, pose

        def preload_current_pose():
            raw_pose = arm.bus.sync_read('Present_Position', normalize=False)
            targets, limits = startup_hold_targets(arm.bus, raw_pose)
            if targets['gripper'] < contact['minimum_target_raw']:
                targets['gripper'] = contact['minimum_target_raw']
                limits['gripper'] = {'raw_sent': targets['gripper'], 'reason': 'measured_fingertip_contact'}
            for name, target in targets.items():
                arm.bus.write('Goal_Position', name, target, normalize=False)
            return targets, limits

        def enable_current_pose_hold():
            nonlocal torque_may_be_on
            check_idle()
            if (out / 'stop').exists() or (out / 'finish').exists():
                raise CancelledBeforeTorque()
            torque_may_be_on = True  # Also covers partial preload/enable failures.
            targets, limits = preload_current_pose()
            arm.bus.enable_torque()
            require_healthy_torque(arm.bus)
            report['hold_targets_raw'] = targets
            report['hold_readback_raw'] = arm.bus.sync_read('Present_Position', normalize=False)
            report['status'] = 'ARMED_HOLDING_POSE'
            events.emit('follower_holding_current_pose', hold_targets=targets, bounded_startup=limits,
                        response='torque_on_model_not_running_wait_for_start')
            save()

        if args.execute:
            report['startup_flow'] = 'arm_hold_then_start'
            report['status'] = 'WAITING_FOR_ARM_TORQUE_OFF'
            save()
            print('SUPPORT AND POSITION FOLLOWER. HOLD: bash scripts/control_smolvla.sh arm', flush=True)
            print('AFTER HOLD IS STABLE AND HANDS CLEAR, START MODEL: bash scripts/control_smolvla.sh start', flush=True)
            print('STOP: bash scripts/control_smolvla.sh stop (support Follower first)', flush=True)
            while True:
                if (out / 'stop').exists() or (out / 'finish').exists():
                    raise CancelledBeforeTorque()
                update_task()
                if not torque_may_be_on and (out / 'arm').exists():
                    enable_current_pose_hold()
                if (out / 'start').exists():
                    if not torque_may_be_on:
                        raise RuntimeError('Model start refused: enable current-pose hold with arm first')
                    require_healthy_torque(arm.bus)
                    (out / 'start').unlink()
                    events.emit('policy_start_requested_after_hold', response='begin_observation_conditioned_actions')
                    break
                if torque_may_be_on:
                    require_healthy_torque(arm.bus)
                _, pose = observe()
                if torque_may_be_on:
                    report['hold_observed_positions'] = pose
                    save()
                time.sleep(.05)
        report['status'] = 'RUNNING_EXECUTE' if args.execute else 'RUNNING_READ_ONLY'
        save()
        policy.reset()
        pre.reset()
        post.reset()
        noise = sampling_noise(config.chunk_size, config.max_action_dim, args.seed, 'mps') if args.noise_mode == 'consistent' else None

        def pause_holding_pose():
            require_healthy_torque(arm.bus)
            targets, limits = preload_current_pose()
            (out / 'pause').unlink(missing_ok=True)
            report['status'] = 'PAUSED_HOLDING_POSE'
            report['pause_targets_raw'] = targets
            report['pause_readback_raw'] = arm.bus.sync_read('Present_Position', normalize=False)
            events.emit('policy_paused_holding_pose', hold_targets=targets, bounded=limits)
            save()
            while True:
                if (out / 'stop').exists() or (out / 'finish').exists():
                    return False
                require_healthy_torque(arm.bus)
                update_task()
                _, pose = observe()
                report['hold_observed_positions'] = pose
                save()
                if (out / 'start').exists():
                    (out / 'start').unlink()
                    policy.reset(); pre.reset(); post.reset()
                    report['status'] = 'RUNNING_EXECUTE'
                    events.emit('policy_resumed_after_hold', task=args.task)
                    save()
                    return True
                time.sleep(.05)

        with (out / 'actions.jsonl').open('w') as stream, torch.inference_mode():
            index = 0
            while not args.steps or index < args.steps:
                if (out / 'stop').exists() or (out / 'finish').exists():
                    break
                if args.execute and (out / 'pause').exists() and not pause_holding_pose():
                    break
                update_task()
                start = time.perf_counter()
                if args.execute:
                    require_healthy_torque(arm.bus)
                raw, pose = observe()
                if coordinate_frame is not None:
                    raw['observation.state'] = to_source(raw['observation.state'], coordinate_frame)
                if args.swap_policy_views:
                    raw['observation.images.camera1'], raw['observation.images.camera2'] = (
                        raw['observation.images.camera2'], raw['observation.images.camera1'])
                batch = pre(raw)
                torch.mps.synchronize()
                infer_start = time.perf_counter()
                normalized = policy.select_action(batch, noise=noise.clone() if noise is not None else None)
                source_physical = post(normalized)
                physical = from_source(source_physical, coordinate_frame) if coordinate_frame else source_physical
                torch.mps.synchronize()
                model_seconds = time.perf_counter() - infer_start
                requested = action_dict(physical)
                controller_requested = dict(requested)
                if args.gripper_state == 'open':
                    controller_requested['gripper.pos'] = args.gripper_open_percent
                bounded, limits = bound_follower_action(arm.bus, controller_requested)
                bounded, gripper_limit = apply_gripper_contact_floor(arm.bus, bounded, contact)
                if gripper_limit:
                    gripper_limit['requested'] = requested['gripper.pos']
                    limits['gripper'] = gripper_limit
                if (out / 'stop').exists() or (out / 'finish').exists():
                    break
                if args.execute and (out / 'pause').exists():
                    continue
                if args.execute:
                    require_healthy_torque(arm.bus)
                    sent = arm.send_action(bounded)
                else:
                    sent = None
                record = {'step': index + 1, 'task': args.task, 'state': pose,
                    'normalized_state': batch['observation.state'].detach().cpu().tolist(),
                    'model_coordinate_action': source_physical.detach().cpu().tolist(),
                    'normalized_action': normalized.detach().cpu().tolist(), 'requested': requested,
                    'controller_requested': controller_requested, 'gripper_state': args.gripper_state,
                    'bounded': bounded, 'sent': sent, 'limits': limits,
                    'inference_seconds': model_seconds,
                    'control_iteration_seconds': time.perf_counter() - start}
                events.update_limits(limits)
                stream.write(json.dumps(record) + '\n')
                stream.flush()
                if index == 0:
                    report['first_action'] = record
                    print('FIRST_ACTION ' + json.dumps(record), flush=True)
                index += 1
                report['frames'] = index
                time.sleep(max(0, 1 / cfg['recording_fps'] - (time.perf_counter() - start)))
        report['status'] = 'FINISHED' if args.execute else 'PASS_READ_ONLY'
        if (out / 'finish').exists():
            report['task_completion'] = 'OPERATOR_REPORTED_SUCCESS'
    except CancelledBeforeTorque:
        report['status'] = 'STOPPED_WHILE_HOLDING' if torque_may_be_on else 'CANCELLED_BEFORE_TORQUE'
    except BaseException as exc:
        report['status'] = 'INTERRUPTED' if isinstance(exc, KeyboardInterrupt) else 'FAULT'
        report['error'] = f'{type(exc).__name__}: {exc}'
        if hasattr(exc, 'states'):
            report['servo_states_before_cleanup'] = exc.states
        events.emit('policy_end_or_fault', error=report['error'])
    finally:
        cleanup_errors = []
        if arm is not None and arm.bus.is_connected:
            if torque_may_be_on:
                try:
                    report['final_state_before_torque_off'] = arm.bus.sync_read('Present_Position')
                except Exception as exc:
                    report['final_state_read_error'] = str(exc)
                try:
                    report['torque_off'] = disable_torque_verified(arm.bus)
                    events.emit('follower_torque_off_verified', registers=report['torque_off'])
                    report['post_stop_status'] = observe_post_stop(arm.bus)
                    if report['post_stop_status']['faults_observed']:
                        report['status'] = 'SERVO_FAULT_AFTER_STOP'
                        events.emit('post_stop_servo_fault', states=report['post_stop_status']['faults_observed'])
                except BaseException as exc:
                    cleanup_errors.append(f'TORQUE OFF NOT VERIFIED: {exc}')
            try:
                arm.bus.disconnect(disable_torque=False)
            except BaseException as exc:
                cleanup_errors.append(str(exc))
        for camera in cameras.values():
            try:
                if camera.is_connected or camera.thread is not None:
                    camera.disconnect()
            except BaseException as exc:
                cleanup_errors.append(str(exc))
        if not args.no_preview:
            cv2.destroyAllWindows()
        if cleanup_errors:
            report['cleanup_errors'] = cleanup_errors
            report['status'] = 'CLEANUP_FAILED'
        report['finished_utc'] = datetime.now(timezone.utc).isoformat()
        save()
        print(f'{report["status"]}: {out / "report.json"}', flush=True)
        lock.close()
    return 0 if report['status'] in ('FINISHED', 'PASS_READ_ONLY', 'CANCELLED_BEFORE_TORQUE', 'STOPPED_WHILE_HOLDING') else 1


if __name__ == '__main__':
    sys.exit(main())
