#!/usr/bin/env python3
"""Follower-only Pi05 sandbox: default read-only; execution uses arm-hold then start."""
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

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
os.environ.setdefault('HF_LEROBOT_CALIBRATION', str(Path.home() / '.cache/huggingface/lerobot/calibration'))
for key in ('HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE', 'TRANSFORMERS_OFFLINE'):
    os.environ[key] = '1'

import cv2
import numpy as np
import torch
from lerobot.cameras.configs import Cv2Backends
from lerobot.cameras.opencv.camera_opencv import OpenCVCamera
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from runtime import native_config, load_strict, processors, dataset_stats, validate_contract
from pretrained_experiment import load_profile, experiment_config, map_observation
from so101_checkpoint import load_ready
from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig
from lerobot.robots.so_follower.so_follower import SOFollower
from lerobot.utils.constants import HF_LEROBOT_CALIBRATION
from macos_camera_devices import camera_devices, resolve_camera_bindings
from hardware import disable_torque_verified, require_healthy_torque, startup_hold_targets
from policy_boundary import dispatch_or_reject
from hardware import (NAMES, action_dict, observe_post_stop, load_gripper_contact,
                      apply_gripper_contact_floor, EventReporter, bound_follower_action,
                      install_position_read_retry, packet_guard, port_for, hold_last_target_until_stop)



class CancelledBeforeTorque(Exception):
    pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'models/pi05_base')
    parser.add_argument('--stats-dataset', type=Path)
    parser.add_argument('--so101-checkpoint-profile', type=Path,
                        help='Pinned external SO101-trained policy; use its saved processors and statistics')
    parser.add_argument('--published-ball-profile', type=Path,
                        help='Isolated OpenPI ball-policy conversion with publisher delta/quantile pipeline')
    parser.add_argument('--red-ball-native', action='store_true',
                        help='Colab-adapted red-ball checkpoint with its own native delta training contract')
    parser.add_argument('--task', default=None)
    parser.add_argument('--execute', action='store_true', help='arm holds current pose; start separately enables model actions')
    parser.add_argument('--pretrained-experiment', type=Path,
                        help='Explicit unmodified-base experiment profile; no training contract required')
    parser.add_argument('--steps', type=int, default=0, help='0 = until finish/stop/Ctrl+C; positive = explicit test length')
    parser.add_argument('--hold-after-steps', action='store_true',
                        help='After a finite action test, keep the last target until manual stop; faults still abort')
    parser.add_argument('--no-preview', action='store_true')
    parser.add_argument('--coordinate-mode', choices=('dataset',), default='dataset')
    parser.add_argument('--replan-every', type=int, default=5, help='Number of queued actions before fresh observation-conditioned generation')
    parser.add_argument('--noise-mode', choices=('consistent', 'independent'), default='consistent')
    parser.add_argument('--seed', type=int, default=2470)
    parser.add_argument('--gripper-state', choices=('policy', 'open'), default='policy')
    parser.add_argument('--gripper-open-percent', type=float, default=80.)
    parser.add_argument('--gripper-contact-profile', type=Path,
                        default=REPO_ROOT / 'outputs/policy-tests/gripper-contact-reference.json')
    args = parser.parse_args()
    if args.red_ball_native and (args.published_ball_profile or args.so101_checkpoint_profile or args.pretrained_experiment or args.stats_dataset):
        parser.error('Red-ball native checkpoint carries its own processors/statistics; omit other profiles')
    if args.published_ball_profile and (args.so101_checkpoint_profile or args.pretrained_experiment or args.stats_dataset):
        parser.error('Published ball policy uses its own saved statistics; omit other policy profiles')
    if args.so101_checkpoint_profile and (args.pretrained_experiment or args.stats_dataset):
        parser.error('External SO101 checkpoint uses its saved statistics; omit base experiment and stats-dataset')
    if not args.so101_checkpoint_profile and not args.published_ball_profile and not args.red_ball_native and not args.stats_dataset:
        parser.error('stats-dataset is required for the original base/native-training routes')
    task_was_provided = args.task is not None
    args.task = args.task or 'Pick up the toy in the lower left and place it in the basket.'
    if args.steps < 0:
        parser.error('steps must be nonnegative')
    if args.hold_after_steps and (not args.execute or args.steps < 1):
        parser.error('hold-after-steps requires --execute and a positive --steps count')
    if not 0 <= args.gripper_open_percent <= 100:
        parser.error('gripper-open-percent must be within calibrated0..100percent')
    if not args.execute and not args.steps:
        args.steps = 55
    base = ROOT / 'outputs/policy-tests'
    base.mkdir(parents=True, exist_ok=True)
    # Share only the existing hardware mutex, never policy configs or model caches.
    lock = (REPO_ROOT / 'outputs/policy-tests/.runtime.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('Another policy runtime is active')
    # Other entry points predate the lock. Do not contend for their serial/cameras.
    process_lines = subprocess.check_output(['ps', '-axo', 'pid=,command='], text=True).splitlines()
    busy = [line for line in process_lines if any(token in line for token in (
        'record_so101.py', 'inspect_so101_grip_hold.py', 'so101-camera-preview',
        'test_smolvla_live.py', 'run_smolvla.py', 'verify_so101_dataset.py', 'verify_so101_cameras.py',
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
        ready = None
        stats, info = dataset_stats(args.stats_dataset) if args.stats_dataset else (None, None)
        cfg = json.loads(Path(os.environ.get('SO101_CAMERA_CONFIG', ROOT / 'configs/cameras.json')).read_text())
        report['target_control_fps'] = cfg['recording_fps']
        report['timing_mode'] = 'synchronous_replanning_nominal_fps_only'
        if list(cfg['cameras']) != ['camera1', 'camera2'] or [v['role'] for v in cfg['cameras'].values()] != ['fixed', 'wrist']:
            raise ValueError('Camera order must be Fixed/camera1 then Wrist/camera2')
        experiment = load_profile(args.pretrained_experiment, args.checkpoint, args.stats_dataset, cfg) if args.pretrained_experiment else None
        published_policy = None
        if args.red_ball_native:
            sys.path.insert(0, str(REPO_ROOT / 'sandboxes/pi05-ball'))
            from finetune_pipeline import load_finetuned
            config, pre, post, ready, published_policy = load_finetuned(args.checkpoint, 'mps', args.replan_every)
            if ready['camera_roles'] != cfg['cameras']:
                raise ValueError('Red-ball training camera roles differ from the local hardware contract')
            report['external_so101_checkpoint'] = ready
            report['weights_fine_tuned'] = True
            report['local_training'] = False
            report['normalization_source'] = 'own_train_only_native_delta_quantiles'
            report['body_boundary_response'] = 'reject_entire_action_pause_holding_pose'
            contract = None
            if not task_was_provided:
                args.task = ready['task']; report['task'] = args.task
        elif args.published_ball_profile:
            sys.path.insert(0, str(REPO_ROOT / 'sandboxes/pi05-ball'))
            from published_ball_policy import load_published_ball
            config, pre, post, ready, published_policy = load_published_ball(
                args.checkpoint, args.published_ball_profile, 'mps', args.replan_every)
            if ready['camera_roles'] != cfg['cameras']:
                raise ValueError('Published ball camera bindings differ from the deployment profile')
            contract = None
            report['external_so101_checkpoint'] = ready
            report['weights_fine_tuned'] = True
            report['local_training'] = False
            report['normalization_source'] = 'publisher_saved_quantiles_delta5_origin_fixed'
            report['body_boundary_response'] = 'reject_entire_action_pause_holding_pose'
            if not task_was_provided:
                args.task = ready['task']
                report['task'] = args.task
        elif args.so101_checkpoint_profile:
            config, pre, post, ready = load_ready(args.checkpoint, args.so101_checkpoint_profile, 'mps', args.replan_every)
            if ready['camera_roles'] != cfg['cameras']:
                raise ValueError('Camera identities differ from the external policy deployment profile')
            contract = None
            report['external_so101_checkpoint'] = ready
            report['weights_fine_tuned'] = True
            report['local_training'] = False
            report['normalization_source'] = 'publisher_saved_processor_tensors'
            if not task_was_provided:
                args.task = ready['task']
                report['task'] = args.task
        elif experiment:
            contract = None
            report['pretrained_experiment'] = experiment
            report['learned_embodiment_mapping_verified'] = False
            report['weights_fine_tuned'] = False
            print('EXPERIMENTAL BASE: target-rig quantiles and first-six action semantics are hypotheses, not learned adaptation.', flush=True)
            if not task_was_provided:
                args.task = experiment['task']
                report['task'] = args.task
        else:
            contract = validate_contract(args.checkpoint, args.stats_dataset, cfg) if args.execute or (args.checkpoint/'pi05_contract.json').exists() else None
        if contract:
            report['training_contract'] = contract
            if not task_was_provided and len(contract['task_instructions']) == 1:
                args.task = contract['task_instructions'][0]
                report['task'] = args.task
        report['initial_task'] = args.task
        if not torch.backends.mps.is_available():
            raise RuntimeError('MPS unavailable')
        if not ready:
            config = (experiment_config if experiment else native_config)(args.checkpoint, 'mps', args.replan_every)
        if not 1 <= args.replan_every <= config.chunk_size:
            raise ValueError('replan-every must be within the action chunk')
        if not ready:
            pre, post = processors(config, args.checkpoint, stats)
        policy = published_policy if published_policy is not None else load_strict(
            args.checkpoint, config, exact_saved_keys=bool(ready or contract))
        report['parameters'] = (policy.parameter_count if hasattr(policy, 'parameter_count')
                                else sum(p.numel() for p in policy.parameters()))
        report['strictly_verified_tensors'] = policy._verified_checkpoint_tensors
        report['coordinate_mode'] = 'native-hiwonder'
        report['replan_every'] = args.replan_every
        arm = SOFollower(SO101FollowerConfig(port=port_for('follower'), id='follower',
            calibration_dir=HF_LEROBOT_CALIBRATION / 'robots/so_follower'))
        expected_calibration = ready['calibration_snapshot'] if ready else experiment['calibration_snapshot'] if experiment else contract.get('calibration_snapshot') if contract else None
        if expected_calibration is not None and expected_calibration != {n: asdict(c) for n, c in arm.calibration.items()}:
            raise RuntimeError('Current calibration differs from the checkpoint/experiment snapshot')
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
                cv2.imshow('Pi05 sandbox | Fixed + Wrist', np.hstack(pictures))
                if cv2.waitKey(1) & 0xff == ord('q'):
                    (out / 'stop').touch()
            return map_observation(raw, ready or experiment) if ready or experiment else raw, pose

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
            print('SUPPORT AND POSITION FOLLOWER. HOLD: bash sandboxes/pi05/control.sh arm', flush=True)
            print('AFTER HOLD IS STABLE AND HANDS CLEAR, START MODEL: bash sandboxes/pi05/control.sh start', flush=True)
            print('STOP: bash sandboxes/pi05/control.sh stop (support Follower first)', flush=True)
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
        torch.manual_seed(args.seed)
        policy.predict_action_chunk_original = policy.predict_action_chunk
        fixed_noise = torch.randn((1, config.chunk_size, config.max_action_dim), device='mps')
        if args.noise_mode == 'consistent':
            policy.predict_action_chunk = lambda batch: policy.predict_action_chunk_original(batch, noise=fixed_noise.clone())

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

        report['model_output_log'] = str(out / 'model-outputs.jsonl')
        report['model_output_log_stage'] = 'prediction_before_dispatch; actions.jsonl records actual sends'
        save()
        with (out / 'actions.jsonl').open('w') as stream, (out / 'model-outputs.jsonl').open('w') as model_stream, torch.inference_mode():
            index = 0
            prediction_index = 0
            generation_id = 0
            queue_index = None
            last_dispatch = None
            while not args.steps or index < args.steps:
                if (out / 'stop').exists() or (out / 'finish').exists():
                    break
                if args.execute and (out / 'pause').exists() and not pause_holding_pose():
                    break
                update_task()
                start = time.perf_counter()
                if args.execute:
                    require_healthy_torque(arm.bus)
                observation_begin = time.perf_counter()
                raw, pose = observe()
                observation_end = time.perf_counter()
                batch = pre(raw)
                torch.mps.synchronize()
                infer_start = time.perf_counter()
                queue = getattr(policy, '_action_queue', None)
                fresh_generation = len(queue) == 0 if queue is not None else None
                if fresh_generation:
                    generation_id += 1
                    queue_index = 0
                elif fresh_generation is False and queue_index is not None:
                    queue_index += 1
                normalized = policy.select_action(batch)
                source_physical = post(normalized)
                physical = source_physical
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
                prediction_index += 1
                prediction = {'prediction_index': prediction_index,
                    'time_utc': datetime.now(timezone.utc).isoformat(),
                    'stage': 'prediction_before_dispatch', 'next_step': index + 1,
                    'task': args.task, 'state': pose,
                    'observation_begin_monotonic': observation_begin,
                    'observation_end_monotonic': observation_end,
                    'inference_begin_monotonic': infer_start,
                    'generation_id': generation_id if fresh_generation is not None else None,
                    'queue_index': queue_index, 'fresh_generation': fresh_generation,
                    'normalized_state': batch['observation.state'].detach().cpu().tolist(),
                    'normalized_action': normalized.detach().cpu().tolist(),
                    'model_coordinate_action': source_physical.detach().cpu().tolist(),
                    'requested': requested, 'controller_requested': controller_requested,
                    'bounded': bounded, 'limits': limits, 'inference_seconds': model_seconds}
                model_stream.write(json.dumps(prediction) + '\n')
                model_stream.flush()
                report['model_predictions'] = prediction_index
                if (out / 'stop').exists() or (out / 'finish').exists():
                    break
                if args.execute and (out / 'pause').exists():
                    continue
                if args.execute:
                    require_healthy_torque(arm.bus)
                    if args.published_ball_profile or args.red_ball_native:
                        sent, rejected = dispatch_or_reject(arm.send_action, bounded, limits)
                        if rejected:
                            rejection = {**prediction, 'event': 'policy_action_rejected_at_body_boundary',
                                'stage': 'rejected_before_dispatch',
                                'next_step': index + 1, 'state': pose, 'requested': requested,
                                'violations': rejected, 'sent': None,
                                'response': 'discard_queued_chunk_and_pause_holding_current_pose'}
                            with (out / 'rejected-actions.jsonl').open('a') as rejected_stream:
                                rejected_stream.write(json.dumps(rejection) + '\n')
                            report['last_rejected_action'] = rejection
                            report['boundary_rejections'] = report.get('boundary_rejections', 0) + 1
                            events.emit('policy_action_rejected_at_body_boundary',
                                        violations=rejected, response=rejection['response'])
                            policy.reset(); pre.reset(); post.reset()
                            (out / 'start').unlink(missing_ok=True)
                            print('UNREACHABLE POLICY TARGET: paused holding; no model action sent. '
                                  'Support Follower before control.sh stop.', flush=True)
                            if not pause_holding_pose():
                                break
                            last_dispatch = None
                            continue
                    else:
                        sent = arm.send_action(bounded)
                else:
                    sent = None
                dispatch = time.perf_counter()
                record = {'step': index + 1, 'prediction_index': prediction_index,
                    'time_utc': prediction['time_utc'], 'task': args.task, 'state': pose,
                    'dispatch_monotonic': dispatch,
                    **{k: prediction[k] for k in ('observation_begin_monotonic', 'observation_end_monotonic',
                        'inference_begin_monotonic', 'generation_id', 'queue_index', 'fresh_generation')},
                    'dispatch_interval_seconds': None if last_dispatch is None else dispatch - last_dispatch,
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
                last_dispatch = dispatch
                report['frames'] = index
                time.sleep(max(0, 1 / cfg['recording_fps'] - (time.perf_counter() - start)))
        if args.hold_after_steps and index == args.steps and not (out / 'stop').exists() and not (out / 'finish').exists():
            report['status'] = 'ACTION_BUDGET_COMPLETE_HOLDING_TARGET'
            report['holding_last_sent_target'] = True
            events.emit('action_budget_complete', response='hold_last_target_no_more_model_actions_wait_for_supported_stop')
            save()
            print('ACTION TEST COMPLETE; TORQUE REMAINS ON. Support Follower, then: bash sandboxes/pi05/control.sh stop', flush=True)
            def held_sample(pose):
                report['hold_observed_positions'] = pose
                save()
            hold_last_target_until_stop(arm.bus, out, observe, held_sample)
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
