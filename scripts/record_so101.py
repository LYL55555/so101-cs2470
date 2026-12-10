#!/usr/bin/env python3
"""Local Hiwonder recording entry point using the validated USB identities.

Uses the fork's recorder/dataset implementation. Bounds positions, preserves
servo tuning, and records the actual sent action. No speed limit is added.
"""
import contextlib
import fcntl
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import time

os.environ.setdefault('HF_LEROBOT_CALIBRATION', str(Path.home() / '.cache/huggingface/lerobot/calibration'))

from lerobot.configs import parser
from lerobot.scripts import lerobot_record as native
from lerobot.robots.so_follower.so_follower import SOFollower
from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig
from lerobot.teleoperators.so_leader.so_leader import SOLeader
from lerobot.teleoperators.so_leader.config_so_leader import SO101LeaderConfig
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.cameras.configs import Cv2Backends
from lerobot.utils.constants import HF_LEROBOT_CALIBRATION
from macos_camera_devices import camera_devices, resolve_camera_bindings
from control_recording import write_state
from finish_recording import process_start
from verify_so101_teleop import NAMES, EventReporter, bound_follower_action, install_position_read_retry, packet_guard, port_for

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class LocalRecordConfig(native.RecordConfig):
    camera_preview: bool = True
    auto_start_recording: bool = False
    manual_episode_end: bool = True
    save_failed_episodes: bool = False


class ServoStateFault(RuntimeError):
    def __init__(self, states):
        self.states = states
        super().__init__('Follower servo status/torque fault: ' + json.dumps(states))


def require_healthy_torque(bus):
    """Keep successful register data distinct from servo protection flags."""
    states = {}
    for name, motor in bus.motors.items():
        address, length = bus.model_ctrl_table[motor.model]['Torque_Enable']
        value, comm, status = bus._read(address, length, motor.id, num_retry=1, raise_on_error=False)
        if not bus._is_comm_success(comm):
            raise ConnectionError(f'{name} (ID {motor.id}): torque status communication failed ({comm})')
        states[name] = {'motor_id': motor.id, 'torque_enabled': value, 'servo_status_bits': status}
    if any(row['torque_enabled'] != 1 or row['servo_status_bits'] != 0 for row in states.values()):
        for name, state in states.items():
            if state['torque_enabled'] == 1 and state['servo_status_bits'] == 0:
                continue
            motor = bus.motors[name]
            snapshot = {}
            for field in ('Goal_Position', 'Present_Position', 'Present_Load', 'Present_Current',
                          'Present_Voltage', 'Present_Temperature'):
                address_length = bus.model_ctrl_table[motor.model].get(field)
                if address_length is None:
                    continue
                try:
                    value, comm, status = bus._read(*address_length, motor.id, num_retry=0, raise_on_error=False)
                    snapshot[field] = {'raw_value': value, 'communication_result': comm, 'servo_status_bits': status}
                except Exception as exc:
                    snapshot[field] = {'read_error': str(exc)}
            state['read_only_fault_snapshot'] = snapshot
        raise ServoStateFault(states)
    return states


def disable_torque_verified(bus, motor_names=None):
    """Only write torque=0, then verify data separately from latched status bits."""
    results = {}
    selected = bus.motors.items() if motor_names is None else ((name, bus.motors[name]) for name in motor_names)
    for name, motor in selected:
        try:
            address, length = bus.model_ctrl_table[motor.model]['Torque_Enable']
            comm, status = bus._write(address, length, motor.id, 0, num_retry=2, raise_on_error=False)
            value, read_comm, read_status = bus._read(address, length, motor.id,
                                                     num_retry=2, raise_on_error=False)
            results[name] = {'motor_id': motor.id, 'torque_enabled': value,
                             'write_communication': comm, 'write_status_bits': status,
                             'read_communication': read_comm, 'read_status_bits': read_status,
                             'verified_off': bus._is_comm_success(read_comm) and value == 0}
        except Exception as exc:
            results[name] = {'motor_id': motor.id, 'verified_off': False, 'error': str(exc)}
    if not all(row['verified_off'] for row in results.values()):
        raise RuntimeError('Torque-off readback not confirmed: ' + json.dumps(results))
    return results


def run_loop_preserving_faults(loop, output, stop_motion, *args, save_failed_episodes=False, **kwargs):
    """Stop on fault; discard its episode unless diagnostic retention is explicit."""
    try:
        return loop(*args, **kwargs)
    except BaseException as exc:
        report = {'status': 'FAULT_NO_FRAMES', 'accepted_for_training': False,
                  'error': f'{type(exc).__name__}: {exc}'}
        if isinstance(exc, ServoStateFault):
            report['live_torque_states_before_cleanup'] = exc.states
        try:
            report['torque_cleanup'] = stop_motion()
        except Exception as cleanup_error:
            report['torque_cleanup_error'] = str(cleanup_error)
        dataset = kwargs.get('dataset')
        if dataset is not None and dataset.has_pending_frames():
            report['episode_index'] = dataset.num_episodes
            report['frames_before_fault'] = int(dataset.writer.episode_buffer['size'])
            report['dataset_root'] = str(dataset.root)
            if save_failed_episodes:
                report['frames_preserved'] = report['frames_before_fault']
                quality = Path(dataset.root) / 'FAULTED_CAPTURE_DO_NOT_TRAIN.json'
                quality.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
                try:
                    dataset.save_episode(parallel_encoding=False)
                    report['status'] = 'FAULTED_EPISODE_SAVED'
                except Exception as save_error:
                    report['status'] = 'FAULT_EPISODE_SAVE_FAILED'
                    report['save_error'] = str(save_error)
                quality.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
            else:
                # The pinned fork clears dtype=image directories only. Videos
                # also have temporary PNGs; delete this episode's dirs after
                # clear_episode_buffer waits for asynchronous writes to finish.
                index = int(dataset.writer.episode_buffer['episode_index'])
                video_dirs = [dataset.writer._get_image_file_dir(index, key)
                              for key in dataset.meta.video_keys]
                dataset.clear_episode_buffer(delete_images=True)
                for directory in video_dirs:
                    directory.resolve().relative_to(Path(dataset.root).resolve())
                    if directory.is_dir():
                        shutil.rmtree(directory)
                report['status'] = 'FAULTED_EPISODE_DISCARDED'
        (Path(output) / 'faulted-capture.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
        raise


def startup_hold_targets(bus, raw_pose):
    """Reuse position bounds before any initial target write, including slack."""
    pose = {f'{name}.pos': bus._normalize({bus.motors[name].id: raw})[bus.motors[name].id]
            for name, raw in raw_pose.items()}
    bounded, limits = bound_follower_action(bus, pose)
    targets = dict(raw_pose)
    for name in limits:
        if abs(bounded[f'{name}.pos'] - pose[f'{name}.pos']) > (20 if name == 'gripper' else 10):
            raise RuntimeError(f'{name} (ID {bus.motors[name].id}): current pose far outside calibration; reposition manually')
        index = bus.motors[name].id
        targets[name] = bus._unnormalize({index: bounded[f'{name}.pos']})[index]
    # Percentage normalization saturates at0/100. That can hide a raw encoder
    # reading just outside the hardware limits (e.g. gripper1044 vs min1050),
    # so also validate/clamp raw preload targets before any register write.
    for name, raw in raw_pose.items():
        calibration = bus.calibration[name]
        inside = min(calibration.range_max, max(calibration.range_min, raw))
        if inside == raw:
            continue
        if name == 'gripper':
            deviation = abs(inside - raw) * 100 / (calibration.range_max - calibration.range_min)
        else:
            resolution = bus.model_resolution_table[bus.motors[name].model] - 1
            deviation = abs(inside - raw) * 360 / resolution
        if deviation > (20 if name == 'gripper' else 10):
            raise RuntimeError(f'{name} (ID {bus.motors[name].id}): current pose far outside calibration; reposition manually')
        targets[name] = int(inside)
        limits.setdefault(name, {'raw_requested': raw, 'raw_sent': int(inside),
                                 'reason': 'startup_raw_position_outside_calibration'})
    return targets, limits


class SentActionFrames:
    """Bind each recorded action frame to the preceding successful send."""
    def __init__(self, builder):
        self.builder = builder
        self.last_sent = None

    def sent(self, action):
        self.last_sent = dict(action)

    def build(self, features, values, prefix):
        if prefix != 'action':
            return self.builder(features, values, prefix)
        if self.last_sent is None:
            raise RuntimeError('Refusing an action frame without a successful current send')
        frame = self.builder(features, self.last_sent, prefix)
        self.last_sent = None
        return frame


class EpisodeFinishControl:
    """Finish the current native loop normally, allowing save_episode() to run."""
    def __init__(self, marker):
        self.marker = Path(marker)
        self.events = {'exit_early': False, 'rerecord_episode': False, 'stop_recording': False}
        self.requested = False

    def poll(self):
        if not self.requested and self.marker.exists():
            self.events['exit_early'] = True
            self.events['stop_recording'] = True
            self.requested = True
            return True
        return False


@contextlib.contextmanager
def recording_runtime(output, fps=15, camera_preview=False, save_failed_episodes=False,
                      auto_start_recording=False):
    """Adapt this recording process only; never edit the upstream checkout."""
    originals = []
    arms = {}
    frames = SentActionFrames(native.build_dataset_frame)
    events = EventReporter(output / 'events.jsonl')
    finish = EpisodeFinishControl(output / 'finish')
    preview_windows = set()
    phase, failure = 'INITIALIZING', None
    torque_result, torque_was_enabled = {}, False
    recording_started = False
    contact_reference = None

    def set_phase(value, **details):
        nonlocal phase
        phase = value
        write_state(output, value, torque_was_enabled=torque_was_enabled, **details)

    set_phase('INITIALIZING')

    def init_controls():
        # Avoid requiring global macOS keyboard-monitoring permission. Ctrl+C
        # remains an immediate interrupt; this marker is the normal save path.
        start_marker = output / 'start'
        if auto_start_recording:
            print('AUTO START: recording begins after the initial following cycle.', flush=True)
        else:
            print('FOLLOWING ONLY; NOT RECORDING. START: bash scripts/control_recording.sh start', flush=True)
        print(f'END AND SAVE after supporting Follower: touch {finish.marker}', flush=True)
        print(f'SAVE AND STOP: bash {ROOT / "scripts/finish_recording.sh"}', flush=True)
        events.emit('waiting_for_episode_start', start_marker=str(start_marker),
                    finish_marker=str(finish.marker), response='native_following_without_dataset_frames')
        processors = native.make_default_processors()
        while True:
            if finish.marker.exists():
                raise RuntimeError('Cancelled before recording; no demonstration was captured')
            follower, leader = arms['follower'], arms['leader']
            native.record_loop(
                robot=follower, teleop=leader, events=finish.events, fps=fps,
                teleop_action_processor=processors[0], robot_action_processor=processors[1],
                robot_observation_processor=processors[2], control_time_s=.25,
                dataset=None, display_data=False,
            )
            if phase != 'FOLLOWING_NOT_RECORDING':
                set_phase('FOLLOWING_NOT_RECORDING')
                events.emit('following_ready_not_recording', response='wait_for_manual_start')
            if auto_start_recording or start_marker.exists():
                leader_pose = leader.bus.sync_read('Present_Position')
                follower_pose = follower.bus.sync_read('Present_Position')
                differences = {n: leader_pose[n] - follower_pose[n] for n in NAMES}
                events.emit('episode_start_requested', initial_difference=differences)
                set_phase('STARTING_RECORDING')
                return None, finish.events

    def patch(owner, name, value):
        originals.append((owner, name, getattr(owner, name)))
        setattr(owner, name, value)

    def checked(arm):
        if arm.config.motor_model != 'hx30hm' or not arm.config.use_degrees:
            raise RuntimeError('Expected the validated Hiwonder degree convention')
        saved = {n: asdict(c) for n, c in arm.calibration.items()}
        hardware = {n: asdict(c) for n, c in arm.bus.read_calibration().items()}
        if set(saved) != set(NAMES) or hardware != saved:
            raise RuntimeError('Calibration mismatch; calibrate separately before recording')
        if any(arm.bus.read('Torque_Enable', n, normalize=False) != 0 or
               arm.bus.read('Operating_Mode', n, normalize=False) != 0 for n in NAMES):
            raise RuntimeError('Recording startup requires torque off and position mode')

    original_follower_init, original_leader_init = SOFollower.__init__, SOLeader.__init__
    original_send, original_observation = SOFollower.send_action, SOFollower.get_observation
    original_loop = native.record_loop

    def stop_motion():
        nonlocal torque_result
        follower = arms.get('follower')
        if follower is not None and follower.bus.is_connected:
            result = disable_torque_verified(follower.bus)
            torque_result = result
            events.emit('follower_torque_off_verified', registers=result)
            return result
        return {}

    def record_loop(*args, **kwargs):
        nonlocal recording_started
        if kwargs.get('dataset') is not None:
            recording_started = True
            set_phase('RECORDING')
            print('RECORDING STARTED: operate Leader now.', flush=True)
        result = run_loop_preserving_faults(original_loop, output, stop_motion, *args,
                                           save_failed_episodes=save_failed_episodes, **kwargs)
        if kwargs.get('dataset') is not None:
            set_phase('SAVING')
            if finish.requested:
                # The operator supports Follower before finish. Stop physical
                # capture and unload before potentially slow video encoding.
                stop_motion()
                for camera in arms['follower'].cameras.values():
                    if camera.is_connected or camera.thread is not None:
                        camera.disconnect()
                if preview_windows:
                    import cv2
                    for title in preview_windows:
                        cv2.destroyWindow(title)
                    preview_windows.clear()
        return result

    def observation(arm):
        result = original_observation(arm)
        if camera_preview:
            import cv2
            for key, role in (('camera1', 'Fixed'), ('camera2', 'Wrist')):
                if key in result:
                    title = f'SO101 {role} / {key}'
                    preview = cv2.cvtColor(result[key], cv2.COLOR_RGB2BGR)
                    label = 'RECORDING' if phase == 'RECORDING' else 'FOLLOWING / NOT RECORDING'
                    cv2.putText(preview, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                                .65, (0, 0, 255) if phase == 'RECORDING' else (0, 255, 0), 2)
                    cv2.imshow(title, preview)
                    preview_windows.add(title)
            cv2.waitKey(1)
        return result

    def follower_init(arm, config):
        original_follower_init(arm, config)
        arms['follower'] = arm
        packet_guard(arm.bus, True)
        install_position_read_retry(arm.bus, 'follower', events)

    def leader_init(arm, config):
        original_leader_init(arm, config)
        arms['leader'] = arm
        packet_guard(arm.bus, False)
        install_position_read_retry(arm.bus, 'leader', events)

    def follower_configure(arm):
        nonlocal contact_reference
        checked(arm)
        pose = arm.bus.sync_read('Present_Position', normalize=False)
        targets, limits = startup_hold_targets(arm.bus, pose)
        contact_path = ROOT / 'outputs/policy-tests/gripper-contact-reference.json'
        if contact_path.exists():
            from smolvla_runtime import load_gripper_contact
            contact_reference = load_gripper_contact(contact_path, arm.bus)
            floor = contact_reference['minimum_target_raw']
            if targets['gripper'] < floor:
                targets['gripper'] = floor
                limits['gripper'] = {**limits.get('gripper', {}), 'raw_sent': floor,
                                     'reason': 'measured_empty_fingertip_contact'}
            events.emit('gripper_contact_reference_applied', 'gripper', minimum_target_raw=floor,
                        response='narrow_target_range_only_servo_protections_unchanged')
        for name, value in targets.items():
            arm.bus.write('Goal_Position', name, value, normalize=False)
        for name, details in limits.items():
            events.emit('startup_position_bounded', name, current_raw=pose[name], **details,
                        response='valid_initial_target_then_continue')
        # Native recorder connects the Leader next. Keep torque off until its check.

    def leader_configure(arm):
        nonlocal torque_was_enabled
        checked(arm)
        follower = arms['follower']
        if not follower.bus.is_connected:
            raise RuntimeError('Follower must connect before Leader')
        leader_pose = arm.bus.sync_read('Present_Position')
        follower_pose = follower.bus.sync_read('Present_Position')
        differences = {n: leader_pose[n] - follower_pose[n] for n in NAMES}
        events.emit('startup_pose_difference', differences=differences,
                    response='report_only_no_inter_arm_pose_gate')
        if finish.marker.exists():
            raise RuntimeError('Save/stop requested during startup; torque was not enabled')
        torque_was_enabled = True  # Covers partial enable failures as well.
        follower.bus.enable_torque()
        events.emit('follower_torque_enabled_holding_current_pose',
                    response='waiting_for_explicit_episode_start')

    def no_calibration(arm):
        raise RuntimeError('Calibration differs; run the separate calibration workflow')

    def leader_disconnect(arm):
        if arm.bus.is_connected:
            arm.bus.disconnect(disable_torque=False)

    def follower_disconnect(arm):
        nonlocal torque_result
        try:
            if arm.bus.is_connected:
                result = disable_torque_verified(arm.bus)
                torque_result = result
                events.emit('follower_torque_off_verified', registers=result)
        finally:
            if arm.bus.is_connected:
                arm.bus.disconnect(disable_torque=False)
            for camera in arm.cameras.values():
                if camera.is_connected or camera.thread is not None:
                    camera.disconnect()

    last_torque_check = time.monotonic()

    def send(arm, action):
        nonlocal last_torque_check
        bounded, limits = bound_follower_action(arm.bus, action)
        if contact_reference is not None:
            from smolvla_runtime import apply_gripper_contact_floor
            bounded, grip_limit = apply_gripper_contact_floor(arm.bus, bounded, contact_reference)
            if grip_limit:
                limits['gripper'] = grip_limit
        result = original_send(arm, bounded)
        events.update_limits(limits)
        frames.sent(result)
        if finish.poll():
            events.emit('episode_finish_requested', response='complete_current_frame_then_save_episode')
        if time.monotonic() - last_torque_check >= 1:
            try:
                require_healthy_torque(arm.bus)
            except ServoStateFault as exc:
                for name, row in exc.states.items():
                    if row['torque_enabled'] != 1 or row['servo_status_bits']:
                        events.emit('servo_status_fault', name, torque_enabled=row['torque_enabled'],
                                    servo_status_bits=row['servo_status_bits'])
                raise
            last_torque_check = time.monotonic()
        return result

    try:
        patch(SOFollower, '__init__', follower_init)
        patch(SOLeader, '__init__', leader_init)
        patch(SOFollower, 'configure', follower_configure)
        patch(SOLeader, 'configure', leader_configure)
        patch(SOFollower, 'calibrate', no_calibration)
        patch(SOLeader, 'calibrate', no_calibration)
        patch(SOLeader, 'disconnect', leader_disconnect)
        patch(SOFollower, 'disconnect', follower_disconnect)
        patch(SOFollower, 'send_action', send)
        patch(SOFollower, 'get_observation', observation)
        patch(native, 'build_dataset_frame', frames.build)
        patch(native, 'init_keyboard_listener', init_controls)
        patch(native, 'record_loop', record_loop)
        yield
    except BaseException as exc:
        failure = exc
        events.emit('recording_end_or_fault', message=f'{type(exc).__name__}: {exc}')
        session_path = output / 'session.json'
        if session_path.exists():
            dataset_root = json.loads(session_path.read_text()).get('dataset_root')
            if dataset_root and Path(dataset_root).exists():
                (Path(dataset_root) / 'REJECTED_CAPTURE_DO_NOT_TRAIN.json').write_text(json.dumps({
                    'reason': f'{type(exc).__name__}: {exc}', 'session': str(output)}) + '\n')
        raise
    finally:
        try:
            cleanup_errors = []
            for role, arm in arms.items():
                try:
                    if role == 'follower' and arm.bus.is_connected:
                        result = disable_torque_verified(arm.bus)
                        torque_result = result
                        events.emit('follower_torque_off_verified', registers=result)
                except Exception as exc:
                    cleanup_errors.append(f'{role} torque cleanup: {exc}')
                finally:
                    try:
                        if arm.bus.is_connected:
                            arm.bus.disconnect(disable_torque=False)
                    except Exception as exc:
                        cleanup_errors.append(f'{role} serial cleanup: {exc}')
                for camera in getattr(arm, 'cameras', {}).values():
                    try:
                        if camera.is_connected or camera.thread is not None:
                            camera.disconnect()
                    except Exception as exc:
                        cleanup_errors.append(f'{role} camera cleanup: {exc}')
            if cleanup_errors:
                events.emit('cleanup_fault', errors=cleanup_errors,
                            response='inspect_hardware_torque_before_handling')
                raise RuntimeError('; '.join(cleanup_errors))
        finally:
            if preview_windows:
                import cv2
                for title in preview_windows:
                    cv2.destroyWindow(title)
            released = not cleanup_errors and all(
                not arm.bus.is_connected and all(
                    not camera.is_connected and (camera.thread is None or not camera.thread.is_alive())
                    for camera in getattr(arm, 'cameras', {}).values()) for arm in arms.values())
            terminal = ('FAULT' if cleanup_errors or (failure and not isinstance(failure, KeyboardInterrupt))
                        else 'DISCARDED' if failure else 'SAVED' if recording_started else 'CANCELLED')
            set_phase(terminal, torque_off=torque_result, resources_released=released,
                      error=f'{type(failure).__name__}: {failure}' if failure else None,
                      cleanup_errors=cleanup_errors)
            events.emit('recording_resources_released', status=terminal,
                        cameras_and_serial_closed=released)
            for owner, name, original in reversed(originals):
                setattr(owner, name, original)


@parser.wrap()
def record(cfg: LocalRecordConfig):
    # Shares the policy runtime's lock; never run two local motion controllers.
    lock_path = ROOT / 'outputs/policy-tests/.runtime.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    runtime_lock = lock_path.open('w')
    try:
        fcntl.flock(runtime_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError('Another policy/recording controller is active; stop it before collection.')
    # The fork aliases SO-100/101 config classes; .type resolves to SO-100 for both.
    if not isinstance(cfg.robot, SO101FollowerConfig) or not isinstance(cfg.teleop, SO101LeaderConfig):
        raise ValueError('Expected so101_follower and so101_leader')
    if cfg.policy is not None or cfg.teleop is None:
        raise ValueError('This entry point is for manual Leader/Follower data collection')
    if cfg.dataset.push_to_hub:
        raise ValueError('Use --dataset.push_to_hub=false for local acceptance/data collection')
    if cfg.robot.port != port_for('follower') or cfg.teleop.port != port_for('leader'):
        raise ValueError('Serial ports do not match the validated Leader/Follower USB identities')
    if cfg.robot.max_relative_target is not None:
        raise ValueError('The validated configuration does not add a relative target cap')
    cfg.robot.calibration_dir = HF_LEROBOT_CALIBRATION / 'robots/so_follower'
    cfg.teleop.calibration_dir = HF_LEROBOT_CALIBRATION / 'teleoperators/so_leader'
    config = json.loads(Path(os.environ.get('SO101_CAMERA_CONFIG', ROOT / 'configs/so101_cameras_macos.json')).read_text())
    if cfg.dataset.fps != config['recording_fps']:
        raise ValueError(f"Validated dataset FPS is {config['recording_fps']}; camera FPS is {config['fps']}")
    if cfg.manual_episode_end:
        cfg.dataset.episode_time_s = float('inf')
    resolved = resolve_camera_bindings(config['cameras'], camera_devices())
    cfg.robot.cameras = {}
    for key, camera in config['cameras'].items():
        cfg.robot.cameras[key] = OpenCVCameraConfig(
            index_or_path=resolved[key]['index'], width=config['width'],
            height=config['height'], fps=config['fps'], backend=Cv2Backends.AVFOUNDATION,
        )
    output = ROOT / 'outputs/recording-events' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'session.json').write_text(json.dumps({
        'pid': os.getpid(),
        'process_start': process_start(os.getpid()),
        'dataset_root': str(Path(cfg.dataset.root).resolve()) if cfg.dataset.root else None,
        'resolved_cameras': resolved,
    }) + '\n')
    with recording_runtime(output, fps=cfg.dataset.fps, camera_preview=cfg.camera_preview,
                           save_failed_episodes=cfg.save_failed_episodes,
                           auto_start_recording=cfg.auto_start_recording):
        # The native decorator accepts only exact RecordConfig types. We have
        # already parsed LocalRecordConfig; call its wrapped function directly.
        return native.record.__wrapped__(cfg)


if __name__ == '__main__':
    native.register_third_party_plugins()
    record()
