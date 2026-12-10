#!/usr/bin/env python3
"""Validate native SO-101 teleoperation without changing servo tuning.

Default: read-only preflight. --run enables Follower torque and native following.
Uses the pinned fork's teleop_loop, processors, get_action and send_action.
No speed, acceleration, PID, relative-target cap or calibration writes.
Position targets are bounded by the Follower's existing calibration; hitting a
position boundary keeps the session and torque active.
"""
import argparse
import contextlib
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('HF_LEROBOT_CALIBRATION', str(Path.home() / '.cache/huggingface/lerobot/calibration'))

from serial.tools import list_ports

from lerobot.processor import make_default_processors
from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig
from lerobot.robots.so_follower.so_follower import SOFollower
from lerobot.scripts.lerobot_teleoperate import TeleoperateConfig, teleop_loop
from lerobot.teleoperators.so_leader.config_so_leader import SO101LeaderConfig
from lerobot.teleoperators.so_leader.so_leader import SOLeader
from lerobot.utils.constants import HF_LEROBOT_CALIBRATION

ROOT = Path(__file__).resolve().parents[1]
NAMES = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper')
LABELS = ('底座', '肩部', '肘部', '手腕俯仰', '手腕轴向旋转', '夹爪')


class EventReporter:
    """Report limit entry/recovery once per occurrence, with joint IDs."""
    def __init__(self, path, stream=None):
        self.path = Path(path)
        self.stream = stream if stream is not None else sys.stderr
        self.active_limits = {}
        self.count = 0
        self.last_event = None

    def emit(self, event, joint=None, **details):
        record = {'event': event, 'timestamp_utc': datetime.now(timezone.utc).isoformat(),
                  'monotonic': time.monotonic(), **details}
        if joint is not None:
            index = NAMES.index(joint)
            record.update(joint=joint, motor_id=index + 1, part=LABELS[index])
        with self.path.open('a') as output:
            output.write(json.dumps(record, ensure_ascii=False) + '\n')
        print('EVENT ' + json.dumps(record, ensure_ascii=False), file=self.stream, flush=True)
        self.count += 1
        self.last_event = record

    def update_limits(self, limits):
        now = time.monotonic()
        for name, details in limits.items():
            if name not in self.active_limits:
                self.active_limits[name] = now
                self.emit('position_limit_entered', name, **details,
                          response='target_clamped_session_continues')
        for name in list(self.active_limits):
            if name not in limits:
                started = self.active_limits.pop(name)
                self.emit('position_limit_cleared', name, duration_seconds=now - started,
                          response='native_following_resumed')


def port_for(role):
    key = f'SO101_{role.upper()}_SERIAL'
    serial = os.environ.get(key)
    if not serial:
        raise ValueError(f'Set {key} to the USB serial number of your {role} arm')
    if serial == os.environ.get('SO101_LEADER_SERIAL') == os.environ.get('SO101_FOLLOWER_SERIAL'):
        raise ValueError('Leader and follower must use different USB serial numbers')
    matches = [p.device for p in list_ports.comports() if p.serial_number == serial]
    if len(matches) != 1:
        raise RuntimeError(f'USB serial {serial} is missing or ambiguous')
    return matches[0]


def packet_guard(bus, allow_motion):
    original = bus.port_handler.writePort

    def guarded(packet):
        instruction = packet[4]
        if instruction in (1, 2, 130):  # PING, READ, SYNC_READ
            return original(packet)
        if allow_motion and instruction == 3 and packet[2] in range(1, 7):
            address, length = packet[5], packet[3] - 3
            if (address, length) in ((40, 1), (55, 1)) and packet[6] in (0, 1):
                return original(packet)
            if (address, length) == (42, 2):
                return original(packet)
        if allow_motion and instruction == 131 and packet[5:7] == [42, 2]:
            payload = packet[7:-1]
            if len(payload) == 18 and {payload[i] for i in range(0, 18, 3)} == set(range(1, 7)):
                return original(packet)
        raise RuntimeError(f'Blocked motor instruction outside telemetry/position/torque: {instruction}')

    bus.port_handler.writePort = guarded


def install_position_read_retry(bus, role, events):
    """Retry one incomplete position read with a fresh packet, never stale state."""
    original = bus.sync_read

    def read(*args, **kwargs):
        data_name = args[0] if args else kwargs.get('data_name')
        if data_name != 'Present_Position':
            return original(*args, **kwargs)
        options = {**kwargs, 'num_retry': 0}
        try:
            return original(*args, **options)
        except ConnectionError as error:
            events.emit('position_read_retry', role=role, motor_ids=list(range(1, 7)),
                        message=str(error), response='discard_incomplete_packet_and_read_fresh_once')
            bus.port_handler.ser.reset_input_buffer()
            bus.port_handler.is_using = False
            value = original(*args, **options)
            events.emit('position_read_recovered', role=role, motor_ids=list(range(1, 7)),
                        response='fresh_complete_position_sample_used')
            return value

    bus.sync_read = read


def bound_follower_action(bus, action):
    """Keep native targets within calibrated positions without limiting their rate.

    This only calculates targets. It never enables/disables torque or writes a
    register. Quantization is checked using the same conversion as send_action.
    """
    bounded = dict(action)
    limits = {}
    for index, name in enumerate(NAMES, 1):
        key = f'{name}.pos'
        requested = float(action[key])
        if not math.isfinite(requested):
            raise ValueError(f'{name}: non-finite position target')
        calibration = bus.calibration[name]
        if calibration.range_min >= calibration.range_max:
            raise ValueError(f'{name}: invalid calibration range')
        endpoints = [bus._normalize({index: raw})[index]
                     for raw in (calibration.range_min, calibration.range_max)]
        lower, upper = min(endpoints), max(endpoints)
        target = min(upper, max(lower, requested))
        raw_target = bus._unnormalize({index: target})[index]
        if not calibration.range_min <= raw_target <= calibration.range_max:
            # Floating-point roundoff at a degree endpoint can otherwise turn a
            # valid limit into an encoder target one count outside the range.
            raw_inside = min(calibration.range_max - 0.5,
                             max(calibration.range_min + 0.5, raw_target))
            target = bus._normalize({index: raw_inside})[index]
            raw_target = bus._unnormalize({index: target})[index]
        if not calibration.range_min <= raw_target <= calibration.range_max:
            raise RuntimeError(f'{name}: failed to construct an in-range position target')
        bounded[key] = target
        if target != requested:
            limits[name] = {'requested': requested, 'sent': target,
                            'raw_sent': raw_target, 'allowed': [lower, upper]}
    return bounded, limits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true', help='Enable native following after preflight')
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = ROOT / 'outputs/teleop-validation' / stamp
    output.mkdir(parents=True, exist_ok=True)
    leader = SOLeader(SO101LeaderConfig(
        port=port_for('leader'), id='leader',
        calibration_dir=HF_LEROBOT_CALIBRATION / 'teleoperators/so_leader',
    ))
    follower = SOFollower(SO101FollowerConfig(
        port=port_for('follower'), id='follower',
        calibration_dir=HF_LEROBOT_CALIBRATION / 'robots/so_follower',
    ))
    report = {'started_utc': datetime.now(timezone.utc).isoformat(), 'motion_requested': args.run,
              'native_mapping': True, 'additional_speed_limit': False, 'frames': 0,
              'position_boundary_behavior': 'clamp_target_keep_torque_and_session_active',
              'position_limit_hits': dict.fromkeys(NAMES, 0),
              'tracking_warning_threshold': {'degrees_or_gripper_percent': 10, 'persistent_seconds': 1},
              'operator_direction_confirmation': 'pending'}
    events = EventReporter(output / 'events.jsonl')
    enabled = False
    latest = {}
    try:
        packet_guard(leader.bus, allow_motion=False)
        packet_guard(follower.bus, allow_motion=args.run)
        install_position_read_retry(leader.bus, 'leader', events)
        install_position_read_retry(follower.bus, 'follower', events)
        for role, arm in [('leader', leader), ('follower', follower)]:
            # Deliberately bypass device.connect()/configure(): they reset servo tuning.
            arm.bus.connect()
            hardware = {n: asdict(c) for n, c in arm.bus.read_calibration().items()}
            saved = {n: asdict(c) for n, c in arm.calibration.items()}
            if hardware != saved or set(saved) != set(NAMES):
                raise RuntimeError(f'{role}: calibration mismatch')
            torque = {n: arm.bus.read('Torque_Enable', n, normalize=False) for n in NAMES}
            mode = {n: arm.bus.read('Operating_Mode', n, normalize=False) for n in NAMES}
            if any(torque.values()) or any(mode.values()):
                raise RuntimeError(f'{role}: expected torque off and position operating mode')
            report[role] = {'port': arm.config.port, 'calibration': saved, 'initial_torque': torque}
        initial_leader = leader.get_action()
        initial_follower = follower.get_observation()
        differences = {n: initial_leader[f'{n}.pos'] - initial_follower[f'{n}.pos'] for n in NAMES}
        report['initial_difference'] = differences
        print(json.dumps({'preflight_difference': differences, 'report_directory': str(output)}), flush=True)
        if not args.run:
            report['status'] = 'READ_ONLY_PREFLIGHT_COMPLETE'
            return
        # Pose differences are informational; no inter-arm startup angle gate.
        original_observation = follower.get_observation
        original_action = leader.get_action
        original_send = follower.send_action
        error_sum = dict.fromkeys(NAMES, 0.0)
        error_max = dict.fromkeys(NAMES, 0.0)
        observed_min = dict.fromkeys(NAMES, float('inf'))
        observed_max = dict.fromkeys(NAMES, float('-inf'))
        last_progress = time.monotonic()
        tracking_bad_since = {}
        tracking_warned = set()
        with (output / 'samples.jsonl').open('w') as samples:
            def observation():
                value = original_observation()
                latest['follower'] = value
                return value

            def action():
                value = original_action()
                latest['leader'] = value
                return value

            def send(value):
                nonlocal last_progress
                bounded, limits = bound_follower_action(follower.bus, value)
                for name in limits:
                    report['position_limit_hits'][name] += 1
                # Keep torque on at a boundary; following resumes as soon as the
                # Leader target returns to the Follower's calibrated workspace.
                result = original_send(bounded)  # max_relative_target=None; no speed limit.
                events.update_limits(limits)
                report['frames'] += 1
                for n in NAMES:
                    target = result[f'{n}.pos']
                    error = abs(target - latest['follower'][f'{n}.pos'])
                    error_sum[n] += error
                    error_max[n] = max(error_max[n], error)
                    if error > 10:
                        tracking_bad_since.setdefault(n, time.monotonic())
                        if n not in tracking_warned and time.monotonic() - tracking_bad_since[n] >= 1:
                            events.emit('persistent_tracking_error', n, absolute_error=error,
                                        unit='percent' if n == 'gripper' else 'degrees')
                            tracking_warned.add(n)
                    else:
                        tracking_bad_since.pop(n, None)
                        if n in tracking_warned:
                            events.emit('tracking_error_recovered', n, absolute_error=error)
                            tracking_warned.remove(n)
                    observed_min[n] = min(observed_min[n], value[f'{n}.pos'])
                    observed_max[n] = max(observed_max[n], value[f'{n}.pos'])
                samples.write(json.dumps({'t': time.monotonic(), **latest, 'sent': result,
                                          'position_limits': limits}) + '\n')
                if time.monotonic() - last_progress >= 1:
                    torque = {n: follower.bus.read('Torque_Enable', n, normalize=False) for n in NAMES}
                    lost_torque = [f'{LABELS[i]} (ID {i + 1})' for i, n in enumerate(NAMES) if torque[n] != 1]
                    if lost_torque:
                        raise RuntimeError('Follower torque unexpectedly off: ' + ', '.join(lost_torque))
                    samples.flush()
                    (output / 'latest.json').write_text(json.dumps({'frames': report['frames'], **latest,
                        'sent': result, 'position_limits': limits,
                        'position_limit_hits': report['position_limit_hits'], 'torque_enabled': torque,
                        'event_count': events.count, 'last_event': events.last_event}, indent=2) + '\n')
                    last_progress = time.monotonic()
                return result

            follower.get_observation, leader.get_action, follower.send_action = observation, action, send
            # Preload the current pose before enabling torque; never reuse a stale Goal_Position.
            current = follower.bus.sync_read('Present_Position', normalize=False)
            for n, raw in current.items():
                follower.bus.write('Goal_Position', n, raw, normalize=False)
            enabled = True  # Ensure cleanup also covers a partially completed enable.
            follower.bus.enable_torque()
            events.emit('following_started', response='native_mapping_with_position_bounds_no_added_speed_limit')
            print('FOLLOWING ACTIVE: native mapping within calibrated positions, no added speed limits. '
                  'Position boundaries keep torque on. Ctrl+C stops and disables Follower torque.', flush=True)
            processors = make_default_processors()
            try:
                with (output / 'native-loop.log').open('w') as loop_log, contextlib.redirect_stdout(loop_log):
                    teleop_loop(leader, follower, fps=TeleoperateConfig.__dataclass_fields__['fps'].default,
                                teleop_action_processor=processors[0], robot_action_processor=processors[1],
                                robot_observation_processor=processors[2])
            finally:
                if report['frames']:
                    report['mean_absolute_error'] = {n: error_sum[n] / report['frames'] for n in NAMES}
                    report['maximum_absolute_error'] = error_max
                    report['leader_observed_span'] = {n: observed_max[n] - observed_min[n] for n in NAMES}
    except KeyboardInterrupt:
        report['status'] = 'STOPPED_BY_OPERATOR'
        events.emit('operator_stop', response='ending_session_disabling_follower_torque')
    except BaseException as exc:
        report['status'] = 'ERROR'
        report['error'] = f'{type(exc).__name__}: {exc}'
        events.emit('fault', message=report['error'], response='ending_session_disabling_follower_torque')
        raise
    finally:
        try:
            if enabled and follower.bus.is_connected:
                follower.bus.disable_torque(num_retry=2)
                report['final_follower_torque'] = {n: follower.bus.read('Torque_Enable', n, normalize=False) for n in NAMES}
        finally:
            for arm in (follower, leader):
                if arm.bus.is_connected:
                    arm.bus.disconnect(disable_torque=False)
            report['ended_utc'] = datetime.now(timezone.utc).isoformat()
            report['event_count'] = events.count
            report['events_path'] = str(events.path)
            (output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
            print(f'Teleoperation report: {output / "summary.json"}', flush=True)


if __name__ == '__main__':
    main()
