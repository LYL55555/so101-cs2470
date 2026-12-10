"""Snapshot of validated Hiwonder protection helpers. No SmolVLA configuration is imported."""
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time
import torch
from serial.tools import list_ports
from runtime import NAMES, FEATURE_NAMES
LABELS = ('底座', '肩部', '肘部', '手腕俯仰', '手腕轴向旋转', '夹爪')


def hold_last_target_until_stop(bus, session, observe, on_sample):
    """Keep the already-sent target, monitor faults, and wait for explicit stop.

    This sends no new position or torque commands. A fault propagates immediately
    to the runtime's existing verified torque-off cleanup.
    """
    session = Path(session)
    while not (session / 'stop').exists() and not (session / 'finish').exists():
        require_healthy_torque(bus)
        _, pose = observe()
        on_sample(pose)
        time.sleep(.05)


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

def action_dict(tensor):
    if tensor.shape != (1, 6) or not torch.isfinite(tensor).all():
        raise ValueError('Policy must return finite (1,6) action')
    return dict(zip(FEATURE_NAMES, tensor.detach().cpu().tolist()[0]))

def load_gripper_contact(path, bus):
    profile = json.loads(Path(path).read_text())
    calibration = asdict(bus.calibration['gripper'])
    if profile['calibration'] != calibration:
        raise ValueError('Gripper contact reference belongs to a different calibration; remeasure torque-off contact')
    contact, floor = profile['contact_raw'], profile['minimum_target_raw']
    if not calibration['range_min'] <= contact <= floor < calibration['range_max']:
        raise ValueError('Invalid measured gripper contact reference')
    return profile

def apply_gripper_contact_floor(bus, action, profile):
    """Narrow position bounds at measured fingertip contact; no rate/servo changes."""
    result = dict(action)
    requested = result['gripper.pos']
    floor = profile['minimum_target_raw']
    raw = bus._unnormalize({6: requested})[6]
    if raw >= floor:
        return result, None
    # Choose an encodable value on the open side of the measured floor.
    for candidate in range(floor, floor + 3):
        target = bus._normalize({6: candidate})[6]
        sent_raw = bus._unnormalize({6: target})[6]
        if floor <= sent_raw <= bus.calibration['gripper'].range_max:
            result['gripper.pos'] = target
            return result, {'requested': requested, 'sent': target, 'raw_sent': sent_raw,
                            'minimum_contact_raw': floor, 'reason': 'measured_empty_fingertip_contact'}
    raise RuntimeError('Cannot encode measured gripper contact floor')

def observe_post_stop(bus, samples=11, interval=.2):
    """Read-only settling check: capture protection flags that latch after stop."""
    faults, last = {}, {}
    for index in range(samples):
        if index:
            time.sleep(interval)
        for name, motor in bus.motors.items():
            address, length = bus.model_ctrl_table[motor.model]['Torque_Enable']
            value, comm, status = bus._read(address, length, motor.id, num_retry=1, raise_on_error=False)
            last[name] = {'motor_id': motor.id, 'torque_enabled': value,
                          'communication_result': comm, 'servo_status_bits': status}
            if not bus._is_comm_success(comm) or value != 0 or status != 0:
                faults[name] = dict(last[name])
    return {'last': last, 'faults_observed': faults, 'samples': samples}
