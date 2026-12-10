#!/usr/bin/env python3
"""Measure a supported gripper-only hold; no movement commands to joints 1–5.

After an operator restores power and supports the Follower, this enables only
gripper ID 6 and maps Leader gripper position to it. Keep the toy resting on the
table/support during the test. Servo protection/configuration is never changed.
"""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time

from record_so101 import disable_torque_verified
from verify_so101_teleop import NAMES, port_for
from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig
from lerobot.robots.so_follower.so_follower import SOFollower
from lerobot.teleoperators.so_leader.config_so_leader import SO101LeaderConfig
from lerobot.teleoperators.so_leader.so_leader import SOLeader
from lerobot.utils.constants import HF_LEROBOT_CALIBRATION

ROOT = Path(__file__).resolve().parents[1]


def gripper_only_guard(bus):
    original = bus.port_handler.writePort
    def guarded(packet):
        instruction = packet[4]
        if instruction in (1, 2, 130):
            return original(packet)
        if instruction == 3 and packet[2] == 6:
            address, length = packet[5], packet[3] - 3
            if address == 42 and length == 2:
                return original(packet)
            if address == 40 and length == 1 and packet[6] in (0, 1):
                return original(packet)
        raise RuntimeError('Blocked packet: test permits only ID 6 position/torque writes')
    bus.port_handler.writePort = guarded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=None,
                        help='Optional duration cap; omitted means run until the finish marker')
    parser.add_argument('--contact-profile', type=Path,
                        help='Hold measured empty contact target with Follower only; no Leader required')
    args = parser.parse_args()
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        parser.error('--seconds must be positive and finite, or omit it for manual finish')
    output = ROOT / 'outputs/gripper-validation' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output.mkdir(parents=True)
    finish_marker = output / 'finish'
    print(f'MEASUREMENT_DIR: {output}\nMANUAL END: touch {finish_marker}', flush=True)
    arms, enabled = {}, False
    report = {'status': 'INITIALIZING', 'motor_writes_allowed_only_id': 6,
              'protection_parameters_changed': False, 'duration_limit_seconds': args.seconds}
    try:
        if args.contact_profile is None:
            arms['leader'] = SOLeader(SO101LeaderConfig(port=port_for('leader'), id='leader',
                calibration_dir=HF_LEROBOT_CALIBRATION / 'teleoperators/so_leader'))
        arms['follower'] = SOFollower(SO101FollowerConfig(port=port_for('follower'), id='follower',
            calibration_dir=HF_LEROBOT_CALIBRATION / 'robots/so_follower'))
        from verify_so101_teleop import packet_guard
        if 'leader' in arms:
            packet_guard(arms['leader'].bus, False)
        gripper_only_guard(arms['follower'].bus)
        for role, arm in arms.items():
            arm.bus.connect()
            if arm.bus.read_calibration() != arm.calibration:
                raise RuntimeError(f'{role}: calibration mismatch')
            if any(arm.bus.read('Torque_Enable', n, normalize=False) != 0 for n in NAMES):
                raise RuntimeError(f'{role}: all joints must have torque off before this test')
        follower = arms['follower'].bus
        leader = arms['leader'].bus if 'leader' in arms else None
        profile = None
        if args.contact_profile is not None:
            from smolvla_runtime import load_gripper_contact
            profile = load_gripper_contact(args.contact_profile, follower)
            report['contact_reference'] = profile
        if follower.read('Operating_Mode', 'gripper', normalize=False) != 0:
            raise RuntimeError('Gripper must already be in position mode; this test will not change its mode')
        cal = follower.calibration['gripper']
        current = follower.read('Present_Position', 'gripper', normalize=False)
        initial_target = profile['minimum_target_raw'] if profile else min(cal.range_max, max(cal.range_min, current))
        follower.write('Goal_Position', 'gripper', initial_target, normalize=False)
        enabled = True
        follower.write('Torque_Enable', 'gripper', 1, normalize=False)
        started = time.monotonic()
        instruction = (f'hold measured raw target {profile["minimum_target_raw"]}; no Leader'
                       if profile else 'close Leader gripper (ID 6) gradually, then hold')
        print(f'GRIPPER TEST ACTIVE: {instruction}. '
              f'All other joints stay torque off. Output: {output}', flush=True)
        with (output / 'samples.jsonl').open('w') as stream:
            while args.seconds is None or time.monotonic() - started < args.seconds:
                if finish_marker.exists():
                    report['status'] = 'MANUALLY_FINISHED'
                    break
                step = time.monotonic()
                if profile:
                    raw_target = profile['minimum_target_raw']
                    opening = follower._normalize({6: raw_target})[6]
                else:
                    opening = min(100., max(0., leader.read('Present_Position', 'gripper')))
                    raw_target = follower._unnormalize({6: opening})[6]
                raw_target = min(cal.range_max, max(cal.range_min, raw_target))
                address, length = follower.model_ctrl_table['hx30hm']['Goal_Position']
                comm, status = follower._write(address, length, 6, raw_target, num_retry=1, raise_on_error=False)
                if not follower._is_comm_success(comm):
                    raise ConnectionError(f'Gripper target communication failed: {comm}')
                row = {'seconds': time.monotonic() - started,
                       'leader_opening_percent': opening if leader else None,
                       'target_opening_percent': opening,
                       'raw_target': raw_target, 'target_reply_status_bits': status, 'registers': {}}
                flags = status
                for field in ('Torque_Enable', 'Present_Position', 'Present_Load', 'Present_Current',
                              'Present_Temperature', 'Present_Voltage'):
                    address, length = follower.model_ctrl_table['hx30hm'][field]
                    value, comm, status = follower._read(address, length, 6, num_retry=1, raise_on_error=False)
                    if not follower._is_comm_success(comm):
                        raise ConnectionError(f'{field} communication failed: {comm}')
                    row['registers'][field] = {'raw_value': value, 'status_bits': status}
                    flags |= status
                row['raw_position_error'] = raw_target - row['registers']['Present_Position']['raw_value']
                stream.write(json.dumps(row) + '\n')
                stream.flush()
                report['last_sample_before_cleanup'] = row
                if flags or row['registers']['Torque_Enable']['raw_value'] != 1:
                    report['status'] = 'PROTECTION_OBSERVED'
                    print(json.dumps(row), flush=True)
                    break
                time.sleep(max(0, .1 - (time.monotonic() - step)))
            else:
                report['status'] = 'DURATION_COMPLETED_NO_SERVO_FLAG'
    except KeyboardInterrupt:
        report['status'] = 'INTERRUPTED_BY_OPERATOR'
    except BaseException as exc:
        report.update(status='ERROR', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        follower = arms.get('follower')
        try:
            if enabled and follower is not None and follower.bus.is_connected:
                report['gripper_torque_cleanup'] = disable_torque_verified(follower.bus, ('gripper',))
                from smolvla_runtime import observe_post_stop
                report['post_stop_status'] = observe_post_stop(follower.bus)
                if report['post_stop_status']['faults_observed']:
                    report['status'] = 'PROTECTION_OBSERVED_AFTER_STOP'
            report['final_torque'] = {role: {n: arm.bus._read(40, 1, arm.bus.motors[n].id,
                num_retry=1, raise_on_error=False) for n in NAMES} for role, arm in arms.items() if arm.bus.is_connected}
        except Exception as cleanup_error:
            report['cleanup_error'] = str(cleanup_error)
            raise
        finally:
            for arm in arms.values():
                if arm.bus.is_connected:
                    arm.bus.disconnect(disable_torque=False)
            (output / 'results.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
            print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0 if report['status'] in ('DURATION_COMPLETED_NO_SERVO_FLAG', 'MANUALLY_FINISHED', 'INTERRUPTED_BY_OPERATOR') else 1


if __name__ == '__main__':
    sys.exit(main())
