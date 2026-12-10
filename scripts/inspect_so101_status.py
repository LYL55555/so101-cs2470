#!/usr/bin/env python3
"""Read motor registers and report status error bits without writing any motor.

Unlike normal control reads, diagnostic reads retain telemetry with nonzero
servo status flags and clearly report both communication and servo errors.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
import time

os.environ.setdefault('HF_LEROBOT_CALIBRATION', str(Path.home() / '.cache/huggingface/lerobot/calibration'))

from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig
from lerobot.robots.so_follower.so_follower import SOFollower
from lerobot.teleoperators.so_leader.config_so_leader import SO101LeaderConfig
from lerobot.teleoperators.so_leader.so_leader import SOLeader
from lerobot.utils.constants import HF_LEROBOT_CALIBRATION
from verify_so101_teleop import NAMES, packet_guard, port_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--summary', action='store_true')
    parser.add_argument('--role', choices=('both', 'leader', 'follower'), default='both')
    parser.add_argument('--capture-gripper-contact', action='store_true',
                        help='Record a local policy bound after manually placing empty fingertips at light contact, torque off')
    parser.add_argument('--capture-policy-reference', choices=('zero', 'rotated'),
                        help='Read 20 stable samples in a manually matched historical reference pose; changes no calibration')
    parser.add_argument('--reference-match-confirmed', action='store_true',
                        help='Operator confirmed physical link/jaw orientation, not merely matching plastic housings')
    parser.add_argument('--reference-note', default='')
    args = parser.parse_args()
    if args.capture_gripper_contact and args.role != 'follower':
        parser.error('--capture-gripper-contact requires --role follower')
    if args.capture_policy_reference and (args.role != 'follower' or args.capture_gripper_contact):
        parser.error('--capture-policy-reference requires --role follower and cannot be combined with contact capture')
    report = {'timestamp_utc': datetime.now(timezone.utc).isoformat(), 'motor_writes_allowed': False, 'arms': {}}
    for role, cls, cfg, relative in (
        ('leader', SOLeader, SO101LeaderConfig, 'teleoperators/so_leader'),
        ('follower', SOFollower, SO101FollowerConfig, 'robots/so_follower'),
    ):
        if args.role != 'both' and role != args.role:
            continue
        arm = cls(cfg(port=port_for(role), id=role, calibration_dir=HF_LEROBOT_CALIBRATION / relative))
        bus = arm.bus
        packet_guard(bus, allow_motion=False)
        rows = {}
        report['arms'][role] = rows
        try:
            # Bypass the handshake to inspect a servo even when PING returns a
            # status flag. Host serial-port configuration sends no motor write.
            if not bus.port_handler.openPort():
                raise RuntimeError(f'Cannot open {role} serial port')
            if not bus.port_handler.setBaudRate(bus.default_baudrate):
                raise RuntimeError(f'Cannot set {role} host serial baud')
            for name in NAMES:
                motor = bus.motors[name]
                row = {'id': motor.id, 'saved_range': [arm.calibration[name].range_min,
                                                     arm.calibration[name].range_max]}
                rows[name] = row
                fields = ('Torque_Enable', 'Present_Position', 'Goal_Position', 'Operating_Mode',
                          'Present_Temperature', 'Present_Voltage', 'Present_Load', 'Present_Current',
                          'Temperature_Limit', 'Max_Temperature_Limit', 'Max_Torque_Limit')
                fields += ('Protection_Current', 'Protective_Torque', 'Protection_Time', 'Overload_Torque',
                           'Over_Current_Protection_Time', 'Unloading_Condition', 'Torque_Limit')
                for field in fields:
                    if field not in bus.model_ctrl_table[motor.model]:
                        continue
                    address, length = bus.model_ctrl_table[motor.model][field]
                    value, comm, error = bus._read(address, length, motor.id, num_retry=1, raise_on_error=False)
                    row[field] = {'raw_value': value if bus._is_comm_success(comm) else None,
                                  'communication_result': comm, 'servo_status_bits': error,
                                  'status': bus.packet_handler.getRxPacketError(error) if error else 'OK'}
            if args.capture_policy_reference:
                from dataclasses import asdict
                if any(row['Torque_Enable']['raw_value'] != 0 or row['Operating_Mode']['raw_value'] != 0 or
                       any(value['communication_result'] != 0 or value['servo_status_bits'] != 0
                           for value in row.values() if isinstance(value, dict)) for row in rows.values()):
                    raise RuntimeError('Reference capture requires torque off, position mode and no servo/communication flags')
                if bus.read_calibration() != arm.calibration:
                    raise RuntimeError('Hardware calibration differs from saved calibration')
                samples = []
                for _ in range(20):
                    sample = {}
                    for name in NAMES:
                        sample[name] = bus.read('Present_Position', name, normalize=False)
                        if bus.read('Torque_Enable', name, normalize=False) != 0:
                            raise RuntimeError('Torque enabled during reference capture; stop other controller')
                    samples.append(sample)
                    time.sleep(.1)
                medians = {name: statistics.median([s[name] for s in samples]) for name in NAMES}
                normalized = {name: bus._normalize({bus.motors[name].id: value})[bus.motors[name].id]
                              for name, value in medians.items()}
                spans, stable = {}, {}
                for name in NAMES:
                    values = [bus._normalize({bus.motors[name].id: s[name]})[bus.motors[name].id] for s in samples]
                    spans[name] = max(values) - min(values)
                    stable[name] = spans[name] <= 1.0
                report['policy_reference'] = {'label': args.capture_policy_reference,
                    'motor_writes_allowed': False, 'sample_count': len(samples), 'raw_samples': samples,
                    'raw_median': medians, 'normalized_positions': normalized,
                    'span_degrees_or_gripper_percent': spans, 'stable_per_joint': stable,
                    'calibration': {name: asdict(c) for name, c in arm.calibration.items()},
                    'operator_pose_match_required': True,
                    'operator_pose_match_confirmed': args.reference_match_confirmed,
                    'operator_note': args.reference_note,
                    'source_reference': 'Historical SO100 horizontal zero or rotated +90deg pose; gripper endpoints0/100percent.'}
        finally:
            bus.port_handler.closePort()
    report['all_selected_torque_off'] = all(
        row['Torque_Enable']['communication_result'] == 0 and row['Torque_Enable']['raw_value'] == 0
        for rows in report['arms'].values() for row in rows.values())
    report['all_12_torque_off'] = report['all_selected_torque_off'] and sum(map(len, report['arms'].values())) == 12
    if args.capture_gripper_contact:
        from dataclasses import asdict
        if not report['all_selected_torque_off'] or any(
                value['communication_result'] != 0 or value['servo_status_bits'] != 0
                for row in report['arms']['follower'].values() for value in row.values() if isinstance(value, dict)):
            raise RuntimeError('Contact capture requires all Follower joints torque off and no status/communication faults')
        cal = asdict(arm.calibration['gripper'])
        raw = report['arms']['follower']['gripper']['Present_Position']['raw_value']
        if not cal['range_min'] <= raw < raw + 2 < cal['range_max']:
            raise RuntimeError('Contact reading is outside the current calibrated range')
        profile = {'motor_id': 6, 'contact_raw': raw, 'minimum_target_raw': raw + 2,
                   'calibration': cal, 'measurement': 'Operator placed empty fingertips at light contact, torque off.',
                   'source': str(args.output), 'servo_parameters_modified': False, 'calibration_modified': False}
        destination = Path(__file__).resolve().parents[1] / 'outputs/policy-tests/gripper-contact-reference.json'
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(profile, indent=2) + '\n')
        report['gripper_contact_reference'] = str(destination)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    if args.summary:
        flagged = [{'role': role, 'joint': name, 'id': row['id'],
                    'fields': {k: v for k, v in row.items() if isinstance(v, dict) and
                               (v['communication_result'] != 0 or v['servo_status_bits'] != 0)}}
                   for role, rows in report['arms'].items() for name, row in rows.items()
                   if any(isinstance(v, dict) and (v['communication_result'] != 0 or v['servo_status_bits'] != 0)
                          for v in row.values())]
        print(json.dumps({'all_12_torque_off': report['all_12_torque_off'],
                          'all_selected_torque_off': report['all_selected_torque_off'],
                          'flagged_motors': flagged, 'report': str(args.output)}, ensure_ascii=False), flush=True)
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
