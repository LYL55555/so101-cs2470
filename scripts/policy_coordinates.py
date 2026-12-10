"""Read-only reference-pose geometry for frozen-policy coordinate adaptation.

This module never opens hardware. Reference agreement is necessary, not proof
of task competence or authorization to execute a profile.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

NAMES = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper')
LEGACY_DEGREE_SCALE = 4095 / 4096  # Both4096-count motors; old API divides by4096, current by4095.


def official_pr777_frame():
    """Exact degree-mode compatibility formula shipped with the pinned fork.

Old->current: shoulder_lift=90-old, elbow_flex=old-90.
State input must apply the inverse before original model normalization.
"""
    return {'source_scale': [1., -1., 1., 1., 1., 1.],
            'source_offset': [0., 90., 90., 0., 0., 0.],
            'name': 'official_PR777_degree_adapter',
            'source': 'hiwonder-SoArm-101/examples/backward_compatibility/replay.py',
            'additional_wrist_rotation': False}


def build_reference_frame(zero_report, rotated_report, tolerance_degrees=5.):
    if not 0 < tolerance_degrees <= 10:
        raise ValueError('Reference measurement tolerance must be between0 and10degrees')
    zero, rotated = zero_report['policy_reference'], rotated_report['policy_reference']
    if zero['label'] != 'zero' or rotated['label'] != 'rotated':
        raise ValueError('Expected zero and rotated measurements')
    if zero['calibration'] != rotated['calibration']:
        raise ValueError('Calibration changed between reference measurements')
    for report, pose in ((zero_report, zero), (rotated_report, rotated)):
        if report.get('motor_writes_allowed') or pose.get('motor_writes_allowed'):
            raise ValueError('Reference measurements must be read-only')
        if pose.get('operator_pose_match_confirmed') is not True:
            raise ValueError('Physical reference pose has not been confirmed; resolve joint housing/180degree ambiguity first')
        if set(pose['normalized_positions']) != set(NAMES) or set(pose['stable_per_joint']) != set(NAMES):
            raise ValueError('Missing joint reference')
        if not all(pose['stable_per_joint'].values()) or pose['sample_count'] < 10:
            raise ValueError('Unstable or insufficient reference samples; remeasure while supporting arm')
        rows = report['arms']['follower']
        if set(rows) != set(NAMES):
            raise ValueError('Incomplete Follower status')
        for index, name in enumerate(NAMES, 1):
            row = rows[name]
            if row['id'] != index or pose['calibration'][name]['id'] != index:
                raise ValueError('Joint IDs changed')
            if row['Torque_Enable']['raw_value'] != 0:
                raise ValueError('Reference requires torque off')
            if row['Operating_Mode']['raw_value'] != 0:
                raise ValueError('Reference requires position operating mode')
            if any(v['communication_result'] != 0 or v['servo_status_bits'] != 0
                   for v in row.values() if isinstance(v, dict)):
                raise ValueError('Faulted reference measurement')
    q0 = np.array([zero['normalized_positions'][name] for name in NAMES])
    q1 = np.array([rotated['normalized_positions'][name] for name in NAMES])
    if not np.isfinite(np.r_[q0, q1]).all():
        raise ValueError('Nonfinite reference position')
    delta = q1-q0
    if delta[5] <= 5:
        raise ValueError('Rotated reference must have gripper clearly open relative to closed reference')
    scale = np.r_[np.where(delta[:5] >= 0, 1., -1.)*LEGACY_DEGREE_SCALE, 100/delta[5]]
    offset = -scale*q0
    measured = scale*q1+offset
    errors = abs(measured[:5]-90)
    checks = {name: {'motor_id': index+1, 'measured_source_degrees': float(measured[index]),
                      'error_from90_degrees': float(errors[index]),
                      'passed': bool(errors[index] <= tolerance_degrees)} for index, name in enumerate(NAMES[:5])}
    return {'status': 'REFERENCE_GEOMETRY_PASSED' if all(c['passed'] for c in checks.values()) else 'REMEASURE_REFERENCE_POSES',
        'ready_for_robot_execution': False, 'operator_reference_pose_match_required': True,
        'calibration': zero['calibration'], 'joint_order': list(NAMES),
        'source_scale': scale.tolist(), 'source_offset': offset.tolist(),
        'zero_robot_positions': q0.tolist(), 'rotated_robot_positions': q1.tolist(),
        'reference_checks': checks, 'reference_tolerance_degrees': tolerance_degrees,
        'formula': 'q_source=scale*q_robot+offset; q_robot_target=(q_source_target-offset)/scale',
        'limitations': 'Photos define a canonical historical reference, not measured training-rig calibration. Source-stat bank, camera slots and model predictions still require offline validation.'}


def to_source(tensor, profile):
    return tensor * tensor.new_tensor(profile['source_scale']) + tensor.new_tensor(profile['source_offset'])


def from_source(tensor, profile):
    return (tensor - tensor.new_tensor(profile['source_offset'])) / tensor.new_tensor(profile['source_scale'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--zero', type=Path, required=True)
    parser.add_argument('--rotated', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit('Output already exists; use a fresh filename')
    profile = build_reference_frame(json.loads(args.zero.read_text()), json.loads(args.rotated.read_text()))
    profile['measurement_files'] = {'zero': str(args.zero), 'rotated': str(args.rotated)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(profile, indent=2)+'\n')
    print(json.dumps(profile, indent=2))


if __name__ == '__main__':
    main()
