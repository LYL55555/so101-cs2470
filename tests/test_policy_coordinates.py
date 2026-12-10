"""Coordinate adapters must invert on observations/actions and reject uncertain references."""
import copy
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from policy_coordinates import NAMES, LEGACY_DEGREE_SCALE, build_reference_frame, official_pr777_frame, to_source, from_source


def reference(label):
    cal = {name: {'id': i, 'drive_mode': 0, 'homing_offset': 0, 'range_min': 0, 'range_max': 4095}
           for i, name in enumerate(NAMES, 1)}
    values = [0.] * 5 + [.7] if label == 'zero' else [90/LEGACY_DEGREE_SCALE, -90/LEGACY_DEGREE_SCALE,
        90/LEGACY_DEGREE_SCALE, 90/LEGACY_DEGREE_SCALE, 90/LEGACY_DEGREE_SCALE, 60.]
    register = lambda value: {'raw_value': value, 'communication_result': 0, 'servo_status_bits': 0}
    return {'motor_writes_allowed': False,
        'arms': {'follower': {name: {'id': i, 'Torque_Enable': register(0), 'Operating_Mode': register(0)}
                            for i, name in enumerate(NAMES, 1)}},
        'policy_reference': {'label': label, 'motor_writes_allowed': False, 'sample_count': 20,
            'operator_pose_match_confirmed': True, 'normalized_positions': dict(zip(NAMES, values)),
            'stable_per_joint': dict.fromkeys(NAMES, True), 'calibration': cal}}


class PolicyCoordinateTests(unittest.TestCase):
    def test_official_documented_shoulder_and_elbow_example(self):
        profile = official_pr777_frame()
        old = torch.tensor([[1., 120., 110., 4., 5., 50.]])
        current = from_source(old, profile)
        torch.testing.assert_close(current, torch.tensor([[1., -30., 20., 4., 5., 50.]]))
        torch.testing.assert_close(to_source(current, profile), old)

    def test_all_chunk_dimensions_round_trip_and_other_axes_unchanged(self):
        profile = official_pr777_frame()
        current = torch.randn(2, 50, 6)
        converted = to_source(current, profile)
        torch.testing.assert_close(from_source(converted, profile), current, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(converted[..., [0, 3, 4, 5]], current[..., [0, 3, 4, 5]])

    def test_geometric_reference_check_does_not_certify_execution(self):
        profile = build_reference_frame(reference('zero'), reference('rotated'))
        self.assertEqual(profile['status'], 'REFERENCE_GEOMETRY_PASSED')
        self.assertFalse(profile['ready_for_robot_execution'])
        self.assertLess(profile['source_scale'][1], 0)

    def test_rejects_ambiguous_or_changed_or_unstable_reference(self):
        for defect in ('unconfirmed', 'changed', 'unstable', 'torque'):
            a, b = reference('zero'), reference('rotated')
            if defect == 'unconfirmed':
                a['policy_reference']['operator_pose_match_confirmed'] = False
            elif defect == 'changed':
                b['policy_reference']['calibration']['wrist_roll']['homing_offset'] = 180
            elif defect == 'unstable':
                b['policy_reference']['stable_per_joint']['elbow_flex'] = False
            else:
                b['arms']['follower']['elbow_flex']['Torque_Enable']['raw_value'] = 1
            with self.subTest(defect=defect), self.assertRaises(ValueError):
                build_reference_frame(a, b)


if __name__ == '__main__':
    unittest.main()
