"""Guard the unit/time alignment used to judge conversion-only hypotheses."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from probe_smolvla_conversions import future_actions, implied_coordinate_maps


class ConversionDiagnosticsTests(unittest.TestCase):
    def test_30hz_prediction_uses_half_steps_of_15hz_demonstration(self):
        actions = np.arange(10)[:, None] * 10 + np.arange(6)[None, :]
        actual = future_actions(actions, start=2, count=4, dataset_fps=15, policy_fps=30)
        expected = np.array([20, 25, 30, 35])[:, None] + np.arange(6)[None, :]
        np.testing.assert_allclose(actual, expected)

    def test_one_physical_affine_frame_must_agree_for_state_and_action(self):
        robot = {'observation.state': {'mean': [1.] * 6, 'std': [2.] * 6},
                 'action': {'mean': [3.] * 6, 'std': [4.] * 6}}
        source = {key: {'mean': (np.array(value['mean']) * 2 + 5).tolist(),
                        'std': (np.array(value['std']) * 2).tolist()} for key, value in robot.items()}
        maps = implied_coordinate_maps(source, robot)
        for key in robot:
            np.testing.assert_allclose(maps[key]['robot_to_source_gain'], [2.] * 6)
            np.testing.assert_allclose(maps[key]['robot_to_source_offset'], [5.] * 6)
        np.testing.assert_allclose(maps['state_minus_action_offset'], [0.] * 6)
        source['action']['mean'][2] += 10
        maps = implied_coordinate_maps(source, robot)
        self.assertEqual(maps['state_minus_action_offset'][2], -10)


if __name__ == '__main__':
    unittest.main()
