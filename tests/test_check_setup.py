import copy
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('check_setup', Path(__file__).resolve().parents[1] / 'scripts/check_setup.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def healthy():
    def field(value):
        return {'raw_value': value, 'communication_result': 0, 'servo_status_bits': 0}
    rows = {name: {'id': i, 'Torque_Enable': field(0), 'Operating_Mode': field(0)}
            for i, name in enumerate(module.JOINTS, 1)}
    return {'arms': {'leader': copy.deepcopy(rows), 'follower': copy.deepcopy(rows)}}


class MotorGateTests(unittest.TestCase):
    def test_healthy(self):
        module.validate_motors(healthy())

    def test_rejects_missing_hardware(self):
        for report in ({'arms': {}}, {'arms': {'leader': {}}}):
            with self.assertRaises(ValueError):
                module.validate_motors(report)
        report = healthy()
        del report['arms']['follower']['gripper']
        with self.assertRaises(ValueError):
            module.validate_motors(report)

    def test_rejects_fault_even_when_torque_off(self):
        for key, value in (('servo_status_bits', 32), ('communication_result', -1)):
            report = healthy()
            report['arms']['follower']['gripper']['Torque_Enable'][key] = value
            with self.assertRaises(ValueError):
                module.validate_motors(report)

    def test_rejects_torque_on_or_wrong_mode_or_id(self):
        for field in ('Torque_Enable', 'Operating_Mode', 'id'):
            report = healthy()
            row = report['arms']['follower']['elbow_flex']
            if field == 'id':
                row[field] = 6
            else:
                row[field]['raw_value'] = 1
            with self.assertRaises(ValueError):
                module.validate_motors(report)


class CameraGateTests(unittest.TestCase):
    def test_distinct_correct_roles(self):
        module.validate_camera_config({'cameras': {
            'camera1': {'role': 'fixed', 'unique_id': 'a'},
            'camera2': {'role': 'wrist', 'unique_id': 'b'}}})

    def test_rejects_duplicate_camera_or_swapped_roles(self):
        for camera2 in ({'role': 'wrist', 'unique_id': 'a'}, {'role': 'fixed', 'unique_id': 'b'}):
            with self.assertRaises(ValueError):
                module.validate_camera_config({'cameras': {
                    'camera1': {'role': 'fixed', 'unique_id': 'a'}, 'camera2': camera2}})


if __name__ == '__main__':
    unittest.main()
