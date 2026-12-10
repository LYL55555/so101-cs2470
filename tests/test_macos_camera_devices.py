import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('camera_devices', Path(__file__).resolve().parents[1] / 'scripts/macos_camera_devices.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class CameraOrderTests(unittest.TestCase):
    def test_matches_opencv_uid_order_instead_of_enumeration_order(self):
        devices = [
            {'index': 0, 'name': 'fixed', 'unique_id': '0x1120000aaaa0001'},
            {'index': 1, 'name': 'Mac', 'unique_id': '6C707041-05AC'},
            {'index': 2, 'name': 'wrist', 'unique_id': '0x110000aaaa0002'},
            {'index': 3, 'name': 'phone', 'unique_id': '09F96B9A'},
        ]
        ordered = module.opencv_device_order(devices)
        self.assertEqual([d['name'] for d in ordered], ['phone', 'wrist', 'fixed', 'Mac'])
        self.assertEqual([d['index'] for d in ordered], [0, 1, 2, 3])
        self.assertEqual(devices[0]['name'], 'fixed')

    def test_resolves_same_cameras_after_system_reorders_devices(self):
        devices = [{'unique_id': uid, 'name': str(i)} for i, uid in enumerate(['b', 'd', 'a', 'c'])]
        self.assertEqual(module.opencv_device_order(devices), module.opencv_device_order(devices[::-1]))


class SharedCameraBindingTests(unittest.TestCase):
    def setUp(self):
        self.bindings = {
            'camera1': {'role': 'fixed', 'usb_model_name': 'icspring camera', 'usb_model_suffix': 'aaaa0001', 'unique_id': '0x110000aaaa0001'},
            'camera2': {'role': 'wrist', 'usb_model_name': 'icspring camera', 'usb_model_suffix': 'aaaa0002', 'unique_id': '0x1110000aaaa0002'},
        }
        self.devices = [
            {'index': 2, 'name': 'MacBook Pro Camera', 'unique_id': 'Mac-camera'},
            {'index': 0, 'name': 'icspring camera', 'unique_id': '0x222000aaaa0002'},
            {'index': 1, 'name': 'icspring camera', 'unique_id': '0x223000aaaa0001'},
        ]

    def test_mac_port_change_preserves_physical_roles(self):
        resolved = module.resolve_camera_bindings(self.bindings, self.devices)
        self.assertEqual(resolved['camera1']['index'], 1)
        self.assertEqual(resolved['camera2']['index'], 0)
        self.assertTrue(all(d['usb_port_rebound'] for d in resolved.values()))
        self.assertEqual(resolved['camera1']['configured_unique_id'], self.bindings['camera1']['unique_id'])

    def test_exact_uid_takes_precedence(self):
        self.devices[2]['unique_id'] = self.bindings['camera1']['unique_id']
        resolved = module.resolve_camera_bindings(self.bindings, self.devices)
        self.assertFalse(resolved['camera1']['usb_port_rebound'])

    def test_duplicate_known_model_is_ambiguous(self):
        self.devices.append({'index': 3, 'name': 'icspring camera', 'unique_id': '0x224000aaaa0001'})
        with self.assertRaisesRegex(RuntimeError, 'ambiguous'):
            module.resolve_camera_bindings(self.bindings, self.devices)

    def test_missing_wrist_does_not_fall_back_to_mac_camera(self):
        with self.assertRaisesRegex(RuntimeError, 'missing'):
            module.resolve_camera_bindings(self.bindings, self.devices[1:][1:])

    def test_reject_same_device_for_both_roles(self):
        self.bindings['camera2']['unique_id'] = self.bindings['camera1']['unique_id']
        self.devices[2]['unique_id'] = self.bindings['camera1']['unique_id']
        with self.assertRaisesRegex(RuntimeError, 'same device'):
            module.resolve_camera_bindings(self.bindings, self.devices)

    def test_unknown_model_has_no_suffix_fallback(self):
        self.bindings['camera1']['unique_id'] = '0x110000deadbeef'
        self.devices.append({'index': 3, 'name': 'icspring camera', 'unique_id': '0x223000deadbeef'})
        with self.assertRaisesRegex(RuntimeError, 'missing'):
            module.resolve_camera_bindings(self.bindings, self.devices)

    def test_pi05_and_recording_resolvers_agree(self):
        path = Path(__file__).resolve().parents[1] / 'sandboxes/pi05/macos_camera_devices.py'
        spec = importlib.util.spec_from_file_location('pi05_camera_devices', path)
        pi05 = importlib.util.module_from_spec(spec); spec.loader.exec_module(pi05)
        self.assertEqual(module.resolve_camera_bindings(self.bindings, self.devices),
                         pi05.resolve_camera_bindings(self.bindings, self.devices))


if __name__ == '__main__':
    unittest.main()
