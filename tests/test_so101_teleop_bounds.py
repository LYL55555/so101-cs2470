"""Hardware-free checks against the real Hiwonder position conversion."""
import copy
import importlib.util
import io
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import Mock
from types import SimpleNamespace

from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from lerobot.motors.hiwonder import HiwonderMotorsBus

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('teleop_check', ROOT / 'scripts/verify_so101_teleop.py')
teleop = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(teleop)


class TeleopPositionBoundsTests(unittest.TestCase):
    def setUp(self):
        ranges = [(720, 3254), (841, 3209), (879, 3065), (977, 3133), (0, 4095), (1050, 2512)]
        calibration = {name: MotorCalibration(index, 0, 0, *limits)
                       for index, (name, limits) in enumerate(zip(teleop.NAMES, ranges), 1)}
        self.bus = HiwonderMotorsBus('NOT_CONNECTED', {
            name: Motor(index, 'hx30hm', MotorNormMode.RANGE_0_100 if name == 'gripper'
                        else MotorNormMode.DEGREES)
            for index, name in enumerate(teleop.NAMES, 1)
        }, calibration=calibration)
        self.bus.port_handler.writePort = Mock(side_effect=AssertionError('No hardware I/O allowed'))

    def action(self, value=0.0):
        return {f'{name}.pos': value for name in teleop.NAMES}

    def assert_in_range(self, action):
        raw = self.bus._unnormalize({index: action[f'{name}.pos']
                                    for index, name in enumerate(teleop.NAMES, 1)})
        for index, name in enumerate(teleop.NAMES, 1):
            cal = self.bus.calibration[name]
            self.assertLessEqual(cal.range_min, raw[index])
            self.assertLessEqual(raw[index], cal.range_max)

    def test_interior_one_to_one_mapping_and_no_rate_limit(self):
        first, _ = teleop.bound_follower_action(self.bus, self.action(-20))
        requested = self.action(40)
        second, limits = teleop.bound_follower_action(self.bus, requested)
        self.assertEqual(second, requested)
        self.assertFalse(limits)
        self.assertEqual(second['shoulder_lift.pos'] - first['shoulder_lift.pos'], 60)

    def test_cross_boundary_hold_then_return_without_shutdown_or_hardware_io(self):
        before = copy.deepcopy(self.bus.calibration)
        self.bus.disable_torque = Mock(side_effect=AssertionError('Boundary must not disable torque'))
        high, high_limits = teleop.bound_follower_action(self.bus, self.action(10000))
        repeated, _ = teleop.bound_follower_action(self.bus, self.action(20000))
        low, low_limits = teleop.bound_follower_action(self.bus, self.action(-10000))
        returned, _ = teleop.bound_follower_action(self.bus, self.action(25))
        self.assertEqual(high, repeated)
        self.assertEqual(len(high_limits), 6)
        self.assertEqual(len(low_limits), 6)
        self.assertEqual(returned, self.action(25))
        self.assert_in_range(high)
        self.assert_in_range(low)
        self.assertEqual(self.bus.calibration, before)
        self.bus.disable_torque.assert_not_called()
        self.bus.port_handler.writePort.assert_not_called()

    def test_boundaries_and_random_targets_use_encodable_in_range_positions(self):
        rng = random.Random(2470)
        for index, name in enumerate(teleop.NAMES, 1):
            cal = self.bus.calibration[name]
            endpoints = [self.bus._normalize({index: raw})[index]
                         for raw in (cal.range_min, cal.range_max)]
            values = [point + delta for point in endpoints for delta in (-1, -1e-10, 0, 1e-10, 1)]
            values += [rng.uniform(-1000, 1000) for _ in range(100)]
            for value in values:
                request = self.action(25)
                request[f'{name}.pos'] = value
                bounded, _ = teleop.bound_follower_action(self.bus, request)
                self.assert_in_range(bounded)

    def test_nonfinite_targets_fail_without_hardware_io(self):
        for value in (float('nan'), float('inf'), -float('inf')):
            with self.assertRaises(ValueError):
                teleop.bound_follower_action(self.bus, self.action(value))
        self.bus.port_handler.writePort.assert_not_called()

    def test_limit_events_report_motor_id_entry_and_recovery_without_flooding(self):
        with tempfile.TemporaryDirectory() as folder:
            stream = io.StringIO()
            path = Path(folder) / 'events.jsonl'
            events = teleop.EventReporter(path, stream)
            high = {'shoulder_lift': {'requested': 120, 'sent': 104, 'raw_sent': 3209}}
            events.update_limits(high)
            events.update_limits(high)
            events.update_limits({})
            events.update_limits({})
            records = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([r['event'] for r in records], ['position_limit_entered', 'position_limit_cleared'])
            self.assertTrue(all(r['motor_id'] == 2 and r['part'] == '肩部' for r in records))
            self.assertIn('target_clamped_session_continues', stream.getvalue())
            self.assertEqual(events.count, 2)

    def test_corrupt_read_retries_fresh_once_and_reports_recovery(self):
        original = Mock(side_effect=[ConnectionError('Incorrect status packet'), {'wrist_roll': 12.5}])
        bus = SimpleNamespace(sync_read=original, port_handler=SimpleNamespace(
            ser=SimpleNamespace(reset_input_buffer=Mock()), is_using=True))
        events = Mock()
        teleop.install_position_read_retry(bus, 'leader', events)
        result = bus.sync_read('Present_Position')
        self.assertEqual(result, {'wrist_roll': 12.5})
        self.assertEqual(original.call_count, 2)
        bus.port_handler.ser.reset_input_buffer.assert_called_once()
        self.assertFalse(bus.port_handler.is_using)
        self.assertEqual([c.args[0] for c in events.emit.call_args_list],
                         ['position_read_retry', 'position_read_recovered'])

    def test_repeated_read_fault_is_not_hidden_or_replaced_with_old_positions(self):
        original = Mock(side_effect=ConnectionError('still invalid'))
        bus = SimpleNamespace(sync_read=original, port_handler=SimpleNamespace(
            ser=SimpleNamespace(reset_input_buffer=Mock()), is_using=True))
        events = Mock()
        teleop.install_position_read_retry(bus, 'follower', events)
        with self.assertRaises(ConnectionError):
            bus.sync_read('Present_Position')
        self.assertEqual(original.call_count, 2)
        self.assertEqual([c.args[0] for c in events.emit.call_args_list], ['position_read_retry'])

    def test_noncommunication_errors_do_not_retry(self):
        original = Mock(side_effect=ValueError('invalid configuration'))
        bus = SimpleNamespace(sync_read=original, port_handler=SimpleNamespace(
            ser=SimpleNamespace(reset_input_buffer=Mock()), is_using=True))
        events = Mock()
        teleop.install_position_read_retry(bus, 'leader', events)
        with self.assertRaises(ValueError):
            bus.sync_read('Present_Position')
        original.assert_called_once()
        bus.port_handler.ser.reset_input_buffer.assert_not_called()


if __name__ == '__main__':
    unittest.main()
