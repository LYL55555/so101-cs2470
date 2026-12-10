"""Hardware-free deployment gates, processor binding, and failure cleanup."""
import copy
import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch
from types import SimpleNamespace

import torch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
runtime = importlib.import_module('smolvla_runtime')
runner = importlib.import_module('run_smolvla')
control = importlib.import_module('control_smolvla')


class DatasetContractTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.dataset = Path(self.directory.name) / 'demo'
        (self.dataset / 'meta').mkdir(parents=True)
        self.info = {'robot_type': 'so_follower', 'total_episodes': 1, 'total_frames': 100,
            'features': {key: {'shape': [6], 'names': list(runtime.FEATURE_NAMES)}
                         for key in ('observation.state', 'action')}}
        self.info['features'].update({key: {} for key in ('observation.images.camera1', 'observation.images.camera2')})
        self.stats = {key: {'mean': [0.] * 6, 'std': [1.] * 6} for key in ('observation.state', 'action')}

    def write(self):
        (self.dataset / 'meta/info.json').write_text(json.dumps(self.info))
        (self.dataset / 'meta/stats.json').write_text(json.dumps(self.stats))

    def test_rejects_swapped_joint_order(self):
        self.info['features']['action']['names'][1:3] = self.info['features']['action']['names'][1:3][::-1]
        self.write()
        with self.assertRaisesRegex(ValueError, 'joint names/order'):
            runtime.load_dataset_stats(self.dataset)

    def test_operator_discarded_capture_cannot_define_training_statistics(self):
        self.write()
        (self.dataset / 'REJECTED_CAPTURE_DO_NOT_TRAIN.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'faulted'):
            runtime.load_dataset_stats(self.dataset)

    def test_native_checkpoint_rejects_legacy_adapter_swapped_views_and_wrong_statistics(self):
        self.write()
        checkpoint = self.dataset.parent / 'checkpoint'
        checkpoint.mkdir()
        camera_keys = ['observation.images.camera1', 'observation.images.camera2']
        (checkpoint / 'config.json').write_text(json.dumps({'input_features': {
            key: {'type': 'VISUAL'} for key in camera_keys}}))
        contract = {'coordinate_mode': 'dataset', 'swap_policy_views': False, 'fps': 15,
                    'stats_sha256': runtime.hashlib.sha256((self.dataset / 'meta/stats.json').read_bytes()).hexdigest(),
                    'camera_order': camera_keys}
        (checkpoint / 'training_contract.json').write_text(json.dumps(contract))
        self.assertEqual(runtime.validate_training_contract(checkpoint, self.dataset, 'dataset', False, 15), contract)
        for mode, swap, fps in [('legacy-pr777', False, 15), ('dataset', True, 15), ('dataset', False, 30)]:
            with self.assertRaises(ValueError):
                runtime.validate_training_contract(checkpoint, self.dataset, mode, swap, fps)
        self.stats['action']['mean'][0] = 99
        self.write()
        with self.assertRaisesRegex(ValueError, 'Statistics do not match'):
            runtime.validate_training_contract(checkpoint, self.dataset, 'dataset', False, 15)

    def test_rejects_zero_variance_empty_and_faulted_datasets(self):
        self.stats['action']['std'][5] = 0
        self.write()
        with self.assertRaisesRegex(ValueError, 'near-zero'):
            runtime.load_dataset_stats(self.dataset)
        self.stats['action']['std'][5] = 1
        self.info['total_episodes'] = 0
        self.write()
        with self.assertRaisesRegex(ValueError, 'no saved'):
            runtime.load_dataset_stats(self.dataset)
        (self.dataset / 'FAULTED_CAPTURE_DO_NOT_TRAIN.json').touch()
        with self.assertRaisesRegex(ValueError, 'faulted'):
            runtime.load_dataset_stats(self.dataset)

    def test_valid_layout_and_nonfinite_actions(self):
        self.write()
        stats, _ = runtime.load_dataset_stats(self.dataset)
        self.assertEqual(stats, self.stats)
        self.assertEqual(runtime.action_dict(torch.arange(6.).reshape(1, 6))['gripper.pos'], 5)
        for value in (torch.zeros(6), torch.full((1, 6), float('nan'))):
            with self.assertRaises(ValueError):
                runtime.action_dict(value)

    def test_consistent_sampling_template_is_reproducible_without_global_rng_changes(self):
        before = torch.random.get_rng_state().clone()
        a = runtime.sampling_noise(50, 32, 2470, 'cpu')
        b = runtime.sampling_noise(50, 32, 2470, 'cpu')
        c = runtime.sampling_noise(50, 32, 2471, 'cpu')
        self.assertTrue(torch.equal(a, b))
        self.assertFalse(torch.equal(a, c))
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))


class StartupCleanupTests(unittest.TestCase):
    def run_startup(self, cancel=False, partial_enable=False, cancel_holding=False, unarmed_start=False,
                    start_after_hold=False, pause_after_action=False, grip_open=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'configs').mkdir()
            cfg = json.loads((ROOT / 'configs/so101_cameras_macos.json').read_text())
            for key, binding in cfg['cameras'].items():
                binding['unique_id'] = f'test-{key}'
            (root / 'configs/so101_cameras_macos.json').write_text(json.dumps(cfg))
            bus = MagicMock()
            bus.is_connected = True
            bus.read_calibration.return_value = {}
            bus.read.return_value = 0
            bus.sync_read.return_value = dict.fromkeys(runtime.NAMES, 0)
            if partial_enable:
                bus.enable_torque.side_effect = ConnectionError('partial enable failure')
            arm = SimpleNamespace(bus=bus, calibration={}, send_action=MagicMock())
            camera = MagicMock()
            camera.is_connected = True

            def connected():
                out = next((root / 'outputs/policy-tests').glob('20*'))
                (out / ('stop' if cancel else 'start' if unarmed_start else 'arm')).touch()

            def observed(*args, **kwargs):
                out = next((root / 'outputs/policy-tests').glob('20*'))
                if cancel_holding:
                    (out / 'stop').touch()
                if start_after_hold:
                    state = json.loads((out / 'report.json').read_text())['status']
                    if state == 'ARMED_HOLDING_POSE':
                        (out / 'start').touch()
                    elif state == 'PAUSED_HOLDING_POSE':
                        (out / 'stop').touch()
                return np.zeros((480, 640, 3), dtype=np.uint8)

            camera.connect.side_effect = connected
            camera.async_read.side_effect = observed
            policy = MagicMock()
            policy.eval.return_value = policy
            policy.parameters.return_value = [torch.zeros(1)]
            policy.select_action.return_value = torch.zeros(1, 6)
            def sent(action):
                if pause_after_action:
                    out = next((root / 'outputs/policy-tests').glob('20*'))
                    (out / 'pause').touch()
                return dict(action)
            arm.send_action.side_effect = sent
            pre = MagicMock(side_effect=lambda raw: raw)
            post = MagicMock(side_effect=lambda action: action)
            argv = ['run_smolvla.py', '--stats-dataset', str(root / 'demo'), '--execute', '--no-preview']
            if start_after_hold and not pause_after_action:
                argv += ['--steps', '1']
            if grip_open:
                argv += ['--gripper-state', 'open', '--gripper-open-percent', '80']
            cleanup = MagicMock(return_value={n: {'verified_off': True} for n in runtime.NAMES})
            patches = [
                patch.object(runner, 'ROOT', root),
                patch.object(runner.subprocess, 'check_output', return_value=''),
                patch.object(runner.signal, 'signal'),
                patch.object(runner, 'load_dataset_stats', return_value=({}, {})),
                patch.object(runner.PreTrainedConfig, 'from_pretrained', return_value=SimpleNamespace(chunk_size=50, max_action_dim=32)),
                patch.object(runner.torch.backends.mps, 'is_available', return_value=True),
                patch.object(runner.SmolVLAPolicy, 'from_pretrained', return_value=policy),
                patch.object(runner, 'make_bound_processors', return_value=(pre, post)),
                patch.object(runner, 'sampling_noise', return_value=torch.zeros(1, 50, 32)),
                patch.object(runner.torch.mps, 'synchronize'),
                patch.object(runner, 'bound_follower_action', side_effect=lambda bus, action: (dict(action), {})),
                patch.object(runner, 'apply_gripper_contact_floor', side_effect=lambda bus, action, profile: (dict(action), None)),
                patch.object(runner, 'load_gripper_contact', return_value={'minimum_target_raw': 0}),
                patch.object(runner, 'SOFollower', return_value=arm),
                patch.object(runner, 'packet_guard'),
                patch.object(runner, 'install_position_read_retry'),
                patch.object(runner, 'port_for', return_value='NO_HARDWARE'),
                patch.object(runner, 'camera_devices', return_value=[{'unique_id': binding['unique_id'], 'index': i}
                    for i, binding in enumerate(cfg['cameras'].values())]),
                patch.object(runner, 'OpenCVCamera', return_value=camera),
                patch.object(runner, 'startup_hold_targets', return_value=(dict.fromkeys(runtime.NAMES, 0), {})),
                patch.object(runner, 'disable_torque_verified', cleanup),
                patch.object(runner, 'observe_post_stop', return_value={'last': {}, 'faults_observed': {}}),
                patch.object(sys, 'argv', argv),
            ]
            from contextlib import ExitStack
            with ExitStack() as stack:
                for item in patches:
                    stack.enter_context(item)
                code = runner.main()
            if start_after_hold:
                policy.select_action.assert_called_once()
            else:
                policy.select_action.assert_not_called()
            report = json.loads(next((root / 'outputs/policy-tests').glob('*/report.json')).read_text())
            return code, report, bus, cleanup

    def test_cancel_before_start_never_enables_or_writes(self):
        code, report, bus, cleanup = self.run_startup(cancel=True)
        self.assertEqual(code, 0)
        self.assertEqual(report['status'], 'CANCELLED_BEFORE_TORQUE')
        bus.enable_torque.assert_not_called()
        bus.write.assert_not_called()
        cleanup.assert_not_called()
        bus.disconnect.assert_called_once_with(disable_torque=False)

    def test_partial_enable_failure_still_verifies_torque_off(self):
        code, report, bus, cleanup = self.run_startup(partial_enable=True)
        self.assertEqual(code, 1)
        self.assertEqual(report['status'], 'FAULT')
        cleanup.assert_called_once_with(bus)
        self.assertEqual(len(report['torque_off']), 6)
        bus.disconnect.assert_called_once_with(disable_torque=False)

    def test_pose_holding_does_not_generate_policy_actions(self):
        code, report, bus, cleanup = self.run_startup(cancel_holding=True)
        self.assertEqual(code, 0)
        self.assertEqual(report['status'], 'STOPPED_WHILE_HOLDING')
        self.assertEqual(report['frames'], 0)
        self.assertIn('hold_targets_raw', report)
        bus.enable_torque.assert_called_once()
        cleanup.assert_called_once_with(bus)

    def test_start_without_arm_never_enables_torque(self):
        code, report, bus, cleanup = self.run_startup(unarmed_start=True)
        self.assertEqual(code, 1)
        self.assertIn('enable current-pose hold', report['error'])
        bus.enable_torque.assert_not_called()
        bus.write.assert_not_called()
        cleanup.assert_not_called()

    def test_pause_stops_predictions_and_holds_without_reenabling_torque(self):
        code, report, bus, cleanup = self.run_startup(start_after_hold=True, pause_after_action=True)
        self.assertEqual(code, 0)
        self.assertEqual(report['frames'], 1)
        self.assertIn('pause_targets_raw', report)
        bus.enable_torque.assert_called_once()
        cleanup.assert_called_once_with(bus)

    def test_approach_opening_override_is_explicit_and_applied_to_sent_action(self):
        code, report, bus, cleanup = self.run_startup(start_after_hold=True, grip_open=True)
        self.assertEqual(code, 0)
        self.assertEqual(report['first_action']['requested']['gripper.pos'], 0.)
        self.assertEqual(report['first_action']['sent']['gripper.pos'], 80.)
        self.assertEqual(report['first_action']['gripper_state'], 'open')


class SessionIdentityTests(unittest.TestCase):
    def test_reused_pid_is_not_a_live_session(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / 'outputs/policy-tests/old'
            out.mkdir(parents=True)
            (out / 'report.json').write_text(json.dumps({'pid': 12, 'execute': True,
                'status': 'WAITING_FOR_ARM_TORQUE_OFF', 'process_start': 'OLD_PROCESS'}))
            def ps(command, **kwargs):
                return SimpleNamespace(stdout='python scripts/run_smolvla.py --execute' if command[-1] == 'command=' else 'NEW_PROCESS')
            with patch.object(control, 'ROOT', root), patch.object(control.subprocess, 'run', side_effect=ps):
                self.assertEqual(control.active_sessions(), [])


class LateFaultTests(unittest.TestCase):
    def test_late_latched_flag_is_not_lost_even_if_last_sample_clears(self):
        bus = MagicMock()
        bus.motors = {'gripper': SimpleNamespace(id=6, model='test')}
        bus.model_ctrl_table = {'test': {'Torque_Enable': (40, 1)}}
        bus._is_comm_success.side_effect = lambda value: value == 0
        bus._read.side_effect = [(0, 0, 0), (0, 0, 32), (0, 0, 0)]
        result = runtime.observe_post_stop(bus, samples=3, interval=0)
        self.assertEqual(result['last']['gripper']['servo_status_bits'], 0)
        self.assertEqual(result['faults_observed']['gripper']['servo_status_bits'], 32)
        bus._write.assert_not_called()


class MeasuredContactBoundsTests(unittest.TestCase):
    def test_measured_floor_preserves_other_joints_and_calibration(self):
        from lerobot.motors import Motor, MotorCalibration, MotorNormMode
        from lerobot.motors.hiwonder import HiwonderMotorsBus
        from dataclasses import asdict
        cal = MotorCalibration(6, 0, 568, 1050, 2512)
        bus = HiwonderMotorsBus('NOT_CONNECTED', {'gripper': Motor(6, 'hx30hm', MotorNormMode.RANGE_0_100)},
                                calibration={'gripper': cal})
        bus.port_handler.writePort = MagicMock(side_effect=AssertionError('No hardware writes'))
        profile = {'contact_raw': 1060, 'minimum_target_raw': 1062, 'calibration': asdict(cal)}
        original = dict(zip(runtime.FEATURE_NAMES, [1., 2., 3., 4., 5., 0.]))
        bounded, limit = runtime.apply_gripper_contact_floor(bus, original, profile)
        self.assertGreaterEqual(bus._unnormalize({6: bounded['gripper.pos']})[6], 1062)
        self.assertEqual({k: v for k, v in bounded.items() if k != 'gripper.pos'},
                         {k: v for k, v in original.items() if k != 'gripper.pos'})
        self.assertEqual(asdict(cal), profile['calibration'])
        opened = dict(original, **{'gripper.pos': 50.})
        self.assertEqual(runtime.apply_gripper_contact_floor(bus, opened, profile), (opened, None))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'contact.json'
            bad = dict(profile, calibration=dict(profile['calibration'], homing_offset=1))
            path.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, 'different calibration'):
                runtime.load_gripper_contact(path, bus)
        bus.port_handler.writePort.assert_not_called()


if __name__ == '__main__':
    unittest.main()
