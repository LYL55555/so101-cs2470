"""Prevent training labels from retaining requests that were clipped before send."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch
from types import SimpleNamespace

import numpy as np
from lerobot.datasets.feature_utils import build_dataset_frame

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
spec = importlib.util.spec_from_file_location('record_so101', ROOT / 'scripts/record_so101.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ActualActionFrameTests(unittest.TestCase):
    def test_manual_warmup_has_no_dataset_until_start_and_publishes_lifecycle(self):
        calls = []
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            bus = SimpleNamespace(is_connected=False, sync_read=lambda _: dict.fromkeys(module.NAMES, 0.0))

            def fake_init(arm, config):
                arm.bus, arm.cameras = bus, {}

            def loop(**kwargs):
                state = json.loads((output / 'state.json').read_text())['status']
                calls.append((state, kwargs.get('dataset')))
                if kwargs.get('dataset') is None and len(calls) == 3:
                    (output / 'start').touch()

            with patch.object(module.SOFollower, '__init__', fake_init), \
                 patch.object(module.SOLeader, '__init__', fake_init), \
                 patch.object(module, 'packet_guard'), \
                 patch.object(module, 'install_position_read_retry'), \
                 patch.object(module.native, 'record_loop', side_effect=loop):
                with module.recording_runtime(output, auto_start_recording=False):
                    module.SOFollower(None)
                    module.SOLeader(None)
                    _, events = module.native.init_keyboard_listener()
                    self.assertFalse(events['stop_recording'])
                    self.assertEqual([v for _, v in calls], [None, None, None])
                    dataset = object()
                    module.native.record_loop(dataset=dataset)
                    self.assertEqual(calls[-1], ('RECORDING', dataset))
                    self.assertEqual(json.loads((output / 'state.json').read_text())['status'], 'SAVING')
            state = json.loads((output / 'state.json').read_text())
            self.assertEqual(state['status'], 'SAVED')
            self.assertTrue(state['resources_released'])

    def test_failed_episode_is_discarded_by_default_without_video_or_saved_rows(self):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        with tempfile.TemporaryDirectory() as directory:
            output, root = Path(directory), Path(directory) / 'dataset'
            features = {key: {'dtype': 'float32', 'shape': (6,), 'names': list(module.NAMES)}
                        for key in ('action', 'observation.state')}
            features.update({f'observation.images.camera{i}': {'dtype': 'video',
                'shape': (16, 16, 3), 'names': ['height', 'width', 'channels']} for i in (1, 2)})
            dataset = LeRobotDataset.create('local/discard-regression', root=root, fps=15,
                features=features, image_writer_threads=2, vcodec='h264')
            for _ in range(3):
                dataset.add_frame({'action': np.zeros(6, dtype=np.float32),
                    'observation.state': np.zeros(6, dtype=np.float32),
                    **{f'observation.images.camera{i}': np.zeros((16,16,3), dtype=np.uint8)
                       for i in (1,2)}, 'task': 'Synthetic discard regression.'})
            def fail(**kwargs):
                raise RuntimeError('simulated protection fault')
            try:
                with patch.object(dataset, 'save_episode', wraps=dataset.save_episode) as save:
                    with self.assertRaisesRegex(RuntimeError, 'simulated protection fault'):
                        module.run_loop_preserving_faults(fail, output, lambda: {'verified_off': True},
                                                         dataset=dataset)
                    save.assert_not_called()
                self.assertFalse(dataset.has_pending_frames())
            finally:
                dataset.finalize()
            info = json.loads((root / 'meta/info.json').read_text())
            self.assertEqual(info['total_episodes'], 0)
            self.assertEqual(info['total_frames'], 0)
            for suffix in ('*.png', '*.mp4', '*.parquet'):
                self.assertEqual(list(root.rglob(suffix)), [])
            report = json.loads((output / 'faulted-capture.json').read_text())
            self.assertEqual(report['status'], 'FAULTED_EPISODE_DISCARDED')

    def test_gripper_only_diagnostic_rejects_body_and_configuration_writes(self):
        from inspect_so101_grip_hold import gripper_only_guard
        writer = MagicMock(return_value=8)
        bus = SimpleNamespace(port_handler=SimpleNamespace(writePort=writer))
        gripper_only_guard(bus)
        for packet in ([255,255,1,4,2,56,2,0], [255,255,6,4,3,40,1,0],
                       [255,255,6,5,3,42,0,8,0]):
            bus.port_handler.writePort(packet)
        for packet in ([255,255,2,4,3,40,1,0], [255,255,4,5,3,42,0,8,0],
                       [255,255,6,4,3,19,0,0], [255,255,6,2,6,0],
                       [255,255,254,7,131,42,2,6,0,8,0]):
            with self.assertRaisesRegex(RuntimeError, 'Blocked packet'):
                bus.port_handler.writePort(packet)
        self.assertEqual(writer.call_count, 3)

    def test_gripper_only_cleanup_never_writes_other_joint_torque(self):
        bus = self.startup_bus()
        bus._write = MagicMock(return_value=(0, 32))
        bus._read = MagicMock(return_value=(0, 0, 32))
        result = module.disable_torque_verified(bus, ('gripper',))
        self.assertEqual(set(result), {'gripper'})
        bus._write.assert_called_once()
        self.assertEqual(bus._write.call_args.args[2:4], (6, 0))

    def test_live_overload_keeps_actual_torque_value_in_fault_snapshot(self):
        for enabled in (0, 1):
            with self.subTest(enabled=enabled):
                bus = self.startup_bus()
                bus._read = MagicMock(side_effect=[(1, 0, 0)] * 5 + [(enabled, 0, 32)])
                with self.assertRaises(module.ServoStateFault) as caught:
                    module.require_healthy_torque(bus)
                grip = caught.exception.states['gripper']
                self.assertEqual(grip['torque_enabled'], enabled)
                self.assertEqual(grip['servo_status_bits'], 32)

    def test_overload_captures_raw_goal_and_position_before_cleanup(self):
        bus = self.startup_bus()
        table = bus.model_ctrl_table['hx30hm']
        def read(address, length, motor_id, **kwargs):
            if address == table['Torque_Enable'][0]:
                return 1, 0, 32 if motor_id == 6 else 0
            if address == table['Goal_Position'][0]:
                return 1062, 0, 32
            if address == table['Present_Position'][0]:
                return 1650, 0, 32
            return 0, 0, 32
        bus._read = MagicMock(side_effect=read)
        with self.assertRaises(module.ServoStateFault) as caught:
            module.require_healthy_torque(bus)
        snapshot = caught.exception.states['gripper']['read_only_fault_snapshot']
        self.assertEqual(snapshot['Goal_Position']['raw_value'], 1062)
        self.assertEqual(snapshot['Present_Position']['raw_value'], 1650)
        self.assertEqual(snapshot['Goal_Position']['servo_status_bits'], 32)

    def test_torque_communication_failure_is_not_misreported_as_disabled(self):
        bus = self.startup_bus()
        bus._read = MagicMock(return_value=(0, -6, 0))
        with self.assertRaises(ConnectionError):
            module.require_healthy_torque(bus)

    def test_torque_off_is_verified_even_with_latched_overload_status(self):
        bus = self.startup_bus()
        bus._write = MagicMock(return_value=(0, 32))
        bus._read = MagicMock(return_value=(0, 0, 32))
        result = module.disable_torque_verified(bus)
        self.assertTrue(all(row['verified_off'] for row in result.values()))
        self.assertTrue(all(row['read_status_bits'] == 32 for row in result.values()))
        self.assertEqual(bus._write.call_count, 6)
        self.assertTrue(all(call.args[3] == 0 for call in bus._write.call_args_list))

    def test_failed_torque_off_readback_is_not_hidden_and_other_joints_are_attempted(self):
        bus = self.startup_bus()
        bus._write = MagicMock(return_value=(0, 32))
        bus._read = MagicMock(return_value=(1, 0, 32))
        with self.assertRaisesRegex(RuntimeError, 'not confirmed'):
            module.disable_torque_verified(bus)
        self.assertEqual(bus._write.call_count, 6)

    def test_actual_native_loop_fault_preserves_rejected_dual_camera_episode(self):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            root = output / 'dataset'
            names = [f'{n}.pos' for n in module.NAMES]
            features = {key: {'dtype': 'float32', 'shape': (6,), 'names': names}
                        for key in ('action', 'observation.state')}
            features.update({f'observation.images.camera{i}': {
                'dtype': 'video', 'shape': (32, 32, 3), 'names': ['height', 'width', 'channels']}
                for i in (1, 2)})
            dataset = LeRobotDataset.create('local/fault-regression', root=root, fps=15,
                features=features, use_videos=True, image_writer_threads=2, vcodec='h264',
                video_backend='torchcodec', robot_type='so_follower')
            pose = dict.fromkeys(names, 42.0)
            robot = MagicMock()
            robot.name, robot.action_features = 'so_follower', dict.fromkeys(names, float)
            robot.get_observation.return_value = {**pose,
                'camera1': np.zeros((32, 32, 3), dtype=np.uint8),
                'camera2': np.full((32, 32, 3), 200, dtype=np.uint8)}
            robot.send_action.side_effect = lambda action: dict(action)
            teleop = MagicMock(spec=module.native.Teleoperator)
            teleop.get_action.side_effect = [dict(pose) for _ in range(3)] + [RuntimeError('simulated motor fault')]
            trace = []
            def stop():
                trace.append('torque_off')
                return {'verified_off': True}
            save = dataset.save_episode
            def traced_save(*args, **kwargs):
                trace.append('save_episode')
                return save(*args, **kwargs)
            try:
                with patch.object(dataset, 'save_episode', side_effect=traced_save):
                    with self.assertRaisesRegex(RuntimeError, 'simulated motor fault'):
                        module.run_loop_preserving_faults(module.native.record_loop, output, stop,
                            save_failed_episodes=True,
                            robot=robot, events={'exit_early': False}, fps=15,
                            teleop_action_processor=lambda pair: pair[0],
                            robot_action_processor=lambda pair: pair[0],
                            robot_observation_processor=lambda obs: obs,
                            dataset=dataset, teleop=teleop, control_time_s=60,
                            single_task='Synthetic fault regression, not a demonstration.')
            finally:
                dataset.finalize()
            self.assertEqual(trace, ['torque_off', 'save_episode'])
            quality = json.loads((root / 'FAULTED_CAPTURE_DO_NOT_TRAIN.json').read_text())
            self.assertFalse(quality['accepted_for_training'])
            self.assertEqual(quality['status'], 'FAULTED_EPISODE_SAVED')
            self.assertEqual(quality['frames_preserved'], 3)
            loaded = LeRobotDataset('local/fault-regression', root=root, video_backend='torchcodec')
            self.assertEqual(len(loaded), 3)
            for i in (1, 2):
                self.assertEqual(tuple(loaded[2][f'observation.images.camera{i}'].shape), (3, 32, 32))
            np.testing.assert_allclose(loaded[2]['action'].numpy(), [42.0] * 6)

    def startup_bus(self):
        from lerobot.motors import Motor, MotorCalibration, MotorNormMode
        from lerobot.motors.hiwonder import HiwonderMotorsBus
        motors = {n: Motor(i, 'hx30hm', MotorNormMode.RANGE_0_100 if n == 'gripper' else MotorNormMode.DEGREES)
                  for i, n in enumerate(module.NAMES, 1)}
        calibration = {n: MotorCalibration(id=i, drive_mode=0, homing_offset=0,
                         range_min=841 if n == 'shoulder_lift' else 1000,
                         range_max=3209 if n == 'shoulder_lift' else 3000)
                       for i, n in enumerate(module.NAMES, 1)}
        return HiwonderMotorsBus(port='/not-opened', motors=motors, calibration=calibration)

    def test_startup_preload_does_not_send_two_counts_below_hardware_limit(self):
        bus = self.startup_bus()
        pose = dict.fromkeys(module.NAMES, 2000)
        pose['shoulder_lift'] = 839
        targets, limits = module.startup_hold_targets(bus, pose)
        self.assertEqual(targets['shoulder_lift'], 841)
        self.assertEqual(set(limits), {'shoulder_lift'})
        self.assertEqual(targets['wrist_roll'], 2000)
        self.assertEqual(pose['shoulder_lift'], 839)

    def test_startup_gripper_raw_underflow_is_not_hidden_by_percentage_saturation(self):
        bus = self.startup_bus()
        bus.calibration['gripper'].range_min = 1050
        bus.calibration['gripper'].range_max = 2512
        pose = dict.fromkeys(module.NAMES, 2000)
        pose['gripper'] = 1044
        self.assertEqual(bus._normalize({6: 1044})[6], 0)
        targets, limits = module.startup_hold_targets(bus, pose)
        self.assertEqual(targets['gripper'], 1050)
        self.assertEqual(limits['gripper']['raw_requested'], 1044)
        self.assertEqual(pose['gripper'], 1044)

    def test_startup_gripper_raw_overflow_is_clamped_and_large_offset_rejected(self):
        bus = self.startup_bus()
        bus.calibration['gripper'].range_min = 1050
        bus.calibration['gripper'].range_max = 2512
        pose = dict.fromkeys(module.NAMES, 2000)
        pose['gripper'] = 2518
        targets, _ = module.startup_hold_targets(bus, pose)
        self.assertEqual(targets['gripper'], 2512)
        pose['gripper'] = 0
        with self.assertRaisesRegex(RuntimeError, 'ID 6'):
            module.startup_hold_targets(bus, pose)

    def test_far_outside_start_pose_requires_reposition_before_any_goal_write(self):
        bus = self.startup_bus()
        pose = dict.fromkeys(module.NAMES, 2000)
        pose['shoulder_lift'] = 0
        with self.assertRaisesRegex(RuntimeError, 'ID 2'):
            module.startup_hold_targets(bus, pose)

    def test_finish_marker_returns_from_native_loop_with_last_frame_recorded(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / 'finish'
            controls = module.EpisodeFinishControl(marker)
            names = [f'{n}.pos' for n in module.NAMES]
            features = {key: {'dtype': 'float32', 'shape': (6,), 'names': names}
                        for key in ('action', 'observation.state')}
            actual = dict.fromkeys(names, 42.0)
            binding = module.SentActionFrames(build_dataset_frame)
            robot = MagicMock()
            robot.name = 'so_follower'
            robot.action_features = dict.fromkeys(names, float)
            robot.get_observation.return_value = dict.fromkeys(names, 40.0)
            teleop = MagicMock(spec=module.native.Teleoperator)
            teleop.get_action.return_value = dict.fromkeys(names, 250.0)
            dataset = MagicMock()
            dataset.fps, dataset.features = 15, features

            def send(action):
                binding.sent(actual)
                marker.touch()  # Operator requests a normal finish during the frame.
                controls.poll()
                return actual

            robot.send_action.side_effect = send
            with patch.object(module.native, 'build_dataset_frame', binding.build):
                module.native.record_loop(
                    robot=robot, events=controls.events, fps=15,
                    teleop_action_processor=lambda pair: pair[0],
                    robot_action_processor=lambda pair: pair[0],
                    robot_observation_processor=lambda obs: obs,
                    dataset=dataset, teleop=teleop, control_time_s=float('inf'),
                    single_task='Pick up the blue plush toy and place it in the small box on the right.')
            dataset.add_frame.assert_called_once()
            recorded = dataset.add_frame.call_args.args[0]
            np.testing.assert_allclose(recorded['action'], [42.0] * 6)
            self.assertTrue(controls.events['stop_recording'])
            self.assertFalse(controls.poll())

    def test_saves_actual_bounded_command_instead_of_out_of_range_request(self):
        binding = module.SentActionFrames(build_dataset_frame)
        names = [f'{n}.pos' for n in module.NAMES]
        features = {'action': {'dtype': 'float32', 'shape': (6,), 'names': names}}
        requested = dict.fromkeys(names, 250.0)
        actual = dict(zip(names, [1, 104.087912, 3, 4, 5, 100]))
        binding.sent(actual)
        frame = binding.build(features, requested, 'action')
        np.testing.assert_allclose(frame['action'], list(actual.values()), rtol=1e-6)
        self.assertEqual(requested[names[1]], 250.0)
        with self.assertRaises(RuntimeError):
            binding.build(features, requested, 'action')

    def test_observation_frame_is_not_replaced_with_actions(self):
        binding = module.SentActionFrames(build_dataset_frame)
        features = {'observation.state': {'dtype': 'float32', 'shape': (1,), 'names': ['joint.pos']}}
        frame = binding.build(features, {'joint.pos': 42}, 'observation')
        np.testing.assert_equal(frame['observation.state'], [42])


if __name__ == '__main__':
    unittest.main()
