"""Recording controls must distinguish following, capture, save, and discard."""
import json
from pathlib import Path
import signal
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import control_recording as control


class RecordingControlTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / 'control'
        self.output.mkdir()
        self.dataset = self.root / 'datasets/demo'
        self.dataset.mkdir(parents=True)
        self.session = {'pid': 123, 'control_dir': str(self.output), 'dataset_root': str(self.dataset)}
        self.addCleanup(patch.stopall)
        patch.object(control, 'ROOT', self.root).start()
        self.match = patch.object(control, 'matches', return_value=True).start()
        self.kill = patch.object(control.os, 'kill').start()

    def state(self, value, **kwargs):
        return control.write_state(self.output, value, **kwargs)

    def off(self):
        return {str(i): {'verified_off': True, 'torque_enabled': 0} for i in range(1, 7)}

    def test_start_marks_only_an_active_following_session(self):
        self.state('FOLLOWING_NOT_RECORDING')
        control.request(self.session, 'start')
        self.assertTrue((self.output / 'start').exists())
        self.assertFalse((self.output / 'finish').exists())
        self.kill.assert_not_called()

    def test_start_refuses_initialization_and_saving(self):
        for status in ('INITIALIZING', 'STARTING_RECORDING', 'SAVING', 'SAVED', 'FAULT'):
            self.state(status)
            with self.assertRaisesRegex(RuntimeError, 'Start requires'):
                control.request(self.session, 'start')
        self.assertFalse((self.output / 'start').exists())

    def test_duplicate_start_does_not_restart_or_clear_recording(self):
        self.state('RECORDING')
        control.request(self.session, 'start')
        self.assertFalse((self.output / 'start').exists())
        self.kill.assert_not_called()

    def test_finish_cannot_save_warmup_as_demonstration(self):
        self.state('FOLLOWING_NOT_RECORDING')
        with self.assertRaisesRegex(RuntimeError, 'Nothing to save'):
            control.request(self.session, 'finish')
        self.assertFalse((self.output / 'finish').exists())

    def test_finish_signals_normal_save_without_interrupt(self):
        self.state('RECORDING')
        control.request(self.session, 'finish')
        self.assertTrue((self.output / 'finish').exists())
        self.kill.assert_not_called()

    def test_discard_interrupts_exact_pid_and_rejects_training(self):
        self.state('RECORDING')
        control.request(self.session, 'discard')
        self.kill.assert_called_once_with(123, signal.SIGINT)
        self.assertTrue((self.output / 'discard').exists())
        self.assertTrue((self.dataset / 'REJECTED_CAPTURE_DO_NOT_TRAIN.json').exists())
        self.assertFalse((self.output / 'finish').exists())

    def test_discard_cannot_interrupt_video_encoding(self):
        self.state('SAVING')
        with self.assertRaisesRegex(RuntimeError, 'Saving is already'):
            control.request(self.session, 'discard')
        self.kill.assert_not_called()

    def test_stale_process_receives_no_marker_or_signal(self):
        self.state('FOLLOWING_NOT_RECORDING')
        self.match.return_value = False
        for action in ('start', 'finish', 'discard'):
            with self.assertRaisesRegex(RuntimeError, 'identity changed'):
                control.request(self.session, action)
        self.assertFalse((self.output / 'start').exists())
        self.kill.assert_not_called()

    def test_finish_verifies_save_and_all_resources_after_process_exit(self):
        self.match.return_value = False
        self.state('SAVED', torque_was_enabled=True, torque_off=self.off(), resources_released=True)
        (self.dataset / 'meta').mkdir()
        (self.dataset / 'meta/info.json').write_text(json.dumps({'total_episodes': 1, 'total_frames': 80}))
        result = control.wait_for_result(self.session, 'finish', timeout=1)
        self.assertEqual(result['saved_frames'], 80)

    def test_unverified_torque_off_is_not_reported_as_success(self):
        self.match.return_value = False
        self.state('SAVED', torque_was_enabled=True, torque_off={}, resources_released=True)
        with self.assertRaisesRegex(RuntimeError, 'torque off not verified'):
            control.wait_for_result(self.session, 'finish', timeout=1)

    def test_open_camera_blocks_successful_shutdown_report(self):
        self.match.return_value = False
        self.state('DISCARDED', torque_was_enabled=True, torque_off=self.off(), resources_released=False)
        with self.assertRaisesRegex(RuntimeError, 'cleanup not confirmed'):
            control.wait_for_result(self.session, 'discard', timeout=1)

    def test_clean_discard_has_no_saved_episode(self):
        self.match.return_value = False
        self.state('DISCARDED', torque_was_enabled=True, torque_off=self.off(), resources_released=True)
        self.assertEqual(control.wait_for_result(self.session, 'discard', timeout=1)['saved_episodes'], 0)

    def test_start_confirmation_requires_live_recording_state(self):
        self.state('RECORDING')
        self.assertEqual(control.wait_for_result(self.session, 'start', timeout=1)['status'], 'RECORDING')

    def test_timeout_never_kills_a_still_live_recorder(self):
        self.state('SAVING')
        with self.assertRaisesRegex(RuntimeError, 'timeout'):
            control.wait_for_result(self.session, 'finish', timeout=0)
        self.kill.assert_not_called()
