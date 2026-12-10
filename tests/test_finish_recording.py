"""Do not signal a stale run just because its folder has the newest timestamp."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('finish_recording', Path(__file__).resolve().parents[1] / 'scripts/finish_recording.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class FinishRecordingTests(unittest.TestCase):
    def test_reused_pid_same_command_different_start_time_is_rejected(self):
        session = {'pid': 11, 'dataset_root': '/data/run11', 'process_start': 'original-start'}
        with patch.object(module, 'process_command', return_value='python record_so101.py --dataset.root=/data/run11'), \
             patch.object(module, 'process_start', return_value='reused-start'):
            self.assertFalse(module.matches(session))

    def test_multiple_live_sessions_are_not_guessed(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            for pid in (11, 22):
                p = base / str(pid)
                p.mkdir()
                (p / 'session.json').write_text(json.dumps({'pid': pid, 'dataset_root': f'/data/run{pid}'}))
            with patch.object(module, 'process_command', side_effect=lambda pid:
                              f'python record_so101.py --dataset.root=/data/run{pid}'):
                with self.assertRaisesRegex(RuntimeError, 'Multiple live'):
                    module.request_finish(base)
            self.assertEqual(list(base.glob('*/finish')), [])

    def test_stale_newer_run_is_ignored_and_only_matching_live_run_is_signaled(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            for name, pid in (('20260101', 11), ('20991231', 22)):
                p = base / name
                p.mkdir()
                (p / 'session.json').write_text(json.dumps({'pid': pid, 'dataset_root': f'/data/run{pid}'}))
            with patch.object(module, 'process_command', side_effect=lambda pid:
                              'python scripts/record_so101.py --dataset.root=/data/run11' if pid == 11 else ''):
                module.request_finish(base)
            self.assertTrue((base / '20260101/finish').exists())
            self.assertFalse((base / '20991231/finish').exists())

    def test_reused_pid_with_different_command_is_not_signaled(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / 'run'
            p.mkdir()
            (p / 'session.json').write_text(json.dumps({'pid': 11, 'dataset_root': '/data/old'}))
            with patch.object(module, 'process_command', return_value='python unrelated.py'):
                self.assertIsNone(module.request_finish(Path(directory)))
            self.assertFalse((p / 'finish').exists())
