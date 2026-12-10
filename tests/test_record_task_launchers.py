"""Offline shell dry-runs: all toy aliases must use the unified manual-start task."""
import os
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class TaskLauncherTests(unittest.TestCase):
    def test_toy_aliases_share_task_and_do_not_auto_record(self):
        with tempfile.TemporaryDirectory() as directory:
            stub = Path(directory) / 'serial/tools'
            stub.mkdir(parents=True)
            (stub.parent / '__init__.py').write_text('')
            (stub / '__init__.py').write_text('')
            (stub / 'list_ports.py').write_text(
                'from types import SimpleNamespace\n'
                'def comports():\n'
                '    return [SimpleNamespace(device="/fake/follower",serial_number="TEST-FOLLOWER"),'
                'SimpleNamespace(device="/fake/leader",serial_number="TEST-LEADER")]\n')
            env = {**os.environ, 'PYTHONPATH': directory, 'SO101_RECORD_PYTHON': sys.executable, 'SO101_FOLLOWER_SERIAL': 'TEST-FOLLOWER', 'SO101_LEADER_SERIAL': 'TEST-LEADER'}
            for name in ('record_toy_basket.sh', 'record_toy_hold.sh', 'record_blue_toy.sh'):
                with self.subTest(name=name):
                    result = subprocess.run(['bash', str(ROOT / 'scripts' / name), '--dry-run'],
                                            cwd=ROOT, env=env, capture_output=True, text=True, timeout=10)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn('so101_toy_basket_', result.stdout)
                    self.assertIn('Pick\\ up\\ the\\ toy\\ and\\ place\\ it\\ in\\ the\\ basket.', result.stdout)
                    self.assertIn('--auto_start_recording=false', result.stdout)
                    self.assertIn('--manual_episode_end=true', result.stdout)
                    self.assertIn('--save_failed_episodes=false', result.stdout)
                    self.assertNotIn('hold\\ it\\ for', result.stdout)
