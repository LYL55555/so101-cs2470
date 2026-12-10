"""Host-only handoff checks: never import a robot driver or open hardware."""
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('shared_rig', ROOT / 'scripts/shared_rig.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class SharedRigTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.calibration = {
            joint: dict(id=index, drive_mode=0, homing_offset=0, range_min=100, range_max=3000)
            for index, joint in enumerate(module.JOINTS, 1)
        }

    def test_local_calibration(self):
        for relative in module.DESTINATIONS.values():
            path = self.root / relative
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(self.calibration))
        result = module.read_calibrations(self.root)
        self.assertEqual(result, dict.fromkeys(('leader', 'follower'), self.calibration))

    def test_missing_file_is_not_created(self):
        with self.assertRaises(FileNotFoundError):
            module.read_calibrations(self.root)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_reject_duplicate_motor_ids(self):
        self.calibration['elbow_flex']['id'] = 2
        with self.assertRaisesRegex(ValueError, 'motor ID'):
            module.validate_calibration(self.calibration)

    def test_import_and_verify_checkpoint(self):
        source = self.root / 'source'
        destination = self.root / 'imported'
        source.mkdir()
        (source / 'config.json').write_text('{"type":"pi05"}')
        (source / 'model.safetensors').write_bytes(b'unit test')
        (source / 'norm_stats.json').write_text('{}')
        (source / 'unrelated.txt').write_text('exclude')
        checksums = {key: module.digest(source / name) for name, key in (
            ('model.safetensors', 'model_sha256'), ('norm_stats.json', 'norm_stats_sha256'))}
        with patch.dict(module.REFERENCE, checksums):
            contract = {**module.REFERENCE, 'joint_order': [f'{j}.pos' for j in module.JOINTS],
                        'camera_config': {'cameras': {'camera1': {'role': 'fixed'}, 'camera2': {'role': 'wrist'}}},
                        'calibration_snapshot': self.calibration}
            (source / 'red_ball_contract.json').write_text(json.dumps(contract))
            module.import_model(source, destination)
            self.assertEqual({p.name for p in destination.iterdir()}, set(module.MODEL_FILES))
            module.check_model(destination, self.calibration)
            with self.assertRaises(FileExistsError):
                module.import_model(source, destination)
            other = copy.deepcopy(self.calibration)
            other['gripper']['homing_offset'] = 1
            with self.assertRaisesRegex(ValueError, 'different follower'):
                module.check_model(destination, other)
            (source / 'model.safetensors').write_bytes(b'corrupted')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                module.import_model(source, self.root / 'failed')
            self.assertFalse((self.root / 'failed').exists())

    def test_git_filters(self):
        allowed = ['sandboxes/pi05-ball/vendor/official/LICENSE',
                   'sandboxes/pi05-ball/vendor/official/packages/openpi-client/src/openpi_client/image_tools.py',
                   'outputs/red-ball-pick-and-place-20261209/keyframes/review.jpg']
        ignored = ['calibration/private.json', 'configs/rigs/so101-shared/calibration/follower.json',
                   '.local/cameras.json', 'outputs/policy-tests/run.jsonl',
                   'sandboxes/pi05-ball/vendor/official/src/openpi/transforms.py',
                   'sandboxes/pi05/datasets.zip', 'sandboxes/pi05/.cache/huggingface/token']
        for name in allowed + ignored:
            with self.subTest(name=name):
                result = subprocess.run(['git', 'check-ignore', '--no-index', '-q', name], cwd=ROOT)
                self.assertEqual(result.returncode, 1 if name in allowed else 0)

    def test_setup_dry_run_does_not_open_hardware_or_download_weights(self):
        result = subprocess.run(['bash', str(ROOT / 'scripts/setup_shared_rig_macos.sh'), '--dry-run'],
                                capture_output=True, text=True, check=True)
        self.assertIn('--skip-model-download', result.stdout)
        self.assertIn('No model download, motor writes', result.stdout)
        self.assertIn('sandboxes/pi05/setup.sh', result.stdout)
        result = subprocess.run(['bash', str(ROOT / 'scripts/setup_shared_rig_macos.sh'), '--record-only', '--dry-run'],
                                capture_output=True, text=True, check=True)
        self.assertNotIn('sandboxes/pi05/setup.sh', result.stdout)


if __name__ == '__main__':
    unittest.main()
