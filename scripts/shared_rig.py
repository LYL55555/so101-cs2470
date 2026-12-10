#!/usr/bin/env python3
"""Check local SO-101 calibration files and import the full red-ball checkpoint."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_DIR = ROOT / 'sandboxes/pi05-ball/outputs/colab-import/step-009000/pretrained_model'
MODEL_FILES = ('model.safetensors', 'config.json', 'norm_stats.json', 'red_ball_contract.json')
REFERENCE = {
    'format': 'pi05-red-ball-native-delta-v1',
    'weight_format': 'full',
    'step': 9000,
    'source_revision': 'a61de19ed40af8a4c2fb12b06f109749d17ee577',
    'task': 'Pick up the red ball and place it in the basket.',
    'fps': 15,
    'horizon': 15,
    'model_sha256': '2695b744220d272456fb54ed8e1c6baff684e6f5f1699eaafd90bbc76405831a',
    'norm_stats_sha256': '1bbee7d24764c88b594d0d7271f81f905727d98d12c14a0c25443440ac200c19',
}
JOINTS = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper')
DESTINATIONS = {'leader': 'teleoperators/so_leader/leader.json',
                'follower': 'robots/so_follower/follower.json'}


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def inside(base, relative):
    path = (base / relative).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ValueError(f'Path leaves the selected directory: {relative}')
    return path


def validate_calibration(value):
    if set(value) != set(JOINTS):
        raise ValueError('Calibration must contain exactly IDs1–6 in the native joint order')
    for expected_id, joint in enumerate(JOINTS, 1):
        row = value[joint]
        if set(row) != {'id', 'drive_mode', 'homing_offset', 'range_min', 'range_max'}:
            raise ValueError(f'{joint}: unexpected calibration fields')
        if not all(type(v) is int for v in row.values()) or row['id'] != expected_id:
            raise ValueError(f'{joint}: invalid motor ID or noninteger calibration')
        if not 0 <= row['range_min'] < row['range_max'] <= 4095:
            raise ValueError(f'{joint}: invalid saved encoder range')


def read_calibrations(root):
    result = {}
    for role, relative in DESTINATIONS.items():
        path = inside(root.expanduser(), relative)
        calibration = json.loads(path.read_text())
        validate_calibration(calibration)
        result[role] = calibration
    return result


def check_model(checkpoint, follower=None):
    contract = json.loads((checkpoint / 'red_ball_contract.json').read_text())
    for key, expected in REFERENCE.items():
        if contract.get(key) != expected:
            raise ValueError(f'Checkpoint differs from the step 9000 reference: {key}')
    if json.loads((checkpoint / 'config.json').read_text()).get('type') != 'pi05':
        raise ValueError('Expected a Pi0.5 policy config')
    if contract.get('joint_order') != [f'{joint}.pos' for joint in JOINTS]:
        raise ValueError('Checkpoint joint order differs')
    cameras = contract['camera_config']['cameras']
    if {key: binding['role'] for key, binding in cameras.items()} != {'camera1': 'fixed', 'camera2': 'wrist'}:
        raise ValueError('Checkpoint camera roles differ')
    validate_calibration(contract['calibration_snapshot'])
    if follower is not None and contract['calibration_snapshot'] != follower:
        raise ValueError('Checkpoint belongs to a different follower calibration')
    for filename, key in [('model.safetensors', 'model_sha256'), ('norm_stats.json', 'norm_stats_sha256')]:
        if digest(checkpoint / filename) != REFERENCE[key]:
            raise ValueError(f'Checkpoint checksum failed: {filename}')


def import_model(source, destination):
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f'Model destination already exists: {destination}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.model-', dir=destination.parent) as folder:
        copied = Path(folder) / 'pretrained_model'
        copied.mkdir()
        for name in MODEL_FILES:
            shutil.copyfile(source / name, copied / name)
        check_model(copied)
        copied.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('check', 'import-model'))
    parser.add_argument('--calibration-root', type=Path,
                        default=Path(os.environ.get('HF_LEROBOT_CALIBRATION',
                                                    Path.home() / '.cache/huggingface/lerobot/calibration')))
    parser.add_argument('--checkpoint', type=Path, help='Full step 9000 pretrained_model folder')
    args = parser.parse_args()
    checkpoint = args.checkpoint.expanduser() if args.checkpoint else None
    try:
        if args.command == 'import-model':
            if not checkpoint:
                parser.error('import-model requires --checkpoint')
            import_model(checkpoint, CHECKPOINT_DIR)
            print(f'Imported step 9000: {CHECKPOINT_DIR}')
        else:
            calibration = read_calibrations(args.calibration_root)
            if checkpoint:
                check_model(checkpoint, calibration['follower'])
                print('Checkpoint checksums and follower calibration match.')
            print('Validated local leader and follower calibration files (IDs 1–6).')
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f'FAIL: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
