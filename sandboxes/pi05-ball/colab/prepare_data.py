"""Freeze a red-ball-only split; originals and ongoing recordings are untouched."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

BALL = Path(__file__).resolve().parents[1]
PI05 = BALL.parent / 'pi05'
TASK = 'Pick up the red ball and place it in the basket.'
NAMES = ['shoulder_pan.pos', 'shoulder_lift.pos', 'elbow_flex.pos', 'wrist_flex.pos', 'wrist_roll.pos', 'gripper.pos']
CAMERAS = ['observation.images.camera1', 'observation.images.camera2']


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def numeric(source):
    table = pa.concat_tables([pq.read_table(p) for p in sorted((source / 'data').rglob('*.parquet'))])
    return {k: np.asarray(table[k].to_pylist(), dtype=np.float32) for k in ('observation.state', 'action')}


def window_targets(state, action, horizon=15):
    indices = np.minimum(np.arange(len(state))[:, None] + np.arange(horizon)[None, :], len(state) - 1)
    result = action[indices].copy()
    result[..., :5] -= state[:, None, :5]
    return result


def collect(raw):
    accepted, excluded = [], []
    for source in sorted(raw.glob('pi05_red_ball_basket_*')):
        if any((source / name).exists() for name in ('FAULTED_CAPTURE_DO_NOT_TRAIN.json', 'REJECTED_CAPTURE_DO_NOT_TRAIN.json')):
            excluded.append({'name': source.name, 'reason': 'rejected_capture'}); continue
        marker = source / 'accepted_demo.json'
        if not marker.exists():
            excluded.append({'name': source.name, 'reason': 'not_accepted_or_still_recording'}); continue
        status = json.loads(marker.read_text())
        if not status.get('clean_save_verified') or not status.get('operator_reported_success'):
            excluded.append({'name': source.name, 'reason': 'missing_clean_success_confirmation'}); continue
        accepted.append(source)
    return accepted, excluded


def split_sources(paths, seed=2470):
    # Hold out whole episodes from each recording day; no overlapping windows.
    groups = {}
    for path in paths:
        groups.setdefault(path.name.removeprefix('pi05_red_ball_basket_')[:8], []).append(path)
    train, validation = [], []
    rng = random.Random(seed)
    for day, values in sorted(groups.items()):
        values = list(values); rng.shuffle(values)
        count = max(1, round(len(values) * .2)) if len(values) > 1 else 0
        validation.extend(values[:count]); train.extend(values[count:])
    return sorted(train), sorted(validation)


def validate(source, cameras):
    info = json.loads((source / 'meta/info.json').read_text())
    provenance = json.loads((source / 'collection_provenance.json').read_text())
    if info['total_episodes'] != 1 or info['fps'] != 15 or info['total_frames'] < 50:
        raise ValueError(f'Not a complete 15 FPS single demonstration: {source}')
    if provenance['task'] != TASK or provenance['camera_config'] != cameras:
        raise ValueError(f'Task or camera contract mismatch: {source}')
    if provenance['action_source'] != 'actual_successfully_sent_native_follower_action':
        raise ValueError(f'Action labels are not verified sent Follower targets: {source}')
    for name in ('observation.state', 'action'):
        if info['features'][name]['shape'] != [6] or info['features'][name]['names'] != NAMES:
            raise ValueError(f'Wrong joint order: {source}/{name}')
    for name in CAMERAS:
        if info['features'][name]['shape'] != [480, 640, 3]:
            raise ValueError(f'Wrong visual schema: {source}/{name}')
    data = numeric(source)
    if any(a.shape != (info['total_frames'], 6) or not np.isfinite(a).all() for a in data.values()):
        raise ValueError(f'Invalid numeric frames: {source}')
    calibration = provenance['follower_calibration']
    limits = np.array([(calibration[n.removesuffix('.pos')]['range_max'] - calibration[n.removesuffix('.pos')]['range_min']) * 180 / 4095 for n in NAMES[:5]])
    if (np.abs(data['action'][:, :5]) > limits + 1e-4).any() or ((data['action'][:, 5] < 0) | (data['action'][:, 5] > 100)).any():
        raise ValueError(f'Sent actions exceed saved bounds: {source}')
    return provenance, data


def stats_for(train_data):
    state = np.concatenate([d['observation.state'] for d in train_data])
    targets = np.concatenate([window_targets(d['observation.state'], d['action']).reshape(-1, 6) for d in train_data])
    result = {}
    for key, values in [('state', state), ('actions', targets)]:
        lo, hi = np.quantile(values.astype(np.float64), [.01, .99], axis=0)
        if (hi - lo < 1e-5).any():
            raise ValueError(f'Degenerate {key} quantiles; inspect coverage before training')
        result[key] = {'q01': np.pad(lo, (0, 26)).tolist(), 'q99': np.pad(hi, (0, 26)).tolist()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=BALL / 'datasets/red_ball_v1')
    parser.add_argument('--plan', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f'Preserve the existing snapshot: {args.output}')
    cameras = json.loads(Path(os.environ.get('SO101_CAMERA_CONFIG', PI05 / 'configs/cameras.json')).read_text())
    paths, excluded = collect(PI05 / 'datasets/raw')
    if len(paths) < 10:
        raise ValueError(f'Need at least 10 clean successful episodes; found {len(paths)}')
    validated = {p.name: validate(p, cameras) for p in paths}
    reference = validated[paths[0].name][0]
    if any(p['follower_calibration'] != reference['follower_calibration'] or p['leader_calibration'] != reference['leader_calibration'] for p, _ in validated.values()):
        raise ValueError('Calibrations differ; do not mix coordinate frames')
    train, validation = split_sources(paths)
    if not validation:
        raise ValueError('No held-out complete episodes')
    statistics = stats_for([validated[p.name][1] for p in train])
    manifest = {'format': 'pi05-red-ball-dataset-v1', 'task': TASK, 'fps': 15, 'horizon': 15,
        'seed': 2470, 'episodes': len(paths), 'train_episodes': len(train), 'validation_episodes': len(validation),
        'frames': sum(len(d['action']) for _, d in validated.values()),
        'train_frames': sum(len(validated[p.name][1]['action']) for p in train),
        'validation_frames': sum(len(validated[p.name][1]['action']) for p in validation),
        'train_sources': [p.name for p in train], 'validation_sources': [p.name for p in validation],
        'excluded': excluded, 'camera_config': cameras, 'joint_order': NAMES,
        'calibration_snapshot': reference['follower_calibration'],
        'action_representation': 'native_degree_delta_first5_absolute_gripper_percent',
        'statistics_source': 'training_episodes_only_all_15_step_windows_tail_clamped_within_episode',
        'source_info_sha256': {p.name: digest(p / 'meta/info.json') for p in paths},
        'success_evidence': 'Operator successful-save confirmation; not automatic visual recognition',
        'physical_task_success_verified': False}
    print(json.dumps(manifest, indent=2), flush=True)
    if args.plan:
        return
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.dataset_tools import merge_datasets
    import torch
    args.output.mkdir(parents=True)
    try:
        for name, sources in [('train', train), ('validation', validation)]:
            datasets = []
            for source in sources:
                ds = LeRobotDataset(f'local/{source.name}', root=source, video_backend='torchcodec')
                hashes = {key: set() for key in CAMERAS}
                for index in (0, len(ds) // 2, len(ds) - 1):
                    item = ds[index]
                    if item['task'] != TASK:
                        raise ValueError(f'Wrong stored task: {source}')
                    for key in CAMERAS:
                        image = item[key]
                        if image.shape != (3, 480, 640) or not torch.isfinite(image).all():
                            raise ValueError(f'Invalid decoded camera: {source}/{key}')
                        hashes[key].add(hashlib.sha256(image.contiguous().numpy().tobytes()).hexdigest())
                if any(len(values) < 2 for values in hashes.values()):
                    raise ValueError(f'Apparently frozen camera: {source}')
                datasets.append(ds)
            merged = merge_datasets(datasets, f'local/red_ball_{name}', output_dir=args.output / name)
            expected = np.concatenate([np.concatenate([validated[p.name][1][key] for key in ('observation.state', 'action')], axis=1) for p in sources])
            actual = numeric(args.output / name)
            actual = np.concatenate([actual[key] for key in ('observation.state', 'action')], axis=1)
            if merged.num_episodes != len(sources) or not np.array_equal(expected, actual):
                raise RuntimeError('Numeric data changed during merge')
        (args.output / 'norm_stats.json').write_text(json.dumps(statistics, indent=2) + '\n')
        manifest['norm_stats_sha256'] = digest(args.output / 'norm_stats.json')
        manifest['status'] = 'PASS_SCHEMA_NUMERIC_VIDEO_SAMPLE_AND_SPLIT_CHECKS'
        (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    except BaseException as exc:
        (args.output / 'PREPARATION_FAILED.json').write_text(json.dumps({'error': str(exc)}) + '\n')
        raise


if __name__ == '__main__':
    main()
