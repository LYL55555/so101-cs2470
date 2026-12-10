#!/usr/bin/env python3
"""Copy an explicitly reviewed interval into a new local LeRobot dataset. No hardware."""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--start-frame', type=int, default=0)
    parser.add_argument('--end-frame', type=int, required=True, help='Exclusive; review both views first.')
    parser.add_argument('--task', help='Correct the task label in the copy; preserve original labels/data.')
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if output.exists():
        parser.error('Output must be new; original data is never overwritten.')
    if source.name.startswith('diagnostic-') or any((source / name).exists() for name in (
            'FAULTED_CAPTURE_DO_NOT_TRAIN.json', 'REJECTED_CAPTURE_DO_NOT_TRAIN.json')):
        parser.error('Diagnostic/fault captures cannot be demonstrations.')
    info = json.loads((source / 'meta/info.json').read_text())
    if info['total_episodes'] != 1 or not 0 <= args.start_frame < args.end_frame <= info['total_frames']:
        parser.error('Expected one episode and a valid reviewed frame interval.')
    keys = ['observation.state', 'action'] + sorted(
        key for key in info['features'] if key.startswith('observation.images.'))
    features = {key: {**info['features'][key], 'shape': tuple(info['features'][key]['shape'])}
                for key in keys}
    src = LeRobotDataset(f'local/{source.name}', root=source, video_backend='torchcodec')
    dst = LeRobotDataset.create(
        f'local/{output.name}', root=output, fps=info['fps'], robot_type=info['robot_type'],
        features=features, use_videos=True, image_writer_threads=4,
        video_backend='torchcodec', vcodec='h264')
    digest = hashlib.sha256()
    tasks = set()
    for index in range(args.start_frame, args.end_frame):
        item = src[index]
        frame = {'task': args.task or item['task']}
        tasks.add(frame['task'])
        for key in keys:
            value = item[key]
            if not torch.isfinite(value).all():
                raise ValueError(f'Nonfinite {key} at frame {index}')
            if key.startswith('observation.images.'):
                value = (value * 255).round().to(torch.uint8).permute(1, 2, 0).numpy()
            else:
                value = value.numpy().astype(np.float32)
                digest.update(value.tobytes())
            frame[key] = value
        dst.add_frame(frame)
    dst.save_episode(parallel_encoding=False)
    dst.finalize()
    # Verify native readback, exact numeric labels, and recomputed statistics.
    loaded = LeRobotDataset(f'local/{output.name}', root=output, video_backend='torchcodec')
    expected_n = args.end_frame - args.start_frame
    assert len(loaded) == expected_n
    check_digest = hashlib.sha256()
    for index in range(expected_n):
        item = loaded[index]
        for key in ('observation.state', 'action'):
            check_digest.update(item[key].numpy().astype(np.float32).tobytes())
    assert check_digest.hexdigest() == digest.hexdigest(), 'Numeric training labels changed'
    for key in ('observation.state', 'action'):
        values = np.stack([loaded[i][key].numpy() for i in range(expected_n)])
        assert np.allclose(values.mean(0), loaded.meta.stats[key]['mean'], atol=1e-4)
        # Upstream streaming float32 variance has small cancellation error.
        assert np.allclose(values.std(0), loaded.meta.stats[key]['std'], atol=1e-4, rtol=1e-3)
    report = {
        'status': 'PASS', 'source': str(source), 'output': str(output),
        'source_interval_exclusive': [args.start_frame, args.end_frame],
        'source_frames': len(src), 'frames': expected_n, 'fps': info['fps'],
        'seconds': expected_n / info['fps'], 'tasks': sorted(tasks),
        'task_label_override': args.task,
        'numeric_labels_sha256': digest.hexdigest(), 'original_preserved': True,
        'coordinate_system': 'native Hiwonder calibrated degrees; gripper percent',
        'camera_order': 'camera1 Fixed, camera2 Wrist',
        'independent_episodes': 1, 'generalization_validated': False,
    }
    (output / 'curation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
