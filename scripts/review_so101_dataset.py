#!/usr/bin/env python3
"""Read-only saved dataset checks and preview export. Never connects hardware."""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
import torch
from torchcodec.decoders import VideoDecoder
from lerobot.datasets.lerobot_dataset import LeRobotDataset

ROOT = Path(__file__).resolve().parents[1]
JOINTS = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper')
TASK = 'Pick up the blue toy and place it in the small box on the right.'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--repo-id')
    parser.add_argument('--expected-task', default=TASK)
    args = parser.parse_args()
    root = args.root.resolve()
    output = ROOT / 'outputs/dataset-validation' / root.name
    output.mkdir(parents=True, exist_ok=True)
    report = {'status': 'IN_PROGRESS', 'root': str(root), 'read_only_hardware': True,
              'task_outcome': 'requires operator confirmation and visual inspection'}
    try:
        assert not (root / 'FAULTED_CAPTURE_DO_NOT_TRAIN.json').exists(), 'Rejected fault capture'
        assert not (root / 'REJECTED_CAPTURE_DO_NOT_TRAIN.json').exists(), 'Rejected operator-discarded capture'
        info = json.loads((root / 'meta/info.json').read_text())
        n, fps = info['total_frames'], info['fps']
        assert info['total_episodes'] == 1 and n > 0 and fps == 15, info
        names = [f'{name}.pos' for name in JOINTS]
        for key in ('action', 'observation.state'):
            assert info['features'][key]['shape'] == [6]
            assert info['features'][key]['names'] == names
        files = sorted((root / 'data').rglob('*.parquet'))
        assert files, 'Missing frame data'
        table = pa.concat_tables([pq.read_table(p) for p in files])
        assert table.num_rows == n
        report.update(frames=n, fps=fps, seconds=n/fps, episodes=1, numeric={})
        for key in ('action', 'observation.state'):
            values = np.asarray(table[key].to_pylist(), dtype=np.float32)
            assert values.shape == (n, 6) and np.isfinite(values).all(), key
            report['numeric'][key] = {'shape': [n, 6], 'all_finite': True,
                'minimum': values.min(axis=0).tolist(), 'maximum': values.max(axis=0).tolist(),
                'span_by_joint': dict(zip(JOINTS, np.ptp(values, axis=0).tolist()))}
        timestamps = np.asarray(table['timestamp'].to_pylist(), dtype=np.float64)
        assert np.allclose(timestamps, np.arange(n)/fps, atol=1e-4, rtol=0)
        assert table['frame_index'].to_pylist() == list(range(n))
        assert set(table['episode_index'].to_pylist()) == {0}
        report['nominal_timestamps'] = 'PASS; dataset timeline, not hardware-trigger synchronization'
        report['videos'] = {}
        for camera in ('camera1', 'camera2'):
            paths = sorted((root / 'videos' / f'observation.images.{camera}').rglob('*.mp4'))
            assert len(paths) == 1, paths
            decoder = VideoDecoder(str(paths[0]), device='cpu')
            assert len(decoder) == n, (camera, len(decoder), n)
            hashes = set()
            for begin in range(0, n, 32):
                indices = list(range(begin, min(n, begin+32)))
                batch = decoder.get_frames_at(indices=indices).data
                assert tuple(batch.shape) == (len(indices), 3, 480, 640)
                assert batch.dtype == torch.uint8
                for frame in batch:
                    hashes.add(hashlib.sha256(frame[:,::16,::16].contiguous().numpy().tobytes()).hexdigest())
            assert len(hashes) > 1, f'{camera}: apparently frozen clip'
            report['videos'][camera] = {'path': str(paths[0]), 'decoded_frames': n,
                'shape': [3,480,640], 'distinct_downsampled_frames': len(hashes),
                'bytes': paths[0].stat().st_size}
            del decoder
        dataset = LeRobotDataset(args.repo_id or f'local/{root.name}', root=root, video_backend='torchcodec')
        assert len(dataset) == n
        report['previews'] = {}
        for index in sorted({0, n//4, n//2, 3*n//4, n-1}):
            frame = dataset[index]
            assert frame['task'] == args.expected_task, frame['task']
            assert tuple(frame['action'].shape) == (6,) and tuple(frame['observation.state'].shape) == (6,)
            for camera in ('camera1', 'camera2'):
                rgb = frame[f'observation.images.{camera}']
                assert tuple(rgb.shape) == (3,480,640) and torch.isfinite(rgb).all()
                assert rgb.min() >= 0 and rgb.max() <= 1
                path = output / f'{camera}_{index:06d}.jpg'
                Image.fromarray((rgb*255).round().to(torch.uint8).permute(1,2,0).numpy()).save(path, quality=95)
                report['previews'].setdefault(camera, []).append(str(path))
        report.update(status='PASS', native_lerobot_readback='PASS', task=args.expected_task)
    except BaseException as exc:
        report.update(status='FAIL', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        (output / 'results.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
