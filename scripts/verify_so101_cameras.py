#!/usr/bin/env python3
"""Capture two real USB streams using the pinned Hiwonder camera driver.

No robot connection or motor commands. Saves raw RGB arrays, previews, and
software arrival timestamps for dataset round-trip validation.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image
from lerobot.cameras.configs import Cv2Backends
from lerobot.cameras.opencv.camera_opencv import OpenCVCamera
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from macos_camera_devices import camera_devices, resolve_camera_bindings

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(os.environ.get('SO101_CAMERA_CONFIG', ROOT / 'configs/so101_cameras_macos.json')))
    parser.add_argument('--frames', type=int, default=300)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    devices = camera_devices()
    resolved = resolve_camera_bindings(config['cameras'], devices)
    selected = []
    for name, settings in config['cameras'].items():
        selected.append({'observation_key': name, **settings, **resolved[name]})
    args.indices = [d['index'] for d in selected]
    if len(selected) != 2 or args.indices[0] == args.indices[1] or args.frames < 60:
        parser.error('Need two distinct camera indices and at least 60 frames')
    output = args.output or ROOT / 'outputs/camera-validation' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output.mkdir(parents=True, exist_ok=False)
    inventory = json.loads(subprocess.check_output(['system_profiler', 'SPCameraDataType', '-json'], text=True))
    (output / 'inventory.json').write_text(json.dumps(inventory, ensure_ascii=False, indent=2) + '\n')
    cameras = []
    buffers = []
    timestamps = []
    hashes = [set(), set()]
    report = {'status': 'IN_PROGRESS', 'indices': args.indices, 'requested_fps': 30,
              'verified_camera_roles': selected, 'in_process_device_enumeration': devices,
              'resolution': [640, 480], 'frames': args.frames, 'robot_connected': False,
              'timestamp_kind': 'software host frame-arrival, not hardware-trigger synchronization'}
    try:
        for index in args.indices:
            camera = OpenCVCamera(OpenCVCameraConfig(
                index_or_path=index, width=640, height=480, fps=30,
                backend=Cv2Backends.AVFOUNDATION, warmup_s=1,
            ))
            cameras.append(camera)
            camera.connect()
            buffers.append(np.lib.format.open_memmap(output / f'camera_{index}.npy', mode='w+',
                                                     dtype=np.uint8, shape=(args.frames, 480, 640, 3)))
        print(f'Two USB streams open; capturing {args.frames} frame pairs. Output: {output}', flush=True)
        started = time.perf_counter()
        for frame_index in range(args.frames):
            pair_times = []
            for camera_number, camera in enumerate(cameras):
                image = camera.async_read(timeout_ms=1000)
                with camera.frame_lock:
                    arrival = camera.latest_timestamp
                assert image.shape == (480, 640, 3) and image.dtype == np.uint8
                buffers[camera_number][frame_index] = image
                pair_times.append(arrival)
                hashes[camera_number].add(hashlib.sha256(image[::16, ::16].tobytes()).hexdigest())
                if frame_index in (0, args.frames - 1):
                    Image.fromarray(image).save(output / f'camera_{args.indices[camera_number]}_{frame_index:04d}.jpg')
            timestamps.append(pair_times)
        elapsed = time.perf_counter() - started
        arrival = np.asarray(timestamps)
        report['elapsed_seconds'] = elapsed
        report['pair_loop_fps'] = args.frames / elapsed
        report['streams'] = {}
        failures = []
        for i, index in enumerate(args.indices):
            intervals = np.diff(arrival[:, i])
            assert np.all(intervals > 0), f'Camera {index}: repeated or reversed frame timestamp'
            fps = (args.frames - 1) / (arrival[-1, i] - arrival[0, i])
            report['streams'][str(index)] = {
                'observed_fps': float(fps), 'interval_p95_ms': float(np.percentile(intervals, 95) * 1000),
                'maximum_gap_ms': float(np.max(intervals) * 1000), 'unique_downsampled_frames': len(hashes[i]),
                'rgb_array': str(output / f'camera_{index}.npy'), 'preview': str(output / f'camera_{index}_0000.jpg'),
            }
            if fps < 27:
                failures.append(f'Camera {index}: insufficient measured FPS {fps}')
            if len(hashes[i]) <= 1:
                failures.append(f'Camera {index}: apparently frozen image')
        skew = np.abs(arrival[:, 0] - arrival[:, 1]) * 1000
        report['host_timestamp_pair_skew_ms'] = {
            'median': float(np.median(skew)), 'p95': float(np.percentile(skew, 95)), 'max': float(np.max(skew)),
        }
        np.save(output / 'arrival_timestamps.npy', arrival)
        if failures:
            raise RuntimeError('; '.join(failures))
        report['status'] = 'PASS'
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    except BaseException as exc:
        report['status'] = 'FAIL'
        report['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        for buffer in buffers:
            buffer.flush()
        for camera in cameras:
            if camera.is_connected or camera.thread is not None:
                camera.disconnect()
        (output / 'results.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
