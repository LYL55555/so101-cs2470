#!/usr/bin/env python3
"""Check CLI, two-camera configs and synthetic video I/O, without opening hardware."""
import json
from pathlib import Path
import subprocess
import sys

import av
import numpy as np
from torchcodec.decoders import VideoDecoder
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig
from lerobot.teleoperators.so_leader.config_so_leader import SO101LeaderConfig

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'outputs/smolvla-setup'


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report = {'commands': {}, 'video': {}}
    for command in ('lerobot-record', 'lerobot-train', 'lerobot-find-cameras', 'lerobot-teleoperate'):
        result = subprocess.run([str(Path(sys.executable).parent / command), '--help'],
                                capture_output=True, text=True)
        (OUTPUT / f'{command}-help.txt').write_text(result.stdout + result.stderr)
        assert result.returncode == 0, f'{command}: {result.stderr}'
        report['commands'][command] = 'PASS (--help only)'
    cameras = {name: OpenCVCameraConfig(index_or_path=index, width=640, height=480, fps=30)
               for name, index in [('camera1', 0), ('camera2', 1)]}
    # Configuration objects only: do not instantiate a robot, camera or motor bus.
    follower = SO101FollowerConfig(port='NOT_CONNECTED', cameras=cameras)
    leader = SO101LeaderConfig(port='NOT_CONNECTED')
    assert follower.motor_model == leader.motor_model == 'hx30hm'
    assert len(follower.cameras) == 2
    report['two_camera_config'] = 'PASS: camera1=Fixed, camera2=Wrist; indices are examples'
    report['motor_driver'] = 'PASS: existing default hx30hm preserved'
    for name in ('fixed', 'wrist'):
        path = OUTPUT / f'synthetic-{name}.mp4'
        with av.open(str(path), mode='w') as container:
            stream = container.add_stream('libx264', rate=30)
            stream.width = stream.height = 256
            stream.pix_fmt = 'yuv420p'
            for index in range(8):
                pixels = np.full((256, 256, 3), index * 24, dtype=np.uint8)
                frame = av.VideoFrame.from_ndarray(pixels, format='rgb24')
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        decoder = VideoDecoder(str(path), device='cpu')
        assert len(decoder) == 8
        assert tuple(decoder[0].shape) == (3, 256, 256)
        report['video'][name] = 'PASS: PyAV H.264 encode -> TorchCodec decode, 8 frames'
    report['hardware_opened'] = False
    report['status'] = 'PASS'
    (OUTPUT / 'tools-results.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
