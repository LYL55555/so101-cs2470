#!/usr/bin/env python3
"""Read-only live-camera SmolVLA loops; NEVER sends actions to the robot."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('HF_LEROBOT_CALIBRATION', str(Path.home() / '.cache/huggingface/lerobot/calibration'))
for key in ('HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE', 'TRANSFORMERS_OFFLINE'):
    os.environ[key] = '1'

import numpy as np
import torch
from safetensors.torch import load_file
from lerobot.cameras.configs import Cv2Backends
from lerobot.cameras.opencv.camera_opencv import OpenCVCamera
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig
from lerobot.robots.so_follower.so_follower import SOFollower
from lerobot.utils.constants import HF_LEROBOT_CALIBRATION
from macos_camera_devices import camera_devices, resolve_camera_bindings
from check_setup import validate_camera_config
from verify_so101_teleop import NAMES, packet_guard, port_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True)
    parser.add_argument('--loops', type=int, default=3)
    parser.add_argument('--steps', type=int, default=55)
    args = parser.parse_args()
    if args.loops < 1 or args.steps < 1:
        parser.error('loops and steps must be positive')
    out = ROOT / 'outputs/policy-tests' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + f'-{os.getpid()}')
    out.mkdir(parents=True)
    print(f'READ ONLY: no robot movement. Results: {out}', flush=True)
    report = {'status': 'IN_PROGRESS', 'motor_writes_allowed': False, 'task': args.task,
              'task_completion': 'NOT_TESTED_NO_ACTUATION', 'runs': []}
    arm, cameras = None, {}
    try:
        checkpoint = ROOT / 'models/smolvla_base'
        state = load_file(str(checkpoint / 'policy_postprocessor_step_0_unnormalizer_processor.safetensors'))
        report['saved_action_stat_keys'] = list(state)
        report['physical_action_mapping'] = 'UNVERIFIED: saved SO100 statistics do not directly map to current action keys'
        config = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True)
        config.device = 'mps'
        assert torch.backends.mps.is_available()
        policy = SmolVLAPolicy.from_pretrained(checkpoint, config=config, local_files_only=True, strict=True).eval()
        assert sum(p.numel() for p in policy.parameters()) == 450046176
        pre, post = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=str(checkpoint),
            preprocessor_overrides={'device_processor': {'device': 'mps'}})
        cfg = json.loads(Path(os.environ.get('SO101_CAMERA_CONFIG', ROOT / 'configs/so101_cameras_macos.json')).read_text())
        validate_camera_config(cfg)
        arm = SOFollower(SO101FollowerConfig(port=port_for('follower'), id='follower',
            calibration_dir=HF_LEROBOT_CALIBRATION / 'robots/so_follower'))
        packet_guard(arm.bus, allow_motion=False)
        arm.bus.connect()  # Do not call arm.connect(): it configures/enables motors.
        assert arm.bus.read_calibration() == arm.calibration, 'Calibration mismatch'

        def check_motors():
            values = {n: arm.bus.read('Torque_Enable', n, normalize=False) for n in NAMES}
            assert all(v == 0 for v in values.values()), 'Stop active control before running this test'
            assert all(arm.bus.read('Operating_Mode', n, normalize=False) == 0 for n in NAMES)
            return values

        report['initial_torque'] = check_motors()
        devices = resolve_camera_bindings(cfg['cameras'], camera_devices())
        report['cameras'] = {}
        for key, binding in cfg['cameras'].items():
            device = devices[key]
            report['cameras'][key] = device
            camera = OpenCVCamera(OpenCVCameraConfig(index_or_path=device['index'],
                width=cfg['width'], height=cfg['height'], fps=cfg['fps'],
                backend=Cv2Backends.AVFOUNDATION, warmup_s=1))
            cameras[key] = camera
            camera.connect()
        with (out / 'actions.jsonl').open('w') as stream, torch.inference_mode():
            for loop in range(args.loops):
                policy.reset()
                pre.reset()
                post.reset()
                times, actions = [], []
                for step in range(args.steps):
                    started = time.perf_counter()
                    pose = arm.bus.sync_read('Present_Position')
                    raw = {'observation.state': torch.tensor([pose[n] for n in NAMES], dtype=torch.float32),
                           'task': args.task}
                    for key, camera in cameras.items():
                        image = camera.async_read(timeout_ms=1000).copy()
                        raw[f'observation.images.{key}'] = torch.from_numpy(image).permute(2, 0, 1).float() / 255
                    batch = pre(raw)
                    torch.mps.synchronize()
                    t = time.perf_counter()
                    action = post(policy.select_action(batch))
                    torch.mps.synchronize()
                    elapsed = time.perf_counter() - t
                    assert action.shape == (1, 6) and torch.isfinite(action).all()
                    values = action.cpu().tolist()[0]
                    stream.write(json.dumps({'loop': loop + 1, 'step': step + 1,
                        'state': [pose[n] for n in NAMES], 'proposed_action': values,
                        'inference_seconds': elapsed, 'sent_to_robot': False}) + '\n')
                    times.append(elapsed)
                    actions.append(values)
                    time.sleep(max(0, 1 / cfg['recording_fps'] - (time.perf_counter() - started)))
                result = {'loop': loop + 1, 'steps': len(actions), 'reset_before_loop': True,
                    'fresh_chunk_generation_steps': list(range(1, args.steps + 1, policy.config.n_action_steps)),
                    'first_action_seconds': times[0], 'maximum_inference_seconds': max(times),
                    'action_min_per_joint': np.min(actions, axis=0).tolist(),
                    'action_max_per_joint': np.max(actions, axis=0).tolist(), 'finite_shape_1x6': True}
                report['runs'].append(result)
                stream.flush()
                print(json.dumps(result), flush=True)
        report['final_torque'] = check_motors()
        report['status'] = 'PASS_READ_ONLY_INFERENCE'
    except BaseException as exc:
        report['status'] = 'FAIL'
        report['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        try:
            for camera in cameras.values():
                if camera.is_connected or camera.thread is not None:
                    camera.disconnect()
            if arm is not None and arm.bus.is_connected:
                arm.bus.disconnect(disable_torque=False)
        finally:
            (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
            print(f'{report["status"]}: {out / "report.json"}', flush=True)


if __name__ == '__main__':
    main()
