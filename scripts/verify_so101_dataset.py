#!/usr/bin/env python3
"""Capture a torque-off diagnostic episode, then test local dataset/model loading.

Every motor packet is restricted to ping/read. Action is Goal_Position readback,
NOT a demonstration label. Never train on this diagnostic dataset.
"""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('HF_LEROBOT_CALIBRATION', str(Path.home() / '.cache/huggingface/lerobot/calibration'))
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import numpy as np
import torch
from lerobot.cameras.configs import Cv2Backends
from lerobot.cameras.opencv.camera_opencv import OpenCVCamera
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig
from lerobot.robots.so_follower.so_follower import SOFollower
from lerobot.teleoperators.so_leader.config_so_leader import SO101LeaderConfig
from lerobot.teleoperators.so_leader.so_leader import SOLeader
from lerobot.utils.constants import HF_LEROBOT_CALIBRATION
from macos_camera_devices import camera_devices, resolve_camera_bindings
from verify_so101_teleop import NAMES, packet_guard, port_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=int, default=120)
    parser.add_argument('--model-check', action='store_true')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    if args.frames < 60:
        parser.error('At least 60 frames are required for action chunk validation')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = args.output_dir or ROOT / 'outputs/dataset-validation' / stamp
    output.mkdir(parents=True)
    dataset_root = ROOT / 'datasets' / f'diagnostic-{stamp}'
    cfg = json.loads(Path(os.environ.get('SO101_CAMERA_CONFIG', ROOT / 'configs/so101_cameras_macos.json')).read_text())
    fps = cfg['recording_fps']
    names = [f'{n}.pos' for n in NAMES]
    features = {
        'observation.state': {'dtype': 'float32', 'shape': (6,), 'names': names},
        'action': {'dtype': 'float32', 'shape': (6,), 'names': names},
        **{f'observation.images.{key}': {'dtype': 'video', 'shape': (cfg['height'], cfg['width'], 3),
            'names': ['height', 'width', 'channels']} for key in cfg['cameras']},
    }
    report = {'status': 'IN_PROGRESS', 'dataset_root': str(dataset_root), 'fps': fps,
              'diagnostic_only_do_not_train': True, 'motor_writes_allowed': False,
              'action_source': 'live Goal_Position readback with torque disabled; not a demonstration',
              'camera_config': cfg}
    arms, cameras, dataset = {}, {}, None
    times, arrivals = [], []
    try:
        arms['follower'] = SOFollower(SO101FollowerConfig(
            port=port_for('follower'), id='follower',
            calibration_dir=HF_LEROBOT_CALIBRATION / 'robots/so_follower'))
        arms['leader'] = SOLeader(SO101LeaderConfig(
            port=port_for('leader'), id='leader',
            calibration_dir=HF_LEROBOT_CALIBRATION / 'teleoperators/so_leader'))
        for role, arm in arms.items():
            packet_guard(arm.bus, allow_motion=False)
            arm.bus.connect()
            assert arm.bus.read_calibration() == arm.calibration, role
            assert all(arm.bus.read('Torque_Enable', n, normalize=False) == 0 for n in NAMES), role
        report['calibration_matches_hardware'] = {role: True for role in arms}
        devices = resolve_camera_bindings(cfg['cameras'], camera_devices())
        report['resolved_devices'] = {}
        for key, settings in cfg['cameras'].items():
            device = devices[key]
            report['resolved_devices'][key] = device
            camera = OpenCVCamera(OpenCVCameraConfig(
                index_or_path=device['index'], width=cfg['width'], height=cfg['height'],
                fps=cfg['fps'], backend=Cv2Backends.AVFOUNDATION, warmup_s=1))
            cameras[key] = camera
            camera.connect()
        dataset = LeRobotDataset.create(
            repo_id=f'local/diagnostic-{stamp}', root=dataset_root, fps=fps, features=features,
            robot_type='so101_follower', use_videos=True, image_writer_threads=4,
            video_backend='torchcodec', vcodec='h264')
        start = time.perf_counter()
        for index in range(args.frames):
            time.sleep(max(0, start + index / fps - time.perf_counter()))
            frame = {}
            pair = []
            for key, camera in cameras.items():
                # Snapshot RGB and timestamp together; insist on a fresh frame.
                camera.async_read(timeout_ms=1000)
                with camera.frame_lock:
                    frame[f'observation.images.{key}'] = camera.latest_frame.copy()
                    pair.append(camera.latest_timestamp)
            pose = arms['follower'].bus.sync_read('Present_Position')
            goal = arms['follower'].bus.sync_read('Goal_Position')
            frame['observation.state'] = np.asarray([pose[n] for n in NAMES], dtype=np.float32)
            frame['action'] = np.asarray([goal[n] for n in NAMES], dtype=np.float32)
            frame['task'] = 'Stationary acceptance diagnostic. Do not use for training.'
            dataset.add_frame(frame)
            times.append(time.perf_counter())
            arrivals.append(pair)
        report['final_torque'] = {role: {n: arm.bus.read('Torque_Enable', n, normalize=False)
                                              for n in NAMES} for role, arm in arms.items()}
        assert all(v == 0 for arm in report['final_torque'].values() for v in arm.values())
        for cam in cameras.values():
            cam.disconnect()
        cameras.clear()
        for arm in arms.values():
            arm.bus.disconnect(disable_torque=False)
        host_intervals = np.diff(times)
        camera_times = np.asarray(arrivals)
        measured = (len(times) - 1) / (times[-1] - times[0])
        report['capture'] = {'frames': len(times), 'measured_loop_fps': measured,
            'loop_interval_p95_ms': float(np.percentile(host_intervals, 95) * 1000),
            'maximum_loop_gap_ms': float(max(host_intervals) * 1000),
            'host_camera_skew_p95_ms': float(np.percentile(abs(camera_times[:,0]-camera_times[:,1]),95)*1000),
            'distinct_frame_timestamps': [len(set(camera_times[:,i])) for i in range(2)]}
        np.savez(output / 'host-timestamps.npz', loop=np.asarray(times), cameras=camera_times)
        assert abs(measured / fps - 1) < .03, report['capture']
        assert all(len(set(camera_times[:,i])) == args.frames for i in range(2))
        dataset.save_episode(parallel_encoding=False)
        dataset.finalize()
        dataset = None
        loaded = LeRobotDataset(repo_id=f'local/diagnostic-{stamp}', root=dataset_root,
                                video_backend='torchcodec', delta_timestamps={'action': [i/fps for i in range(50)]})
        assert len(loaded) == args.frames
        for index in (0, args.frames // 2, args.frames - 1):
            item = loaded[index]
            assert item['observation.state'].shape == (6,)
            assert item['action'].shape == (50, 6)
            assert torch.isfinite(item['action']).all()
            assert abs(item['timestamp'].item() - index / fps) < 1e-4
            for key in cfg['cameras']:
                image = item[f'observation.images.{key}']
                assert image.shape == (3, cfg['height'], cfg['width'])
                assert torch.isfinite(image).all() and image.min() >= 0 and image.max() <= 1
        report['dataset_readback'] = {'status': 'PASS', 'frames': len(loaded), 'episodes': loaded.num_episodes,
                                      'state_shape': [6], 'action_chunk_shape': [50, 6],
                                      'image_shape': [3, cfg['height'], cfg['width']], 'decoder': 'torchcodec'}
        if args.model_check:
            from lerobot.configs.policies import PreTrainedConfig
            from lerobot.policies.factory import make_pre_post_processors
            from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
            checkpoint = ROOT / 'models/smolvla_base'
            config = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True)
            config.device = 'mps'
            policy = SmolVLAPolicy.from_pretrained(checkpoint, config=config, local_files_only=True, strict=True)
            pre, post = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=str(checkpoint),
                       preprocessor_overrides={'device_processor': {'device': 'mps'}})
            raw = next(iter(torch.utils.data.DataLoader(loaded, batch_size=1, shuffle=False)))
            batch = pre(raw)
            with torch.inference_mode():
                loss, info = policy.forward(batch)
                assert torch.isfinite(loss).all()
                policy.reset()
                action = post(policy.select_action(batch))
                torch.mps.synchronize()
                assert action.shape == (1, 6) and torch.isfinite(action).all()
            report['two_real_camera_model_check'] = {'status': 'PASS', 'device': 'mps',
                 'training_forward_loss': loss.item(), 'action': action.cpu().tolist(), 'shape': [1,6],
                 'weight_updates': 0, 'third_camera_omitted': True,
                 'normalization': 'base checkpoint statistics; future fine-tuning must use demonstration dataset statistics'}
        report['status'] = 'PASS'
    except BaseException as exc:
        report['status'] = 'FAIL'
        report['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        for camera in cameras.values():
            if camera.is_connected or camera.thread is not None:
                camera.disconnect()
        for arm in arms.values():
            if arm.bus.is_connected:
                arm.bus.disconnect(disable_torque=False)
        if dataset is not None:
            dataset.finalize()
        (output / 'results.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
