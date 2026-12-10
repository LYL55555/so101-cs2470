#!/usr/bin/env python3
"""Strictly offline CPU/MPS smoke test. Never imports or connects a robot instance."""
import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import socket
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ['HF_HOME'] = str(ROOT / 'models/huggingface')
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'
# Do not silently satisfy an MPS test with unsupported operators on the CPU.
os.environ.pop('PYTORCH_ENABLE_MPS_FALLBACK', None)


def deny_network(event, args):
    if event == 'socket.connect' and args[0].family in (socket.AF_INET, socket.AF_INET6):
        raise RuntimeError(f'Offline verification attempted network access: {args[1]}')


sys.addaudithook(deny_network)

import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.motors.hiwonder import HiwonderMotorsBus
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

EXPECTED_REVISION = '5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6'
TASK = 'Pick up the cube and place it in the target area'


def git_head(path):
    return subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()


def observation():
    generator = torch.Generator().manual_seed(2470)
    return {'observation.state': torch.zeros(6), 'task': TASK, **{
        f'observation.images.camera{i}': torch.rand(3, 256, 256, generator=generator)
        for i in (1, 2, 3)
    }}


def synchronize(device):
    if device == 'mps':
        torch.mps.synchronize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/smolvla-setup/offline-results.json')
    parser.add_argument('--runs-per-device', type=int, help='Run equally many generations per device (at least 2); first run is warm-up')
    args = parser.parse_args()
    if args.runs_per_device is not None and args.runs_per_device < 2:
        parser.error('--runs-per-device must be at least 2')
    manifest = json.loads((ROOT / 'models/smolvla_manifest.json').read_text())
    assert manifest['revision'] == EXPECTED_REVISION
    for name, expected in manifest['sha256'].items():
        with (ROOT / name).open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        assert actual == expected, f'Asset checksum mismatch: {name}'
    assert torch.backends.mps.is_available(), 'Apple MPS must be available for sign-off'
    report = dict(
        git_commit=git_head(ROOT), hiwonder_commit=git_head(ROOT / 'hiwonder-SoArm-101'),
        python=platform.python_version(), macos=platform.mac_ver()[0], machine=platform.machine(),
        versions={name: importlib.metadata.version(name) for name in
                  ('lerobot', 'torch', 'torchvision', 'torchcodec', 'transformers', 'huggingface-hub')},
        checkpoint_revision=manifest['revision'], backbone_revision=manifest['backbone_revision'],
        offline=True, network_connections_blocked=True, mps_fallback=False,
        mps_available=True, cpu_threads=torch.get_num_threads(), task=TASK, runs=[],
    )
    checkpoint = ROOT / 'models/smolvla_base'
    counts = [('cpu', args.runs_per_device or 1), ('mps', args.runs_per_device or 2)]
    for device, count in counts:
        config = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True)
        config.device = device
        started = time.perf_counter()
        policy = SmolVLAPolicy.from_pretrained(
            checkpoint, config=config, local_files_only=True, strict=True,
        )
        synchronize(device)
        load_seconds = time.perf_counter() - started
        parameters = sum(p.numel() for p in policy.parameters())
        assert parameters == 450046176, parameters
        assert next(policy.parameters()).device.type == device
        report['parameters'] = parameters
        report['generation_config'] = dict(chunk_size=policy.config.chunk_size,
                                         num_steps=policy.config.num_steps)
        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=policy.config, pretrained_path=str(checkpoint),
            preprocessor_overrides={'device_processor': {'device': device}},
        )
        for index in range(count):
            policy.reset()  # Force a new action chunk rather than dequeue a cached action.
            preprocessor.reset()
            postprocessor.reset()
            torch.manual_seed(2470 + index)
            raw = observation()
            synchronize(device)
            started = time.perf_counter()
            with torch.inference_mode():
                batch = preprocessor(raw)
                synchronize(device)
                inference_started = time.perf_counter()
                action = policy.select_action(batch)
                synchronize(device)
                inference_seconds = time.perf_counter() - inference_started
                action = postprocessor(action)
            synchronize(device)
            elapsed = time.perf_counter() - started
            assert tuple(action.shape) == (1, 6), action.shape
            assert torch.isfinite(action).all().item(), action
            run = dict(device=device, iteration=index + 1, reset_before_call=True,
                       load_seconds=load_seconds, pipeline_seconds=elapsed,
                       select_action_seconds=inference_seconds, shape=list(action.shape),
                       finite=True, action=action.cpu().tolist())
            report['runs'].append(run)
            print(json.dumps(run), flush=True)
        # Check the native missing-camera path without changing any saved config.
        two_camera_batch = preprocessor({k: v for k, v in observation().items()
                                         if k != 'observation.images.camera3'})
        images, masks = policy.prepare_images(two_camera_batch)
        assert len(images) == 2 and len(masks) == 2
        report['two_camera_preparation'] = 'PASS: camera1 + camera2 accepted; camera3 omitted'
        del policy, preprocessor, postprocessor, batch, action, two_camera_batch, images, masks
        gc.collect()
        if device == 'mps':
            torch.mps.empty_cache()
    report['timing_summary'] = {}
    for device, _ in counts:
        runs = [run for run in report['runs'] if run['device'] == device]
        warm = [run['select_action_seconds'] for run in runs[1:]]
        summary = dict(first_seconds=runs[0]['select_action_seconds'], warm_runs=len(warm))
        if warm:
            summary.update(warm_mean_seconds=statistics.mean(warm),
                           warm_median_seconds=statistics.median(warm),
                           warm_min_seconds=min(warm), warm_max_seconds=max(warm))
        report['timing_summary'][device] = summary
    if all('warm_median_seconds' in summary for summary in report['timing_summary'].values()):
        report['warm_median_speedup_cpu_over_mps'] = (
            report['timing_summary']['cpu']['warm_median_seconds'] /
            report['timing_summary']['mps']['warm_median_seconds'])
    report['status'] = 'PASS'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['timing_summary']), flush=True)
    print(f'PASS: independent CPU/MPS generations; report: {args.output}', flush=True)


if __name__ == '__main__':
    main()
