#!/usr/bin/env python3
"""Offline input ablations from a read-only live snapshot. Opens no hardware."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
for key in ('HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE', 'TRANSFORMERS_OFFLINE'):
    os.environ[key] = '1'

import numpy as np
from PIL import Image
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from lerobot.motors.hiwonder import HiwonderMotorsBus
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from smolvla_runtime import NAMES, load_dataset_stats, make_bound_processors, apply_gripper_contact_floor, load_gripper_contact
from verify_so101_teleop import bound_follower_action


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live-run', type=Path, required=True)
    parser.add_argument('--stats-dataset', type=Path, required=True)
    parser.add_argument('--seeds', type=int, default=3)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error('seeds must be positive')
    live = json.loads((args.live_run / 'report.json').read_text())
    if live.get('execute') or live['status'] != 'PASS_READ_ONLY':
        raise ValueError('Use a completed read-only capture')
    first = json.loads((args.live_run / 'actions.jsonl').read_text().splitlines()[0])
    out = ROOT / 'outputs/policy-tests' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-input-comparison')
    out.mkdir()
    report = {'status': 'IN_PROGRESS', 'hardware_opened': False, 'live_run': str(args.live_run),
              'task': live['task'], 'task_success_evaluated': False, 'cases': {}}
    try:
        config = PreTrainedConfig.from_pretrained(live['checkpoint'], local_files_only=True)
        config.device = 'mps'
        stats, provenance = load_dataset_stats(args.stats_dataset)
        report['normalization'] = provenance
        info = json.loads((args.stats_dataset / 'meta/info.json').read_text())
        dataset = LeRobotDataset(f'local/{args.stats_dataset.name}', root=args.stats_dataset,
            video_backend='torchcodec', delta_timestamps={'action': [i / info['fps'] for i in range(config.chunk_size)]})
        reference = dataset[0]
        live_images, demo_images = {}, {}
        for key in ('camera1', 'camera2'):
            image = np.asarray(Image.open(args.live_run / f'first-observation-{key}.jpg').convert('RGB')).copy()
            live_images[f'observation.images.{key}'] = torch.from_numpy(image).permute(2, 0, 1).float() / 255
            demo_images[f'observation.images.{key}'] = reference[f'observation.images.{key}']
            pixels = (demo_images[f'observation.images.{key}'].permute(1, 2, 0).numpy() * 255).clip(0, 255).astype('uint8')
            Image.fromarray(pixels).save(out / f'demo-start-{key}.jpg')
        live_state = torch.tensor([first['state'][n] for n in NAMES], dtype=torch.float32)
        demo_state = reference['observation.state']
        cases = {
            'A_live_images_live_state': {'observation.state': live_state, **live_images},
            'B_live_images_demo_start_state_COUNTERFACTUAL': {'observation.state': demo_state, **live_images},
            'C_demo_start_images_demo_start_state': {'observation.state': demo_state, **demo_images},
        }
        report['counterfactual_limit'] = 'B pairs live images with a different measured pose solely to isolate state sensitivity; it is not a physically consistent robot observation.'
        # Construct the real conversion implementation without connecting a port.
        bus = HiwonderMotorsBus('NOT_CONNECTED',
            {n: Motor(i, 'hx30hm', MotorNormMode.RANGE_0_100 if n == 'gripper' else MotorNormMode.DEGREES)
             for i, n in enumerate(NAMES, 1)},
            calibration={n: MotorCalibration(**live['calibration'][n]) for n in NAMES})
        def deny_io(*args, **kwargs):
            raise RuntimeError('Offline comparison forbids motor I/O')
        bus.port_handler.writePort = deny_io
        contact = load_gripper_contact(ROOT / 'outputs/policy-tests/gripper-contact-reference.json', bus)
        policy = SmolVLAPolicy.from_pretrained(live['checkpoint'], config=config, local_files_only=True, strict=True).eval()
        pre, post = make_bound_processors(config, live['checkpoint'], stats, 'mps')
        truth = reference['action']
        for name, raw_case in cases.items():
            case_report = {'raw_state': raw_case['observation.state'].tolist(), 'runs': []}
            report['cases'][name] = case_report
            for seed in range(2470, 2470 + args.seeds):
                policy.reset()
                pre.reset()
                post.reset()
                raw = {key: value.clone() for key, value in raw_case.items()}
                raw['task'] = live['task']
                batch = pre(raw)
                case_report['normalized_state'] = batch['observation.state'].cpu().tolist()
                noise = torch.randn((1, config.chunk_size, config.max_action_dim),
                                    generator=torch.Generator().manual_seed(seed)).to('mps')
                torch.mps.synchronize()
                started = time.perf_counter()
                with torch.inference_mode():
                    predicted = post(policy.predict_action_chunk(batch, noise=noise.clone()))
                torch.mps.synchronize()
                assert predicted.shape == (1, config.chunk_size, 6) and torch.isfinite(predicted).all()
                generation_seconds = time.perf_counter() - started
                actions = predicted[0].cpu()
                rows, clipped, body_clipped, grip_clipped, per_joint = [], 0, 0, 0, dict.fromkeys(NAMES, 0)
                for values in actions.tolist():
                    requested = {f'{n}.pos': value for n, value in zip(NAMES, values)}
                    bounded, limits = bound_follower_action(bus, requested)
                    bounded, grip_limit = apply_gripper_contact_floor(bus, bounded, contact)
                    if grip_limit:
                        limits['gripper'] = grip_limit
                    clipped += bool(limits)
                    body_clipped += any(joint != 'gripper' for joint in limits)
                    grip_clipped += 'gripper' in limits
                    for joint in limits:
                        per_joint[joint] += 1
                    rows.append({'requested': requested, 'bounded': bounded, 'limits': limits})
                record = {'seed': seed, 'chunk_steps': config.chunk_size,
                    'chunk_generation_seconds': generation_seconds,
                    'bounded_steps': clipped, 'bounded_steps_by_joint': per_joint,
                    'body_only_bounded_steps': body_clipped, 'gripper_bounded_steps': grip_clipped,
                    'first_target_minus_input_state': (actions[0] - raw_case['observation.state']).tolist()}
                if name.startswith('C_'):
                    record['recorded_action_mae_per_joint'] = (actions - truth).abs().mean(0).tolist()
                    record['recorded_action_normalized_mse'] = ((actions - truth) / torch.tensor(stats['action']['std'])).square().mean().item()
                case_report['runs'].append(record)
                (out / f'{name}-seed{seed}.json').write_text(json.dumps(rows, indent=2) + '\n')
            case_report['bounded_fraction'] = sum(r['bounded_steps'] for r in case_report['runs']) / (args.seeds * config.chunk_size)
            case_report['body_only_bounded_fraction'] = sum(r['body_only_bounded_steps'] for r in case_report['runs']) / (args.seeds * config.chunk_size)
            case_report['gripper_bounded_fraction'] = sum(r['gripper_bounded_steps'] for r in case_report['runs']) / (args.seeds * config.chunk_size)
            print(name, 'bounded_fraction', case_report['bounded_fraction'], flush=True)
        report['status'] = 'PASS_OFFLINE_COMPARISON_ONLY'
    except BaseException as exc:
        report['status'] = 'FAIL'
        report['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        print(f'{report["status"]}: {out / "report.json"}', flush=True)


if __name__ == '__main__':
    main()
