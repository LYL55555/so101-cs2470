#!/usr/bin/env python3
"""Compare demonstration fit with fixed sampling noise. No hardware; not a generalization test."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

for key in ('HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE', 'TRANSFORMERS_OFFLINE'):
    os.environ[key] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.feature_utils import dataset_to_policy_features
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.processor.normalize_processor import NormalizerProcessorStep
from safetensors import safe_open
from smolvla_runtime import (NAMES, load_dataset_stats, make_bound_processors, sampling_noise,
                            load_gripper_contact, apply_gripper_contact_floor, validate_training_contract)
from verify_so101_teleop import bound_follower_action


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, type=Path)
    parser.add_argument('--base', type=Path, default=Path('models/smolvla_base'))
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seed', type=int, default=2470)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a new report path.')
    if not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable')
    dataset_root = args.dataset.resolve()
    stats, provenance = load_dataset_stats(dataset_root)
    meta = LeRobotDatasetMetadata(f'local/{dataset_root.name}', root=dataset_root)
    features = dataset_to_policy_features(meta.features)
    report = {'dataset': provenance, 'scope': 'training-episode fit diagnostic; no held-out episodes',
              'robot_access': False, 'generalization_validated': False, 'task_success_verified': False,
              'seed': args.seed, 'models': {}}
    indices = []
    for begin, end in zip(meta.episodes['dataset_from_index'], meta.episodes['dataset_to_index']):
        begin, end = int(begin), int(end)
        last = max(begin, end - 51)
        indices.extend(sorted({begin + (last - begin) * k // 4 for k in range(5)}))
    report['frames'] = indices
    dataset = LeRobotDataset(f'local/{dataset_root.name}', root=dataset_root, video_backend='torchcodec',
                            delta_timestamps={'action': [i / meta.fps for i in range(50)]})
    scale = torch.tensor(stats['action']['std'])
    contract = validate_training_contract(args.checkpoint, dataset_root, 'dataset', False, meta.fps)
    virtual_bus, contact = None, None
    if contract and contract.get('calibration_snapshot'):
        from lerobot.motors import Motor, MotorCalibration, MotorNormMode
        from lerobot.motors.hiwonder import HiwonderMotorsBus
        motors = {name: Motor(i, 'hx30hm', MotorNormMode.RANGE_0_100 if name == 'gripper'
                              else MotorNormMode.DEGREES) for i, name in enumerate(NAMES, 1)}
        calibration = {name: MotorCalibration(**value) for name, value in contract['calibration_snapshot'].items()}
        # Construction only: never connect/open this fictional port.
        virtual_bus = HiwonderMotorsBus(port='/not-opened-offline-evaluation', motors=motors, calibration=calibration)
        contact_path = Path(__file__).resolve().parents[1] / 'outputs/policy-tests/gripper-contact-reference.json'
        if contact_path.exists():
            contact = load_gripper_contact(contact_path, virtual_bus)
    forecasts = {'frames': np.array(indices)}
    for name, path in (('base_with_target_stats', args.base), ('fine_tuned', args.checkpoint)):
        cfg = PreTrainedConfig.from_pretrained(path.resolve(), local_files_only=True)
        cfg.device = 'mps'
        cfg.n_action_steps = cfg.chunk_size
        cfg.input_features = {k: v for k, v in features.items() if v.type != FeatureType.ACTION}
        cfg.output_features = {k: v for k, v in features.items() if v.type == FeatureType.ACTION}
        policy = SmolVLAPolicy.from_pretrained(path.resolve(), config=cfg,
                                              local_files_only=True, strict=True).eval()
        tensor_count = None
        if name == 'fine_tuned':
            # Strict loading checks names/shapes; also catch silent dtype casts
            # or changed values in the retained fine-tuned weights.
            state = policy.state_dict()
            with safe_open(str(path / 'model.safetensors'), framework='pt', device='cpu') as saved:
                keys = list(saved.keys())
                for key in keys:
                    source = saved.get_tensor(key)
                    loaded = state[key].detach().cpu()
                    if source.dtype != loaded.dtype or not torch.equal(source, loaded):
                        raise RuntimeError(f'Checkpoint tensor did not reload exactly: {key} ({source.dtype} -> {loaded.dtype})')
                tensor_count = len(keys)
        if name == 'base_with_target_stats':
            pre, post = make_bound_processors(cfg, path, stats, 'mps')
        else:
            # Load the saved processors without replacing their normalization statistics.
            pre, post = make_pre_post_processors(
                policy_cfg=cfg, pretrained_path=str(path.resolve()),
                preprocessor_overrides={'device_processor': {'device': 'mps'}})
            norm = next(s for s in pre.steps if isinstance(s, NormalizerProcessorStep))
            for key in ('observation.state', 'action'):
                for stat in ('mean', 'std'):
                    assert torch.allclose(torch.as_tensor(norm.stats[key][stat]).cpu(),
                                          torch.tensor(stats[key][stat]), atol=1e-5)
            probe = torch.zeros((1, 6), device='mps')
            assert torch.allclose(post(probe), torch.tensor(stats['action']['mean']).unsqueeze(0))
        rows, errors, baselines, flow_losses, chunks, labels = [], [], [], [], [], []
        for index in indices:
            policy.reset(); pre.reset(); post.reset()
            item = dataset[index]
            target = item['action'].unsqueeze(0)
            raw = next(iter(torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, [index]), batch_size=1)))
            batch = pre(raw)
            noise = sampling_noise(cfg.chunk_size, cfg.max_action_dim, args.seed, 'mps')
            torch.mps.synchronize()
            start = time.perf_counter()
            with torch.inference_mode():
                loss, _ = policy.forward(batch, noise=noise.clone(), time=torch.tensor([0.5], device='mps'))
                normalized = torch.stack([policy.select_action(batch, noise=noise.clone())
                                          for _ in range(cfg.chunk_size)], dim=1)
                predicted = post(normalized).cpu()
            torch.mps.synchronize()
            seconds = time.perf_counter() - start
            assert predicted.shape == (1, 50, 6) and torch.isfinite(predicted).all()
            assert torch.isfinite(loss)
            error = predicted - target
            persistence = item['observation.state'].view(1, 1, 6) - target
            errors.append(error); baselines.append(persistence); flow_losses.append(loss.item())
            chunks.append(predicted); labels.append(target)
            rows.append({'frame': index, 'seconds': seconds, 'flow_loss': loss.item(),
                         'first_action_shape': [1, 6],
                         'gripper_first_predicted_percent': predicted[0, 0, 5].item(),
                         'gripper_first_label_percent': target[0, 0, 5].item(),
                         'per_joint_mae': error.abs().mean((0, 1)).tolist()})
        errors = torch.cat(errors); baselines = torch.cat(baselines)
        forecasts[name] = torch.cat(chunks).numpy()
        forecasts['labels'] = torch.cat(labels).numpy()
        bounds = None
        if virtual_bus is not None:
            corrected, hits, contact_hits = [], [], 0
            for values in torch.cat(chunks).reshape(-1, 6).tolist():
                requested = {f'{n}.pos': value for n, value in zip(NAMES, values)}
                bounded, limits = bound_follower_action(virtual_bus, requested)
                hits.append([n in limits for n in NAMES])
                if contact is not None:
                    bounded, contact_limit = apply_gripper_contact_floor(virtual_bus, bounded, contact)
                    contact_hits += bool(contact_limit)
                corrected.append([bounded[f'{n}.pos'] - requested[f'{n}.pos'] for n in NAMES])
            hits = np.array(hits); corrections = np.abs(np.array(corrected))
            bounds = {'hardware_access': False, 'port_opened': False, 'action_targets_checked': len(hits),
                      'body_calibration_bounded_steps': int(hits[:, :5].any(1).sum()),
                      'gripper_calibration_bounded_steps': int(hits[:, 5].sum()),
                      'gripper_contact_floor_steps': contact_hits,
                      'maximum_adjustment_by_joint_native_units': corrections.max(0).tolist(),
                      'limitation': 'Pure target validation; no collision, force, arrival, or task-success validation.'}
        report['models'][name] = {
            'checkpoint': str(path.resolve()), 'parameters': sum(p.numel() for p in policy.parameters()),
            'flow_loss_fixed_noise_time': sum(flow_losses) / len(flow_losses),
            'normalized_chunk_rmse': ((errors / scale).square().mean().sqrt().item()),
            'persistence_normalized_chunk_rmse': ((baselines / scale).square().mean().sqrt().item()),
            'per_joint_mae': errors.abs().mean((0, 1)).tolist(), 'samples': rows,
            'checkpoint_tensors_exact_after_reload': tensor_count,
            'saved_processors_reload_passed': name == 'fine_tuned', 'all_finite': True}
        report['models'][name]['offline_bounds_rehearsal'] = bounds
        del policy, pre, post
        torch.mps.empty_cache()
    before, after = report['models']['base_with_target_stats'], report['models']['fine_tuned']
    report['normalized_rmse_reduction_fraction'] = 1 - after['normalized_chunk_rmse'] / before['normalized_chunk_rmse']
    report['flow_loss_reduction_fraction'] = 1 - after['flow_loss_fixed_noise_time'] / before['flow_loss_fixed_noise_time']
    report['status'] = 'PASS_OFFLINE_ONLY'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output.with_suffix('.npz'), **forecasts)
    report['forecast_arrays'] = str(args.output.with_suffix('.npz'))
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'models'}, indent=2))
    for name, result in report['models'].items():
        print(name, json.dumps({k: v for k, v in result.items() if k != 'samples'}), flush=True)


if __name__ == '__main__':
    main()
