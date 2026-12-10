#!/usr/bin/env python3
"""Frozen-weight, hardware-free coordinate/statistics/camera-order diagnostics.

Candidate legacy frames are hypotheses, NOT physical calibrations. This script
never exports a live-control profile or modifies checkpoint/calibration files.
"""
import argparse
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for key in ('HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE', 'TRANSFORMERS_OFFLINE'):
    os.environ[key] = '1'

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from smolvla_runtime import NAMES, load_dataset_stats, make_bound_processors


def source_stats(tensors, bank):
    return {feature: {stat: tensors[f'{prefix}.{bank}_buffer_{suffix}.{stat}'] for stat in ('mean', 'std')}
            for feature, prefix, suffix in (
                ('observation.state', 'normalize_inputs', 'observation_state'),
                ('action', 'unnormalize_outputs', 'action'))}


def future_actions(actions, start, count, dataset_fps, policy_fps):
    positions = start + np.arange(count) * dataset_fps / policy_fps
    return np.stack([np.interp(positions, np.arange(len(actions)), actions[:, j]) for j in range(6)], axis=-1)


def fit_output_affine(prediction, target):
    """Diagnostic regression only; fitted output maps do not validate input frames."""
    scale, offset = [], []
    for j in range(6):
        coef = np.linalg.lstsq(np.c_[prediction[:, j], np.ones(len(prediction))], target[:, j], rcond=None)[0]
        scale.append(float(coef[0]))
        offset.append(float(coef[1]))
    return np.array(scale), np.array(offset)


def implied_coordinate_maps(original_stats, replacement_stats):
    """Necessary consistency check if stat replacement is claimed as a joint frame change.

q_source = gain*q_robot + offset must be the SAME map for state and action.
Passing this check alone does not identify a physical coordinate calibration.
"""
    result = {}
    for feature in ('observation.state', 'action'):
        gain = np.asarray(original_stats[feature]['std']) / np.asarray(replacement_stats[feature]['std'])
        offset = np.asarray(original_stats[feature]['mean']) - gain * np.asarray(replacement_stats[feature]['mean'])
        result[feature] = {'robot_to_source_gain': gain.tolist(), 'robot_to_source_offset': offset.tolist()}
    result['state_minus_action_offset'] = (np.array(result['observation.state']['robot_to_source_offset']) -
                                          np.array(result['action']['robot_to_source_offset'])).tolist()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--live-run', type=Path, required=True, help='Completed read-only run supplies calibration limits and task')
    parser.add_argument('--local-only', action='store_true', help='Compare target-statistics formulas only; omit historical bank hypotheses')
    parser.add_argument('--seed', type=int, default=2470)
    parser.add_argument('--official-only', action='store_true', help='Test documented PR777 conversion rather than hypothetical historical auto-calibration frames')
    args = parser.parse_args()
    out = ROOT / 'outputs/policy-tests' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-conversion-probe')
    out.mkdir()
    report = {'status': 'IN_PROGRESS', 'hardware_opened': False, 'model_weights_changed': False,
              'physical_mapping_identified': False, 'task_success_evaluated': False, 'seed': args.seed, 'variants': {}}
    try:
        torch.set_num_threads(6)
        live = json.loads((args.live_run / 'report.json').read_text())
        if live.get('execute') or live['status'] != 'PASS_READ_ONLY':
            raise ValueError('Use a successful read-only live run')
        local_stats, provenance = load_dataset_stats(args.dataset)
        old = json.loads((ROOT / 'outputs/policy-tests/provenance/legacy-normalization.json').read_text())
        report['legacy_revision'] = old['revision']
        report['local_stats'] = provenance
        report['implied_coordinate_maps_from_stat_replacement'] = {
            bank: implied_coordinate_maps(source_stats(old['tensors'], bank), local_stats)
            for bank in ('so100', 'so100-blue', 'so100-red')}
        train = json.loads((ROOT / 'outputs/policy-tests/provenance/legacy-train-config.json').read_text())
        policy_fps = train['dataset']['max_fps']
        info = json.loads((args.dataset / 'meta/info.json').read_text())
        table = pa.concat_tables([pq.read_table(p) for p in sorted((args.dataset / 'data').rglob('*.parquet'))])
        actions = np.array(table['action'].to_pylist(), dtype=np.float32)
        dataset = LeRobotDataset(f'local/{args.dataset.name}', root=args.dataset, video_backend='torchcodec')
        frames = [0, 75, 150, 225, 300, 375, 450, 525]
        frames = [i for i in frames if i + 50 < len(dataset)]
        calibration_indices = list(range(0, len(frames), 2))
        validation_indices = list(range(1, len(frames), 2))
        samples = [dataset[i] for i in frames]
        truth30 = np.stack([future_actions(actions, i, 50, info['fps'], policy_fps) for i in frames])
        truth15 = np.stack([future_actions(actions, i, 50, info['fps'], info['fps']) for i in frames])
        std = np.array(local_stats['action']['std'])
        hold = np.stack([np.repeat(item['observation.state'].numpy()[None], 50, axis=0) for item in samples])
        report.update(task=live['task'], frames=frames, calibration_frames=[frames[i] for i in calibration_indices],
            validation_frames=[frames[i] for i in validation_indices], dataset_fps=info['fps'], pretrained_policy_fps=policy_fps,
            temporal_validation_limit='Interleaved nonoverlapping windows of ONE episode; no independent task generalization established.',
            persistence_baseline_validation_normalized_mse=float(np.mean(((hold[validation_indices]-truth30[validation_indices])/std)**2)))
        config = PreTrainedConfig.from_pretrained(live['checkpoint'], local_files_only=True)
        config.device = 'mps'
        policy = SmolVLAPolicy.from_pretrained(live['checkpoint'], config=config, local_files_only=True, strict=True).eval()
        for parameter in policy.parameters():
            parameter.requires_grad_(False)
        report['trainable_parameters'] = sum(p.numel() for p in policy.parameters() if p.requires_grad)
        coefficient = 4095 / 4096
        frames_to_test = {
            'identity_units_UNVERIFIED_ZERO': (np.ones(6), np.zeros(6)),
            'legacy_signs_HYPOTHESIS': (np.array([coefficient, -coefficient, coefficient, coefficient, -coefficient, 1]), np.zeros(6)),
            # Old automatic calibration is one historical path, not proof of the training rig frame.
            'legacy_auto_HYPOTHESIS': (np.array([coefficient, -coefficient, coefficient, coefficient, -coefficient, 1]),
                np.array([0., 974*360/4096, 944*360/4096, -80*360/4096, 0., 0.])),
        }
        if args.official_only:
            frames_to_test = {'official_PR777': (np.array([1., -1., 1., 1., 1., 1.]),
                                                 np.array([0., 90., 90., 0., 0., 0.]))}
        variants = [('local_demo_stats', local_stats, np.ones(6), np.zeros(6))]
        calibration_states = np.stack([future_actions(np.array(table['observation.state'].to_pylist()),
            frames[i], 50, info['fps'], policy_fps) for i in calibration_indices])
        calibration_stats = {}
        for key, values in (('observation.state', calibration_states), ('action', truth30[calibration_indices])):
            calibration_stats[key] = {'mean': values.mean(axis=(0,1)).tolist(), 'std': values.std(axis=(0,1)).tolist()}
        report['calibration_window_stats'] = calibration_stats
        variants.append(('local_calibration_window_stats', calibration_stats, np.ones(6), np.zeros(6)))
        for bank in (() if args.local_only else ('so100', 'so100-blue', 'so100-red')):
            for frame_name, (scale, offset) in frames_to_test.items():
                variants.append((f'{bank}__{frame_name}', source_stats(old['tensors'], bank), scale, offset))
        lower, upper = [], []
        for name in NAMES:
            cal = live['calibration'][name]
            half = (cal['range_max']-cal['range_min'])*180/4095
            lower.append(0 if name == 'gripper' else -half)
            upper.append(100 if name == 'gripper' else half)
        lo, hi = np.array(lower), np.array(upper)
        for name, stats, scale, offset in variants:
            pre, post = make_bound_processors(config, live['checkpoint'], stats, 'mps')
            for swap in (False, True):
                label = name + ('__views_swapped' if swap else '__views_current')
                predictions = []
                with torch.inference_mode():
                    for item in samples:
                        policy.reset(); pre.reset(); post.reset()
                        raw = {'observation.state': torch.tensor(item['observation.state'].numpy()*scale+offset, dtype=torch.float32),
                               'task': live['task']}
                        for key, source in (('camera1', 'camera2' if swap else 'camera1'), ('camera2', 'camera1' if swap else 'camera2')):
                            raw[f'observation.images.{key}'] = item[f'observation.images.{source}'].clone()
                        batch = pre(raw)
                        noise = torch.randn((1, config.chunk_size, config.max_action_dim), generator=torch.Generator().manual_seed(args.seed)).to('mps')
                        output = post(policy.predict_action_chunk(batch, noise=noise))
                        torch.mps.synchronize()
                        predicted = (output[0].cpu().numpy()-offset)/scale
                        assert predicted.shape == (50, 6) and np.isfinite(predicted).all()
                        predictions.append(predicted)
                predictions = np.array(predictions)
                clipped = (predictions < lo) | (predictions > hi)
                record = {'source_scale': scale.tolist(), 'source_offset': offset.tolist(), 'camera_views_swapped': swap,
                    'calibration_normalized_mse30': float(np.mean(((predictions[calibration_indices]-truth30[calibration_indices])/std)**2)),
                    'validation_normalized_mse30': float(np.mean(((predictions[validation_indices]-truth30[validation_indices])/std)**2)),
                    'validation_normalized_mse15': float(np.mean(((predictions[validation_indices]-truth15[validation_indices])/std)**2)),
                    'validation_mae_per_joint30': np.mean(abs(predictions[validation_indices]-truth30[validation_indices]),axis=(0,1)).tolist(),
                    'validation_first_action_mae_per_joint': np.mean(abs(predictions[validation_indices,0]-truth30[validation_indices,0]),axis=0).tolist(),
                    'validation_body_outside_calibration': float(clipped[validation_indices,:,:5].any(axis=-1).mean())}
                a,b = fit_output_affine(predictions[calibration_indices].reshape(-1,6), truth30[calibration_indices].reshape(-1,6))
                corrected = predictions * a + b
                record['output_only_fit_DIAGNOSTIC_NOT_PHYSICAL_CALIBRATION'] = {
                    'scale': a.tolist(), 'offset': b.tolist(),
                    'validation_normalized_mse30': float(np.mean(((corrected[validation_indices]-truth30[validation_indices])/std)**2)),
                    'validation_mae_per_joint30': np.mean(abs(corrected[validation_indices]-truth30[validation_indices]),axis=(0,1)).tolist()}
                report['variants'][label] = record
                np.savez_compressed(out / f'{label}.npz', predictions=predictions, truth30=truth30, truth15=truth15, frames=frames)
                (out / 'report.json').write_text(json.dumps(report,indent=2)+'\n')
                print(label, 'validation_mse30', round(record['validation_normalized_mse30'],4),
                      'body_outside',record['validation_body_outside_calibration'],flush=True)
        selected = min(report['variants'],key=lambda name:report['variants'][name]['calibration_normalized_mse30'])
        report['selected_on_calibration_windows_only'] = selected
        report['status'] = 'PASS_OFFLINE_HYPOTHESES_ONLY'
    except BaseException as exc:
        report['status']='FAIL';report['error']=f'{type(exc).__name__}: {exc}'
        raise
    finally:
        (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        print(report['status'],out/'report.json',flush=True)


if __name__=='__main__':
    main()
