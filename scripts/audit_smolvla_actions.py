#!/usr/bin/env python3
"""Audit action units and actual processor behavior offline; opens no hardware."""
import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for key in ('HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE', 'TRANSFORMERS_OFFLINE'):
    os.environ[key] = '1'

import torch
from safetensors import safe_open
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.processor.normalize_processor import NormalizerProcessorStep, UnnormalizerProcessorStep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/policy-tests/action-semantics-audit.json')
    args = parser.parse_args()
    checkpoint = ROOT / 'models/smolvla_base'
    config = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True)
    config.device = 'cpu'
    manifest = json.loads((ROOT / 'models/smolvla_manifest.json').read_text())
    verified = []
    for relative, expected in manifest['sha256'].items():
        if relative.startswith('models/smolvla_base/') and relative != 'models/smolvla_base/model.safetensors':
            assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected, relative
            verified.append(relative)
    pre, post = make_pre_post_processors(policy_cfg=config, pretrained_path=str(checkpoint),
        preprocessor_overrides={'device_processor': {'device': 'cpu'}})
    normalizer = next(step for step in pre.steps if isinstance(step, NormalizerProcessorStep))
    unnormalizer = next(step for step in post.steps if isinstance(step, UnnormalizerProcessorStep))
    pose = torch.tensor([-6.68, 35.16, -13.98, 74.20, -115.47, 22.02], dtype=torch.float32)
    probe = torch.full((1, 6), 0.63)

    def batch():
        return {'observation.state': pose.clone(), 'action': probe[0].clone(),
                'task': 'Pick up the blue toy and place it in the basket.'}

    actual_batch = pre(batch())
    actual_action = post(probe.clone())
    assert torch.equal(actual_batch['observation.state'], pose.unsqueeze(0))
    assert torch.equal(actual_batch['action'], probe)
    assert torch.equal(actual_action, probe)
    assert 'action' not in unnormalizer.stats and 'observation.state' not in normalizer.stats
    with safe_open(str(checkpoint / 'model.safetensors'), framework='pt', device='cpu') as weights:
        normalization_weights = [k for k in weights.keys() if any(
            token in k for token in ('normalize_inputs', 'normalize_targets', 'unnormalize_outputs'))]
    assert not normalization_weights, normalization_weights

    # Control: explicitly supply known stats through the supported override API.
    # These are deliberately hypothetical, never used to command the arm.
    control_stats = {key: {'mean': [30.] * 6, 'std': [10.] * 6}
                     for key in ('action', 'observation.state')}
    control_pre, control_post = make_pre_post_processors(policy_cfg=config, pretrained_path=str(checkpoint),
        preprocessor_overrides={'device_processor': {'device': 'cpu'},
                                'normalizer_processor': {'stats': control_stats}},
        postprocessor_overrides={'unnormalizer_processor': {'stats': control_stats}})
    controlled_batch = control_pre(batch())
    controlled_action = control_post(probe.clone())
    assert torch.allclose(controlled_batch['observation.state'], (pose.unsqueeze(0) - 30) / (10 + 1e-8))
    assert torch.allclose(controlled_action, torch.full((1, 6), 36.3))

    # Dataset stats alone do not override saved SmolVLA processors in this factory path.
    _, argument_only_post = make_pre_post_processors(policy_cfg=config, pretrained_path=str(checkpoint),
        dataset_stats=control_stats, preprocessor_overrides={'device_processor': {'device': 'cpu'}})
    assert torch.equal(argument_only_post(probe.clone()), probe)

    report = {
        'status': 'PASS_AUDIT_CONFIRMS_MISSING_NORMALIZATION', 'hardware_opened': False,
        'checkpoint_revision': manifest['revision'], 'verified_processor_assets': verified,
        'configured_normalization': {getattr(k, 'value', k): getattr(v, 'value', v)
                                     for k, v in config.normalization_mapping.items()},
        'adapt_to_pi_aloha': config.adapt_to_pi_aloha,
        'preprocessor_stat_keys': sorted(normalizer.stats),
        'postprocessor_stat_keys': sorted(unnormalizer.stats),
        'missing_state_stats': 'observation.state' not in normalizer.stats,
        'missing_action_stats': 'action' not in unnormalizer.stats,
        'normalization_weights_in_policy': normalization_weights,
        'actual_pipeline': {
            'state_before': pose.tolist(), 'state_after': actual_batch['observation.state'].tolist(),
            'training_action_unchanged': True,
            'action_before_post': probe.tolist(), 'action_after_post': actual_action.tolist()},
        'hypothetical_control_not_for_deployment': {
            'mean': 30, 'std': 10, 'state_after': controlled_batch['observation.state'].tolist(),
            'action_after_post': controlled_action.tolist()},
        'dataset_stats_argument_alone_overrides_saved_processors': False,
        'supported_fix_mechanism': 'Explicit normalizer_processor/unnormalizer_processor stats overrides; values must match checkpoint training conventions.',
        'conclusions': {
            'current_runtime': 'Model outputs pass through unchanged; direct execution would interpret them as absolute body degrees and gripper percent.',
            'configured_contract': 'MEAN_STD training/inference pipeline expects normalized targets and inverse normalization before motor commands.',
            'unproven': 'Original base-weight training conventions and the correct SO100 statistic bank/state transform cannot be established from tensor magnitudes or current runtime alone.',
            'no_delta_conversion': 'SmolVLA configuration disables Aloha adaptation; native action dispatch adds no current joint position.'},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)
    print(f'PASS: {args.output}', flush=True)


if __name__ == '__main__':
    main()
