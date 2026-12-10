"""Dataset-bound SmolVLA processors and validated six-joint action layout.

The historical official loader deliberately preserves target-dataset stats:
https://github.com/huggingface/lerobot/blob/882c80d446a63a44868c67ae535467af32ce0e80/src/lerobot/policies/smolvla/modeling_smolvla.py#L160
This supplies a target coordinate distribution, not a fine-tuned task policy.
"""
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
import time

import torch
from lerobot.policies.factory import make_pre_post_processors
from lerobot.processor.normalize_processor import NormalizerProcessorStep, UnnormalizerProcessorStep

NAMES = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper')
FEATURE_NAMES = [f'{name}.pos' for name in NAMES]


def validate_training_contract(checkpoint, dataset, coordinate_mode, swap_policy_views, fps):
    """Prevent deploying a native-trained checkpoint through the legacy adapter."""
    path = Path(checkpoint) / 'training_contract.json'
    if not path.exists():
        return None
    contract = json.loads(path.read_text())
    if coordinate_mode != contract['coordinate_mode'] or swap_policy_views != contract['swap_policy_views']:
        raise ValueError('Fine-tuned checkpoint requires its native dataset coordinates and camera order')
    if fps != contract['fps']:
        raise ValueError('Control FPS differs from the fine-tuning dataset')
    digest = hashlib.sha256((Path(dataset) / 'meta/stats.json').read_bytes()).hexdigest()
    if digest != contract['stats_sha256']:
        raise ValueError('Statistics do not match the fine-tuned checkpoint training dataset')
    config = json.loads((Path(checkpoint) / 'config.json').read_text())
    cameras = [key for key, value in config['input_features'].items() if value['type'] == 'VISUAL']
    if cameras != contract['camera_order']:
        raise ValueError('Checkpoint camera order differs from its training contract')
    return contract


def sampling_noise(chunk_size, action_dim, seed, device):
    """One reproducible episode noise template; avoids independent replan sampling."""
    return torch.randn((1, chunk_size, action_dim), generator=torch.Generator().manual_seed(seed)).to(device)


def load_dataset_stats(dataset):
    dataset = Path(dataset).resolve()
    if dataset.name.startswith('diagnostic-') or any((dataset / name).exists() for name in (
            'FAULTED_CAPTURE_DO_NOT_TRAIN.json', 'REJECTED_CAPTURE_DO_NOT_TRAIN.json')):
        raise ValueError('Diagnostic or faulted datasets cannot define deployment statistics')
    info = json.loads((dataset / 'meta/info.json').read_text())
    stats = json.loads((dataset / 'meta/stats.json').read_text())
    if info.get('total_episodes', 0) < 1 or info.get('total_frames', 0) < 1:
        raise ValueError('Dataset has no saved demonstration')
    if info['robot_type'] != 'so_follower':
        raise ValueError('Expected the validated SO Follower dataset')
    for key in ('observation.state', 'action'):
        feature = info['features'][key]
        if feature['shape'] != [6] or feature['names'] != FEATURE_NAMES:
            raise ValueError(f'{key}: joint names/order must match IDs 1–6')
        for stat in ('mean', 'std'):
            value = torch.tensor(stats[key][stat], dtype=torch.float32)
            if value.shape != (6,) or not torch.isfinite(value).all():
                raise ValueError(f'{key}.{stat}: expected six finite values')
            if stat == 'std' and (value <= 1e-6).any():
                raise ValueError(f'{key}: near-zero standard deviation; collect varied demonstrations')
    for key in ('observation.images.camera1', 'observation.images.camera2'):
        if key not in info['features']:
            raise ValueError(f'Missing dataset camera {key}')
    selected = {key: {stat: stats[key][stat] for stat in ('mean', 'std')}
                for key in ('observation.state', 'action')}
    return selected, {'dataset': str(dataset), 'episodes': info['total_episodes'],
        'frames': info['total_frames'], 'joint_order': FEATURE_NAMES,
        'stats_sha256': hashlib.sha256((dataset / 'meta/stats.json').read_bytes()).hexdigest(),
        'units': 'IDs 1–5: degrees about saved calibration range midpoint; ID 6: calibrated opening percent',
        'experimental_base_model': True, 'task_success_not_established': True}


def load_legacy_stats(checkpoint, bank):
    """Recover original state/action normalization, checking pinned provenance."""
    from safetensors.torch import load_file
    if bank not in ('so100', 'so100-blue', 'so100-red'):
        raise ValueError('Unknown original normalization bank')
    compatibility = Path(checkpoint).resolve().parent / 'smolvla_compat'
    manifest = json.loads((compatibility / 'manifest.json').read_text())
    path = compatibility / manifest['normalization_file']
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['sha256']:
        raise ValueError('Recovered original normalization checksum mismatch')
    source = json.loads(path.read_text())
    if source['revision'] != '3326b100334ffc0a0bd1ec27e3afb1cfa2a6000c':
        raise ValueError('Unexpected original checkpoint revision')
    tensors = source['tensors']
    current = load_file(str(Path(checkpoint) / 'policy_postprocessor_step_0_unnormalizer_processor.safetensors'))
    selected = {}
    for feature, prefix, suffix in (('observation.state', 'normalize_inputs', 'observation_state'),
                                     ('action', 'unnormalize_outputs', 'action')):
        selected[feature] = {}
        for stat in ('mean', 'std'):
            value = tensors[f'{prefix}.{bank}_buffer_{suffix}.{stat}']
            tensor = torch.tensor(value)
            if tensor.shape != (6,) or not torch.isfinite(tensor).all() or (stat == 'std' and (tensor <= 0).any()):
                raise ValueError('Invalid original normalization tensor')
            if feature == 'action' and not torch.equal(tensor, current[f'{bank}.buffer.action.{stat}']):
                raise ValueError('Original statistics do not match current pinned checkpoint')
            selected[feature][stat] = value
    return selected, {'mode': 'original_stats_with_official_PR777_coordinates', 'source_bank': bank,
        'source_revision': source['revision'], 'normalization_sha256': manifest['sha256'],
        'weights_changed': False, 'task_success_not_established': True}


def make_bound_processors(config, checkpoint, stats, device):
    pre, post = make_pre_post_processors(policy_cfg=config, pretrained_path=str(checkpoint),
        preprocessor_overrides={
            'device_processor': {'device': device},
            'normalizer_processor': {'stats': stats,
                'features': {**config.input_features, **config.output_features},
                'norm_map': config.normalization_mapping}},
        postprocessor_overrides={'unnormalizer_processor': {'stats': stats,
            'features': config.output_features, 'norm_map': config.normalization_mapping}})
    norm = next(step for step in pre.steps if isinstance(step, NormalizerProcessorStep))
    unnorm = next(step for step in post.steps if isinstance(step, UnnormalizerProcessorStep))
    if not {'observation.state', 'action'} <= set(norm.stats) or 'action' not in unnorm.stats:
        raise RuntimeError('Required state/action normalization did not bind')
    # Exercise the actual saved postprocessor, rather than checking names only.
    probe = torch.tensor([[0., .5, -1., 1., -.5, .25]], device=device)
    expected = probe.cpu() * torch.tensor(stats['action']['std']) + torch.tensor(stats['action']['mean'])
    if not torch.allclose(post(probe), expected, atol=1e-5):
        raise RuntimeError('Postprocessor failed physical-unit reconstruction')
    physical_state = torch.tensor(stats['observation.state']['mean']) + .5 * torch.tensor(stats['observation.state']['std'])
    physical_action = torch.tensor(stats['action']['mean']) + .25 * torch.tensor(stats['action']['std'])
    checked = pre({'observation.state': physical_state, 'action': physical_action,
                   'task': 'Processor verification.'})
    if not torch.allclose(checked['observation.state'].cpu(), torch.full((1, 6), .5), atol=1e-5):
        raise RuntimeError('Preprocessor failed state normalization')
    if not torch.allclose(post(checked['action']).cpu(), physical_action.unsqueeze(0), atol=1e-5):
        raise RuntimeError('Action normalization round trip failed')
    pre.reset()
    post.reset()
    return pre, post


def action_dict(tensor):
    if tensor.shape != (1, 6) or not torch.isfinite(tensor).all():
        raise ValueError('Policy must return finite (1,6) action')
    return dict(zip(FEATURE_NAMES, tensor.detach().cpu().tolist()[0]))


def load_gripper_contact(path, bus):
    profile = json.loads(Path(path).read_text())
    calibration = asdict(bus.calibration['gripper'])
    if profile['calibration'] != calibration:
        raise ValueError('Gripper contact reference belongs to a different calibration; remeasure torque-off contact')
    contact, floor = profile['contact_raw'], profile['minimum_target_raw']
    if not calibration['range_min'] <= contact <= floor < calibration['range_max']:
        raise ValueError('Invalid measured gripper contact reference')
    return profile


def apply_gripper_contact_floor(bus, action, profile):
    """Narrow position bounds at measured fingertip contact; no rate/servo changes."""
    result = dict(action)
    requested = result['gripper.pos']
    floor = profile['minimum_target_raw']
    raw = bus._unnormalize({6: requested})[6]
    if raw >= floor:
        return result, None
    # Choose an encodable value on the open side of the measured floor.
    for candidate in range(floor, floor + 3):
        target = bus._normalize({6: candidate})[6]
        sent_raw = bus._unnormalize({6: target})[6]
        if floor <= sent_raw <= bus.calibration['gripper'].range_max:
            result['gripper.pos'] = target
            return result, {'requested': requested, 'sent': target, 'raw_sent': sent_raw,
                            'minimum_contact_raw': floor, 'reason': 'measured_empty_fingertip_contact'}
    raise RuntimeError('Cannot encode measured gripper contact floor')


def observe_post_stop(bus, samples=11, interval=.2):
    """Read-only settling check: capture protection flags that latch after stop."""
    faults, last = {}, {}
    for index in range(samples):
        if index:
            time.sleep(interval)
        for name, motor in bus.motors.items():
            address, length = bus.model_ctrl_table[motor.model]['Torque_Enable']
            value, comm, status = bus._read(address, length, motor.id, num_retry=1, raise_on_error=False)
            last[name] = {'motor_id': motor.id, 'torque_enabled': value,
                          'communication_result': comm, 'servo_status_bits': status}
            if not bus._is_comm_success(comm) or value != 0 or status != 0:
                faults[name] = dict(last[name])
    return {'last': last, 'faults_observed': faults, 'samples': samples}
