"""Explicit, untrained SO101 interpretation for controlled Pi05 base experiments.

The profile pins engineering assumptions. It is not a learned embodiment adapter
or a claim that the original checkpoint was validated on this arm.
"""
import json
from pathlib import Path

from runtime import ROOT, FEATURE_NAMES, native_config, sha256

SLOTS = ('observation.images.base_0_rgb', 'observation.images.left_wrist_0_rgb',
         'observation.images.right_wrist_0_rgb')
REVISION = '22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0'
MODEL_SHA256 = '0eb11ca9587678c1d2ef8cf32807c29f8ce53a2bfdfc1aa4a4c96f16fca59b0f'


def load_profile(path, checkpoint, dataset, cameras):
    profile = json.loads(Path(path).read_text())
    if profile.get('mode') != 'unmodified-pi05-base-experiment':
        raise ValueError('Expected an explicit unmodified-base experiment profile')
    if profile.get('learned_embodiment_mapping_verified') is not False:
        raise ValueError('This experimental profile must not claim verified learned embodiment semantics')
    if profile['checkpoint_revision'] != REVISION or profile['checkpoint_sha256'] != MODEL_SHA256:
        raise ValueError('Unexpected pretrained checkpoint pin')
    if sha256(Path(checkpoint) / 'model.safetensors') != MODEL_SHA256:
        raise ValueError('Weights differ from the original pinned Pi05 base checkpoint')
    original = json.loads((Path(checkpoint) / 'config.json').read_text())
    if original.get('type') != 'pi05' or original['max_action_dim'] != 32:
        raise ValueError('Unexpected Pi05 checkpoint architecture')
    if original['input_features']['observation.state']['shape'] != [32] or original['output_features']['action']['shape'] != [32]:
        raise ValueError('The experiment expects the original padded 32-dimensional base config')
    if tuple(k for k,v in original['input_features'].items() if v['type'] == 'VISUAL') != SLOTS:
        raise ValueError('Original checkpoint camera slots changed')
    if profile['joint_order'] != FEATURE_NAMES or profile['action_indices'] != list(range(6)):
        raise ValueError('Experimental first-six action order changed')
    if profile['state_token_dimensions'] != 6 or profile['normalization_mode'] != 'QUANTILES':
        raise ValueError('Unexpected state-token/normalization convention')
    if profile['stats_sha256'] != sha256(Path(dataset) / 'meta/stats.json'):
        raise ValueError('Target-rig statistics changed; review the experiment profile')
    if profile['camera_roles'] != cameras['cameras'] or profile['nominal_fps'] != cameras['recording_fps']:
        raise ValueError('Camera identities or nominal FPS differ from this experiment')
    if profile['camera_slot_map'] != {'camera1': SLOTS[0], 'camera2': SLOTS[1]} or profile['masked_slots'] != [SLOTS[2]]:
        raise ValueError('Expected Fixed/base, Wrist/left-wrist, masked right-wrist')
    return profile


def experiment_config(checkpoint, device, n_action_steps=5):
    config = native_config(checkpoint, device, n_action_steps)
    # Preserve the original three ordered visual slots. Missing right-wrist data
    # is supplied and masked by the pinned policy's official _preprocess_images.
    from lerobot.configs.types import FeatureType, PolicyFeature
    config.input_features = {key: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224))
                             for key in SLOTS}
    config.input_features['observation.state'] = PolicyFeature(type=FeatureType.STATE, shape=(6,))
    return config


def map_observation(raw, profile):
    result = dict(raw)
    for camera, slot in profile['camera_slot_map'].items():
        result[slot] = result.pop(f'observation.images.{camera}')
    return result
