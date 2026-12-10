"""Saved SO101 policy semantics, kept separate from the original-base hypothesis."""
from dataclasses import fields
import json
from pathlib import Path
import draccus
import torch
from safetensors.torch import load_file
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.factory import make_pre_post_processors
from lerobot.processor.normalize_processor import NormalizerProcessorStep
from runtime import ROOT, FEATURE_NAMES, sha256
from pretrained_experiment import SLOTS

REPO = 'fysical/so101ball_pi05expert_S100_seed0'
REVISION = '40b6e4f27f3a50ba9f1820db891b7e360485c7e6'
MODEL_SHA256 = 'eb4ffa7b3d3ebac0134d1d6272db7c863297ea8393c124e3068f3b03322def1c'
# Fields added in the publisher's newer LeRobot release. Only disabled memory
# and training-delay settings can be omitted; architecture changes fail closed.
EXTRAS = {'use_visual_memory': False, 'use_proprioceptive_memory': False,
          'memory_frames': 6, 'memory_stride': 30, 'memory_temporal_attention_every': 4,
          'rtc_training_max_delay': 0, 'pretrained_revision': None,
          'text_tokenizer_name': 'google/paligemma-3b-pt-224'}

def decode_ready_config(raw, device, n_action_steps):
    if raw.get('type') != 'pi05' or raw.get('use_relative_actions') is not False:
        raise ValueError('Expected the selected absolute-action Pi05 policy')
    if raw['output_features']['action']['shape'] != [6] or raw['action_feature_names'] != FEATURE_NAMES:
        raise ValueError('Wrong trained six-joint action order')
    if tuple(k for k,v in raw['input_features'].items() if v['type']=='VISUAL') != SLOTS:
        raise ValueError('Unexpected trained visual slots')
    if raw['normalization_mapping'] != {'VISUAL':'IDENTITY','STATE':'QUANTILES','ACTION':'QUANTILES'}:
        raise ValueError('Unexpected checkpoint normalization')
    supported = {f.name for f in fields(PI05Config)}
    clean = {}
    for key, value in raw.items():
        if key == 'type': continue
        if key in supported: clean[key] = value
        elif key not in EXTRAS or value != EXTRAS[key]:
            raise ValueError(f'Unsupported checkpoint setting: {key}={value}')
    if not 1 <= n_action_steps <= raw['chunk_size']:
        raise ValueError('Action window must be within the trained chunk')
    clean.update(device=device, compile_model=False, use_amp=False, push_to_hub=False,
                 n_action_steps=n_action_steps)
    return draccus.decode(PI05Config, clean)

def load_ready(checkpoint, profile_path, device, n_action_steps=20):
    checkpoint = Path(checkpoint)
    manifest = json.loads((ROOT/'models/so101-basket-manifest.json').read_text())
    if (manifest['repo_id'], manifest['revision']) != (REPO, REVISION):
        raise ValueError('Unexpected SO101 checkpoint source')
    if manifest['sha256'].get('model.safetensors') != MODEL_SHA256:
        raise ValueError('Weights are not the pinned publisher checkpoint')
    for name, expected in manifest['sha256'].items():
        if sha256(checkpoint/name) != expected:
            raise ValueError(f'SO101 checkpoint checksum mismatch: {name}')
    raw = json.loads((checkpoint/'config.json').read_text())
    config = decode_ready_config(raw, device, n_action_steps)
    info = json.loads((checkpoint/'source-dataset/meta/info.json').read_text())
    for key in ('observation.state', 'action'):
        if info['features'][key]['shape'] != [6] or info['features'][key]['names'] != FEATURE_NAMES:
            raise ValueError('Dataset does not describe the six native SO101 joints')
    pre, post = make_pre_post_processors(config, str(checkpoint),
        preprocessor_overrides={'tokenizer_processor':{'tokenizer_name':str(ROOT/'models/paligemma-tokenizer')},
                                'device_processor':{'device':device}})
    # Compare the loaded processors against the publisher's actual serialized
    # tensors. Never replace these statistics with our old demonstrations.
    pre_json = json.loads((checkpoint/'policy_preprocessor.json').read_text())
    norm_file = next(s['state_file'] for s in pre_json['steps'] if s['registry_name']=='normalizer_processor')
    saved = load_file(str(checkpoint/norm_file))
    norm = next(s for s in pre.steps if isinstance(s, NormalizerProcessorStep))
    for feature in ('observation.state','action'):
        for quantile in ('q01','q99'):
            actual = torch.as_tensor(norm.stats[feature][quantile]).cpu()
            expected = saved[f'{feature}.{quantile}']
            if actual.shape != (6,) or not torch.equal(actual, expected) or not torch.isfinite(actual).all():
                raise ValueError(f'Saved normalization not loaded exactly: {feature}.{quantile}')
        if not (norm.stats[feature]['q99'] > norm.stats[feature]['q01']).all():
            raise ValueError(f'Degenerate quantiles: {feature}')
    probe = torch.tensor([[-1.,0.,1.,-.5,.5,.25]], device=device)
    lo, hi = saved['action.q01'], saved['action.q99']
    expected = (probe.cpu()+1)/2*(hi-lo)+lo
    if not torch.allclose(post(probe), expected, atol=1e-4):
        raise ValueError('Saved postprocessor does not reconstruct absolute native actions')
    profile = json.loads(Path(profile_path).read_text())
    if profile['mode'] != 'external-so101-trained-checkpoint' or profile['action_mode'] != 'absolute':
        raise ValueError('Wrong SO101 deployment mode')
    if profile['checkpoint_repo'] != REPO or profile['checkpoint_revision'] != REVISION:
        raise ValueError('Deployment profile source mismatch')
    if profile['camera_slot_map'] != {'camera1':SLOTS[0], 'camera2':SLOTS[1]}:
        raise ValueError('Wrong Fixed/Wrist mapping')
    profile['training_fps'] = info['fps']
    profile['checkpoint_sha256'] = manifest['sha256']['model.safetensors']
    return config, pre, post, profile
