"""Sandbox-only Pi05 loading, native SO101 feature/statistics binding."""
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers.initialization import no_init_weights
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05 import PI05Policy
from lerobot.processor import ProcessorStepRegistry, RelativeActionsProcessorStep
from lerobot.processor.normalize_processor import NormalizerProcessorStep

# The pinned HF checkpoint serializes the newer name, while this Hiwonder
# revision registers the identical relative-action step as delta_actions_processor.
# Register a subclass alias in this process only; no vendor or checkpoint edits.
try:
    ProcessorStepRegistry.get('relative_actions_processor')
except KeyError:
    @ProcessorStepRegistry.register('relative_actions_processor')
    class CompatibleRelativeActions(RelativeActionsProcessorStep):
        pass

ROOT = Path(__file__).resolve().parent
NAMES = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper')
FEATURE_NAMES = [f'{n}.pos' for n in NAMES]
CAMERAS = ('observation.images.camera1', 'observation.images.camera2')


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def dataset_stats(dataset):
    dataset = Path(dataset).resolve()
    for name in ('FAULTED_CAPTURE_DO_NOT_TRAIN.json', 'REJECTED_CAPTURE_DO_NOT_TRAIN.json'):
        if (dataset / name).exists():
            raise ValueError('Faulted/rejected demonstrations cannot define Pi05 statistics')
    info = json.loads((dataset / 'meta/info.json').read_text())
    if info['robot_type'] != 'so_follower' or info['total_episodes'] < 1 or info['total_frames'] < 1:
        raise ValueError('Expected a saved native Hiwonder SO Follower dataset')
    stats = json.loads((dataset / 'meta/stats.json').read_text())
    selected = {}
    for key in ('observation.state', 'action'):
        feature = info['features'][key]
        if feature['shape'] != [6] or feature['names'] != FEATURE_NAMES:
            raise ValueError(f'{key}: expected IDs 1–6 in native joint order')
        selected[key] = {}
        for name in ('q01', 'q99'):
            tensor = torch.tensor(stats[key][name], dtype=torch.float32)
            if tensor.shape != (6,) or not torch.isfinite(tensor).all():
                raise ValueError(f'{key}.{name}: expected six finite quantiles')
            selected[key][name] = tensor
        if (selected[key]['q99'] - selected[key]['q01'] <= 1e-5).any():
            raise ValueError(f'{key}: degenerate quantiles; more varied data required')
    for key in CAMERAS:
        if key not in info['features']:
            raise ValueError(f'Missing Fixed/Wrist feature: {key}')
    return selected, info


def native_config(checkpoint, device, n_action_steps=5):
    config = PreTrainedConfig.from_pretrained(str(checkpoint), local_files_only=True)
    if config.type != 'pi05':
        raise ValueError('Only Pi05 checkpoints are accepted in this sandbox')
    config.device = device
    config.dtype = 'float32'
    config.compile_model = False
    config.use_amp = False
    config.push_to_hub = False
    config.n_action_steps = n_action_steps
    config.input_features = {key: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224))
                             for key in CAMERAS}
    config.input_features['observation.state'] = PolicyFeature(type=FeatureType.STATE, shape=(6,))
    config.output_features = {'action': PolicyFeature(type=FeatureType.ACTION, shape=(6,))}
    if config.use_relative_actions:
        raise ValueError('This native deployment contract currently requires absolute actions')
    return config


def load_strict(checkpoint, config, *, exact_saved_keys=False):
    """Fail closed, unlike upstream from_pretrained's exception-swallowing fallback."""
    checkpoint = Path(checkpoint).resolve()
    path = checkpoint / 'model.safetensors'
    if not path.is_file():
        raise FileNotFoundError(path)
    print(f'PI05_LOAD build model without random initialization: {path}', flush=True)
    # Keep deterministic nonpersistent buffers on CPU, but skip costly random
    # parameter initialization. Strict assignment supplies every real weight.
    device = config.device
    config.device = 'cpu'
    try:
        with no_init_weights():
            policy = PI05Policy(config)
    finally:
        config.device = device
    state = load_file(str(path), device='cpu')
    if not exact_saved_keys:
        state = policy._fix_pytorch_state_dict_keys(state, config)
        state = {key if key.startswith('model.') else f'model.{key}': value for key, value in state.items()}
    policy.load_state_dict(state, strict=True, assign=True)
    # Compare every tensor after loading, including dtype, before moving to GPU.
    loaded = policy.state_dict()
    for key, tensor in state.items():
        if tensor.dtype != loaded[key].dtype or not torch.equal(tensor, loaded[key]):
            raise RuntimeError(f'Checkpoint tensor did not load exactly: {key}')
    policy._verified_checkpoint_tensors = len(state)
    del state
    print(f'PI05_LOAD verified {policy._verified_checkpoint_tensors} tensors; moving to {device}', flush=True)
    return policy.to(device).eval()


def processors(config, checkpoint, stats):
    tokenizer = ROOT / 'models/paligemma-tokenizer'
    if not (tokenizer / 'tokenizer_config.json').is_file():
        raise FileNotFoundError('Official tokenizer not cached. Accept PaliGemma access, log in, then run download.py --only tokenizer')
    pre_overrides = {'tokenizer_processor': {'tokenizer_name': str(tokenizer)},
                     'device_processor': {'device': config.device}}
    post_overrides = {}
    native_trained = (Path(checkpoint) / 'pi05_contract.json').exists()
    if not native_trained:
        pre_overrides['normalizer_processor'] = {
            'features': {**config.input_features, **config.output_features},
            'norm_map': config.normalization_mapping, 'stats': stats}
        post_overrides['unnormalizer_processor'] = {
            'features': config.output_features, 'norm_map': config.normalization_mapping, 'stats': stats}
    pre, post = make_pre_post_processors(config, str(checkpoint),
        preprocessor_overrides=pre_overrides, postprocessor_overrides=post_overrides)
    # A trained checkpoint must carry its real saved normalization. Do not hide a
    # corrupt/missing saved state by replacing it with a fresh dataset override.
    norm = next(step for step in pre.steps if isinstance(step, NormalizerProcessorStep))
    for feature in ('observation.state', 'action'):
        for name in ('q01', 'q99'):
            if feature not in norm.stats or name not in norm.stats[feature]:
                raise RuntimeError(f'Missing processor statistic: {feature}.{name}')
            if not torch.equal(torch.as_tensor(norm.stats[feature][name]).cpu(), stats[feature][name]):
                raise RuntimeError(f'Saved processor statistic differs from dataset: {feature}.{name}')
    # Quantile normalization must actually bind; empty base processor configs don't carry robot stats.
    lower, upper = stats['action']['q01'], stats['action']['q99']
    probe = torch.tensor([[-1., 0., 1., -.5, .5, .25]], device=config.device)
    expected = (probe.cpu() + 1) / 2 * (upper - lower) + lower
    if not torch.allclose(post(probe), expected, atol=1e-4):
        raise RuntimeError('Pi05 quantile postprocessor failed native-unit reconstruction')
    return pre, post


def validate_contract(checkpoint, dataset, camera_config):
    path = Path(checkpoint) / 'pi05_contract.json'
    if not path.exists():
        raise ValueError('Real execution requires a Pi05 native-trained deployment contract; base weights are not an SO101 controller')
    contract = json.loads(path.read_text())
    if contract['policy_type'] != 'pi05' or contract['coordinate_mode'] != 'native-hiwonder':
        raise ValueError('Wrong policy/coordinate contract')
    if contract['stats_sha256'] != sha256(Path(dataset) / 'meta/stats.json'):
        raise ValueError('Dataset statistics differ from Pi05 training')
    if contract['camera_order'] != list(CAMERAS) or contract['fps'] != camera_config['recording_fps']:
        raise ValueError('Camera ordering or control FPS differs from training')
    if contract['camera_roles'] != camera_config['cameras'] or contract['joint_order'] != FEATURE_NAMES:
        raise ValueError('Camera hardware identities or joint order differ from training')
    raw = json.loads((Path(checkpoint) / 'config.json').read_text())
    if list(k for k, f in raw['input_features'].items() if f['type'] == 'VISUAL') != list(CAMERAS):
        raise ValueError('Saved Pi05 image features differ from the native contract')
    if raw['input_features']['observation.state']['shape'] != [6] or raw['output_features']['action']['shape'] != [6]:
        raise ValueError('Saved checkpoint must have six native state/action dimensions')
    if contract['model_sha256'] != sha256(Path(checkpoint) / 'model.safetensors'):
        raise ValueError('Checkpoint weight checksum differs from its training contract')
    return contract
