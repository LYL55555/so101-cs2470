"""One explicit native-delta contract for red-ball training and Mac inference.

Weights start from the verified publisher checkpoint. Raw data is our native
degrees/percent, never the publisher's normalized servo travel coordinates.
"""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer
from transformers.initialization import no_init_weights
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.pi05 import PI05Policy
from lerobot.policies.pi05.configuration_pi05 import PI05Config

ROOT = Path(__file__).resolve().parent
BASE_SHA = 'b0fe75c012923728367689b7c71670bcaa4eb7035096af260a95007ff9182b5a'
REVISION = 'a61de19ed40af8a4c2fb12b06f109749d17ee577'
TASK = 'Pick up the red ball and place it in the basket.'
FORMAT = 'pi05-red-ball-native-delta-v1'
SLOTS = ('observation.images.base_0_rgb', 'observation.images.left_wrist_0_rgb', 'observation.images.right_wrist_0_rgb')
CAMERA_MAP = {'camera1': SLOTS[1], 'camera2': SLOTS[0]}


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def make_config(device, training=False, n_action_steps=15):
    if device == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS is required; no silent CPU fallback')
    config = PI05Config(device=device, dtype='float32', chunk_size=15, n_action_steps=n_action_steps,
        tokenizer_max_length=200, compile_model=False, use_amp=training,
        freeze_vision_encoder=True, train_expert_only=True, gradient_checkpointing=training,
        push_to_hub=False,
        input_features={**{name: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)) for name in SLOTS},
                        'observation.state': PolicyFeature(type=FeatureType.STATE, shape=(32,))},
        output_features={'action': PolicyFeature(type=FeatureType.ACTION, shape=(6,))})
    return config


def load_policy(checkpoint, config, *, expected_sha=None, overlay=None):
    checkpoint = Path(checkpoint)
    if expected_sha and digest(checkpoint / 'model.safetensors') != expected_sha:
        raise ValueError('Initialization/full-model checksum mismatch')
    # Allocate on CPU, retaining FP32 masters; autocast is applied only in CUDA training.
    device = config.device; config.device = 'cpu'
    try:
        with no_init_weights():
            policy = PI05Policy(config)
    finally:
        config.device = device
    policy.model.paligemma_with_expert.gemma_expert.lm_head = None
    state = load_file(str(checkpoint / 'model.safetensors'))
    if len(state) != 812:
        raise ValueError('Expected the exact 812-tensor converted publisher architecture')
    policy.load_state_dict(state, strict=True, assign=True)
    policy._verified_checkpoint_tensors = len(state)
    if overlay is not None:
        patch = load_file(str(overlay))
        expected = {name for name, parameter in policy.named_parameters() if parameter.requires_grad}
        if set(patch) != expected:
            raise ValueError('Expert overlay tensor set differs from the training contract')
        with torch.no_grad():
            for name, parameter in policy.named_parameters():
                if name in patch:
                    tensor = patch[name]
                    if parameter.shape != tensor.shape or tensor.dtype != torch.float32:
                        raise ValueError(f'Expert tensor mismatch: {name}')
                    parameter.copy_(tensor)
    return policy.to(device).eval()


class NativePreprocessor:
    def __init__(self, stats, device, tokenizer_path=None):
        self.stats, self.device = stats, device
        path = tokenizer_path or ROOT.parent / 'pi05/models/paligemma-tokenizer'
        self.tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
        manifest_path = Path(path).parent / 'paligemma-tokenizer-manifest.json'
        if manifest_path.exists():
            for name, checksum in json.loads(manifest_path.read_text())['sha256'].items():
                if digest(Path(path) / name) != checksum:
                    raise ValueError(f'Tokenizer differs from the pinned training artifact: {name}')
        image_tools = ROOT / 'vendor/official/packages/openpi-client/src/openpi_client/image_tools.py'
        spec = importlib.util.spec_from_file_location('red_ball_image_tools', image_tools)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        self.resize = module.resize_with_pad

    def reset(self):
        pass

    def __call__(self, raw):
        state = torch.as_tensor(raw['observation.state']).detach().cpu().numpy().reshape(-1, 6)
        if not np.isfinite(state).all():
            raise ValueError('Nonfinite native state')
        padded = np.pad(state, ((0, 0), (0, 26)))
        lo, hi = (np.asarray(self.stats['state'][k], dtype=np.float32) for k in ('q01', 'q99'))
        normalized = (padded - lo) / (hi - lo + 1e-6) * 2 - 1
        tasks = raw.get('task', TASK)
        tasks = [tasks] * len(state) if isinstance(tasks, str) else list(tasks)
        if len(tasks) != len(state):
            raise ValueError('Task batch size differs from state')
        token_rows, masks = [], []
        for task, row in zip(tasks, normalized):
            task = task.strip().replace('_', ' ').replace('\n', ' ')
            discrete = np.digitize(row, bins=np.linspace(-1, 1, 257)[:-1]) - 1
            text = f'Task: {task}, State: {" ".join(map(str, discrete))};\nAction: '
            ids = self.tokenizer.encode(text, add_special_tokens=True)
            if len(ids) > 200:
                raise ValueError('Prompt exceeded original 200-token context')
            token_rows.append(ids + [0] * (200 - len(ids)))
            masks.append([True] * len(ids) + [False] * (200 - len(ids)))
        batch = {'observation.state': torch.tensor(normalized, device=self.device),
                 'observation.language.tokens': torch.tensor(token_rows, device=self.device),
                 'observation.language.attention_mask': torch.tensor(masks, device=self.device),
                 '_native_origin': state.copy()}
        for camera, slot in CAMERA_MAP.items():
            key = slot if slot in raw else f'observation.images.{camera}'
            images = torch.as_tensor(raw[key]).detach().cpu().numpy()
            if images.ndim == 3:
                images = images[None]
            if len(images) != len(state):
                raise ValueError('Image batch size differs from state')
            resized = []
            for image in images:
                if image.shape[0] == 3:
                    image = image.transpose(1, 2, 0)
                if np.issubdtype(image.dtype, np.floating):
                    image = (image * 255).astype(np.uint8)
                resized.append(self.resize(image, 224, 224).copy())
            batch[slot] = torch.tensor(np.stack(resized), device=self.device).permute(0, 3, 1, 2).float() / 255
        if 'action' in raw:
            action = torch.as_tensor(raw['action']).detach().cpu().numpy().reshape(len(state), 15, 6).copy()
            action[..., :5] -= state[:, None, :5]
            lo, hi = (np.asarray(self.stats['actions'][k], dtype=np.float32)[:6] for k in ('q01', 'q99'))
            normalized_action = (action - lo) / (hi - lo + 1e-6) * 2 - 1
            if not np.isfinite(normalized_action).all():
                raise ValueError('Nonfinite training target')
            batch['action'] = torch.tensor(normalized_action, device=self.device)
        return batch


class NativePostprocessor:
    def __init__(self, stats):
        self.stats, self.origin = stats, None

    def reset(self):
        self.origin = None

    def __call__(self, action):
        if self.origin is None:
            raise RuntimeError('Native delta decoding requires a fixed inference-origin state')
        lo, hi = (torch.tensor(self.stats['actions'][k][:6], dtype=torch.float32, device=action.device) for k in ('q01', 'q99'))
        result = (action.float() + 1) / 2 * (hi - lo + 1e-6) + lo
        origin = torch.as_tensor(self.origin, dtype=torch.float32, device=action.device)
        result[..., :5] += origin[:, None, :5] if action.ndim == 3 else origin[:, :5]
        return result


def bind_origin(policy, post):
    original = policy.predict_action_chunk

    def predict(batch, **kwargs):
        post.origin = batch['_native_origin'].copy()
        return original(batch, **kwargs)

    policy.predict_action_chunk = predict


def load_finetuned(checkpoint, device='mps', n_action_steps=15):
    checkpoint = Path(checkpoint)
    contract = json.loads((checkpoint / 'red_ball_contract.json').read_text())
    if contract['format'] != FORMAT or contract['source_base_sha256'] != BASE_SHA:
        raise ValueError('Wrong red-ball checkpoint/initialization contract')
    if contract.get('weight_format') != 'full':
        raise ValueError('Import and reconstruct the expert overlay before local deployment')
    if contract['source_revision'] != REVISION or contract['horizon'] != 15 or contract['fps'] != 15:
        raise ValueError('Wrong source revision or action timebase')
    if digest(checkpoint / 'norm_stats.json') != contract['norm_stats_sha256']:
        raise ValueError('Checkpoint training statistics changed')
    policy = load_policy(checkpoint, make_config(device, n_action_steps=n_action_steps), expected_sha=contract['model_sha256'])
    stats = json.loads((checkpoint / 'norm_stats.json').read_text())
    pre, post = NativePreprocessor(stats, device), NativePostprocessor(stats)
    bind_origin(policy, post)
    ready = {'camera_roles': contract['camera_config']['cameras'],
             'camera_slot_map': CAMERA_MAP,
             'calibration_snapshot': contract['calibration_snapshot'], 'task': contract['task'],
             'active_inference_backend': 'fine-tuned-red-ball-native-delta-mps',
             'normalization': 'own_training_only_native_delta_quantiles', 'training_fps': 15,
             'source_revision': REVISION, 'global_step': contract['step']}
    return policy.config, pre, post, ready, policy
