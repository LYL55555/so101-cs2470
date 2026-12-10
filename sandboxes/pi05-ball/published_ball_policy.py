"""Isolated publisher pipeline for the demonstrated OpenPI ball policy."""
import importlib.util
import json
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer
from transformers.initialization import no_init_weights
from safetensors.torch import load_file
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05 import PI05Policy
from runtime import sha256
from semantics import native_to_publisher, normalized_state, reconstruct_chunk

ROOT = Path(__file__).resolve().parent
SHARED = ROOT.parent / 'pi05'
SLOTS = ('observation.images.base_0_rgb', 'observation.images.left_wrist_0_rgb',
         'observation.images.right_wrist_0_rgb')
REVISION = 'a61de19ed40af8a4c2fb12b06f109749d17ee577'


def load_converted(checkpoint, config):
    device = config.device
    config.device = 'cpu'
    try:
        with no_init_weights():
            policy = PI05Policy(config)
    finally:
        config.device = device
    # This head is absent in JAX and unused: both attention paths invoke
    # gemma_expert.model, never GemmaForCausalLM.forward or lm_head.
    policy.model.paligemma_with_expert.gemma_expert.lm_head = None
    state = load_file(str(Path(checkpoint)/'model.safetensors'))
    policy.load_state_dict(state, strict=True, assign=True)
    loaded = policy.state_dict()
    for key, value in state.items():
        if value.dtype != loaded[key].dtype or not torch.equal(value, loaded[key]):
            raise ValueError(f'Converted tensor failed strict readback: {key}')
    policy._verified_checkpoint_tensors = len(state)
    print(f'PUBLISHER_MODEL_STRICTLY_LOADED {len(state)} tensors; moving to {device}',flush=True)
    return policy.to(device).eval()


class PublisherPreprocessor:
    def __init__(self, stats, device, camera_slot_map):
        self.stats, self.device = stats, device
        self.camera_slot_map = camera_slot_map
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(SHARED / 'models/paligemma-tokenizer'), local_files_only=True)
        path = ROOT / 'vendor/official/packages/openpi-client/src/openpi_client/image_tools.py'
        spec = importlib.util.spec_from_file_location('ball_publisher_image_tools', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.resize = module.resize_with_pad

    def reset(self):
        pass

    def __call__(self, raw):
        native = torch.as_tensor(raw['observation.state']).detach().cpu().numpy().reshape(6)
        source = native_to_publisher(native)
        state = normalized_state(source, self.stats['state'])
        task = raw['task'].strip().replace('_', ' ').replace('\n', ' ')
        discrete = np.digitize(state, bins=np.linspace(-1, 1, 257)[:-1]) - 1
        text = f'Task: {task}, State: {" ".join(map(str, discrete))};\nAction: '
        # OpenPI right-pads with token0, not the HF tokenizer's normal padding id.
        ids = self.tokenizer.encode(text, add_special_tokens=True)[:200]
        assert ids and ids[0] == self.tokenizer.bos_token_id
        count = len(ids)
        batch = {
            'observation.state': torch.tensor(state, device=self.device).unsqueeze(0),
            'observation.language.tokens': torch.tensor(ids + [0] * (200-count), device=self.device).unsqueeze(0),
            'observation.language.attention_mask': torch.tensor(
                [True]*count + [False]*(200-count), device=self.device).unsqueeze(0),
            '_publisher_origin': source,
        }
        for camera, slot in self.camera_slot_map.items():
            image_key = slot if slot in raw else f'observation.images.{camera}'
            image = raw[image_key].detach().cpu().numpy()
            if image.ndim == 4:
                image = image[0]
            if image.shape[0] == 3:
                image = image.transpose(1, 2, 0)
            pixels = (255*image).astype(np.uint8) if np.issubdtype(image.dtype, np.floating) else image
            resized = self.resize(pixels, 224, 224)
            batch[slot] = torch.tensor(resized.copy(), device=self.device).permute(2,0,1).float().unsqueeze(0)/255
        return batch


class PublisherPostprocessor:
    def __init__(self, stats):
        self.stats = stats
        self.origin = None

    def reset(self):
        self.origin = None

    def __call__(self, action):
        if self.origin is None:
            raise RuntimeError('No inference-origin state for delta reconstruction')
        values = reconstruct_chunk(action.detach().cpu().numpy(), self.origin, self.stats['actions'])
        return torch.tensor(values, dtype=torch.float32, device=action.device)


def bind_chunk_origin(policy, post):
    predict = policy.predict_action_chunk

    def anchored_chunk(batch, **kwargs):
        post.origin = batch['_publisher_origin'].copy()
        return predict(batch, **kwargs)

    policy.predict_action_chunk = anchored_chunk


def load_published_ball(checkpoint, profile_path, device, n_action_steps, diagnostic_torch=False):
    checkpoint = Path(checkpoint).resolve()
    manifest = json.loads((ROOT / 'models/publisher-manifest.json').read_text())
    profile = json.loads(Path(profile_path).read_text())
    use_original=profile.get('inference_backend')=='original-openpi-jax-cpu' and not diagnostic_torch
    expected=ROOT/('models/publisher/4999' if use_original else 'models/converted')
    if checkpoint != expected.resolve():
        raise ValueError('Unexpected published-ball checkpoint path')
    if manifest['revision'] != REVISION:
        raise ValueError('Publisher revision mismatch')
    if use_original:
        for name, checksum in manifest['sha256'].items():
            if name.startswith(('4999/params/','4999/assets/')) and sha256(ROOT/'models/publisher'/name)!=checksum:
                raise ValueError(f'Original publisher file changed: {name}')
        checkpoint_hash=sha256(ROOT/'models/publisher-manifest.json')
    else:
        conversion = json.loads((checkpoint / 'conversion.json').read_text())
        if (conversion['source_revision']!=REVISION or conversion['converted_tensors']!=812
                or sha256(checkpoint/'model.safetensors')!=conversion['model_sha256']):
            raise ValueError('Converted checkpoint checksum/tensor mismatch')
        checkpoint_hash=conversion['model_sha256']
        if not diagnostic_torch:
            if (profile.get('inference_backend')!='verified-pytorch-mps'
                    or not conversion.get('serialized_tensors_match_source_mapping')):
                raise RuntimeError('MPS hardware use requires the repaired conversion and original-JAX parity')
            for name in ('reference-parity.json','reference-parity-red-scene.json'):
                parity=json.loads((ROOT/'outputs'/name).read_text())
                if not parity.get('passed') or parity.get('converted_model_sha256')!=checkpoint_hash:
                    raise RuntimeError(f'MPS hardware use blocked: missing/mismatched numerical proof {name}')
    if profile['checkpoint_revision'] != REVISION or profile['action_mode'] != 'publisher-delta5-gripper-absolute':
        raise ValueError('Wrong published-ball deployment profile')
    asset = '4999/assets/abdul004/so101_ball_in_cup_v5/norm_stats.json'
    stats_path = ROOT / 'models/publisher' / asset
    if sha256(stats_path) != manifest['sha256'][asset]:
        raise ValueError('Publisher normalization changed')
    stats = json.loads(stats_path.read_text())['norm_stats']
    if not 1 <= n_action_steps <= 15:
        raise ValueError('Publisher horizon is15; requested action window is invalid')
    config = PI05Config(device=device, dtype='float32', chunk_size=15, n_action_steps=n_action_steps,
        tokenizer_max_length=200, compile_model=False, use_amp=False, push_to_hub=False,
        input_features={**{slot:PolicyFeature(type=FeatureType.VISUAL,shape=(3,224,224)) for slot in SLOTS},
                        'observation.state':PolicyFeature(type=FeatureType.STATE,shape=(32,))},
        output_features={'action':PolicyFeature(type=FeatureType.ACTION,shape=(6,))})
    if use_original:
        from original_jax_policy import OriginalJaxPolicy
        config.device = 'cpu'
        pre, post = PublisherPreprocessor(stats, 'cpu', profile['camera_slot_map']), PublisherPostprocessor(stats)
        policy = OriginalJaxPolicy(config, post)
    else:
        if device!='mps' and not diagnostic_torch:
            raise RuntimeError('Verified MPS mode cannot silently fall back to CPU')
        pre, post = PublisherPreprocessor(stats, device, profile['camera_slot_map']), PublisherPostprocessor(stats)
        policy = load_converted(checkpoint, config)
        bind_chunk_origin(policy, post)
    profile.update(checkpoint_sha256=checkpoint_hash, training_fps=30,
                   checkpoint_hash_scope='original_file_hash_manifest' if use_original else 'converted_model',
                   active_inference_backend='original-openpi-jax-cpu' if use_original else ('diagnostic_mps_only' if diagnostic_torch else 'verified-pytorch-mps'),
                   normalization='publisher_saved_quantiles', state_token_dimensions=32,
                   padded_normalized_state_value=-1, chunk_origin_fixed=True,
                   publisher_action_units='RANGE_M100_100 body; RANGE_0_100 gripper',
                   target_action_units='Hiwonder body degrees; gripper percent')
    return config, pre, post, profile, policy
