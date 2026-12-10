"""Original OpenPI/JAX inference, wrapped for the existing protected controller."""
from collections import deque
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
source=ROOT/'vendor/openpi-full'
sys.path[:0]=[str(source/'src'),str(source/'packages/openpi-client/src')]
import jax
import jax.numpy as jnp
from openpi.models.pi0_config import Pi0Config
from openpi.models.model import restore_params,Observation
from openpi.shared.nnx_utils import module_jit

SLOTS=('observation.images.base_0_rgb','observation.images.left_wrist_0_rgb',
       'observation.images.right_wrist_0_rgb')


class OriginalJaxPolicy:
    def __init__(self,config,post):
        self.config,self.post=config,post
        print('LOADING_ORIGINAL_PUBLISHED_JAX_CHECKPOINT_CPU',flush=True)
        params=restore_params(ROOT/'models/publisher/4999/params',dtype=jnp.float32)
        self.parameter_count=sum(x.size for x in jax.tree.leaves(params))
        self._verified_checkpoint_tensors=len(jax.tree.leaves(params))
        model_config=Pi0Config(pi05=True,action_horizon=15,dtype='float32')
        self.model=model_config.load(params)
        self.predict=module_jit(self.model.sample_actions)
        self._key=jax.random.key(2470)
        self._action_queue=deque()
        print('ORIGINAL_JAX_WEIGHTS_LOADED',self._verified_checkpoint_tensors,'parameter_arrays',flush=True)
        begin=time.perf_counter()
        warm=self.predict(jax.random.key(0),model_config.fake_obs(),noise=jnp.zeros((1,15,32),dtype=jnp.float32))
        jax.block_until_ready(warm)
        self.warmup_seconds=time.perf_counter()-begin
        print('ORIGINAL_JAX_WARMUP_COMPLETE',self.warmup_seconds,flush=True)

    def reset(self):
        self._action_queue.clear()

    def _preprocess_images(self,batch):
        images=[];masks=[]
        sample=batch[SLOTS[0]]
        for slot in SLOTS:
            present=slot in batch
            images.append(batch[slot]*2-1 if present else torch.full_like(sample,-1))
            masks.append(torch.tensor([present],dtype=torch.bool))
        return images,masks

    def predict_action_chunk(self,batch,noise=None):
        self.post.origin=batch['_publisher_origin'].copy()
        images,masks=self._preprocess_images(batch)
        names=['base_0_rgb','left_wrist_0_rgb','right_wrist_0_rgb']
        obs=Observation(images={name:jnp.asarray(image.permute(0,2,3,1).cpu().numpy())
                                for name,image in zip(names,images)},
            image_masks={name:jnp.asarray(mask.numpy()) for name,mask in zip(names,masks)},
            state=jnp.asarray(batch['observation.state'].cpu().numpy()),
            tokenized_prompt=jnp.asarray(batch['observation.language.tokens'].cpu().numpy(),dtype=jnp.int32),
            tokenized_prompt_mask=jnp.asarray(batch['observation.language.attention_mask'].cpu().numpy()))
        self._key,key=jax.random.split(self._key)
        kwargs={} if noise is None else {'noise':jnp.asarray(noise.detach().cpu().numpy())}
        result=self.predict(key,obs,**kwargs)
        return torch.from_numpy(np.asarray(jax.block_until_ready(result))[...,:6].copy())

    def select_action(self,batch):
        if not self._action_queue:
            chunk=self.predict_action_chunk(batch)[:,:self.config.n_action_steps]
            self._action_queue.extend(chunk.transpose(0,1))
        return self._action_queue.popleft()
