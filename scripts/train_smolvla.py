#!/usr/bin/env python3
"""Local native-coordinate SmolVLA fine-tuning using the Hiwonder training loop. No hardware/upload."""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['WANDB_MODE'] = 'disabled'
os.environ['ACCELERATE_MIXED_PRECISION'] = 'no'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, type=Path)
    parser.add_argument('--checkpoint', type=Path, default=Path('models/smolvla_base'))
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=2470)
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error('Steps, batch size, and learning rate must be positive.')
    if args.output.exists():
        parser.error('Use a new output directory; existing checkpoints are preserved.')

    import torch
    from accelerate import Accelerator
    from lerobot.configs.default import DatasetConfig
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.configs.types import FeatureType
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from lerobot.datasets.feature_utils import dataset_to_policy_features
    from lerobot.scripts.lerobot_train import train
    from smolvla_runtime import load_dataset_stats

    dataset = args.dataset.resolve()
    load_dataset_stats(dataset)  # Reject diagnostic/faulted/wrong-coordinate metadata.
    if not torch.backends.mps.is_available():
        raise RuntimeError('MPS is required for this local training command.')
    accelerator = Accelerator(mixed_precision='no', step_scheduler_with_optimizer=False)
    if accelerator.device.type != 'mps':
        raise RuntimeError(f'Accelerate selected {accelerator.device}, expected MPS.')
    metadata = LeRobotDatasetMetadata(f'local/{dataset.name}', root=dataset)
    features = dataset_to_policy_features(metadata.features)
    policy = PreTrainedConfig.from_pretrained(args.checkpoint.resolve(), local_files_only=True)
    policy.pretrained_path = args.checkpoint.resolve()
    policy.device = 'mps'
    policy.use_amp = False
    policy.push_to_hub = False
    policy.input_features = {k: v for k, v in features.items() if v.type != FeatureType.ACTION}
    policy.output_features = {k: v for k, v in features.items() if v.type == FeatureType.ACTION}
    policy.freeze_vision_encoder = True
    policy.train_expert_only = True
    policy.train_state_proj = True
    policy.optimizer_lr = args.lr
    policy.scheduler_warmup_steps = min(20, max(1, args.steps // 10))
    policy.scheduler_decay_steps = args.steps
    policy.scheduler_decay_lr = args.lr * 0.1
    cfg = TrainPipelineConfig(
        dataset=DatasetConfig(repo_id=f'local/{dataset.name}', root=str(dataset),
                              video_backend='torchcodec'),
        policy=policy, output_dir=args.output.resolve(), job_name=f'smolvla_{dataset.name}',
        seed=args.seed, num_workers=0, batch_size=args.batch_size, steps=args.steps,
        eval_freq=0, log_freq=1 if args.steps <= 20 else 10,
        save_freq=args.steps, save_checkpoint=True,
    )
    train(cfg, accelerator=accelerator)
    checkpoint = (args.output / 'checkpoints/last/pretrained_model').resolve()
    calibration_path = Path.home() / '.cache/huggingface/lerobot/calibration/robots/so_follower/follower.json'
    contract = {
        'coordinate_mode': 'dataset', 'swap_policy_views': False,
        'dataset_root': str(dataset), 'fps': metadata.fps,
        'stats_sha256': hashlib.sha256((dataset / 'meta/stats.json').read_bytes()).hexdigest(),
        'camera_order': list(policy.image_features),
        'task_instructions': [str(t) for t in metadata.tasks.index.tolist()],
        'joint_order': metadata.features['action']['names'],
        'calibration_snapshot': json.loads(calibration_path.read_text()) if calibration_path.exists() else None,
        'steps': args.steps, 'seed': args.seed, 'source_checkpoint': str(args.checkpoint.resolve()),
        'independent_training_episodes': metadata.total_episodes,
        'task_success_verified': False, 'generalization_validated': False,
    }
    (checkpoint / 'training_contract.json').write_text(json.dumps(contract, indent=2) + '\n')
    print(f'Trained checkpoint and native-coordinate contract: {checkpoint}', flush=True)


if __name__ == '__main__':
    main()
