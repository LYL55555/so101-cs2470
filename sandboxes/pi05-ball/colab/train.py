"""Colab-only expert adaptation from the published step4999 ball checkpoint."""
import argparse
import fcntl
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import signal
import statistics
import sys
import time

BALL = Path(__file__).resolve().parents[1]
PI05 = BALL.parent / 'pi05'
sys.path[:0] = [str(BALL), str(PI05 / 'colab')]
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1', WANDB_MODE='disabled')

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.random_utils import get_rng_state, set_rng_state
from lerobot.utils.train_utils import save_training_state, load_training_state
from drive_backup import VerifiedDriveStore
from evaluation_v2 import evaluate, selection_metrics, write_json, VERSION
from retention_v2 import cleanup, space_check, records, SCORE_KEY, candidate_scores
from event_timing_v2 import supplement
from finetune_pipeline import (BASE_SHA, REVISION, FORMAT, TASK, digest, make_config,
                               load_policy, NativePreprocessor, NativePostprocessor)


class StepBatches:
    """Full logical batches; step-indexed sampling survives restarts/prefetch."""
    def __init__(self, size, batch_size, start, stop, seed):
        self.size, self.batch_size, self.start, self.stop, self.seed = size, batch_size, start, stop, seed

    def __iter__(self):
        for step in range(self.start, self.stop):
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, step]))
            yield rng.integers(0, self.size, size=self.batch_size).tolist()

    def __len__(self):
        return self.stop - self.start


def lr_factor(step, steps=5000, warmup=500):
    if step < warmup:
        return (step + 1) / warmup
    fraction = min(1., (step - warmup) / max(1, steps - warmup))
    return .1 + .9 * .5 * (1 + math.cos(math.pi * fraction))


def scheduled_lr_factor(step, plan):
    if plan['kind'] == 'initial_cosine':
        return lr_factor(step, plan['target_steps'], plan.get('warmup_steps', 500))
    if plan['kind'] != 'continued_cosine':
        raise ValueError('Unknown saved learning-rate schedule')
    fraction = min(1., max(0., (step - plan['anchor_step']) / max(1, plan['target_steps'] - plan['anchor_step'])))
    floor = plan.get('floor_multiplier', .1)
    return floor + (plan['anchor_multiplier'] - floor) * .5 * (1 + math.cos(math.pi * fraction))


def subset(raw, lo, hi):
    return {key: value[lo:hi] if isinstance(value, (torch.Tensor, list)) else value for key, value in raw.items()}



def verify_archive_directory(directory):
    directory = Path(directory).resolve()
    manifest = json.loads((directory / 'BACKUP_COMPLETE.json').read_text())
    for name, expected in manifest.items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory) or digest(path) != expected:
            raise ValueError(f'Corrupt checkpoint file: {name}')


def store_for(parent, folder, run_id):
    if not folder:
        return VerifiedDriveStore(parent, run_id)
    import google.auth
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload
    credentials, _ = google.auth.default()
    api = build('drive', 'v3', credentials=credentials, cache_discovery=False)
    info = api.files().get(fileId=folder, fields='id,name,mimeType,ownedByMe,trashed,appProperties').execute()
    props = info.get('appProperties', {})
    if (not info.get('ownedByMe') or info.get('trashed') or props.get('managed_by') != 'so101-forge-pi05'
            or props.get('run_id') != run_id or info['mimeType'] != 'application/vnd.google-apps.folder'):
        raise ValueError('Resume folder must be this exact owned managed training run')
    store = VerifiedDriveStore.__new__(VerifiedDriveStore)
    store.api, store.media_factory, store.folder_id, store.run_id = api, MediaFileUpload, folder, run_id
    return store


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--drive-parent')
    parser.add_argument('--drive-run-folder')
    parser.add_argument('--steps', type=int, default=5000)
    parser.add_argument('--extend-target', action='store_true', help='Explicitly extend a resumed target with continuous LR decay; keep optimizer/RNG/batch')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--microbatch-size', type=int, default=16)
    parser.add_argument('--save-freq', type=int, default=500)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--video-backend', choices=('torchcodec', 'pyav'), default='pyav',
                        help='PyAV avoids the observed TorchCodec packet/seek failure; frame timestamps remain checked')
    parser.add_argument('--max-hours', type=float, default=0, help='0: run to target steps; positive: optional session cap')
    parser.add_argument('--cleanup-dominated', action='store_true', help='Delete only v2-comparable dominated archives after verified backup; default dry run')
    parser.add_argument('--archive-budget-gib', type=float, default=0, help='0: use actual Drive free space, preserving reserve')
    parser.add_argument('--drive-reserve-gib', type=float, default=5)
    parser.add_argument('--expected-account', help='Google account used for checkpoint storage')
    parser.add_argument('--smoke', action='store_true', help='Three transient updates; no checkpoint or Drive writes')
    parser.add_argument('--expected-gpu', choices=('A100', 'H100', 'G4'), help='Refuse a different GPU, including Colab fallback allocations')
    args = parser.parse_args()
    budget_started = time.monotonic()
    deadline = budget_started + args.max_hours * 3600 if args.max_hours > 0 else None
    reserve_seconds = min(1200, args.max_hours * 3600 / 5)
    if sys.platform != 'linux' or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Run training on Colab A100/H100/G4 CUDA/BF16, never on the Mac')
    if torch.cuda.get_device_properties(0).total_memory < 35 * 1024**3:
        raise RuntimeError('This FP32-master expert run requires A100-class >=35GiB VRAM')
    gpu_name = torch.cuda.get_device_name(0)
    expected_name = 'RTX PRO 6000' if args.expected_gpu == 'G4' else args.expected_gpu
    if expected_name and expected_name not in gpu_name:
        raise RuntimeError(f'Requested {args.expected_gpu}, received {gpu_name}; refusing a fallback run')
    if not (args.batch_size >= args.microbatch_size > 0 and args.steps > 500 and args.save_freq > 0 and args.max_hours >= 0 and args.archive_budget_gib >= 0 and args.drive_reserve_gib > 0):
        parser.error('Invalid steps, microbatch or save interval')
    if args.output.exists():
        raise FileExistsError('Choose a new local output directory, including on resume')
    if not args.smoke and not (args.drive_parent or args.drive_run_folder):
        parser.error('Verified Drive checkpoint backup is required')
    if not args.smoke and not args.expected_account:
        parser.error('Provide --expected-account for the Google Drive backup')
    if args.drive_run_folder and not args.resume:
        parser.error('An existing Drive run is used only with a verified resume checkpoint')
    (BALL / 'outputs').mkdir(exist_ok=True)
    training_lock = (BALL / 'outputs/.cuda-training.lock').open('a')
    try:
        fcntl.flock(training_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError('A trainer is already active in this VM; do not launch a duplicate')
    torch.manual_seed(2470); np.random.seed(2470)
    torch.backends.cuda.matmul.allow_tf32 = True
    dataset = BALL / 'datasets/red_ball_v1'
    manifest = json.loads((dataset / 'manifest.json').read_text())
    if manifest['norm_stats_sha256'] != digest(dataset / 'norm_stats.json') or manifest['task'] != TASK:
        raise ValueError('Dataset/statistics contract changed')
    stats = json.loads((dataset / 'norm_stats.json').read_text())
    config = make_config('cuda', training=True)
    policy = load_policy(BALL / 'models/converted', config, expected_sha=BASE_SHA)
    trainable = {name: parameter for name, parameter in policy.named_parameters() if parameter.requires_grad}
    if not trainable or any('paligemma_with_expert.paligemma.' in name for name in trainable):
        raise RuntimeError('Expected frozen VLM and trainable action expert/projections only')
    optimizer = torch.optim.AdamW(list(trainable.values()), lr=1e-5, betas=(.9, .95), eps=1e-8, weight_decay=.01)
    schedule_plan = {'kind': 'initial_cosine', 'target_steps': args.steps, 'warmup_steps': 500}
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: scheduled_lr_factor(step, schedule_plan))
    pre = NativePreprocessor(stats, 'cuda')
    start, previous_contract = 0, None
    if args.resume:
        verify_archive_directory(args.resume)
        previous_contract = json.loads((args.resume / 'pretrained_model/red_ball_contract.json').read_text())
        if (previous_contract['format'] != FORMAT or previous_contract['weight_format'] != 'red-ball-expert-overlay-v1'
                or previous_contract['source_base_sha256'] != BASE_SHA or previous_contract['dataset_manifest_sha256'] != digest(dataset / 'manifest.json')
                or previous_contract['batch_size'] != args.batch_size
                or previous_contract['norm_stats_sha256'] != digest(dataset / 'norm_stats.json')):
            raise ValueError('Resume must keep initialization, split, statistics and batch')
        old_target = previous_contract['target_steps']
        extending_target = args.steps != old_target
        if extending_target and not (args.extend_target and args.steps > old_target):
            raise ValueError('Changing a resumed target requires --extend-target and a larger target')
        saved_plan = previous_contract.get('lr_schedule', {'kind': 'initial_cosine', 'target_steps': old_target, 'warmup_steps': 500})
        if saved_plan['target_steps'] != old_target:
            raise ValueError('Saved schedule target differs from checkpoint contract')
        patch = load_file(str(args.resume / 'pretrained_model/model.safetensors'))
        if set(patch) != set(trainable):
            raise ValueError('Resume expert tensor keys differ')
        with torch.no_grad():
            for name, parameter in trainable.items():
                if patch[name].shape != parameter.shape or patch[name].dtype != torch.float32:
                    raise ValueError(f'Resume tensor shape/dtype: {name}')
                parameter.copy_(patch[name].to('cuda'))
        start, optimizer, scheduler = load_training_state(args.resume, optimizer, scheduler)
        if start != previous_contract['step'] or scheduler.last_epoch != start:
            raise ValueError('Resume global step/scheduler mismatch')
        schedule_plan.clear()
        if extending_target:
            group = optimizer.param_groups[0]
            schedule_plan.update(kind='continued_cosine', target_steps=args.steps,
                anchor_step=start, anchor_multiplier=group['lr'] / group['initial_lr'],
                floor_multiplier=.1, previous_target_steps=old_target)
        else:
            schedule_plan.update(saved_plan)
        expected_lr = optimizer.param_groups[0]['initial_lr'] * scheduled_lr_factor(start, schedule_plan)
        if not math.isclose(optimizer.param_groups[0]['lr'], expected_lr, rel_tol=1e-8, abs_tol=1e-12):
            raise ValueError('Resumed learning rate is discontinuous')
    if start >= args.steps:
        raise ValueError('This checkpoint already reached the requested target')
    stop = min(args.steps, start + 3) if args.smoke else args.steps
    delta = {'action': [i / 15 for i in range(15)]}
    train = LeRobotDataset('local/red_ball_train', root=dataset / 'train', video_backend=args.video_backend, delta_timestamps=delta)
    validation = LeRobotDataset('local/red_ball_validation', root=dataset / 'validation', video_backend=args.video_backend, delta_timestamps=delta)
    loader = torch.utils.data.DataLoader(train,
        batch_sampler=StepBatches(len(train), args.batch_size, start, stop, 2470),
        num_workers=args.workers, pin_memory=True,
        generator=torch.Generator().manual_seed(2470),
        **({'prefetch_factor': 1, 'persistent_workers': True} if args.workers else {}))
    run_id = previous_contract['run_id'] if previous_contract else args.output.name
    store = None if args.smoke else store_for(args.drive_parent, args.drive_run_folder, run_id)
    if store:
        account = store.api.about().get(fields='user(emailAddress)').execute()['user']['emailAddress']
        if account != args.expected_account:
            raise ValueError(f'Wrong authenticated training account: {account}')
        capacity = space_check(store, budget_gib=args.archive_budget_gib, reserve_gib=args.drive_reserve_gib)
        if not capacity['ok']:
            raise RuntimeError('Insufficient protected-checkpoint staging capacity: ' + json.dumps(capacity))
    args.output.mkdir(parents=True)
    state = {'source_repo': 'abdul004/pi05_so101_checkpoint', 'source_revision': REVISION,
        'source_checkpoint_step': 4999, 'fresh_optimizer': not bool(args.resume),
        'start_adaptation_step': start, 'target_adaptation_steps': args.steps,
        'effective_batch_size': args.batch_size, 'microbatch_size': args.microbatch_size,
        'gpu': torch.cuda.get_device_name(0), 'train_episodes': train.num_episodes,
        'validation_episodes': validation.num_episodes, 'trainable_parameters': sum(p.numel() for p in trainable.values()),
        'precision': 'FP32 master weights and Adam; CUDA BF16 autocast',
        'drive_run_folder': store.folder_id if store else None, 'run_id': run_id,
        'physical_robot_access': False, 'smoke_only': args.smoke, 'lr_schedule': dict(schedule_plan),
        'eval_version': VERSION, 'video_backend': args.video_backend, 'account': args.expected_account, 'max_session_hours': args.max_hours,
        'archive_budget_gib': args.archive_budget_gib, 'drive_reserve_gib': args.drive_reserve_gib, 'cleanup_comparable_dominated': args.cleanup_dominated}
    print('TRAINING_SETUP ' + json.dumps(state), flush=True)
    evaluation_datasets = {'train': train, 'validation': validation}
    baseline = evaluate(policy, pre, stats, evaluation_datasets, dataset, device='cuda',
                        output=args.output / f'evaluation-step-{start:06d}',
                        checkpoint_hash=previous_contract['model_sha256'] if previous_contract else BASE_SHA)
    print('INITIAL_VALIDATION ' + json.dumps({'version': VERSION, 'cohort': baseline['cohort'],
                                             'scores': selection_metrics(baseline)}), flush=True)
    def publish_score(identity, report):
        compact = {k: round(v, 6) if v is not None else None for k, v in candidate_scores(report).items()}
        value = json.dumps(compact, separators=(',', ':'))
        if len(SCORE_KEY.encode()) + len(value.encode()) > 124:
            raise ValueError('Drive score property exceeds its byte limit')
        store.api.files().update(fileId=identity, body={'appProperties': {
            'red_ball_eval_cohort': report['cohort'], SCORE_KEY: value}}, fields='id').execute()

    if store:
        supplement(args.output / f'evaluation-step-{start:06d}')
        store.upload(args.output / f'evaluation-step-{start:06d}/evaluation.json', name=f'evaluation_v2_step_{start:06d}.json')
        for item in records(store):
            if item['name'] == f'checkpoint_step_{start:06d}.tar':
                publish_score(item['id'], baseline)
    # Old red_ball_score is never read. Legacy archives remain protected until rescored.
    best = None
    timings, losses = [], []
    completed = start; interrupted = False

    def save(step):
        nonlocal best, reserve_seconds
        directory = args.output / 'checkpoints' / f'{step:06d}'
        if directory.exists():
            return
        pretrained = directory / 'pretrained_model'; pretrained.mkdir(parents=True)
        patch = {name: parameter.detach().cpu().contiguous() for name, parameter in trainable.items()}
        save_file(patch, pretrained / 'model.safetensors'); del patch
        shutil.copy2(dataset / 'norm_stats.json', pretrained / 'norm_stats.json')
        config.save_pretrained(pretrained)
        contract = {'format': FORMAT, 'weight_format': 'red-ball-expert-overlay-v1',
            'source_base_sha256': BASE_SHA, 'source_revision': REVISION, 'source_checkpoint_step': 4999,
            'step': step, 'target_steps': args.steps, 'run_id': run_id, 'task': TASK, 'fps': 15, 'horizon': 15,
            'batch_size': args.batch_size, 'microbatch_size': args.microbatch_size,
            'camera_config': manifest['camera_config'], 'calibration_snapshot': manifest['calibration_snapshot'],
            'joint_order': manifest['joint_order'], 'action_representation': manifest['action_representation'],
            'norm_stats_sha256': digest(pretrained / 'norm_stats.json'),
            'dataset_manifest_sha256': digest(dataset / 'manifest.json'),
            'model_sha256': digest(pretrained / 'model.safetensors'), 'trainable_tensor_names': sorted(trainable),
            'physical_task_success_verified': False, 'lr_schedule': dict(schedule_plan), 'trainer_sha256': digest(Path(__file__))}
        (pretrained / 'red_ball_contract.json').write_text(json.dumps(contract, indent=2) + '\n')
        save_training_state(directory, step, optimizer, scheduler)
        save_started = time.monotonic()
        # Persist the complete optimizer update before lengthy scoring. A sidecar
        # supplies the eventual v2 report; a pending archive is never a quality pass.
        write_json(directory / 'held-out-evaluation.json', {'eval_version': VERSION,
            'status': 'PENDING_VERSIONED_SIDECAR', 'physical_success_verified': False})
        backed = store.checkpoint(directory, step)
        progress = {**state, 'completed_step': step, 'latest': backed,
                    'best': best, 'evaluation_status': 'pending_v2'}
        write_json(args.output / 'progress.json', progress)
        store.upload(args.output / 'progress.json', name=f'progress_step_{step:06d}_backup_verified.json')
        print('BACKUP_VERIFIED_BEFORE_EVALUATION ' + json.dumps(backed), flush=True)
        result = evaluate(policy, pre, stats, evaluation_datasets, dataset, device='cuda',
                          output=args.output / f'evaluation-step-{step:06d}', checkpoint_hash=contract['model_sha256'])
        publish_score(backed['file_id'], result)
        supplement(args.output / f'evaluation-step-{step:06d}')
        retention = cleanup(store, result['cohort'], backed['file_id'], apply=args.cleanup_dominated)
        write_json(args.output / 'retention-plan.json', retention)
        best = {'cohort': result['cohort'], 'candidates': retention['keep'], 'unique_best_claimed': False}
        progress = {**state, 'completed_step': step, 'latest': backed, 'best': best,
                    'validation': {'version': VERSION, 'cohort': result['cohort'], 'scores': selection_metrics(result)},
                    'retention': retention, 'median_step_seconds': statistics.median(timings[-50:]) if timings else None}
        write_json(args.output / 'progress.json', progress)
        store.upload(args.output / 'progress.json', name=f'progress_step_{step:06d}.json')
        store.upload(args.output / f'evaluation-step-{step:06d}/evaluation.json', name=f'evaluation_v2_step_{step:06d}.json')
        store.upload(args.output / f'evaluation-step-{step:06d}/event-timing.json', name=f'event_timing_v2_step_{step:06d}.json')
        reserve_seconds = max(1200, (time.monotonic() - save_started) * 1.5)
        # Delete only this process's previous local checkpoint directories after cloud verification.
        for old in (args.output / 'checkpoints').iterdir():
            if old.is_dir() and old.name.isdigit() and int(old.name) < step:
                shutil.rmtree(old)
        print('VERIFIED_CHECKPOINT ' + json.dumps(progress), flush=True)
        capacity = space_check(store, budget_gib=args.archive_budget_gib, reserve_gib=args.drive_reserve_gib)
        if not capacity['ok']:
            stop_requested(None, None)
            print('STOPPING_STORAGE_BUDGET ' + json.dumps(capacity), flush=True)

    def stop_requested(signum, frame):
        nonlocal interrupted
        interrupted = True  # Save after this complete optimizer update.

    signal.signal(signal.SIGTERM, stop_requested)
    signal.signal(signal.SIGINT, stop_requested)
    try:
        previous = time.perf_counter()
        for global_step, raw in zip(range(start, stop), loader):
            if interrupted or (deadline is not None and time.monotonic() >= deadline - reserve_seconds):
                break
            policy.train(); optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.
            for lo in range(0, args.batch_size, args.microbatch_size):
                hi = min(args.batch_size, lo + args.microbatch_size)
                batch = pre(subset(raw, lo, hi))
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss, _ = policy.forward(batch)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite loss; no optimizer step')
                weight = (hi - lo) / args.batch_size
                (loss * weight).backward(); loss_sum += loss.detach().item() * weight
            norm = torch.nn.utils.clip_grad_norm_(list(trainable.values()), 1., error_if_nonfinite=True)
            optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize(); completed = global_step + 1
            elapsed = time.perf_counter() - previous; timings.append(elapsed); losses.append(loss_sum)
            if completed % 10 == 0 or args.smoke:
                median = statistics.median(timings[-50:])
                print(json.dumps({'step': completed, 'loss': loss_sum, 'grad_norm': norm.item(),
                    'lr': optimizer.param_groups[0]['lr'], 'seconds_per_step': median,
                    'session_budget_hours_remaining': max(0, deadline-time.monotonic())/3600 if deadline is not None else None,
                    'remaining_training_hours': (args.steps - completed) * median / 3600}), flush=True)
            if not args.smoke and completed % args.save_freq == 0:
                save(completed)
            previous = time.perf_counter()
    except KeyboardInterrupt:
        interrupted = True
        optimizer.zero_grad(set_to_none=True)
    except BaseException as exc:
        (args.output / 'FAILURE.json').write_text(json.dumps({'last_complete_step': completed, 'error': str(exc),
            'instruction': 'Resume a server-verified archive; no partial optimizer update is checkpointed.'}) + '\n')
        raise
    if not args.smoke and completed > start:
        save(completed)
    result = {**state, 'completed_step': completed, 'interrupted_or_budget_reached': completed < args.steps,
              'median_step_seconds': statistics.median(timings[1:] or timings) if timings else None,
              'estimated_5000_training_hours': 5000 * statistics.median(timings[1:] or timings) / 3600 if timings else None,
              'estimated_target_training_hours': args.steps * statistics.median(timings[1:] or timings) / 3600 if timings else None,
              'peak_cuda_gib': torch.cuda.max_memory_allocated() / 1024**3, 'best': best}
    (args.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    if store:
        store.upload(args.output / 'result.json', name=f'result_step_{completed:06d}.json')
    print('TRAINING_RESULT ' + json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
