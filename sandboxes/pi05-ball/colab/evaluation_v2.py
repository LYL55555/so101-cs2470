"""Versioned, paired offline imitation evaluation. No hardware or optimizer access."""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import numpy as np

BALL = Path(__file__).resolve().parents[1]
VERSION = 'red-ball-eval-v2.0'
PROTOCOL = dict(version=VERSION, horizon=15, stride=15, seed=2470,
                event_offsets=[-15, -5, 0, 5, 15], relative_low=.35,
                relative_high=.65, confirmation_frames=3, minimum_span_pp=1.,
                label_quantiles=[.05, .95], train_subset_episodes=13,
                action_points=[1, 5, 15], padding='full_windows_only')


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def numeric(root):
    import pyarrow.parquet as pq
    import pyarrow as pa
    table = pa.concat_tables([pq.read_table(p) for p in sorted((Path(root) / 'data').rglob('*.parquet'))])
    return {key: np.asarray(table[key].to_pylist()) for key in ('episode_index', 'observation.state', 'action')}


def select_train(sources):
    """Proportional day strata, with deterministic largest-remainder allocation."""
    groups = {}
    for i, name in enumerate(sources):
        groups.setdefault(name.removeprefix('pi05_red_ball_basket_')[:8], []).append(i)
    size = min(PROTOCOL['train_subset_episodes'], len(sources))
    exact = {day: len(ids) * size / len(sources) for day, ids in groups.items()}
    counts = {day: int(n) for day, n in exact.items()}
    for day in sorted(groups, key=lambda k: (-(exact[k] - counts[k]), k))[:size - sum(counts.values())]:
        counts[day] += 1
    rng = random.Random(PROTOCOL['seed']); selected = []
    for day, ids in sorted(groups.items()):
        ids = list(ids); rng.shuffle(ids); selected.extend(ids[:counts[day]])
    return sorted(selected)


def events(gripper):
    lo, hi = np.quantile(gripper, PROTOCOL['label_quantiles'])
    scale = {'q05': float(lo), 'q95': float(hi), 'span_pp': float(hi - lo),
             'reliable': bool(hi - lo >= PROTOCOL['minimum_span_pp'])}
    if not scale['reliable']:
        return scale, []
    relative = (gripper - lo) / (hi - lo)
    phase = None; pending = None; count = 0; first = 0; result = []
    for frame, value in enumerate(relative):
        level = 'large' if value >= .65 else 'small' if value <= .35 else None
        if level is None or level == phase:
            pending = None; count = 0; continue
        if level != pending:
            pending = level; count = 1; first = frame
        else:
            count += 1
        if count == PROTOCOL['confirmation_frames']:
            if phase is not None:
                result.append({'frame': first, 'confirmed_frame': frame,
                               'direction': 'opening_event' if level == 'large' else 'closing_event'})
            phase = level; pending = None; count = 0
    return scale, result


def build_plan(root):
    root = Path(root); manifest = json.loads((root / 'manifest.json').read_text())
    if set(manifest['train_sources']) & set(manifest['validation_sources']):
        raise ValueError('Train/validation episode leakage')
    plan = {'protocol': PROTOCOL, 'dataset_sha256': file_hash(root / 'manifest.json'),
            'stats_sha256': file_hash(root / 'norm_stats.json'), 'splits': {}}
    for split in ('train', 'validation'):
        data = numeric(root / split); sources = manifest[split + '_sources']
        chosen = select_train(sources) if split == 'train' else list(range(len(sources)))
        windows, episodes = [], []
        for ep in chosen:
            rows = np.flatnonzero(data['episode_index'] == ep)
            if len(rows) < 15 or not np.all(np.diff(rows) == 1):
                raise ValueError('Need contiguous complete episodes of at least 15 frames')
            lo, hi = int(rows[0]), int(rows[-1] + 1)
            scale, detected = events(data['action'][lo:hi, 5])
            membership = {}
            uniform = sorted(set(range(0, hi - lo - 14, 15)) | {hi - lo - 15})
            for start in uniform:
                membership.setdefault(start, set()).add('uniform')
            for event in detected:
                for offset in PROTOCOL['event_offsets']:
                    start = min(max(0, event['frame'] + offset), hi - lo - 15)
                    membership.setdefault(start, set()).add(event['direction'])
            episodes.append(dict(episode=ep, source=sources[ep], begin=lo, end=hi,
                                 scale=scale, events=detected))
            for start, groups in sorted(membership.items()):
                windows.append(dict(index=lo + start, episode=ep, source=sources[ep],
                                    frame=start, episode_frames=hi-lo, groups=sorted(groups), scale=scale))
        plan['splits'][split] = dict(episodes=episodes, windows=windows)
    plan['plan_sha256'] = fingerprint(plan)
    return plan


def train_mean(root):
    """All training origins; use the actual tail-clamped 15-step training labels."""
    data = numeric(Path(root) / 'train'); totals = np.zeros((15, 6)); count = 0
    for ep in np.unique(data['episode_index']):
        ids = np.flatnonzero(data['episode_index'] == ep)
        state, action = data['observation.state'][ids], data['action'][ids]
        targets = action[np.minimum(np.arange(len(ids))[:, None] + np.arange(15), len(ids)-1)].copy()
        targets[..., :5] -= state[:, None, :5]
        totals += targets.sum(axis=0); count += len(ids)
    return totals / count


def shape_metrics(predicted, label):
    output = []
    for joint in range(6):
        p, y = predicted[..., joint].reshape(-1), label[..., joint].reshape(-1)
        ps, ys = float(np.std(p)), float(np.std(y))
        pspan, yspan = float(np.ptp(np.quantile(p, [.05, .95]))), float(np.ptp(np.quantile(y, [.05, .95])))
        output.append(dict(std_ratio=ps / ys if ys > 1e-8 else None,
                           span_ratio=pspan / yspan if yspan > 1e-8 else None,
                           correlation=float(np.corrcoef(p, y)[0, 1]) if min(ps, ys) > 1e-8 else None,
                           constant_prediction=ps < 1e-8, label_std=ys, prediction_std=ps))
    return output


def summarize(pred, target, states, windows, stats):
    span = np.asarray(stats['actions']['q99'][:6]) - np.asarray(stats['actions']['q01'][:6]) + 1e-6
    result = {}
    for group in ('all', 'uniform', 'opening_event', 'closing_event'):
        ids = [i for i, w in enumerate(windows) if group == 'all' or group in w['groups']]
        if not ids:
            result[group] = {'windows': 0, 'metrics': None}; continue
        p, y, s = pred[ids], target[ids], states[ids]
        error = p - y; normalized_error = error * 2 / span
        low = np.array([windows[i]['scale']['q05'] for i in ids])[:, None]
        width = np.array([windows[i]['scale']['span_pp'] for i in ids])[:, None]
        reliable = np.array([windows[i]['scale']['reliable'] for i in ids])[:, None]
        yr = (y[..., 5] - low) / np.maximum(width, 1e-8)
        pr = (p[..., 5] - low) / np.maximum(width, 1e-8)
        points = {}
        for n in (1, 5, 15):
            j = n - 1; eligible = reliable[:, 0] & (yr[:, j] >= .65)
            numerator = int(np.sum(eligible & (pr[:, j] <= .35))); denominator = int(eligible.sum())
            points[str(n)] = dict(native_mae_by_joint=np.abs(error[:, j]).mean(0).tolist(),
                native_bias_by_joint=error[:, j].mean(0).tolist(),
                native_rmse_by_joint=np.sqrt(np.mean(error[:, j] ** 2, 0)).tolist(),
                normalized_rmse=float(np.sqrt(np.mean(normalized_error[:, j] ** 2))),
                false_close=dict(numerator=numerator, denominator=denominator,
                                 rate=numerator / denominator if denominator else None))
        pd, yd = p.copy(), y.copy(); pd[..., :5] -= s[:, None, :5]; yd[..., :5] -= s[:, None, :5]
        result[group] = dict(windows=len(ids), normalized_rmse=float(np.sqrt(np.mean(normalized_error ** 2))),
            native_mae_by_joint=np.abs(error).mean((0, 1)).tolist(),
            native_rmse_by_joint=np.sqrt(np.mean(error ** 2, (0, 1))).tolist(),
            native_bias_by_joint=error.mean((0, 1)).tolist(), points=points,
            cumulative_normalized_rmse={str(n): float(np.sqrt(np.mean(normalized_error[:, :n] ** 2))) for n in (1, 5, 15)},
            amplitude_delta_first5_absolute_gripper=shape_metrics(pd, yd))
    return result


def window_errors(pred, target, windows):
    rows = []
    for p, y, w in zip(pred, target, windows):
        row = {k: w[k] for k in ('index', 'episode', 'source', 'frame', 'episode_frames', 'groups')}
        row['relative_episode_position'] = w['frame'] / max(1, w['episode_frames']-1)
        row['id6_mae_pp'] = float(np.abs(p[:, 5] - y[:, 5]).mean())
        row['id6_points'] = {str(n): dict(predicted=float(p[n-1, 5]), label=float(y[n-1, 5]),
                                         signed_error=float(p[n-1, 5]-y[n-1, 5])) for n in (1, 5, 15)}
        rows.append(row)
    return sorted(rows, key=lambda row: -row['id6_mae_pp'])


def evaluate(policy, pre, stats, datasets, root, *, device, output=None, checkpoint_hash=None):
    import torch
    from finetune_pipeline import NativePostprocessor
    from lerobot.utils.random_utils import get_rng_state, set_rng_state
    root = Path(root); plan = build_plan(root); mean = train_mean(root)
    noise = torch.randn((1, 15, 32), generator=torch.Generator().manual_seed(PROTOCOL['seed']))
    identity = dict(version=VERSION, plan_sha256=plan['plan_sha256'], protocol=PROTOCOL,
        backend=device, video_backends={s: getattr(ds, '_video_backend', None) for s, ds in datasets.items()},
        dtype='bf16-autocast-fp32-master' if device == 'cuda' else 'float32',
        torch=torch.__version__, noise_sha256=hashlib.sha256(noise.numpy().tobytes()).hexdigest(),
        evaluator_sha256=file_hash(__file__), preprocessor_sha256=file_hash(BALL / 'finetune_pipeline.py'))
    cohort = fingerprint(identity)
    report = dict(eval_version=VERSION, cohort=cohort, identity=identity,
                  checkpoint_sha256=checkpoint_hash, plan=plan, splits={}, physical_success_verified=False)
    was_training = policy.training; rng = get_rng_state(); start = time.monotonic()
    try:
        policy.eval()
        for split, ds in datasets.items():
            windows = plan['splits'][split]['windows']; predictions, targets, states = [], [], []
            cache = Path(output) / f'{split}-predictions.npz' if output else None
            cached = None
            if cache and cache.exists():
                with np.load(cache, allow_pickle=False) as saved:
                    if str(saved['cohort']) != cohort or str(saved['checkpoint']) != str(checkpoint_hash):
                        raise ValueError('Cached predictions belong to another checkpoint/protocol/backend')
                    cached = saved['prediction'].copy()
            for i, window in enumerate(windows):
                try:
                    raw = ds[window['index']]
                except Exception as exc:
                    raise RuntimeError(f"Dataset read failed: split={split}, index={window['index']}, "
                                       f"episode={window['episode']}, frame={window['frame']}") from exc
                batch = pre(raw)
                post = NativePostprocessor(stats); post.origin = batch['_native_origin']
                target = torch.as_tensor(raw['action']).reshape(15, 6).numpy()
                if cached is not None and i < len(cached):
                    native = cached[i]
                else:
                    amp = torch.autocast('cuda', dtype=torch.bfloat16) if device == 'cuda' else nullcontext()
                    with torch.inference_mode(), amp:
                        predicted = policy.predict_action_chunk(batch, noise=noise.to(device))
                        if not torch.isfinite(predicted).all():
                            raise FloatingPointError('Nonfinite full-chunk prediction')
                        native = post(predicted).float().cpu().numpy()[0]
                predictions.append(native); targets.append(target); states.append(batch['_native_origin'][0])
                if (i+1) % 25 == 0 or i+1 == len(windows):
                    print(json.dumps(dict(evaluation=VERSION, split=split, windows=i+1, total=len(windows))), flush=True)
                    if cache:
                        cache.parent.mkdir(parents=True, exist_ok=True)
                        temporary = cache.with_suffix('.partial.npz')
                        np.savez_compressed(temporary, prediction=np.asarray(predictions),
                            target=np.asarray(targets), states=np.asarray(states), cohort=cohort,
                            checkpoint=str(checkpoint_hash), noise=noise.numpy())
                        temporary.replace(cache)
            p, y, s = map(np.asarray, (predictions, targets, states))
            hold = np.repeat(s[:, None, :], 15, axis=1)
            lo, hi = (np.asarray(stats['actions'][k][:6]) for k in ('q01', 'q99'))
            zero = np.broadcast_to((lo+hi+1e-6)/2, y.shape).copy(); zero[..., :5] += s[:, None, :5]
            avg = np.broadcast_to(mean, y.shape).copy(); avg[..., :5] += s[:, None, :5]
            report['splits'][split] = dict(model=summarize(p, y, s, windows, stats),
                baselines={name: summarize(value, y, s, windows, stats) for name, value in
                           [('hold_current', hold), ('normalized_zero_midquantile', zero), ('training_horizon_mean', avg)]},
                windows_by_id6_error=window_errors(p, y, windows))
        report['seconds'] = time.monotonic() - start
        if output: write_json(Path(output) / 'evaluation.json', report)
        return report
    finally:
        policy.train(was_training); set_rng_state(rng)


def selection_metrics(report):
    group = report['splits']['validation']['model']['all']
    # Separate objectives; no mixed-unit weighted scalar or forced single best.
    return {'overall': group['normalized_rmse'], 'id6': group['native_mae_by_joint'][5],
            'id6_opening': report['splits']['validation']['model']['opening_event'].get('native_mae_by_joint', [None]*6)[5],
            'id6_closing': report['splits']['validation']['model']['closing_event'].get('native_mae_by_joint', [None]*6)[5]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'mps', 'cuda'], default='mps')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, default=BALL / 'datasets/red_ball_v1')
    args = parser.parse_args(); sys.path.insert(0, str(BALL))
    from finetune_pipeline import load_policy, make_config, NativePreprocessor, BASE_SHA
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    checkpoint = args.checkpoint; overlay = None; expected = BASE_SHA
    if (checkpoint / 'red_ball_contract.json').exists():
        contract = json.loads((checkpoint / 'red_ball_contract.json').read_text())
        if contract['source_base_sha256'] != BASE_SHA or contract['norm_stats_sha256'] != file_hash(args.dataset / 'norm_stats.json'):
            raise ValueError('Checkpoint data/normalization contract mismatch')
        expected = contract['model_sha256']
        if file_hash(checkpoint / 'model.safetensors') != expected:
            raise ValueError('Checkpoint weight checksum mismatch')
        if contract['weight_format'] != 'full':
            overlay = checkpoint / 'model.safetensors'; checkpoint = BALL / 'models/converted'
    policy = load_policy(checkpoint, make_config(args.device), expected_sha=BASE_SHA if overlay else expected, overlay=overlay)
    stats = json.loads((args.dataset / 'norm_stats.json').read_text())
    datasets = {s: LeRobotDataset('local/red_ball_' + s, root=args.dataset / s, video_backend='torchcodec',
                delta_timestamps={'action': [i/15 for i in range(15)]}) for s in ('train', 'validation')}
    report = evaluate(policy, NativePreprocessor(stats, args.device), stats, datasets, args.dataset,
                      device=args.device, output=args.output, checkpoint_hash=expected)
    print(json.dumps({'output': str(args.output), 'cohort': report['cohort'], 'scores': selection_metrics(report)}))


if __name__ == '__main__': main()
