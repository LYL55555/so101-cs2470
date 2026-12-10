"""Publisher coordinate/quantile semantics; no motor or model access."""
import numpy as np

# Unique encoder spans recovered from >600 distinct recorded values per joint.
# These reconstruct publisher RANGE_M100_100 values within 5e-5 encoder counts;
# the competing degree hypothesis fails by approximately half a count.
SOURCE_SPANS = np.asarray([2705, 2373, 2225, 2354, 4095], dtype=np.float32)
SOURCE_HALF_RANGE_DEGREES = SOURCE_SPANS * np.float32(180 / 4095)


def native_to_publisher(state):
    result = np.asarray(state, dtype=np.float32).copy()
    if result.shape[-1] != 6 or not np.isfinite(result).all():
        raise ValueError('Expected six finite native joint values')
    result[..., :5] *= 100 / SOURCE_HALF_RANGE_DEGREES
    result[..., :5] = np.clip(result[..., :5], -100, 100)
    result[..., 5] = np.clip(result[..., 5], 0, 100)
    return result


def publisher_to_native(action):
    result = np.asarray(action, dtype=np.float32).copy()
    if result.shape[-1] != 6 or not np.isfinite(result).all():
        raise ValueError('Expected six finite publisher joint values')
    result[..., :5] *= SOURCE_HALF_RANGE_DEGREES / 100
    return result


def normalized_state(state, stats):
    padded = np.pad(np.asarray(state, dtype=np.float32), (0, 26))
    lo, hi = np.asarray(stats['q01'], dtype=np.float32), np.asarray(stats['q99'], dtype=np.float32)
    if lo.shape != (32,) or hi.shape != (32,):
        raise ValueError('Publisher state statistics must have32 elements')
    return (padded - lo) / (hi - lo + 1e-6) * 2 - 1


def reconstruct_chunk(normalized_actions, origin, stats):
    """Add the inference-origin pose once to arm deltas; gripper stays absolute."""
    action = np.asarray(normalized_actions, dtype=np.float32)
    lo, hi = np.asarray(stats['q01'], dtype=np.float32)[:6], np.asarray(stats['q99'], dtype=np.float32)[:6]
    result = (action[..., :6] + 1) / 2 * (hi - lo + 1e-6) + lo
    result[..., :5] += np.asarray(origin, dtype=np.float32)[..., :5]
    return publisher_to_native(result)
