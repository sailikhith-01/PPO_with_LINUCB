import math
import numpy as np

from .config import (
    FRONT_SECTOR_WIDTH,
    MAX_RANGE,
    MIN_RANGE,
    SECTOR_PERCENTILE,
    SIDE_SECTOR_INNER,
    SIDE_SECTOR_OUTER,
)


def sanitize_ranges(ranges, max_range=MAX_RANGE, min_range=MIN_RANGE):
    """Replaces NaN/Inf with max_range and clips valid readings."""
    cleaned = []
    for r in ranges:
        if math.isnan(r) or math.isinf(r):
            cleaned.append(float(max_range))
        else:
            cleaned.append(float(np.clip(r, min_range, max_range)))
    return cleaned


def add_sensor_noise(ranges, noise_std=0.03, dropout_prob=0.02, max_range=MAX_RANGE, min_range=MIN_RANGE):
    """Injects Gaussian range noise and occasional extreme dropout values."""
    if noise_std <= 0.0 and dropout_prob <= 0.0:
        return list(ranges)

    noisy = []
    for r in ranges:
        if dropout_prob > 0.0 and np.random.rand() < dropout_prob:
            noisy.append(float(np.random.choice([min_range, max_range])))
        else:
            val = r + np.random.normal(0.0, noise_std) if noise_std > 0.0 else r
            noisy.append(float(np.clip(val, min_range, max_range)))
    return noisy


def extract_sectors(ranges, max_range=MAX_RANGE):
    """Extracts normalized [bias, front, left, right] vector + sector distances."""
    n = len(ranges)
    if n == 0:
        return np.array([[1.0], [1.0], [1.0], [1.0]]), max_range, max_range, max_range

    front_idx = (
        list(range(0, min(FRONT_SECTOR_WIDTH, n)))
        + list(range(max(0, n - FRONT_SECTOR_WIDTH), n))
    )
    left_idx = list(range(min(SIDE_SECTOR_INNER, n), min(SIDE_SECTOR_OUTER, n)))
    right_idx = list(range(max(0, n - SIDE_SECTOR_OUTER), max(0, n - SIDE_SECTOR_INNER)))

    def sector_dist(idxs):
        vals = [ranges[i] for i in idxs if i < n]
        if not vals:
            return float(max_range)
        return float(np.percentile(vals, SECTOR_PERCENTILE))

    front = sector_dist(front_idx)
    left = sector_dist(left_idx)
    right = sector_dist(right_idx)

    context = np.array([
        [1.0],
        [front / max_range],
        [left / max_range],
        [right / max_range],
    ])
    return context, front, left, right