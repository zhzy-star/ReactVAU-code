"""Calibrate head rankings on held-out videos, without retaining all pairs."""

import numpy as np


def cosine_distance(a, b):
    """Last-axis AV distance. Two zero vectors match; a single zero costs one."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    dot = np.einsum("...i,...i->...", a, b)
    aa = np.einsum("...i,...i->...", a, a)
    bb = np.einsum("...i,...i->...", b, b)
    norm = np.sqrt(aa * bb)
    if not np.isfinite(norm).all():
        raise ValueError("non-finite head features")
    similarity = np.divide(dot, norm, out=np.zeros_like(dot), where=norm > 0)
    return np.where((aa == 0) & (bb == 0), 0., 1 - np.clip(similarity, -1, 1))


def rank_heads(videos, features, lags, slow_threshold=0.5):
    """Return flat head indices and two independent calibration scores.

    For each lag, measure correlation of cosine change with Slow decision
    flips under equal weights for the flip and stable classes. Rank by mean
    minus half a population standard deviation across usable lags. The GT
    control is a trace Fisher ratio on the unnormalized per-head outputs.
    Neither score requires training the backbone. Larger is better for both.
    """
    lags = tuple(dict.fromkeys(lags))
    if not lags or any(not isinstance(k, (int, np.integer)) or k < 1 for k in lags):
        raise ValueError("lags must be positive integers")
    if not 0 <= slow_threshold <= 1:
        raise ValueError("slow_threshold must be in [0, 1]")

    gt_count = np.zeros(2, dtype=np.int64)
    pair_count = np.zeros((len(lags), 2), dtype=np.int64)
    shape = None
    for video in videos:
        idx = np.flatnonzero(video.triggered)
        if not idx.size:
            continue
        x = features[video.key]  # [triggers, flattened heads, head dimension]
        if x.ndim != 3 or x.shape[0] != idx.size or min(x.shape[1:]) == 0:
            raise ValueError(f"{video.key}: unexpected head cache shape {x.shape}")
        if shape is None:
            shape = x.shape[1:]
            gt_sum = np.zeros((2, *shape))
            gt_sq = np.zeros((2, shape[0]))
            pair_sum = np.zeros((len(lags), 2, shape[0]))
            pair_sq = np.zeros_like(pair_sum)
        if x.shape[1:] != shape:
            raise ValueError(f"{video.key}: inconsistent head dimensions")
        slow = video.slow[idx]
        if not np.isfinite(slow).all():
            raise ValueError(f"{video.key}: missing Slow score on a trigger")
        decisions = slow >= slow_threshold
        labels = video.gt[idx].astype(bool)

        # Bound temporary allocations even for long memmapped videos.
        for start in range(0, idx.size, 128):
            stop = min(idx.size, start + 128)
            batch = np.asarray(x[start:stop], dtype=np.float64)
            if not np.isfinite(batch).all():
                raise ValueError(f"{video.key}: non-finite head features")
            for c in (0, 1):
                values = batch[labels[start:stop] == c]
                gt_count[c] += len(values)
                gt_sum[c] += values.sum(axis=0)
                gt_sq[c] += np.einsum("thd,thd->h", values, values)

            for j, lag in enumerate(lags):
                i = max(start, lag)
                if i >= stop:
                    continue
                # Cache rows omit non-triggers. Reject pairs spanning any gap.
                same_run = idx[i:stop] - idx[i-lag:stop-lag] == lag
                if not same_run.any():
                    continue
                flips = decisions[i:stop] != decisions[i-lag:stop-lag]
                delta = cosine_distance(batch[i-start:], x[i-lag:stop-lag])
                for c in (0, 1):
                    d = delta[same_run & (flips == c)]
                    pair_count[j, c] += len(d)
                    pair_sum[j, c] += d.sum(axis=0)
                    pair_sq[j, c] += np.einsum("th,th->h", d, d)

    if not gt_count.all():
        raise ValueError("anomaly calibration requires both normal and abnormal triggered samples")
    valid = pair_count.min(axis=1) > 0
    if not valid.any():
        raise ValueError("verification calibration needs both flips and stable pairs at a common lag")

    centroids = gt_sum / gt_count[:, None, None]
    trace = gt_sq / gt_count[:, None] - (centroids ** 2).sum(axis=-1)
    between = ((centroids[1] - centroids[0]) ** 2).sum(axis=-1)
    fisher = between / (trace.clip(min=0).sum(axis=0) + 1e-12)

    count = pair_count[valid, :, None]
    mu = pair_sum[valid] / count
    var = (pair_sq[valid] / count - mu ** 2).clip(min=0)
    diff = mu[:, 1] - mu[:, 0]
    correlation = diff / np.sqrt(diff ** 2 + 2 * var.sum(axis=1) + 1e-12)
    mean, std = correlation.mean(axis=0), correlation.std(axis=0)
    stable, flipped = pair_count[valid].sum(axis=0)
    return [
        dict(head=h, verification_score=float(mean[h] - .5 * std[h]),
             anomaly_score=float(fisher[h]), mean_correlation=float(mean[h]),
             std_correlation=float(std[h]), usable_lags=int(valid.sum()),
             stable_pairs=int(stable), flip_pairs=int(flipped))
        for h in range(len(fisher))
    ]
