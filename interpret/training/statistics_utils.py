
import hashlib
import itertools

import numpy as np


def topk_inclusion(scores, k):
    scores = np.asarray(scores, dtype=float)
    k = min(k, len(scores))
    cutoff = np.sort(scores)[-k]
    ties = np.isclose(scores, cutoff, rtol=1e-7, atol=1e-10)
    above = (scores > cutoff) & ~ties
    weights = above.astype(float)
    weights[ties] = (k - above.sum()) / ties.sum()
    return weights


def expected_transitions(r, s, k):
    pr, ps = topk_inclusion(r, k), topk_inclusion(s, k)
    return dict(both=pr * ps, R_only=pr * (1 - ps), S_only=(1 - pr) * ps,
                neither=(1 - pr) * (1 - ps))


def bootstrap_mean(values, key, samples=2000):
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError('Statistics require nonempty finite observations')
    if len(values) < 2:
        return dict(n=1, mean=float(values[0]), ci95_low=None, ci95_high=None)
    seed = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (samples, len(values)))].mean(1)
    lo, hi = np.quantile(means, [.025, .975])
    return dict(n=len(values), mean=float(values.mean()), ci95_low=float(lo), ci95_high=float(hi))


def spearman_rank(x, y):
    def rank(a):
        a = np.asarray(a)
        return np.asarray([np.sum(a < v) + (np.sum(a == v) - 1) / 2 for v in a])
    x, y = rank(x), rank(y)
    if np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])
