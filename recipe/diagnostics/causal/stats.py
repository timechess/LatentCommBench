"""Paired bootstrap over questions; macro averages resample every dataset independently."""
import numpy as np


def bootstrap(columns, fn, *, reps=10_000, seed=0):
    """columns: {dataset: [n, k] per-question values}; fn maps k mean rows [k, reps] to [reps].

    Returns {dataset: (point, lo, hi)} plus 'macro' (mean over datasets of the statistic).
    """
    rng = np.random.default_rng(seed)
    draws, points = {}, {}
    for name, x in columns.items():
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[:, None]
        index = rng.integers(0, len(x), (reps, len(x)))
        draws[name] = fn(x[index].mean(1).T)
        points[name] = float(fn(x.mean(0)[:, None])[0])
    draws['macro'] = np.mean([draws[k] for k in columns], axis=0)
    points['macro'] = float(np.mean([points[k] for k in columns]))
    return {k: (points[k], *np.quantile(draws[k], [.025, .975]).tolist()) for k in draws}


def disagreement(a, b):
    """Per-question indicator 1[c_a != c_b]."""
    return (np.asarray(a) != np.asarray(b)).astype(np.float64)


def flips(base, other):
    """(correct->wrong, wrong->correct) counts."""
    base, other = np.asarray(base), np.asarray(other)
    return int(((base == 1) & (other == 0)).sum()), int(((base == 0) & (other == 1)).sum())
