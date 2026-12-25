"""Metrics, block bootstrap and the Diebold-Mariano test."""
import numpy as np
import pandas as pd
from .config import HORIZON, LIMIT, SEED


def metrics(y, p, thr=LIMIT):
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    act, al = y > LIMIT, p > thr
    tp, fp, fn = int((act & al).sum()), int((~act & al).sum()), int((act & ~al).sum())
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan
    ss = ((y - y.mean()) ** 2).sum()
    return {"MAE": np.abs(e).mean(), "RMSE": np.sqrt((e ** 2).mean()), "R2": 1 - (e ** 2).sum() / ss,
            "Bias": e.mean(), "Precision": prec, "Recall": rec, "F1": f1, "FalseAlarms": fp, "Missed": fn,
            "n": len(y)}


def block_bootstrap(frame, stat, block_days=3, n=2000, seed=SEED):
    """Moving-block bootstrap over calendar days; all cities of a day stay together.

    Hourly errors are strongly autocorrelated, so resampling single rows would give intervals that
    are far too narrow. `stat` maps a resampled frame to a scalar or 1-D array.
    """
    day = frame["time"].dt.normalize()
    days = np.sort(day.unique())
    idx = {d: np.flatnonzero((day == d).to_numpy()) for d in days}
    rng = np.random.default_rng(seed)
    b = min(block_days, len(days))
    k = int(np.ceil(len(days) / b))
    out = []
    for _ in range(n):
        starts = rng.integers(0, len(days) - b + 1, k)
        pick = np.concatenate([days[s:s + b] for s in starts])[:len(days)]
        out.append(stat(np.concatenate([idx[d] for d in pick])))
    return np.asarray(out, float)


def ci(samples, level=95):
    a = (100 - level) / 2
    return np.nanpercentile(samples, [a, 100 - a], axis=0)


def diebold_mariano(frame, a, b, lag=2 * HORIZON):
    """DM test on the city-averaged hourly absolute-error difference (a - b), Newey-West variance."""
    from scipy.stats import t as tdist
    d = ((frame[a] - frame["y"]).abs() - (frame[b] - frame["y"]).abs()).groupby(frame["time"]).mean()
    x = d.to_numpy() - d.mean()
    n = len(x)
    var = x @ x / n + 2 * sum((1 - k / (lag + 1)) * (x[k:] @ x[:-k]) / n for k in range(1, lag + 1))
    stat = d.mean() / np.sqrt(var / n)
    return float(stat), float(2 * tdist.sf(abs(stat), n - 1))
