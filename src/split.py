"""Chronological split with a 24 h purge gap. Validation/test windows are those of Assignment 4."""
import numpy as np
import pandas as pd
from .config import CV_SPLITS, HORIZON, T_TEST, T_VAL

GAP = pd.Timedelta(hours=HORIZON)


def time_split(feat, t_val=T_VAL, t_test=T_TEST):
    t1, t2 = pd.Timestamp(t_val), pd.Timestamp(t_test)
    train = feat[feat["time"] + GAP < t1]
    val = feat[(feat["time"] >= t1) & (feat["time"] + GAP < t2)]
    test = feat[feat["time"] >= t2]
    return tuple(d.reset_index(drop=True) for d in (train, val, test))


def cv_folds(train, n=CV_SPLITS):
    """Expanding-window folds on unique timestamps, so all cities share the same boundaries."""
    ts = np.sort(train["time"].unique())
    size = len(ts) // (n + 1)
    folds = []
    for k in range(n):
        start = pd.Timestamp(ts[len(ts) - (n - k) * size])
        stop = pd.Timestamp(ts[len(ts) - (n - k - 1) * size - 1])
        tr = np.flatnonzero(train["time"] + GAP < start)
        va = np.flatnonzero((train["time"] >= start) & (train["time"] <= stop))
        folds.append((tr, va))
    return folds
