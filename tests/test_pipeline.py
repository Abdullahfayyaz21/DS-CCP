"""Checks on the parts where a silent mistake would invalidate the results."""
import numpy as np
import pandas as pd
from src.config import HORIZON, POLLUTANTS, WX_VARS
from src.evaluate import block_bootstrap, metrics
from src.features import build_features, columns, GROUPS
from src.prepare import clean
from src.split import cv_folds, time_split


def synth(hours=2400, cities=("Aa", "Bb")):
    t = pd.date_range("2026-08-01", periods=hours, freq="h")
    rng = np.random.default_rng(0)
    aq, wx = [], []
    for c in cities:
        aq.append(pd.DataFrame({"time": t, "city": c, **{p: rng.gamma(4, 10, hours) for p in POLLUTANTS}}))
        wx.append(pd.DataFrame({"time": t, "city": c, **{f"{v}_previous_day{d}": rng.gamma(4, 2, hours)
                                                        for v in WX_VARS for d in (1, 2)}}))
    return pd.concat(aq, ignore_index=True), pd.concat(wx, ignore_index=True)


def test_target_is_24h_ahead():
    aq, wx = synth()
    f = build_features(aq, wx)
    s = aq.set_index(["city", "time"])["pm2_5"]
    r = f.sample(50, random_state=0)
    assert np.allclose(r["y"], [s[(c, t + pd.Timedelta(hours=HORIZON))] for c, t in zip(r["city"], r["time"])])
    assert np.allclose(r["pm2_5_lag24"], [s[(c, t - pd.Timedelta(hours=24))] for c, t in zip(r["city"], r["time"])])


def test_features_do_not_use_future_air_quality():
    aq, wx = synth()
    cut = pd.Timestamp("2026-10-01")
    a = build_features(aq, wx)
    aq2 = aq.copy()
    aq2.loc[aq2["time"] > cut, POLLUTANTS] *= 7
    b = build_features(aq2, wx)
    cols = [c for g in GROUPS for c in columns([g]) if c != "city"]
    m = (a["time"] <= cut)
    assert np.allclose(a.loc[m, cols], b.loc[m, cols])


def test_split_and_folds_have_no_overlap():
    aq, wx = synth()
    tr, va, te = time_split(build_features(aq, wx), "2026-10-15", "2026-10-28")
    gap = pd.Timedelta(hours=HORIZON)
    assert (tr["time"] + gap).max() < va["time"].min()
    assert (va["time"] + gap).max() < te["time"].min()
    for a, b in cv_folds(tr):
        assert (tr["time"].iloc[a] + gap).max() < tr["time"].iloc[b].min()


def test_cleaning_rules():
    aq, _ = synth(200)
    aq.loc[5, "pm2_5"] = -1                       # invalid -> interpolated
    aq.loc[50:60, "pm2_5"] = np.nan               # long gap -> 3 h filled, remainder dropped
    full, _, log = clean(pd.concat([aq, aq.iloc[[0]]]))
    assert log["duplicates_removed"] == 1 and log["negative_values_set_missing"] == 1
    assert (full["pm2_5"] >= 0).all() and log["rows_dropped_long_gaps"] == 8


def test_metrics_and_bootstrap():
    m = metrics([10, 40, 50, 20], [36, 50, 30, 20])
    assert (m["Recall"], m["Precision"], m["Missed"], m["FalseAlarms"]) == (.5, .5, 1, 1)
    f = pd.DataFrame({"time": pd.date_range("2026-01-01", periods=240, freq="h"), "e": 1.0})
    assert np.allclose(block_bootstrap(f, lambda i: f["e"].to_numpy()[i].mean(), n=20), 1)
