"""Final stage: score the frozen design ONCE on the locked test set."""
import json
import time
import joblib
import numpy as np
import pandas as pd
from .config import LIMIT, PROCESSED, RESULTS
from .evaluate import block_bootstrap, ci, diebold_mariano, metrics
from .features import columns
from .models import MeanBaseline, Persistence, PM25Model

BASE = "Persistence baseline"


def make(spec):
    return PM25Model(columns(spec["groups"]), kind=spec["kind"], target=spec["target"], **spec["params"])


def run(dev, decision):
    """dev = training + validation rows whose targets end before the test window starts."""
    test = pd.read_csv(PROCESSED / "test_LOCKED.csv", parse_dates=["time"])
    ch, thr, q = decision["chosen"], decision["alert_threshold"], decision["interval_log_quantiles"]
    models = {"Mean baseline": MeanBaseline(), BASE: Persistence(),
              **{n: make(s) for n, s in decision["specs"].items()}}
    pr = test[["time", "city", "y", "pm2_5_lag0"]].copy()
    timing = {}
    for n, m in models.items():
        t0 = time.perf_counter()
        m.fit(dev, dev["y"])
        timing[n] = time.perf_counter() - t0
        pr[n] = m.predict(test)
    joblib.dump({"model": models[ch], "threshold": thr, "q": q, "name": ch}, RESULTS / "final_model.joblib")
    pr["low"] = np.expm1(np.log1p(pr[ch]) + q[0]).clip(lower=0)
    pr["high"] = np.expm1(np.log1p(pr[ch]) + q[1])
    pr.to_csv(RESULTS / "test_predictions.csv", index=False)

    y = pr["y"].to_numpy()
    names = list(models)
    E = np.column_stack([np.abs(pr[n] - y) for n in names])
    b = names.index(BASE)
    boot = block_bootstrap(pr, lambda i: E[i].mean(0))
    lo, hi = ci(boot)
    dlo, dhi = ci(boot - boot[:, [b]])
    rows = []
    for j, n in enumerate(names):
        dm = diebold_mariano(pr, n, BASE) if n != BASE else (np.nan, np.nan)
        rows.append({"model": n, **metrics(y, pr[n]), "MAE_lo": lo[j], "MAE_hi": hi[j],
                     "Skill_pct": 100 * (1 - E[:, j].mean() / E[:, b].mean()),
                     "dMAE": E[:, j].mean() - E[:, b].mean(), "dMAE_lo": dlo[j], "dMAE_hi": dhi[j],
                     "DM": dm[0], "DM_p": dm[1], "fit_seconds": timing[n]})
    tab = pd.DataFrame(rows)
    tab.to_csv(RESULTS / "test_metrics.csv", index=False)

    # chosen model against each learned rival
    j0 = names.index(ch)
    riv = []
    for j, n in enumerate(names):
        if n != ch:
            a, c = ci(boot[:, j0] - boot[:, j])
            riv.append({"rival": n, "dMAE": E[:, j0].mean() - E[:, j].mean(), "lo": a, "hi": c})
    pd.DataFrame(riv).to_csv(RESULTS / "test_vs_rivals.csv", index=False)

    # alerts: hourly at both thresholds, and on daily means (the unit in which the legal limit is defined)
    al = []
    day = pr.assign(day=(pr["time"] + pd.Timedelta(hours=24)).dt.normalize()).groupby(["city", "day"])
    cnt = day.size()
    dm = day[["y", ch, BASE]].mean()[cnt == 24]
    for lab, frame in (("hourly", pr), ("daily mean", dm)):
        for n, t in ((BASE, LIMIT), (ch, LIMIT), (ch, thr)):
            r = metrics(frame["y"], frame[n], t)
            al.append({"unit": lab, "model": n, "threshold": t, "exceedances": int((frame["y"] > LIMIT).sum()),
                       **{k: r[k] for k in ("n", "Precision", "Recall", "F1", "FalseAlarms", "Missed", "MAE")}})
    pd.DataFrame(al).to_csv(RESULTS / "test_alerts.csv", index=False)

    # groups: city, concentration level, hour
    g = []
    for c, d in pr.groupby("city"):
        d = d.reset_index(drop=True)
        e = np.column_stack([np.abs(d[ch] - d["y"]), np.abs(d[BASE] - d["y"])])
        bs = block_bootstrap(d, lambda i: e[i].mean(0))
        l, h = ci(bs[:, 0])
        sl, sh = ci(100 * (1 - bs[:, 0] / bs[:, 1]))
        r = metrics(d["y"], d[ch], thr)
        g.append({"city": c, "mean_pm25": d["y"].mean(), "exceed_share": (d["y"] > LIMIT).mean(),
                  "MAE": r["MAE"], "MAE_lo": l, "MAE_hi": h, "rel_MAE": r["MAE"] / d["y"].mean(),
                  "Bias": r["Bias"], "persistence_MAE": e[:, 1].mean(),
                  "Skill_pct": 100 * (1 - e[:, 0].mean() / e[:, 1].mean()), "Skill_lo": sl, "Skill_hi": sh,
                  "Recall": r["Recall"], "Precision": r["Precision"], "Missed": r["Missed"],
                  "FalseAlarms": r["FalseAlarms"],
                  "coverage80": ((d["y"] >= d["low"]) & (d["y"] <= d["high"])).mean()})
    pd.DataFrame(g).to_csv(RESULTS / "test_by_city.csv", index=False)
    lev = pd.cut(pr["y"], [-1, 35, 75, 150, 1e9], labels=["<=35", "35-75", "75-150", ">150"])
    pd.DataFrame([{"level": k, "n": len(d), "MAE": np.abs(d[ch] - d["y"]).mean(), "Bias": (d[ch] - d["y"]).mean(),
                   "persistence_MAE": np.abs(d[BASE] - d["y"]).mean(),
                   "persistence_Bias": (d[BASE] - d["y"]).mean()}
                  for k, d in pr.groupby(lev, observed=True)]).to_csv(RESULTS / "test_by_level.csv", index=False)

    # permutation importance by feature group (shuffled jointly; test rows, frozen model)
    rng = np.random.default_rng(42)
    base = E[:, j0].mean()
    imp = []
    for grp in decision["specs"][ch]["groups"]:
        inc = []
        for _ in range(10):
            X = test.copy()
            cols = columns([grp])
            X[cols] = X[cols].to_numpy()[rng.permutation(len(X))]
            inc.append(np.abs(models[ch].predict(X) - y).mean() - base)
        imp.append({"group": grp, "increase": np.mean(inc), "sd": np.std(inc)})
    pd.DataFrame(imp).sort_values("increase", ascending=False).to_csv(RESULTS / "group_importance.csv", index=False)
    cov = float(((y >= pr["low"]) & (y <= pr["high"])).mean())
    out = {"n_test": len(pr), "test_from": str(pr["time"].min()), "test_to": str(pr["time"].max()),
           "coverage80": cov, "fit_seconds": timing[ch], "n_dev": len(dev)}
    (RESULTS / "test_summary.json").write_text(json.dumps(out, indent=2))
    print(tab[["model", "MAE", "MAE_lo", "MAE_hi", "Skill_pct", "DM_p"]].round(3).to_string(index=False))
    return out
