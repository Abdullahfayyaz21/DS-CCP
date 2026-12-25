"""Design stage: feature selection, tuning, model choice, alert threshold. Never reads the test set."""
import json
import time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from .config import COST_MISS, DROP_TOL, LIMIT, PROCESSED, RESULTS, SEED
from .evaluate import metrics
from .features import A4_GROUPS, GROUPS, columns
from .models import GRIDS, MeanBaseline, Persistence, PM25Model
from .split import cv_folds

N_JOBS = 4          # HistGradientBoosting is itself multi-threaded; keep the machine responsive
STRIDE = 3          # tuning fits use every 3rd training hour (adjacent hours are near-duplicates)


def _fit_fold(model, train, tr, va, stride):
    keep = tr[(train["time"].dt.hour.to_numpy()[tr] % stride) == 0] if stride > 1 else tr
    m = model.fit(train.iloc[keep], train["y"].iloc[keep])
    return m.predict(train.iloc[va])


def cv_predict(model, train, folds, stride=STRIDE):
    """Out-of-fold predictions and the MAE of each fold."""
    preds, maes = [], []
    for k, (tr, va) in enumerate(folds):
        p = _fit_fold(model, train, tr, va, stride)
        maes.append(np.abs(p - train["y"].to_numpy()[va]).mean())
        preds.append(pd.DataFrame({"row": va, "fold": k + 1, "p": p}))
    return pd.concat(preds, ignore_index=True), np.array(maes)


def cv_many(models, train, folds, stride=STRIDE):
    return Parallel(n_jobs=N_JOBS)(delayed(cv_predict)(m, train, folds, stride) for m in models)


def eliminate(train, folds, kind):
    """Backward elimination: repeatedly drop the group whose removal hurts least, while the result
    stays within DROP_TOL % of the best score seen so far (so the total loss is bounded). The lag group
    is the core signal and always stays."""
    make = lambda gs: PM25Model(columns(gs), kind=kind, target="change")
    groups = list(GROUPS)
    full = cv_many([make(groups)], train, folds)[0][1].mean()
    rows = [{"model": kind, "step": 0, "candidate": "ALL groups", "CV_MAE": full, "change_pct": 0.0,
             "decision": "reference"}]
    step, best_seen = 0, full
    while True:
        step += 1
        cand = [g for g in groups if g != "lags"]
        if not cand:
            return groups, pd.DataFrame(rows)
        res = cv_many([make([x for x in groups if x != g]) for g in cand], train, folds)
        score = {g: r[1].mean() for g, r in zip(cand, res)}
        best = min(score, key=score.get)
        best_seen = min(best_seen, score[best])
        drop = 100 * (score[best] / best_seen - 1) <= DROP_TOL
        for g in cand:
            rows.append({"model": kind, "step": step, "candidate": g, "CV_MAE": score[g],
                         "change_pct": 100 * (score[g] / full - 1),
                         "decision": "DROPPED" if drop and g == best else "kept"})
        if not drop:
            return groups, pd.DataFrame(rows)
        groups.remove(best)


def best_threshold(y, p, cost=COST_MISS):
    grid = np.arange(15, 60.5, 0.5)
    c = [cost * ((y > LIMIT) & (p <= t)).sum() + ((y <= LIMIT) & (p > t)).sum() for t in grid]
    return float(grid[int(np.argmin(c))])


def run(train, val, train_day2):
    t0 = time.perf_counter()
    folds = cv_folds(train)
    pd.DataFrame([{"fold": k + 1, "train_rows": len(tr), "valid_from": train["time"].iloc[va].min(),
                   "valid_to": train["time"].iloc[va].max(), "mean_pm25": train["y"].iloc[va].mean()}
                  for k, (tr, va) in enumerate(folds)]).to_csv(RESULTS / "cv_folds.csv", index=False)

    # 1. feature groups, chosen separately for each learner on training folds only
    kept, abl = {}, []
    for kind in ("ridge", "hgb"):
        kept[kind], a = eliminate(train, folds, kind)
        abl.append(a)
        print(f"  {kind}: kept {kept[kind]}")
    pd.concat(abl).to_csv(RESULTS / "feature_ablation.csv", index=False)

    # 2. hyper-parameter search over learner x target formulation
    jobs = [(kind, target, g) for kind in GRIDS for target in ("level", "change") for g in GRIDS[kind]]
    t1 = time.perf_counter()
    res = cv_many([PM25Model(columns(kept[k]), kind=k, target=t, **g) for k, t, g in jobs], train, folds)
    search = pd.DataFrame([{"learner": k, "target": t, "params": json.dumps(g), "CV_MAE": r[1].mean(),
                            "CV_sd": r[1].std(ddof=1), **{f"fold{i+1}": v for i, v in enumerate(r[1])}}
                           for (k, t, g), r in zip(jobs, res)])
    search.to_csv(RESULTS / "hyperparameter_search.csv", index=False)
    search_s = time.perf_counter() - t1

    # 3. candidates with their best settings, re-run on every training hour
    cands = {"Mean baseline": MeanBaseline(), "Persistence baseline": Persistence()}
    spec = {}
    label = {"ridge": "Ridge", "hgb": "Gradient boosting"}
    for (k, t), g in search.groupby(["learner", "target"], sort=False):
        b = json.loads(g.loc[g["CV_MAE"].idxmin(), "params"])
        name = f"{label[k]} ({t})"
        spec[name] = {"kind": k, "target": t, "groups": kept[k], "params": b}
        cands[name] = PM25Model(columns(kept[k]), kind=k, target=t, **b)
    # design controls: Assignment 4 configuration, and the best learners without weather
    a4 = PM25Model(columns(A4_GROUPS), kind="ridge", target="level", alpha=100)
    cands["Ridge (Assignment 4 set-up)"] = a4
    spec["Ridge (Assignment 4 set-up)"] = {"kind": "ridge", "target": "level", "groups": A4_GROUPS,
                                          "params": {"alpha": 100}}
    names = list(cands)
    out = cv_many([cands[n] for n in names], train, folds, stride=1)
    fold_tab = pd.DataFrame({n: r[1] for n, r in zip(names, out)})
    fold_tab.index = range(1, len(folds) + 1)
    fold_tab.rename_axis("fold").to_csv(RESULTS / "cv_by_fold.csv")
    oof = train.loc[out[0][0]["row"], ["time", "city", "y", "pm2_5_lag0"]].reset_index(drop=True)
    oof["fold"] = out[0][0]["fold"].to_numpy()
    for n, r in zip(names, out):
        oof[n] = r[0]["p"].to_numpy()
    oof.to_csv(PROCESSED / "oof_predictions.csv", index=False)

    # 4. validation window (same hours as Assignment 4)
    rows, vp = [], val[["time", "city", "y", "pm2_5_lag0"]].copy()
    for n in names:
        f0 = time.perf_counter()
        mod = cands[n].fit(train, train["y"])
        fit_s = time.perf_counter() - f0
        vp[n] = mod.predict(val)
        rows.append({"model": n, **metrics(val["y"], vp[n]), "fit_seconds": fit_s})
    vt = pd.DataFrame(rows)
    vt["Skill_pct"] = 100 * (1 - vt["MAE"] / vt.loc[vt["model"] == "Persistence baseline", "MAE"].iloc[0])
    vt.to_csv(RESULTS / "validation_metrics.csv", index=False)
    vp.to_csv(PROCESSED / "val_predictions.csv", index=False)

    # 5. selection rule. Contenders are models whose paired per-fold CV gap to the best is within one
    #    standard error. A Ridge contender wins for simplicity; otherwise validation MAE breaks the tie.
    learned = [n for n in spec if "Assignment 4" not in n]
    m = fold_tab[learned].mean()
    best = m.idxmin()
    se = lambda x: x.std(ddof=1) / np.sqrt(len(x))
    gap = {n: fold_tab[n] - fold_tab[best] for n in learned}
    contenders = [n for n in learned if n == best or gap[n].mean() <= se(gap[n])]
    vmae = vt.set_index("model")["MAE"]
    ridge_c = [n for n in contenders if n.startswith("Ridge")]
    chosen = min(ridge_c, key=lambda n: m[n]) if ridge_c else min(contenders, key=lambda n: vmae[n])
    ridge_best = min((n for n in learned if n.startswith("Ridge")), key=lambda n: m[n])

    # 6. weather ablation, stricter 48 h-old weather, one-model-per-city, for the chosen learner
    s = spec[chosen]
    mk = lambda gs: PM25Model(columns(gs), kind=s["kind"], target=s["target"], **s["params"])
    nowx = [g for g in s["groups"] if not g.startswith("weather")]
    extra = cv_many([mk(nowx)], train, folds, stride=1)[0]
    folds2 = cv_folds(train_day2)
    lead2 = cv_many([mk(s["groups"])], train_day2, folds2, stride=1)[0]
    percity = np.full(len(oof), np.nan)
    row = out[0][0]["row"].to_numpy()
    solo = [g for g in s["groups"] if g != "city"]
    cities = sorted(train["city"].unique())
    jobs2 = [(c, tr[(train["city"].iloc[tr] == c).to_numpy()], va[(train["city"].iloc[va] == c).to_numpy()])
             for c in cities for tr, va in folds]
    ps = Parallel(n_jobs=N_JOBS)(delayed(_fit_fold)(mk(solo), train, tr, va, 1) for _, tr, va in jobs2)
    lookup = pd.Series(np.concatenate(ps), index=np.concatenate([j[2] for j in jobs2]))
    percity = lookup.loc[row].to_numpy()
    pd.DataFrame([
        {"variant": "Chosen model", "CV_MAE": m[chosen]},
        {"variant": "without any weather features", "CV_MAE": extra[1].mean()},
        {"variant": "with weather issued 48 h ahead", "CV_MAE": lead2[1].mean()},
        {"variant": "one separate model per city",
         "CV_MAE": np.mean([np.abs(percity - oof["y"])[oof["fold"] == k].mean() for k in fold_tab.index])},
        {"variant": "Persistence baseline", "CV_MAE": fold_tab["Persistence baseline"].mean()},
    ]).to_csv(RESULTS / "design_variants.csv", index=False)
    pd.DataFrame([{"city": c, "pooled": np.abs(oof[chosen] - oof["y"])[oof["city"] == c].mean(),
                   "separate": np.abs(percity - oof["y"])[oof["city"] == c].mean(),
                   "persistence": np.abs(oof["pm2_5_lag0"] - oof["y"])[oof["city"] == c].mean()}
                  for c in cities]).to_csv(RESULTS / "pooled_vs_city.csv", index=False)

    # 7. alert threshold and 80 % interval from out-of-fold predictions
    y, p = oof["y"].to_numpy(), oof[chosen].to_numpy()
    thr = best_threshold(y, p)
    pd.DataFrame([{"cost_ratio": c, "threshold": best_threshold(y, p, c),
                   **{k: v for k, v in metrics(y, p, best_threshold(y, p, c)).items()
                      if k in ("Precision", "Recall", "FalseAlarms", "Missed")}}
                  for c in (1, 2, 3, 5, 10)]).to_csv(RESULTS / "threshold_costs.csv", index=False)
    pd.DataFrame([{"threshold": t, **{k: v for k, v in metrics(y, p, t).items() if k in ("Precision", "Recall")}}
                  for t in np.arange(10, 80.5, 1)]).to_csv(RESULTS / "pr_curve.csv", index=False)
    r = np.log1p(y) - np.log1p(p)
    q = [float(np.quantile(r, a)) for a in (.1, .9)]

    decision = {"chosen": chosen, "best_cv": best, "simpler_rival": ridge_best, "rival_gap": float(gap[ridge_best].mean()),
                "rival_gap_se": float(se(gap[ridge_best])), "contenders": contenders,
                "cv_mae": {n: float(m[n]) for n in learned}, "specs": spec, "alert_threshold": thr, "cost_miss": COST_MISS,
                "interval_log_quantiles": q, "seed": SEED, "search_seconds": search_s,
                "search_fits": len(jobs) * len(folds), "design_seconds": time.perf_counter() - t0}
    (RESULTS / "final_decision.json").write_text(json.dumps(decision, indent=2))
    print(f"  chosen: {chosen} | CV MAE {m[chosen]:.2f} | alert threshold {thr}")
    return decision
