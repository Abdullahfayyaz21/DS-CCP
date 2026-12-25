"""Check that this code base reproduces the published Assignment 4 validation table (Table 16)."""
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from src import ingest
from src.config import A4_START, RESULTS
from src.evaluate import metrics
from src.features import A4_GROUPS, build_features, columns
from src.models import MeanBaseline, Persistence, PM25Model
from src.prepare import clean
from src.split import time_split

PUBLISHED = {"Mean baseline": 29.109, "Persistence baseline": 16.051, "Ridge regression": 15.168,
             "Gradient boosting": 16.588}
raw, _ = ingest.load()
_, m, _ = clean(raw[raw["time"] >= A4_START])
feat = build_features(m)
tr, va, te = time_split(feat)
print("rows train/val/test:", len(tr), len(va), len(te), "(published 5884 / 1184 / 1284)")
cols = columns(A4_GROUPS)
cv = TimeSeriesSplit(4, gap=120)
r = GridSearchCV(PM25Model(cols), {"alpha": [.01, .1, 1, 10, 100, 1000]}, scoring="neg_mean_absolute_error", cv=cv)
h = GridSearchCV(PM25Model(cols, kind="hgb"), {"learning_rate": [.03, .1], "max_leaf_nodes": [8, 15],
                 "min_samples_leaf": [20, 50], "l2": [0., 1.]}, scoring="neg_mean_absolute_error", cv=cv)
rows = []
for n, mod in (("Mean baseline", MeanBaseline()), ("Persistence baseline", Persistence()),
               ("Ridge regression", r), ("Gradient boosting", h)):
    mod.fit(tr, tr["y"])
    x = metrics(va["y"], mod.predict(va))
    rows.append({"model": n, "MAE_published": PUBLISHED[n], "MAE_reproduced": x["MAE"], "Recall": x["Recall"],
                 "Precision": x["Precision"]})
out = pd.DataFrame(rows)
out.to_csv(RESULTS / "a4_reproduction.csv", index=False)
print(out.round(3).to_string(index=False), "\n", r.best_params_, h.best_params_)
