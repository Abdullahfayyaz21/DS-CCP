"""Single entry point: raw data -> cleaned data -> features -> design -> locked test -> figures.

  python run_pipeline.py                    # uses the committed raw CSV files (exact reproduction)
  python run_pipeline.py --source api       # re-download from Open-Meteo first
  python run_pipeline.py --stage design     # everything except the locked test set
  python run_pipeline.py --stage final      # score the frozen design on the test set
"""
import argparse
import json
import platform
import time
import numpy as np
import pandas as pd
import sklearn
from src import design, figures, final_eval, ingest
from src.config import FIGURES, PROCESSED, RESULTS, SEED
from src.features import build_features
from src.prepare import clean, iqr_outlier_table
from src.split import time_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["csv", "api"], default="csv")
    ap.add_argument("--stage", choices=["design", "final", "all"], default="all")
    a = ap.parse_args()
    t0, c0 = time.perf_counter(), time.process_time()
    np.random.seed(SEED)
    for d in (PROCESSED, FIGURES):
        d.mkdir(parents=True, exist_ok=True)

    print("[1] ingest")
    if a.source == "api":
        ingest.download()
    raw, wx = ingest.load()
    print("[2] prepare")
    full, model_df, log = clean(raw)
    (RESULTS / "cleaning_log.json").write_text(json.dumps(log, indent=2))
    iqr_outlier_table(full).to_csv(RESULTS / "outliers.csv", index=False)
    full.groupby("city")["pm2_5"].describe().round(2).to_csv(RESULTS / "city_summary.csv")
    print("[3] features and split")
    train, val, test = time_split(build_features(model_df, wx))
    test.to_csv(PROCESSED / "test_LOCKED.csv", index=False)
    sizes = {"n_train": len(train), "n_val": len(val), "n_test": len(test),
             "train_from": str(train["time"].min()), "train_to": str(train["time"].max())}
    del test                                                  # not in memory during design
    if a.stage in ("design", "all"):
        print("[4] design (training and validation data only)")
        t2 = time_split(build_features(model_df, wx, wx_day=2))[0]
        design.run(train, val, t2)
    if a.stage in ("final", "all"):
        print("[5] final evaluation on the locked test set")
        decision = json.loads((RESULTS / "final_decision.json").read_text())
        final_eval.run(pd.concat([train, val], ignore_index=True), decision)
        print("[6] figures")
        figures.run(full, decision)
        figures.run_bw(full, decision)
    meta = {**sizes, "stage": a.stage, "wall_seconds": time.perf_counter() - t0,
            "main_process_cpu_seconds": time.process_time() - c0, "python": platform.python_version(),
            "sklearn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__}
    (RESULTS / f"meta_{a.stage}.json").write_text(json.dumps(meta, indent=2))
    print(f"done in {meta['wall_seconds']:.0f} s")


if __name__ == "__main__":
    main()
