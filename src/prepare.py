"""Data-quality treatments (same rules as Assignment 4)."""
import pandas as pd
from .config import POLLUTANTS


def iqr_outlier_table(df):
    rows = []
    for (city), g in df.groupby("city"):
        for p in POLLUTANTS:
            q1, q3 = g[p].quantile([.25, .75])
            n = int(((g[p] < q1 - 1.5 * (q3 - q1)) | (g[p] > q3 + 1.5 * (q3 - q1))).sum())
            rows.append({"city": city, "pollutant": p, "outliers": n})
    return pd.DataFrame(rows)


def find_duplicate_gridcells(df):
    """Cities whose PM2.5 series is identical to an alphabetically earlier city."""
    w = df.pivot(index="time", columns="city", values="pm2_5")
    cols, dup = sorted(w.columns), []
    for i, b in enumerate(cols):
        if any(w[a].equals(w[b]) for a in cols[:i] if a not in dup):
            dup.append(b)
    return dup


def clean(df):
    """Return (clean_df, modelling_df, log)."""
    log = {"rows_in": int(len(df))}
    df = df.copy()
    df["time"] = pd.to_datetime(df["time"])
    for p in POLLUTANTS:
        df[p] = pd.to_numeric(df[p], errors="coerce")
    df["city"] = df["city"].astype(str).str.strip().str.title()
    log["duplicates_removed"] = int(df.duplicated(["city", "time"]).sum())
    df = df.drop_duplicates(["city", "time"]).sort_values(["city", "time"])
    log["negative_values_set_missing"] = int((df[POLLUTANTS] < 0).sum().sum())
    df[POLLUTANTS] = df[POLLUTANTS].mask(df[POLLUTANTS] < 0)
    log["missing_before"] = int(df[POLLUTANTS].isna().sum().sum())
    log["completeness_pct"] = round(100 * (1 - df["pm2_5"].isna().mean()), 2)
    parts = []
    for city, g in df.groupby("city"):
        g = g.set_index("time").reindex(pd.date_range(g["time"].min(), g["time"].max(), freq="h"))
        g["city"] = city
        g[POLLUTANTS] = g[POLLUTANTS].interpolate("time", limit=3)       # short gaps only
        parts.append(g.rename_axis("time").reset_index())
    df = pd.concat(parts, ignore_index=True)
    before = len(df)
    df = df.dropna(subset=POLLUTANTS)                                      # long gaps are dropped
    log["rows_dropped_long_gaps"] = int(before - len(df))
    log["outliers_flagged_kept"] = int(iqr_outlier_table(df)["outliers"].sum())
    dup = find_duplicate_gridcells(df)
    log["duplicate_gridcells"] = dup
    modelling = df[~df["city"].isin(dup)].reset_index(drop=True)
    log["rows_out"] = int(len(df))
    log["modelling_cities"] = sorted(modelling["city"].unique())
    return df.reset_index(drop=True), modelling, log
