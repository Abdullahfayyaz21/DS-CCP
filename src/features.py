"""Feature table: one row per (city, t); everything is known at t; target is PM2.5 at t+24 h."""
import numpy as np
import pandas as pd
from .config import HORIZON, LAGS, OTHERS, TARGET, WX_VARS

GROUPS = {
    "lags": [f"pm2_5_lag{k}" for k in LAGS],
    "rolling": ["pm2_5_rollmean6", "pm2_5_rollmean24", "pm2_5_rollstd24"],
    "co_pollutants": OTHERS,
    "calendar_hour": ["hour_sin", "hour_cos"],
    "calendar_dow": ["dow_sin", "dow_cos"],
    "season": ["doy_sin", "doy_cos"],
    "weather_target": ["wx_temp", "wx_rh", "wx_wind", "wx_u", "wx_v", "wx_pres", "wx_rain24", "wx_wind24"],
    "weather_change": ["wx_dtemp", "wx_drh", "wx_dwind", "wx_dpres"],
    "city": ["city"],
}
A4_GROUPS = ["lags", "co_pollutants", "calendar_hour"]
SKEWED = GROUPS["lags"] + GROUPS["rolling"] + OTHERS + ["wx_rain24"]


def _weather(w, g_index, day):
    """Forecast weather valid at t+24 that was issued at or before t (Open-Meteo 'previous runs')."""
    w = w.set_index("time").sort_index()
    v = {k: w[f"{k}_previous_day{day}"].interpolate("time", limit=6) for k in WX_VARS}
    wind, rad = v["wind_speed_10m"], np.deg2rad(v["wind_direction_10m"])
    now = pd.DataFrame({"temp": v["temperature_2m"], "rh": v["relative_humidity_2m"], "wind": wind,
                        "pres": v["surface_pressure"]})
    f = pd.DataFrame({
        "wx_temp": now["temp"], "wx_rh": now["rh"], "wx_wind": wind,
        "wx_u": -wind * np.sin(rad), "wx_v": -wind * np.cos(rad), "wx_pres": now["pres"],
        "wx_rain24": v["precipitation"].rolling(24).sum(), "wx_wind24": wind.rolling(24).mean()})
    f = f.shift(-HORIZON)
    for k in now:
        f[f"wx_d{k}"] = now[k].shift(-HORIZON) - now[k]
    return f.reindex(g_index)


def build_features(df, weather=None, wx_day=1, keep_unlabelled=False):
    """keep_unlabelled=True keeps the newest hours whose target (t+24) is not known yet (live forecasts)."""
    out = []
    for city, g in df.sort_values(["city", "time"]).groupby("city"):
        g = g.set_index("time")
        g = g.reindex(pd.date_range(g.index.min(), g.index.max(), freq="h"))   # lag k == exactly k hours
        f = pd.DataFrame(index=g.index)
        f["city"] = city
        for k in LAGS:
            f[f"pm2_5_lag{k}"] = g[TARGET].shift(k)
        for w in (6, 24):
            f[f"pm2_5_rollmean{w}"] = g[TARGET].rolling(w).mean()
        f["pm2_5_rollstd24"] = g[TARGET].rolling(24).std()
        for p in OTHERS:
            f[p] = g[p]
        h, d, y = g.index.hour, g.index.dayofweek, g.index.dayofyear
        f["hour_sin"], f["hour_cos"] = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
        f["dow_sin"], f["dow_cos"] = np.sin(2 * np.pi * d / 7), np.cos(2 * np.pi * d / 7)
        f["doy_sin"], f["doy_cos"] = np.sin(2 * np.pi * y / 365.25), np.cos(2 * np.pi * y / 365.25)
        if weather is not None:
            f = f.join(_weather(weather[weather["city"] == city], f.index, wx_day))
        f["y"] = g[TARGET].shift(-HORIZON)                                      # only use of the future
        out.append(f)
    feat = pd.concat(out)
    feat = (feat.dropna(subset=[c for c in feat.columns if c != "y"]) if keep_unlabelled else feat.dropna())
    feat = feat.rename_axis("time").reset_index()
    return feat.sort_values(["time", "city"]).reset_index(drop=True)


def columns(groups):
    return [c for g in groups for c in GROUPS[g]]
