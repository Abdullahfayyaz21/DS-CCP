"""Live forecasts: recent observations and weather -> the same features as training -> the frozen model.

Nothing here is retrained. The locked model only sees hours up to `now`; the weather for the next
24 hours comes from a live forecast, because the archive does not yet contain it.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from .config import CITIES, HORIZON, POLLUTANTS, TZ, WX_VARS
from .features import build_features

AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WX_PAST_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"   # forecasts issued one day earlier
WX_FC_URL = "https://api.open-meteo.com/v1/forecast"                  # live forecast, for hours after now
PAST_DAYS = 10
FUTURE_DAYS = 3


def now_local():
    """The current hour in Pakistan time (independent of the server's own time zone)."""
    return pd.Timestamp.now(tz=TZ).tz_localize(None).floor("h")


def make_live_frame(aq, wx, model, now):
    """aq: city, time, POLLUTANTS (observed). wx: city, time, <var>_previous_day1.
    Returns one row per city and hour up to `now`: time, city, pm2_5_lag0, y (NaN if unknown), pred."""
    aq = aq[aq["time"] <= now].copy()
    parts = []
    for city, g in aq.groupby("city"):
        g = g.sort_values("time").set_index("time")[POLLUTANTS]
        g = g.reindex(pd.date_range(g.index.min(), now, freq="h"))
        g = g.mask(g < 0)                                           # same rule as src/prepare.py
        g = g.interpolate("time", limit=3, limit_area="inside")    # short gaps only
        g = g.reindex(pd.date_range(g.index.min(), now + pd.Timedelta(hours=HORIZON), freq="h"))
        g["city"] = city
        parts.append(g.rename_axis("time").reset_index())
    feat = build_features(pd.concat(parts, ignore_index=True), wx, wx_day=1, keep_unlabelled=True)
    feat = feat[feat["time"] <= now].reset_index(drop=True)
    feat["pred"] = model.predict(feat)
    return feat[["time", "city", "pm2_5_lag0", "y", "pred"]]


def _get(url, params):
    r = requests.get(url, params=params, timeout=60)
    r.raise_for_status()
    return pd.DataFrame(r.json()["hourly"]).assign(time=lambda d: pd.to_datetime(d["time"]))


def _fetch_city(city, now):
    lat, lon = CITIES[city]
    start = (now - pd.Timedelta(days=PAST_DAYS)).strftime("%Y-%m-%d")
    end = (now + pd.Timedelta(days=FUTURE_DAYS)).strftime("%Y-%m-%d")
    common = dict(latitude=lat, longitude=lon, timezone=TZ, start_date=start)
    aq = _get(AQ_URL, dict(common, end_date=end, hourly=",".join(POLLUTANTS)))
    aq["city"] = city
    prev_cols = [f"{v}_previous_day1" for v in WX_VARS]
    past = _get(WX_PAST_URL, dict(common, end_date=now.strftime("%Y-%m-%d"), hourly=",".join(prev_cols)))
    live = _get(WX_FC_URL, dict(common, end_date=end, hourly=",".join(WX_VARS)))
    live = live.rename(columns={v: f"{v}_previous_day1" for v in WX_VARS})
    wx = pd.concat([past[past["time"] <= now], live[live["time"] > now]], ignore_index=True)
    wx["city"] = city
    return aq, wx


def fetch_raw(now):
    """Download recent observations and weather for all modelled cities (in parallel)."""
    cities = ["Islamabad", "Karachi", "Lahore", "Peshawar"]
    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(lambda c: _fetch_city(c, now), cities))
    aq = pd.concat([r[0] for r in results], ignore_index=True)
    wx = pd.concat([r[1] for r in results], ignore_index=True)
    return aq, wx
