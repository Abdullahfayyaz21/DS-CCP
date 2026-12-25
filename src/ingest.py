"""Download hourly air quality and archived day-ahead weather forecasts from Open-Meteo."""
import time
import pandas as pd
import requests
from .config import CITIES, END, POLLUTANTS, RAW, START, TZ, WEATHER, WX_VARS

AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WX_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"


def _get(url, lat, lon, hourly, start, end, tries=4):
    params = dict(latitude=lat, longitude=lon, hourly=",".join(hourly), timezone=TZ,
                  start_date=start, end_date=end)
    for i in range(tries):
        r = requests.get(url, params=params, timeout=90)
        if r.status_code == 200:
            return pd.DataFrame(r.json()["hourly"])
        time.sleep(5 * (i + 1))
    raise RuntimeError(f"{url} failed: {r.status_code} {r.text[:200]}")


def download(start=START, end=END):
    """Fetch every city and write the two raw CSV files."""
    wx_cols = [f"{v}_previous_day{d}" for d in (1, 2) for v in WX_VARS]
    edges = list(pd.date_range(start, end, freq="180D"))
    spans = [(a, min(a + pd.Timedelta(days=179), pd.Timestamp(end))) for a in edges]
    for url, cols, path in ((AQ_URL, POLLUTANTS, RAW), (WX_URL, wx_cols, WEATHER)):
        out = []
        for city, (lat, lon) in CITIES.items():
            for a, b in spans:
                d = _get(url, lat, lon, cols, f"{a:%Y-%m-%d}", f"{b:%Y-%m-%d}")
                d.insert(1, "city", city)
                out.append(d)
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(out, ignore_index=True).to_csv(path, index=False)
        print(f"  saved {path.name}")


def load():
    return (pd.read_csv(RAW, parse_dates=["time"]), pd.read_csv(WEATHER, parse_dates=["time"]))
