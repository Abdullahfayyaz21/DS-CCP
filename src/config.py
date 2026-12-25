"""Project-wide settings. Every constant that affects a result lives here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "air_quality_raw.csv"
WEATHER = ROOT / "data" / "raw" / "weather_forecast_raw.csv"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

SEED = 42
TZ = "Asia/Karachi"
CITIES = {
    "Rawalpindi": (33.5651, 73.0169),
    "Islamabad": (33.6844, 73.0479),
    "Lahore": (31.5204, 74.3587),
    "Karachi": (24.8607, 67.0011),
    "Peshawar": (34.0151, 71.5249),
}
POLLUTANTS = ["pm2_5", "pm10", "nitrogen_dioxide", "sulphur_dioxide", "carbon_monoxide", "ozone"]
TARGET = "pm2_5"
OTHERS = [p for p in POLLUTANTS if p != TARGET]
# Forecast weather (NOT observed weather): value for hour T issued >= 24 h (day1) or >= 48 h (day2) before T
WX_VARS = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "wind_direction_10m",
           "surface_pressure", "precipitation"]

START, END = "2024-09-01", "2026-12-19"      # extended training history (final submission)
A4_START = "2026-09-19"                       # the 92-day window used in Assignment 4
# Validation and test windows are frozen at the Assignment 4 boundaries
T_VAL = "2026-11-22 07:00"
T_TEST = "2026-12-05 15:00"

HORIZON = 24
LAGS = [0, 1, 2, 3, 6, 12, 24, 48]
CV_SPLITS = 6
LIMIT = 35.0             # Pakistan NEQS 24-hour PM2.5 limit, ug/m3
COST_MISS = 3.0          # assumed cost of a missed exceedance relative to one false alarm
DROP_TOL = 0.5           # % CV-MAE: a feature group is dropped if removing it costs less than this
