"""Demo: replay the final model's 24-hour-ahead forecasts.   Run: streamlit run app.py"""
import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from src.config import LIMIT, PROCESSED, RESULTS

st.set_page_config(page_title="PM2.5 24-hour forecast", layout="wide")


@st.cache_resource
def load():
    bundle = joblib.load(RESULTS / "final_model.joblib")          # our own file, created by run_pipeline.py
    rows = pd.read_csv(PROCESSED / "test_LOCKED.csv", parse_dates=["time"])
    return bundle, rows


bundle, rows = load()
thr, (qlo, qhi) = bundle["threshold"], bundle["q"]
st.title("PM2.5 forecast, 24 hours ahead")
st.caption("Replay of the held-out test period. Values are CAMS model estimates on a ~45 km grid, "
           "not station measurements, and are not health advice.")

left, right = st.columns([1, 3])
city = left.selectbox("City", sorted(rows["city"].unique()), index=2)
d = rows[rows["city"] == city].reset_index(drop=True)
i = left.slider("Hours into the test period", 0, len(d) - 1, min(200, len(d) - 1))
now = d.iloc[[i]]
p = float(bundle["model"].predict(now)[0])
lo, hi = (max(0, np.expm1(np.log1p(p) + q)) for q in (qlo, qhi))
t = now["time"].iloc[0]
left.metric("PM2.5 now", f"{now['pm2_5_lag0'].iloc[0]:.0f} µg/m³")
left.metric("Forecast for +24 h", f"{p:.0f} µg/m³", f"{p - now['pm2_5_lag0'].iloc[0]:+.0f}", delta_color="inverse")
left.write(f"80 % range: **{lo:.0f} to {hi:.0f}** µg/m³")
if p > thr:
    left.warning(f"Alert: forecast is above the alert threshold ({thr:g} µg/m³).")
else:
    left.success(f"No alert: forecast is below the alert threshold ({thr:g} µg/m³).")
if left.toggle("Reveal what happened"):
    left.write(f"Actual value: **{now['y'].iloc[0]:.0f}** µg/m³")

h = d.iloc[max(0, i - 120): i + 1]
past = pd.DataFrame({"time": h["time"], "PM2.5": h["pm2_5_lag0"]})
fc = pd.DataFrame({"time": h["time"] + pd.Timedelta(hours=24), "PM2.5": bundle["model"].predict(h)})
fc["low"], fc["high"] = (np.expm1(np.log1p(fc["PM2.5"]) + q).clip(lower=0) for q in (qlo, qhi))
fig, ax = plt.subplots(figsize=(9, 4.1))
ax.fill_between(fc["time"], fc["low"], fc["high"], color="#257de0", alpha=.18, lw=0, label="80 % range")
ax.plot(past["time"], past["PM2.5"], color="#191919", lw=1.6, label="Known so far")
ax.plot(fc["time"], fc["PM2.5"], color="#257de0", lw=2, label="Forecast made 24 h earlier")
ax.plot(fc["time"].iloc[-1], p, "o", color="#f47230", ms=9, mec="white", label="Forecast for +24 h")
ax.axhline(LIMIT, color="#666666", ls=":", lw=1.2)
ax.set(ylabel="PM2.5 (µg/m³)", ylim=(0, None))
ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=8))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
ax.grid(color="#e4e4e4")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(.5, -.08), fontsize=9)
right.pyplot(fig)
plt.close(fig)
right.caption(f"Time now: {t:%d %b %Y %H:%M}. Dotted line: {LIMIT:g} µg/m³ limit. Model: {bundle['name']}.")
with st.expander("How accurate is it? (locked test set)"):
    m = pd.read_csv(RESULTS / "test_metrics.csv")[["model", "MAE", "MAE_lo", "MAE_hi", "Skill_pct"]]
    st.markdown("| Model | Test MAE | 95 % interval | Better than persistence |\n|---|---|---|---|\n" + "\n".join(
        f"| {r.model} | {r.MAE:.1f} | {r.MAE_lo:.1f} to {r.MAE_hi:.1f} | {r.Skill_pct:+.0f} % |" for r in m.itertuples()))
