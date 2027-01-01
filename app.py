"""Demo: replay the final model's 24-hour-ahead forecasts.   Run: streamlit run app.py"""
import io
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
    # The model predicts each row from that row's own features, so predict all rows once here
    # instead of again on every slider or city change.
    rows["pred"] = bundle["model"].predict(rows)
    return bundle, rows


@st.cache_data
def metrics():
    return pd.read_csv(RESULTS / "test_metrics.csv")


@st.cache_data(show_spinner=False)
def chart_png(city, i):
    """Chart for one city and hour, cached as PNG bytes so repeat views are instant."""
    d = rows[rows["city"] == city].reset_index(drop=True)
    h = d.iloc[max(0, i - 120): i + 1]
    past = pd.DataFrame({"time": h["time"], "PM2.5": h["pm2_5_lag0"]})
    fc = pd.DataFrame({"time": h["time"] + pd.Timedelta(hours=24), "PM2.5": h["pred"].to_numpy()})
    fc["low"], fc["high"] = (np.expm1(np.log1p(fc["PM2.5"]) + q).clip(lower=0) for q in (qlo, qhi))
    fig, ax = plt.subplots(figsize=(9, 4.1))
    ax.fill_between(fc["time"], fc["low"], fc["high"], color="#257de0", alpha=.18, lw=0, label="Likely range (80 %)")
    ax.plot(past["time"], past["PM2.5"], color="#191919", lw=1.6, label="Actual so far")
    ax.plot(fc["time"], fc["PM2.5"], color="#257de0", lw=2, label="Earlier forecast for the same hour")
    ax.plot(fc["time"].iloc[-1], h["pred"].iloc[-1], "o", color="#f47230", ms=9, mec="white",
            label="Forecast for 24 h ahead")
    ax.axhline(LIMIT, color="#666666", ls=":", lw=1.2)
    ax.set(ylabel="PM2.5 (µg/m³)", ylim=(0, None))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=8))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.grid(color="#e4e4e4")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(.5, -.08), fontsize=9)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


bundle, rows = load()
thr, (qlo, qhi) = bundle["threshold"], bundle["q"]
mrow = metrics().set_index("model").loc[bundle["name"]]
st.title("PM2.5 forecast, 24 hours ahead")
start, end = rows["time"].min(), rows["time"].max()
st.caption(f"Latest data: {end:%d %b %Y %H:%M} (test period from {start:%d %b %Y}, hourly). Values are CAMS "
           "model estimates on a ~45 km grid, not station measurements, and are not health advice.")
st.markdown("**How to read this:** the blue line is what the model predicted 24 hours earlier for each hour. "
            "The orange dot is the forecast for 24 hours after the selected time. The shaded band is the likely range.")
st.markdown(f"**Alert threshold:** {thr:g} µg/m³. The dotted line on the chart is the {LIMIT:g} µg/m³ limit. "
            f"**Average error on the locked test set:** {mrow['MAE']:.1f} µg/m³ "
            f"(95 % range {mrow['MAE_lo']:.1f} to {mrow['MAE_hi']:.1f}).")

left, right = st.columns([1, 3])
city = left.selectbox("City", sorted(rows["city"].unique()), index=2)
d = rows[rows["city"] == city].reset_index(drop=True)
i = left.slider("Hours into the test period", 0, len(d) - 1, len(d) - 1)
now = d.iloc[i]
p = float(now["pred"])
now_pm = float(now["pm2_5_lag0"])
lo, hi = (max(0, np.expm1(np.log1p(p) + q)) for q in (qlo, qhi))
t = now["time"]
left.metric("PM2.5 now", f"{now_pm:.0f} µg/m³")
left.metric("Forecast for +24 h", f"{p:.0f} µg/m³", f"{p - now_pm:+.0f}", delta_color="inverse")
left.write(f"80 % range: **{lo:.0f} to {hi:.0f}** µg/m³")
if p > thr:
    left.warning(f"Alert: forecast is above the alert threshold ({thr:g} µg/m³).")
else:
    left.success(f"No alert: forecast is below the alert threshold ({thr:g} µg/m³).")
if left.toggle("Reveal what happened"):
    left.write(f"Actual value: **{float(now['y']):.0f}** µg/m³")

right.image(chart_png(city, i))
right.caption(f"Time now: {t:%d %b %Y %H:%M}. Dotted line: {LIMIT:g} µg/m³ limit. Model: {bundle['name']}.")
with st.expander("How accurate is it? (locked test set)"):
    m = metrics()[["model", "MAE", "MAE_lo", "MAE_hi", "Skill_pct"]]
    st.markdown("| Model | Test MAE | 95 % interval | Better than persistence |\n|---|---|---|---|\n" + "\n".join(
        f"| {r.model} | {r.MAE:.1f} | {r.MAE_lo:.1f} to {r.MAE_hi:.1f} | {r.Skill_pct:+.0f} % |" for r in m.itertuples()))
