"""All report figures, drawn from the results files. City colours are fixed across every figure."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from .config import FIGURES, LIMIT, PROCESSED, RESULTS, T_TEST, T_VAL

BLUE, ORANGE, AQUA, YELLOW, RED = "#257de0", "#f47230", "#00b894", "#f2a600", "#ec4647"
CITY = {"Islamabad": BLUE, "Lahore": ORANGE, "Karachi": AQUA, "Peshawar": YELLOW}
INK, MUTED, GRID, GREY = "#191919", "#666666", "#e4e4e4", "#a9a9a9"
BASE = "Persistence baseline"
BW = False
OUT = FIGURES
LINE = dict.fromkeys(CITY, "-")
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": .8, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight"})


def save(name):
    plt.savefig(OUT / f"{name}.png")
    plt.close()


def trend(full):
    d = full[full["city"].isin(CITY)].groupby(["city", pd.Grouper(key="time", freq="7D")])["pm2_5"].mean().unstack(0)
    fig, ax = plt.subplots(figsize=(7.4, 2.9))
    for c, k in CITY.items():
        ax.plot(d.index, d[c], color=k, ls=LINE[c], lw=1.5 if BW else 1.8, label=c)
    ax.axhline(LIMIT, color=MUTED, lw=1, ls=":")
    ax.axvspan(pd.Timestamp(T_VAL), pd.Timestamp(T_TEST), color="#dddddd", lw=0)
    ax.axvspan(pd.Timestamp(T_TEST), d.index.max() + pd.Timedelta(days=7), color="#bbbbbb", lw=0)
    ax.set(title="Weekly mean PM2.5 by city, with validation (light) and test (dark) windows", ylabel="PM2.5 (µg/m³)",
           ylim=(0, None))
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 5, 9)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(.5, -.12))
    save("fig_trend")


def pipeline():
    fig, ax = plt.subplots(figsize=(7.4, 2.5))
    ax.axis("off")
    ax.set(xlim=(0, 100), ylim=(0, 34))
    top = [("1 Ingest", "air quality,\nweather forecast"), ("2 Prepare", "dedupe, gaps,\nflag outliers"),
           ("3 Features", "lags, weather,\ncalendar"), ("4 Split", "train / val / test\n24 h purge gap"),
           ("5 Design", "ablation, tuning,\nmodel, threshold")]
    bot = [("8 Demo", "Streamlit app"), ("7 Report", "tables, figures,\nWord report"),
           ("6 Final test", "locked set,\nscored once")]

    def box(x, y, t, s, hl=False):
        ax.add_patch(FancyBboxPatch((x, y), 16, 12, boxstyle="round,pad=0,rounding_size=1.2", lw=1.2,
                                    fc="white" if BW else "#e9f1fc" if hl else "#f5f5f5", ec=BLUE if hl else GREY))
        ax.text(x + 8, y + 9.3, t, ha="center", va="center", weight="bold", fontsize=8.5)
        ax.text(x + 8, y + 4.2, s, ha="center", va="center", fontsize=7.2, color=MUTED)
    ar = dict(arrowstyle="-|>", color=MUTED, lw=1.2)
    for i, (t, s) in enumerate(top):
        box(1 + i * 20.5, 20, t, s, i == 4)
        if i:
            ax.annotate("", (1 + i * 20.5, 26), (1 + i * 20.5 - 4.5, 26), arrowprops=ar)
    for i, (t, s) in enumerate(bot):
        box(42 + i * 20.5, 2, t, s, i == 2)
        if i:
            ax.annotate("", (42 + i * 20.5 - 4.5, 8), (42 + i * 20.5, 8), arrowprops=ar)
    ax.annotate("", (91, 14), (91, 20), arrowprops=ar)
    ax.text(1, 9, "The design is written to final_decision.json\nand committed before stage 6 was run.", fontsize=7.6,
            color=MUTED, va="center")
    save("fig_pipeline")


def cv_folds(dec):
    f = pd.read_csv(RESULTS / "cv_by_fold.csv", index_col=0)
    meta = pd.read_csv(RESULTS / "cv_folds.csv", parse_dates=["valid_from", "valid_to"])
    lab = [f"{a:%b %y}–\n{b:%b %y}" for a, b in zip(meta["valid_from"], meta["valid_to"])]
    show = [(BASE, GREY), ("Ridge (Assignment 4 set-up)", YELLOW), (dec["simpler_rival"], AQUA)]
    if BW:
        show[0] = (BASE, "white")
    if dec["chosen"] != dec["simpler_rival"]:
        show.append((dec["chosen"], BLUE))
    fig, ax = plt.subplots(figsize=(7.4, 2.8))
    w = .8 / len(show)
    for i, (n, c) in enumerate(show):
        ax.bar(np.arange(len(f)) + (i - (len(show) - 1) / 2) * w, f[n], w * .92, color=c, label=n, **(dict(edgecolor="black", lw=.7) if BW else {}))
    ax.set_xticks(range(len(f)), lab)
    ax.grid(axis="x", visible=False)
    ax.set(title="Cross-validated error by season", ylabel="MAE (µg/m³)")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(.5, -.22), fontsize=8)
    save("fig_cv_folds")


def forest():
    t = pd.read_csv(RESULTS / "test_metrics.csv")
    t = t[t["model"] != BASE].sort_values("dMAE", ascending=False).reset_index(drop=True)
    t = t[t["model"] != "Mean baseline"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.4, 2.4))
    ax.axvline(0, color=MUTED, lw=1)
    ax.hlines(t.index, t["dMAE_lo"], t["dMAE_hi"], color=BLUE, lw=2)
    ax.plot(t["dMAE"], t.index, "o", ms=8, color=BLUE, mec="white", mew=1.5)
    for i, r in t.iterrows():
        ax.text(r["dMAE"], i + .22, f"{r['dMAE']:+.1f}", ha="center", fontsize=8)
    ax.set_yticks(t.index, t["model"])
    ax.grid(axis="y", visible=False)
    ax.set(ylim=(-.5, len(t) - .3), title="Test MAE minus persistence MAE (95 % block-bootstrap interval)",
           xlabel="µg/m³ — left of zero is better than persistence")
    save("fig_test_forest")


def forecast(dec):
    p = pd.read_csv(RESULTS / "test_predictions.csv", parse_dates=["time"])
    p["target"] = p["time"] + pd.Timedelta(hours=24)
    fig, axs = plt.subplots(2, 2, figsize=(7.4, 4.3), sharex=True)
    for ax, (c, d) in zip(axs.flat, p.groupby("city")):
        ax.fill_between(d["target"], d["low"], d["high"], color=BLUE, alpha=.18, lw=0, label="80 % interval")
        ax.plot(d["target"], d["y"], color=GREY if BW else INK, lw=1.6 if BW else 1.3, label="Actual (CAMS)")
        ax.plot(d["target"], d[dec["chosen"]], color=BLUE, lw=1.3 if BW else 1.6, ls="--" if BW else "-", label="Forecast made 24 h earlier")
        ax.axhline(LIMIT, color=MUTED, lw=1, ls=":")
        ax.set(title=c, ylim=(0, None))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    axs[0, 0].set_ylabel("PM2.5 (µg/m³)")
    axs[1, 0].set_ylabel("PM2.5 (µg/m³)")
    fig.legend(*axs[0, 0].get_legend_handles_labels(), ncol=3, loc="lower center", bbox_to_anchor=(.5, -.05))
    fig.tight_layout()
    save("fig_test_forecast")


def pr_curve(dec):
    c = pd.read_csv(RESULTS / "pr_curve.csv")
    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    ax.plot(c["Recall"], c["Precision"], color=BLUE, lw=2)
    for t, name, off in ((dec["alert_threshold"], "chosen", (-8, -16)), (LIMIT, "legal limit", (-8, -16))):
        r = c.iloc[(c["threshold"] - t).abs().idxmin()]
        ax.plot(r["Recall"], r["Precision"], "o", ms=8, color=ORANGE if name == "chosen" else GREY, mec="white")
        ax.annotate(f"{t:g} ({name})", (r["Recall"], r["Precision"]), xytext=off, textcoords="offset points",
                    ha="right", fontsize=8)
    ax.set(title="Alert threshold trade-off (CV)", xlabel="Recall", ylabel="Precision")
    save("fig_pr_curve")


def importance():
    g = pd.read_csv(RESULTS / "group_importance.csv").sort_values("increase")
    names = {"lags": "Past PM2.5", "co_pollutants": "Other pollutants", "weather_target": "Weather forecast for t+24",
             "weather_change": "Weather change to t+24", "calendar_hour": "Hour of day", "season": "Season",
             "calendar_dow": "Weekday", "rolling": "Rolling PM2.5", "city": "City"}
    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    ax.barh([names[x] for x in g["group"]], g["increase"], color=BLUE, height=.6)
    for i, v in enumerate(g["increase"]):
        ax.text(max(v, 0), i, f" {v:.1f}", va="center", fontsize=8)
    ax.grid(axis="y", visible=False)
    ax.margins(x=.15)
    ax.set(title="Error added when shuffled", xlabel="Increase in test MAE (µg/m³)")
    save("fig_importance")


def run(full, dec):
    trend(full)
    pipeline()
    cv_folds(dec)
    forest()
    forecast(dec)
    pr_curve(dec)
    importance()


def run_bw(full, dec):
    """Black-and-white set for the report: Times New Roman, greys and line patterns instead of colour."""
    keep, rc = dict(globals()), plt.rcParams.copy()
    globals().update(BW=True, OUT=FIGURES / "bw", BLUE="black", ORANGE="black", AQUA="#8c8c8c", YELLOW="#d4d4d4",
                     GREY="#8c8c8c", MUTED="black", INK="black",
                     CITY={"Islamabad": "#8c8c8c", "Lahore": "black", "Karachi": "black", "Peshawar": "#555555"},
                     LINE={"Islamabad": "-", "Lahore": "-", "Karachi": "-.", "Peshawar": "--"})
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": ["Times New Roman", "DejaVu Serif"], "font.size": 10, "axes.titlesize": 11, "text.color": "black", "xtick.color": "black",
                         "ytick.color": "black", "axes.labelcolor": "black", "axes.edgecolor": "black"})
    try:
        run(full, dec)
    finally:
        globals().update({k: keep[k] for k in ("BW", "OUT", "BLUE", "ORANGE", "AQUA", "YELLOW", "GREY", "MUTED", "INK", "CITY", "LINE")})
        plt.rcParams.update(rc)
