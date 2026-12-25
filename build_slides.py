"""Build the final presentation from the results files, in the visual style of the proposal deck."""
import json
import pandas as pd
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt
from src.config import FIGURES, RESULTS, ROOT

DARK, TEAL, PALE, ORANGE, PEACH, INK, MUTED, GREY = ("173F4C", "1F6E82", "E6EFF1", "D9762B", "F8E7D8", "1B2B31", "5F6F75", "A9B4B8")
rgb = RGBColor.from_string
csv = lambda n, **k: pd.read_csv(RESULTS / f"{n}.csv", **k)
dec = json.loads((RESULTS / "final_decision.json").read_text())
CH, BASE, A4 = dec["chosen"], "Persistence baseline", "Ridge (Assignment 4 set-up)"
test, city, alerts, level = csv("test_metrics").set_index("model"), csv("test_by_city").set_index("city"), csv("test_alerts"), csv("test_by_level")
cv, var = csv("cv_by_fold", index_col=0).mean(), csv("design_variants").set_index("variant")["CV_MAE"]
thr = dec["alert_threshold"]

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
TITLE_ONLY = prs.slide_layouts[5]


def text(s, x, y, w, h, paras, size=16, color=INK, bold=False, font="Calibri", align=None, anchor=None):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    fill_text(tb.text_frame, paras, size, color, bold, font, align, anchor)
    return tb


def fill_text(tf, paras, size=16, color=INK, bold=False, font="Calibri", align=None, anchor=None, margin=0):
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(margin)
    if anchor:
        tf.vertical_anchor = anchor
    for i, p in enumerate([paras] if isinstance(paras, (str, tuple)) else paras):
        t, o = (p, {}) if isinstance(p, str) else p
        par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        par.space_after = Pt(o.get("after", 4))
        if align:
            par.alignment = align
        r = par.add_run()
        r.text = t
        r.font.size, r.font.bold, r.font.name = Pt(o.get("size", size)), o.get("bold", bold), font
        r.font.color.rgb = rgb(o.get("color", color))


def card(s, x, y, w, h, paras, fill=PALE, size=18, color=INK, anchor=MSO_ANCHOR.TOP, align=None):
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    b.adjustments[0] = .04
    b.fill.solid()
    b.fill.fore_color.rgb = rgb(fill)
    b.line.fill.background()
    b.shadow.inherit = False
    fill_text(b.text_frame, paras, size, color, anchor=anchor, align=align or PP_ALIGN.LEFT, margin=.18)
    return b


def slide(title, notes, dark=False, source=None):
    s = prs.slides.add_slide(TITLE_ONLY)
    if dark:
        s.background.fill.solid()
        s.background.fill.fore_color.rgb = rgb(DARK)
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(.6), Inches(.4), Inches(12.1), Inches(.85)
    fill_text(t.text_frame, title, 32, "FFFFFF" if dark else DARK, True, "Cambria", PP_ALIGN.LEFT, MSO_ANCHOR.MIDDLE)
    s.notes_slide.notes_text_frame.text = notes
    n = len(prs.slides)
    if n > 1:
        text(s, 12.2, 7.0, .55, .3, str(n), 11, GREY if dark else MUTED, align=PP_ALIGN.RIGHT)
    if source:
        text(s, .6, 7.0, 11, .3, source, 11, MUTED)
    return s


def bars(s, x, y, w, h, cats, series, colors, title, fmt="0.0", kind=XL_CHART_TYPE.COLUMN_CLUSTERED, legend=False, points=None):
    cd = CategoryChartData()
    cd.categories = cats
    for n, v in series:
        cd.add_series(n, v)
    c = s.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
    c.font.size, c.font.name, c.font.color.rgb = Pt(13), "Calibri", rgb(MUTED)
    c.has_title = True
    c.chart_title.text_frame.text = title
    r = c.chart_title.text_frame.paragraphs[0].runs[0]
    r.font.size, r.font.bold, r.font.color.rgb = Pt(14), False, rgb(MUTED)
    c.has_legend = legend
    if legend:
        c.legend.position, c.legend.include_in_layout = XL_LEGEND_POSITION.BOTTOM, False
    c.value_axis.visible, c.value_axis.has_major_gridlines = False, False
    c.value_axis.minimum_scale = 0
    c.category_axis.format.line.color.rgb = rgb(GREY)
    c.category_axis.has_major_gridlines = False
    if kind == XL_CHART_TYPE.BAR_CLUSTERED:
        c.category_axis.reverse_order = True
    pl = c.plots[0]
    pl.gap_width, pl.overlap = 60, -5
    pl.has_data_labels = True
    pl.data_labels.number_format, pl.data_labels.number_format_is_linked = fmt, False
    pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    pl.data_labels.font.size, pl.data_labels.font.bold, pl.data_labels.font.color.rgb = Pt(14), True, rgb(INK)
    for se, col in zip(pl.series, colors):
        se.format.fill.solid()
        se.format.fill.fore_color.rgb = rgb(col)
    for i, col in (points or {}).items():
        f = pl.series[0].points[i].format.fill
        f.solid()
        f.fore_color.rgb = rgb(col)
    return c


def picture(s, name, x, y, w, alt):
    p = s.shapes.add_picture(str(FIGURES / f"{name}.png"), Inches(x), Inches(y), width=Inches(w))
    p._element.nvPicPr.cNvPr.set("descr", alt)
    return p
f1 = lambda x: f"{x:.1f}"
T, P = test.loc[CH], test.loc[BASE]
al = lambda u, m, x: alerts[(alerts["unit"] == u) & (alerts["model"] == m) & (alerts["threshold"] == x)].iloc[0]
H, H35 = al("hourly", CH, thr), al("hourly", CH, 35)

# 1 title
s = slide("", "Introduce the team and the question: can we tell a city today how bad tomorrow's air will be?", dark=True)
s.shapes.title.top, s.shapes.title.height, s.shapes.title.width = Inches(1.5), Inches(2.3), Inches(7.4)
fill_text(s.shapes.title.text_frame, "Cross-City Air Pollution Analysis and 24-Hour PM2.5 Forecasting", 38, "FFFFFF", True, "Cambria", PP_ALIGN.LEFT, MSO_ANCHOR.TOP)
text(s, .6, 4.15, 7.4, .9, [("Final CCP Presentation, Data Science", {"size": 20}), ("Submitted to Lec Hafsa Ali  |  BS Software Engineering, SE-24", {"size": 15})], color="C9DDE2")
for i, (n, r) in enumerate((("Abdullah Fayyaz", "F24608052"), ("Manahil Malik", "F24608055"), ("Fajr Khalid", "F24608009"), ("Hassam Idrees", "F24608053"), ("Abu Bakar", "F24608043"))):
    card(s, 8.9, 1.0 + i * 1.12, 3.8, .95, [(n, {"bold": True, "size": 17, "after": 0}), (r, {"size": 14})], TEAL, color="FFFFFF", anchor=MSO_ANCHOR.MIDDLE)

# 2 problem
s = slide("Lahore’s air averages twice the legal PM2.5 limit", "The limit is a 24-hour standard; the averages here cover 27 months. Rawalpindi shares Islamabad's grid cell, so it has the same value. "
          "All values are CAMS model estimates, not station measurements.", source="CAMS estimates via Open-Meteo, Sep 2024 to Dec 2026. Limit: S.R.O. 1062(I)/2010")
m = csv("city_summary").set_index("city")["mean"][["Lahore", "Peshawar", "Islamabad", "Rawalpindi", "Karachi"]]
bars(s, .5, 1.5, 7.6, 5.2, list(m.index), [("Mean PM2.5", list(m))], [TEAL], "Mean PM2.5 in µg/m³ (24-hour legal limit: 35)", points={0: ORANGE})
card(s, 8.5, 1.6, 4.25, 2.0, [("Our question", {"bold": True, "size": 18, "color": "9A4A10"}), "Can we predict PM2.5 24 hours ahead better than “tomorrow looks like today”?"], PEACH)
card(s, 8.5, 3.9, 4.25, 2.7, [("Who needs it", {"bold": True, "size": 18, "color": DARK}), "Residents: do not miss a bad day", "Agencies: few false alarms", "Policymakers: fair city comparison", "Researchers: results they can repeat"])

# 3 data
s = slide("We forecast from 27 months of open data", "Key point: we use the weather forecast that existed 24 hours earlier, not the weather that happened. Using the real weather would be cheating. "
          "Also mention the correction: the Assignment 4 dataset did not match the API, so every result was recomputed.", source="Open-Meteo Air Quality API and Previous Runs API, CC BY 4.0")
for i, (a, b, c) in enumerate((("100,800", "hourly rows", "5 cities, 6 pollutants, no missing values"), ("4", "independent cities", "Rawalpindi and Islamabad share one 45 km grid cell"), ("24 h", "old weather forecasts", "Archived forecasts, so no information leaks from the future"))):
    card(s, .6 + i * 4.1, 1.6, 3.9, 2.35, [(a, {"bold": True, "size": 38, "color": TEAL, "after": 0}), (b, {"bold": True, "size": 18}), (c, {"size": 16})])
card(s, .6, 4.35, 5.95, 1.9, [("Model estimates, not measurements", {"bold": True, "size": 18, "color": "9A4A10"}), "CAMS values describe a 45 km area. They cannot show one street or one factory."], PEACH)
card(s, 6.8, 4.35, 5.9, 1.9, [("Correction since Assignment 4", {"bold": True, "size": 18, "color": "9A4A10"}), "Its dataset did not match the API. We switched to verified data and recomputed every result."], PEACH)

# 4 design
s = slide("The design was frozen before the test was opened", "Walk through the steps. Stress that the test set was scored once, after the design was committed. A tie between the two boosting versions was broken with the validation set.")
for i, (a, b) in enumerate((("Prepare", "Clean, keep smog outliers, add lags and weather"), ("Split", "By time, with a 24-hour gap"), ("Design", "9 feature groups, 288 tuning fits, 6 seasonal folds"), ("Freeze", "Model and alert level committed to the repository"), ("Test", "5 to 18 December, scored once"))):
    x = .6 + i * 2.47
    card(s, x, 1.6, 2.1, 2.7, [(str(i + 1), {"bold": True, "size": 30, "color": ORANGE, "after": 0}), (a, {"bold": True, "size": 18, "color": DARK}), (b, {"size": 14})])
    if i < 4:
        ar = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 2.14), Inches(2.8), Inches(.29), Inches(.28))
        ar.fill.solid()
        ar.fill.fore_color.rgb = rgb(ORANGE)
        ar.line.fill.background()
for i, (a, b) in enumerate((("Baselines", "City average; tomorrow equals today"), ("Ridge regression", "Linear, fast, easy to explain"), ("Gradient boosting (chosen)", "Many small trees; captures joint effects, such as wind with smog"))):
    card(s, .6 + i * 4.1, 4.75, 3.9, 1.5, [(a, {"bold": True, "size": 18}), (b, {"size": 16})], TEAL if i == 2 else PALE, color="FFFFFF" if i == 2 else INK)

# 5 weather
s = slide("Weather forecasts gave the biggest gain", "Cross-validated error over six periods. Assignment 4 guessed that missing weather was the problem; this supports it. Boosting versus Ridge gives a further gain.",
          source="Cross-validated MAE, December 2024 to November 2026")
bars(s, .5, 1.5, 7.6, 5.2, ["Tomorrow equals today", "Assignment 4 set-up", "Final, without weather", "Final model"],
     [("CV MAE", [cv[BASE], cv[A4], var["without any weather features"], cv[CH]])], [GREY], "Mean absolute error in µg/m³ (lower is better)", points={3: ORANGE})
card(s, 8.5, 1.6, 4.25, 2.3, [("Kept", {"bold": True, "size": 18, "color": DARK}), "Past PM2.5, other pollutants, hour of day, weather forecast, weather change"])
card(s, 8.5, 4.2, 4.25, 2.3, [("Dropped", {"bold": True, "size": 18, "color": DARK}), "Season, weekday, rolling averages, city: they did not reduce the error"])

# 6 result
s = slide(f"The final model cuts forecast error by {T['Skill_pct']:.0f} %", "The interval comes from a block bootstrap. Against Ridge the gain is about 1.5 with an interval of 0.2 to 3.1, so it is real but modest. The two boosting versions tie.",
          source="Locked test set: 1,284 hours, 5 to 18 December 2026. Interval: 3-day block bootstrap")
o = [BASE, A4, "Ridge (level)", CH]
bars(s, .5, 1.5, 7.6, 5.2, ["Tomorrow equals today", "Assignment 4 set-up", "Best Ridge", "Final model"], [("Test MAE", [test.loc[n, "MAE"] for n in o])], [GREY], "Test MAE in µg/m³ (lower is better)", points={3: ORANGE})
card(s, 8.5, 1.6, 4.25, 2.3, [(f"{-T['dMAE']:.1f} µg/m³", {"bold": True, "size": 36, "color": "9A4A10", "after": 0}), f"better than “tomorrow equals today” (95 % interval {-T['dMAE_hi']:.1f} to {-T['dMAE_lo']:.1f})"], PEACH)
card(s, 8.5, 4.2, 4.25, 2.3, [("Not just noise", {"bold": True, "size": 18, "color": DARK}), "It wins in all 6 cross-validation periods", "It wins in all 4 cities"])

# 7 forecasts
s = slide("Forecasts follow the daily cycle but miss the worst peaks", f"In the {int(level.iloc[-1]['n'])} hours above 150, every forecast was too low, by {-level.iloc[-1]['Bias']:.0f} on average. Persistence was worse. The 80 percent range held 77 percent of values.",
          source="Locked test set. Black: actual CAMS value. Blue: forecast made 24 hours earlier. Band: 80 % range")
picture(s, "fig_test_forecast", .5, 1.4, 8.9, "Forecast and actual PM2.5 for four cities in December 2026")
card(s, 9.75, 1.6, 3.0, 2.3, [(f"{-level.iloc[-1]['Bias']:.0f} µg/m³", {"bold": True, "size": 30, "color": "9A4A10", "after": 0}), ("too low on average when PM2.5 is above 150", {"size": 15})], PEACH)
card(s, 9.75, 4.2, 3.0, 2.3, [("How to read it", {"bold": True, "size": 18, "color": DARK}), ("Treat a high forecast as “at least this bad”.", {"size": 15})])

# 8 trade-offs
s = slide("Trade-offs were settled with evidence", "The three-to-one cost ratio is our assumption. We did not interview stakeholders. An agency can pick its own threshold from the table in Appendix B.",
          source="Alerts and model comparison: locked test set. City models: cross-validation")
rows = [("Missed warnings or false alarms?", f"Alert above {thr:g}: recall {H35['Recall']:.2f} to {H['Recall']:.2f}, precision {H35['Precision']:.2f} to {H['Precision']:.2f}", f"Alert early. We assume a miss costs 3 false alarms."),
        ("Accurate or easy to explain?", "Boosting beats Ridge by 1.5 µg/m³; Ridge failed in the smog episode", "Boosting, explained by feature-group importance."),
        ("One model or one per city?", f"Error {var['Chosen model']:.2f} shared, {var['one separate model per city']:.2f} separate", "One shared model. Peshawar loses about 3 %.")]
for i, (a, b, c) in enumerate(rows):
    y = 1.6 + i * 1.75
    card(s, .6, y, 7.3, 1.45, [(a, {"bold": True, "size": 18, "color": DARK}), (b, {"size": 15})], anchor=MSO_ANCHOR.MIDDLE)
    ar = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(8.02), Inches(y + .55), Inches(.42), Inches(.36))
    ar.fill.solid()
    ar.fill.fore_color.rgb = rgb(ORANGE)
    ar.line.fill.background()
    card(s, 8.55, y, 4.2, 1.45, [(c, {"size": 16})], TEAL, color="FFFFFF", anchor=MSO_ANCHOR.MIDDLE)

# 9 fairness
k = city.loc["Karachi"]
s = slide("The alerts work less well for Karachi", "Karachi's pollution sits close to the limit, so small errors flip the alert. The fix is a separate threshold tuned on new data, not on this test set.",
          source=f"Locked test set, alert threshold {thr:g} µg/m³")
c4 = ["Islamabad", "Lahore", "Peshawar", "Karachi"]
bars(s, .5, 1.5, 7.6, 5.2, c4, [("Recall: bad hours caught", [city.loc[c, "Recall"] for c in c4]), ("Precision: alerts that were right", [city.loc[c, "Precision"] for c in c4])], [TEAL, ORANGE],
     "Alert quality by city", "0.00", legend=True)
card(s, 8.5, 1.6, 4.25, 2.0, [("Fairness", {"bold": True, "size": 18, "color": "9A4A10"}), f"Karachi would miss {int(k['Missed'])} of {round(k['exceed_share'] * 321)} bad hours. It needs its own threshold."], PEACH)
card(s, 8.5, 3.9, 4.25, 2.7, [("Other impacts", {"bold": True, "size": 18, "color": DARK}), ("Privacy: no personal data", {"size": 15}), ("Misuse: “no alert” is not “clean air”", {"size": 15}), ("Hidden bias: roadside areas are averaged away", {"size": 15}), ("Compute: about 3 Wh for a full run (estimate)", {"size": 15})])

# 10 demo
s = slide("Demo: replay a forecast, then reveal what happened", "Live: run 'streamlit run app.py'. Pick Lahore, move the slider to a smog day, read the forecast and range, then switch on 'Reveal what happened'. Then pick Karachi to show a weak case. "
          "If the live demo fails, use this screenshot.", source="Run with: streamlit run app.py")
shot = ROOT / "assets" / "demo.png"
if shot.exists():
    s.shapes.add_picture(str(shot), Inches(.5), Inches(1.5), width=Inches(8.75))._element.nvPicPr.cNvPr.set("descr", "Screenshot of the demo app")

card(s, 9.6, 1.6, 3.15, 2.5, [("Try it", {"bold": True, "size": 18, "color": DARK}), ("Pick a city", {"size": 16}), ("Move through time", {"size": 16}), ("Read the forecast, range and alert", {"size": 16})])
card(s, 9.6, 4.4, 3.15, 2.3, [("An honest miss", {"bold": True, "size": 18, "color": "9A4A10"}), ("Forecast 99, actual 52: below the 80 % range of 65 to 145.", {"size": 16})], PEACH)

# 11 close
s = slide("A useful prototype, not yet a warning system", "Close with the honest limits, then invite questions. Everyone should be ready to answer on any part.", dark=True)
card(s, .6, 1.6, 5.9, 2.9, [("What we showed", {"bold": True, "size": 24}), f"Error {f1(T['MAE'])} µg/m³, {T['Skill_pct']:.0f} % below the simple rule", f"{100 * H['Recall']:.0f} % of bad hours caught, {100 * H['Precision']:.0f} % of alerts right",
     "7 of 9 requirements met, 2 partly met"], TEAL, 20, "FFFFFF")
card(s, 6.8, 1.6, 5.9, 2.9, [("What comes next", {"bold": True, "size": 24}), "Check against real ground monitors", "Compare with CAMS’s own forecast", "Test a full year; set thresholds by city"], TEAL, 20, "FFFFFF")
text(s, .6, 5.1, 12, .9, "Thank you. Any questions?", 34, "FFFFFF", True, "Cambria")

out = ROOT / "report" / "Final_CCP_Presentation.pptx"
prs.save(out)
print("saved", out.name)
