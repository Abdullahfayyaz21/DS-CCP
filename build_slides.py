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


def card(s, x, y, w, h, paras, fill=PALE, size=16, color=INK, anchor=MSO_ANCHOR.TOP, align=None):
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
