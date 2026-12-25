"""One list of content blocks -> a Word file (python-docx) and an HTML file (printed to PDF by Edge/Chrome)."""
import base64
import html
import re
import subprocess
from pathlib import Path
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

TEAL, INK = "1F6E82", "191919"
BROWSERS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe", "/usr/bin/google-chrome", "/usr/bin/chromium"]


class Doc:
    def __init__(self):
        self.b, self.nt, self.nf = [], 0, 0

    def h1(self, t): self.b.append(("h1", t))
    def h2(self, t): self.b.append(("h2", t))
    def p(self, t): self.b.append(("p", t))
    def ul(self, *items): self.b.append(("ul", items))
    def br(self): self.b.append(("br",))
    def refs(self, items): self.b.append(("refs", items))

    def cover(self, **k): self.b.append(("cover", k))

    def table(self, caption, head, rows, widths, num=()):
        """widths: relative column widths; num: indexes of right-aligned numeric columns."""
        self.nt += 1
        self.b.append(("table", f"Table {self.nt}: {caption}", head, [[str(c) for c in r] for r in rows], widths, num))
        return self.nt

    def fig(self, caption, *files, cm=16.0):
        self.nf += 1
        self.b.append(("fig", f"Figure {self.nf}: {caption}", files, cm))
        return self.nf


def _runs(t):
    """Split '**bold**' markup into (text, bold) runs."""
    return [(s, i % 2 == 1) for i, s in enumerate(re.split(r"\*\*(.+?)\*\*", t)) if s]


# ------------------------------------------------------------------ Word
def _para(par, text, size=None, color=None):
    for s, b in _runs(text):
        r = par.add_run(s)
        r.bold = b or None
        if size:
            r.font.size = Pt(size)
        if color:
            r.font.color.rgb = RGBColor.from_string(color)
    return par


def _shade(cell, fill):
    e = OxmlElement("w:shd")
    for k, v in (("val", "clear"), ("color", "auto"), ("fill", fill)):
        e.set(qn(f"w:{k}"), v)
    cell._tc.get_or_add_tcPr().append(e)


def to_docx(doc, path):
    d = Document()
    s = d.sections[0]
    s.page_width, s.page_height = Cm(21), Cm(29.7)
    s.left_margin = s.right_margin = Cm(2.2)
    s.top_margin = s.bottom_margin = Cm(2)
    st = d.styles
    st["Normal"].font.name, st["Normal"].font.size = "Calibri", Pt(11)
    st["Normal"].paragraph_format.space_after = Pt(6)
    for n, sz, bef in (("Heading 1", 16, 12), ("Heading 2", 12.5, 8)):
        f = st[n]
        f.font.name, f.font.size, f.font.bold = "Calibri", Pt(sz), True
        f.font.color.rgb = RGBColor.from_string(TEAL)
        f.element.rPr.rFonts.set(qn("w:asciiTheme"), "minorHAnsi")
        f.element.rPr.rFonts.set(qn("w:hAnsiTheme"), "minorHAnsi")
        f.paragraph_format.space_before, f.paragraph_format.space_after = Pt(bef), Pt(4)
        f.paragraph_format.keep_with_next = True
    foot = s.footer.paragraphs[0]
    foot.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = foot.add_run()
    for typ, txt in (("begin", None), (None, "PAGE"), ("end", None)):
        e = OxmlElement("w:fldChar" if typ else "w:instrText")
        if typ:
            e.set(qn("w:fldCharType"), typ)
        else:
            e.text = txt
        r._r.append(e)
    s.different_first_page_header_footer = True

    def caption(t, keep):
        p = _para(d.add_paragraph(), t, 9.5, "555555")
        p.paragraph_format.keep_with_next = keep
        p.paragraph_format.space_after = Pt(3 if keep else 9)
        return p

    for k, *a in doc.b:
        if k in ("h1", "h2"):
            d.add_heading(a[0], int(k[1]))
        elif k == "p":
            _para(d.add_paragraph(), a[0])
        elif k == "ul":
            for i in a[0]:
                p = _para(d.add_paragraph(style="List Bullet"), i)
                p.paragraph_format.space_after = Pt(2)
        elif k == "br":
            d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
        elif k == "refs":
            for i, t in enumerate(a[0], 1):
                p = _para(d.add_paragraph(), f"[{i}] {t}", 9.5)
                p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Cm(.8), Cm(-.8)
                p.paragraph_format.space_after = Pt(2)
        elif k == "cover":
            c = a[0]
            p = d.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(50)
            p.add_run().add_picture(str(c["logo"]), width=Cm(4.5))
            for t, sz, col, aft in c["lines"]:
                p = _para(d.add_paragraph(), t, sz, col)
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_after = Pt(aft)
        elif k == "fig":
            cap, files, cm = a
            p = d.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.space_after = Pt(2)
            for f in files:
                pic = p.add_run().add_picture(str(f), width=Cm(cm / len(files) - .1))
                pic._inline.docPr.set("descr", cap)
            caption(cap, False).alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif k == "table":
            cap, head, rows, widths, num = a
            caption(cap, True)
            t = d.add_table(rows=1 + len(rows), cols=len(head))
            t.style, t.alignment, t.autofit = "Table Grid", WD_TABLE_ALIGNMENT.CENTER, False
            tot = sum(widths)
            for i, row in enumerate([head] + rows):
                trp = t.rows[i]._tr.get_or_add_trPr()
                trp.append(OxmlElement("w:cantSplit"))
                if i == 0:
                    trp.append(OxmlElement("w:tblHeader"))
                for j, v in enumerate(row):
                    c = t.cell(i, j)
                    c.width = Cm(16.6 * widths[j] / tot)
                    p = c.paragraphs[0]
                    p.paragraph_format.space_after = Pt(0)
                    p.paragraph_format.keep_with_next = i < min(len(rows), 12)
                    if j in num:
                        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                    _para(p, f"**{v}**" if i == 0 else v, 9, "FFFFFF" if i == 0 else None)
                    if i == 0:
                        _shade(c, TEAL)
            for g, w in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), widths):
                g.set(qn("w:w"), str(int(16.6 * w / tot * 567)))
            d.add_paragraph().paragraph_format.space_after = Pt(2)
    d.save(path)


# ------------------------------------------------------------------ HTML -> PDF
CSS = """@page{size:A4;margin:2cm 2.2cm;@bottom-center{content:counter(page);font:9pt Calibri;color:#666}}
@page:first{@bottom-center{content:''}} body{font:11pt/1.28 Calibri,Carlito,sans-serif;color:#191919;margin:0}
h1{font-size:16pt;color:#1F6E82;margin:12pt 0 4pt;break-after:avoid} h2{font-size:12.5pt;color:#1F6E82;margin:8pt 0 4pt;break-after:avoid}
p{margin:0 0 6pt} ul{margin:0 0 6pt;padding-left:16pt} li{margin-bottom:2pt} table{border-collapse:collapse;width:100%;font-size:9pt;line-height:1.2;table-layout:fixed;margin-bottom:9pt}
th{background:#1F6E82;color:#fff;text-align:left} th,td{border:.6pt solid #b5b5b5;padding:2pt 4pt;vertical-align:top;overflow-wrap:break-word} tr{break-inside:avoid}
.n{text-align:right} .cap{font-size:9.5pt;color:#555;margin:0 0 3pt;break-after:avoid} .keep{break-inside:avoid}
.fig{text-align:center;break-inside:avoid;margin:0 0 9pt} .fig .cap{margin-top:2pt} .cover{text-align:center;padding-top:50pt} .br{break-after:page}
.ref{font-size:9.5pt;padding-left:.8cm;text-indent:-.8cm;margin-bottom:2pt;overflow-wrap:anywhere}"""


def _h(t):
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(t))


def _img(f, w):
    return f'<img alt="" style="width:{w}cm" src="data:image/png;base64,{base64.b64encode(Path(f).read_bytes()).decode()}">'


def to_pdf(doc, path):
    o = []
    for k, *a in doc.b:
        if k in ("h1", "h2", "p"):
            o.append(f"<{k}>{_h(a[0])}</{k}>")
        elif k == "ul":
            o.append("<ul>" + "".join(f"<li>{_h(i)}</li>" for i in a[0]) + "</ul>")
        elif k == "br":
            o.append('<div class="br"></div>')
        elif k == "refs":
            o += [f'<p class="ref">[{i}] {_h(t)}</p>' for i, t in enumerate(a[0], 1)]
        elif k == "cover":
            o.append(f'<div class="cover">{_img(a[0]["logo"], 4.5)}' + "".join(
                f'<p style="font-size:{s}pt;color:#{c or INK};margin-bottom:{m}pt">{_h(t)}</p>'
                for t, s, c, m in a[0]["lines"]) + "</div>")
        elif k == "fig":
            o.append('<div class="fig">' + "".join(_img(f, a[2] / len(a[1]) - .1) for f in a[1])
                     + f'<p class="cap">{_h(a[0])}</p></div>')
        elif k == "table":
            cap, head, rows, widths, num = a
            tot = sum(widths)
            cls = lambda j: ' class="n"' if j in num else ""
            o.append(f'<div class="{"keep" if len(rows) <= 12 else ""}"><p class="cap">{_h(cap)}</p><table><colgroup>'
                     + "".join(f'<col style="width:{100 * w / tot:.1f}%">' for w in widths) + "</colgroup><thead><tr>"
                     + "".join(f"<th{cls(j)}>{_h(h)}</th>" for j, h in enumerate(head)) + "</tr></thead><tbody>"
                     + "".join("<tr>" + "".join(f"<td{cls(j)}>{_h(c)}</td>" for j, c in enumerate(r)) + "</tr>"
                               for r in rows) + "</tbody></table></div>")
    h = Path(path).with_suffix(".html").resolve()
    h.write_text(f'<!doctype html><html lang="en"><meta charset="utf-8"><title>Final CCP Report</title><style>{CSS}</style>'
                 + "".join(o) + "</html>", encoding="utf-8")
    exe = next((b for b in BROWSERS if Path(b).exists()), None)
    if exe:
        subprocess.run([exe, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={Path(path).resolve()}", h.as_uri()], check=True, capture_output=True, timeout=90)
        h.unlink()
    return exe is not None
