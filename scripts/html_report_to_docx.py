#!/usr/bin/env python
"""Convert an Arabic RTL HTML study report (our house template) to a formatted .docx.

Produces a right-to-left Arabic Word document: institutional title page (NRIAG/
ADMiR logos), executive summary, headings, paragraphs with bold, embedded figures
with captions, the field-data table, and notes. Fonts set for Arabic (complex
script). Usage:
    python scripts/html_report_to_docx.py <report_ar.html> <out.docx> ["Title"]
"""
from __future__ import annotations
import sys
from pathlib import Path
from bs4 import BeautifulSoup, NavigableString, Tag
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from PIL import Image as PImage

AR = "Arial"
BLUE = RGBColor(0x0b, 0x4f, 0x8a); NILE = RGBColor(0x0d, 0x7a, 0x8c)
DIM = RGBColor(0x5b, 0x6b, 0x7b); RED = RGBColor(0xb9, 0x1c, 0x1c); GREEN = RGBColor(0x0a, 0x8f, 0x4f)


def _bidi(p, align=WD_ALIGN_PARAGRAPH.RIGHT):
    pPr = p._p.get_or_add_pPr()
    if pPr.find(qn('w:bidi')) is None:
        pPr.append(OxmlElement('w:bidi'))
    p.alignment = align
    return p


def _run(p, text, bold=False, italic=False, size=None, color=None):
    r = p.add_run(text)
    r.bold = bold; r.italic = italic
    if size:
        r.font.size = Pt(size)
    if color:
        r.font.color.rgb = color
    r.font.name = AR
    rPr = r._r.get_or_add_rPr()
    # complex-script (Arabic) counterparts so bold/size actually apply to RTL text
    if bold:
        rPr.append(OxmlElement('w:bCs'))
    if italic:
        rPr.append(OxmlElement('w:iCs'))
    if size:
        szcs = OxmlElement('w:szCs'); szcs.set(qn('w:val'), str(int(size * 2))); rPr.append(szcs)
    rPr.append(OxmlElement('w:rtl'))
    rf = OxmlElement('w:rFonts')
    for a in ('w:ascii', 'w:hAnsi', 'w:cs'):
        rf.set(qn(a), AR)
    rPr.insert(0, rf)
    return r


def _table_rtl(t):
    tblPr = t._tbl.tblPr
    if tblPr.find(qn('w:bidiVisual')) is None:
        tblPr.append(OxmlElement('w:bidiVisual'))


def _shade(cell_or_p, hexfill):
    el = cell_or_p._tc if hasattr(cell_or_p, "_tc") else cell_or_p._p.get_or_add_pPr()
    sh = OxmlElement('w:shd'); sh.set(qn('w:val'), 'clear'); sh.set(qn('w:fill'), hexfill)
    el.append(sh)


def _inline(p, el):
    """Emit runs from an inline element preserving <b>/<strong>/<i>/<span class=hi>."""
    for node in el.children:
        if isinstance(node, NavigableString):
            t = str(node)
            if t.strip():
                _run(p, t)
        elif isinstance(node, Tag):
            if node.name in ('b', 'strong'):
                _run(p, node.get_text(), bold=True)
            elif node.name in ('i', 'em'):
                _run(p, node.get_text(), italic=True)
            elif node.name == 'br':
                _run(p, "").add_break()
            elif node.name == 'span':
                cls = node.get('class', [])
                _run(p, node.get_text(), bold=any(c in cls for c in ('hi', 'cy', 'rd', 'gr')))
            else:
                _run(p, node.get_text())


def _img(doc, src_path, caption):
    if not src_path.exists():
        return
    iw, ih = PImage.open(src_path).size
    w = Cm(15.5); h = Cm(15.5 * ih / iw)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(src_path), width=w, height=h)
    if caption:
        cp = _bidi(doc.add_paragraph()); _run(cp, caption, italic=True, size=9, color=DIM)


def main():
    html_path = Path(sys.argv[1]); out = Path(sys.argv[2])
    title_override = sys.argv[3] if len(sys.argv) > 3 else None
    soup = BeautifulSoup(html_path.read_text(), "html.parser")
    base = html_path.parent

    doc = Document()
    st = doc.styles["Normal"]; st.font.name = AR; st.font.size = Pt(11)
    for s in doc.sections:
        s.left_margin = s.right_margin = Cm(2.2); s.top_margin = s.bottom_margin = Cm(2.0)
        sectPr = s._sectPr
        if sectPr.find(qn('w:bidi')) is None:
            sectPr.append(OxmlElement('w:bidi'))

    # ---- title page ----
    logos = soup.select("header.masthead .logos img")
    if logos:
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for img in logos:
            fp = (base / img["src"]).resolve()
            if fp.exists():
                p.add_run().add_picture(str(fp), height=Cm(1.5)); p.add_run("     ")
    org = soup.select_one("header.masthead .org")
    if org:
        op = _bidi(doc.add_paragraph(), WD_ALIGN_PARAGRAPH.CENTER); _inline(op, org)
    doc.add_paragraph()
    h1 = soup.select_one(".title-band h1")
    tp = _bidi(doc.add_paragraph(), WD_ALIGN_PARAGRAPH.CENTER)
    _run(tp, title_override or (h1.get_text(" ").strip() if h1 else "تقرير"), bold=True, size=20, color=BLUE)
    for sel, sz, col in [(".title-band .sub", 12, DIM), (".title-band .authors", 11, None)]:
        e = soup.select_one(sel)
        if e:
            pp = _bidi(doc.add_paragraph(), WD_ALIGN_PARAGRAPH.CENTER); _run(pp, e.get_text(" ").strip(), size=sz, color=col)
    doc.add_page_break()

    # ---- body ----
    doc_div = soup.select_one(".doc") or soup.body
    for el in doc_div.find_all(["h2", "h3", "p", "figure", "table", "div", "ul"], recursive=True):
        cls = el.get("class", [])
        if el.name == "div" and "exec" in cls:
            for h in el.find_all("h3"):
                hp = _bidi(doc.add_paragraph()); _run(hp, h.get_text(), bold=True, size=14, color=NILE)
            for para in el.find_all("p"):
                bp = _bidi(doc.add_paragraph()); _shade(bp, "EEF6FB"); _inline(bp, para)
            continue
        if el.name == "div" and "kpis" in cls:
            kpis = el.select(".kpi")
            if kpis:
                t = doc.add_table(rows=2, cols=len(kpis)); t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.style = "Table Grid"; _table_rtl(t)
                for j, k in enumerate(kpis):
                    v = k.select_one(".v"); kk = k.select_one(".k")
                    c0 = t.cell(0, j).paragraphs[0]; _bidi(c0, WD_ALIGN_PARAGRAPH.CENTER); _run(c0, v.get_text() if v else "", bold=True, size=13, color=BLUE)
                    c1 = t.cell(1, j).paragraphs[0]; _bidi(c1, WD_ALIGN_PARAGRAPH.CENTER); _run(c1, kk.get_text() if kk else "", size=9, color=DIM)
            continue
        if el.find_parent("div", class_="exec") or el.find_parent("div", class_="kpis"):
            continue
        if el.name == "h2":
            hp = _bidi(doc.add_paragraph()); _run(hp, el.get_text(), bold=True, size=16, color=BLUE)
        elif el.name == "h3":
            hp = _bidi(doc.add_paragraph()); _run(hp, el.get_text(), bold=True, size=13, color=NILE)
        elif el.name == "p":
            if "note" in cls:
                np = _bidi(doc.add_paragraph()); _shade(np, "FFF8EC"); _inline(np, el)
            else:
                _inline(_bidi(doc.add_paragraph()), el)
        elif el.name == "ul":
            for li in el.find_all("li", recursive=False):
                lp = _bidi(doc.add_paragraph(style="List Bullet")); _inline(lp, li)
        elif el.name == "figure":
            img = el.find("img"); cap = el.find("figcaption")
            if img:
                _img(doc, (base / img["src"]).resolve(), cap.get_text() if cap else "")
        elif el.name == "table":
            rows = el.find_all("tr")
            if not rows:
                continue
            ncol = max(len(r.find_all(["td", "th"])) for r in rows)
            t = doc.add_table(rows=0, cols=ncol); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER; _table_rtl(t)
            for ri, r in enumerate(rows):
                cells = r.find_all(["td", "th"])
                row = t.add_row().cells
                for ci in range(ncol):
                    cp = row[ci].paragraphs[0]; _bidi(cp, WD_ALIGN_PARAGRAPH.CENTER)
                    if ci < len(cells):
                        head = ri == 0 or cells[ci].name == "th"
                        col = RED if "bad" in cells[ci].get("class", []) else (GREEN if "ok" in cells[ci].get("class", []) else None)
                        _run(cp, cells[ci].get_text(" ").strip(), bold=head, size=9,
                             color=(RGBColor(0xFF, 0xFF, 0xFF) if head else col))
                        if head:
                            _shade(row[ci], "0B4F8A")

    doc.save(str(out))
    print("wrote", out, f"({out.stat().st_size//1024} KB)")


if __name__ == "__main__":
    main()
