#!/usr/bin/env python
"""Minimal, dependency-light Markdown -> PDF for the study reports.

Handles: # / ## / ### headings, paragraphs, ![alt](img) figures, pipe tables,
- bullet lists, **bold**, *italic*, `code`, and a top rule. Not a full Markdown
engine -- just enough for the Hapi/INWO study reports. Emphasis is stripped as a
fallback if a run fails to parse.

Usage: python scripts/md_to_pdf.py <report.md> [out.pdf]
"""
from __future__ import annotations
import re, sys
from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image,
                                Table, TableStyle, HRFlowable)

SS = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=SS["Title"], fontSize=17, leading=21, spaceAfter=8)
H2 = ParagraphStyle("H2", parent=SS["Heading2"], fontSize=13, leading=16, spaceBefore=12, spaceAfter=5,
                    textColor=colors.HexColor("#0b4f8a"))
H3 = ParagraphStyle("H3", parent=SS["Heading3"], fontSize=11.5, leading=14, spaceBefore=8, spaceAfter=3,
                    textColor=colors.HexColor("#0d7a8c"))
BODY = ParagraphStyle("Body", parent=SS["BodyText"], fontSize=9.5, leading=13.5, spaceAfter=6)
CAP = ParagraphStyle("Cap", parent=BODY, fontSize=8, textColor=colors.grey, spaceBefore=1, spaceAfter=10)
CELL = ParagraphStyle("Cell", parent=BODY, fontSize=7.6, leading=9.5, spaceAfter=0)
CELLH = ParagraphStyle("CellH", parent=CELL, textColor=colors.white)


def inline(t: str) -> str:
    t = t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<i>\1</i>", t)
    t = re.sub(r"`(.+?)`", r'<font face="Courier">\1</font>', t)
    return t


def P(text, style):
    try:
        return Paragraph(inline(text), style)
    except Exception:
        return Paragraph(re.sub(r"[*`]", "", text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"), style)


def main():
    src = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_suffix(".pdf")
    lines = src.read_text().splitlines()
    story, i = [], 0
    while i < len(lines):
        ln = lines[i].rstrip("\n")
        if ln.strip() == "---":
            story.append(HRFlowable(width="100%", color=colors.HexColor("#cccccc"), spaceBefore=4, spaceAfter=8))
        elif ln.startswith("### "):
            story.append(P(ln[4:], H3))
        elif ln.startswith("## "):
            story.append(P(ln[3:], H2))
        elif ln.startswith("# "):
            story.append(P(ln[2:], H1))
        elif ln.startswith("!["):
            m = re.match(r"!\[(.*?)\]\((.*?)\)", ln)
            if m:
                cap, rel = m.group(1), m.group(2)
                fp = (src.parent / rel)
                if fp.exists():
                    try:
                        from PIL import Image as PImage
                        iw, ih = PImage.open(fp).size
                        w = min(16 * cm, 16 * cm); h = w * ih / iw
                        story.append(Image(str(fp), width=w, height=h))
                    except Exception:
                        story.append(Image(str(fp), width=15 * cm, height=8 * cm))
                    if cap:
                        story.append(P("Figure: " + cap, CAP))
        elif ln.startswith("|") and i + 1 < len(lines) and set(lines[i + 1].strip()) <= set("|-: "):
            # table
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            i -= 1
            header, body = rows[0], rows[2:]
            data = [[P(c, CELLH) for c in header]] + [[P(c, CELL) for c in r] for r in body]
            t = Table(data, repeatRows=1)
            t.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0b4f8a")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#bbbbbb")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef3f8")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3), ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
            story.append(t); story.append(Spacer(1, 8))
        elif ln.startswith("- ") or ln.startswith("* "):
            story.append(P("•&nbsp;&nbsp;" + ln[2:], BODY))
        elif ln.strip():
            story.append(P(ln, BODY))
        i += 1
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.8 * cm, bottomMargin=1.8 * cm, title=src.stem)
    doc.build(story)
    print("wrote", out, f"({out.stat().st_size//1024} KB)")


if __name__ == "__main__":
    main()
