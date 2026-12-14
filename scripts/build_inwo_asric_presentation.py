#!/usr/bin/env python3
"""Build the INWO / ASRIC decision-support presentation.

The deck is intentionally generated from simple, editable PowerPoint shapes.
Logos are embedded from the user's approved local logo directory.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs" / "presentations"
ASSET_DIR = OUTPUT_DIR / "assets"
LOGO_DIR = Path("/home/elgabry/Pictures/logos")
OUTPUT_PPTX = OUTPUT_DIR / "INWO_Open_Data_AI_Decision_Support_ASRIC.pptx"
OUTPUT_NOTES = OUTPUT_DIR / "INWO_Open_Data_AI_Decision_Support_ASRIC_speaker_notes.md"

NRIAG_LOGO = LOGO_DIR / "NRIAG_logo.png"
ADMIR_LOGO = LOGO_DIR / "ADMiR_logo.png"
ASRIC_LOGO = ASSET_DIR / "ASRIC.png"

SCREENSHOT_DIR = Path("/home/elgabry/Pictures/Screenshots")
BASIN_DASHBOARD = SCREENSHOT_DIR / "Screenshot from 2026-08-13 15-02-05.png"
SPATIAL_DASHBOARD = SCREENSHOT_DIR / "Screenshot from 2026-08-12 11-14-59.png"
QUANTITY_DASHBOARD = SCREENSHOT_DIR / "Screenshot from 2026-07-08 15-25-40.png"
SHORELINE_DASHBOARD = SCREENSHOT_DIR / "Screenshot from 2026-07-08 15-38-38.png"

SLIDE_W = Inches(13.333333)
SLIDE_H = Inches(7.5)

NAVY = "071A2F"
NAVY_2 = "0C2A45"
CYAN = "16BFD1"
CYAN_LIGHT = "DDF7F9"
GREEN = "42B978"
GREEN_LIGHT = "E6F5EC"
GOLD = "C7A158"
GOLD_LIGHT = "F5EDDC"
RED = "8F2118"
RED_LIGHT = "F8E7E4"
INK = "142433"
MUTED = "5C6F7D"
PALE = "F3F6F7"
WHITE = "FFFFFF"
LINE = "D4DEE3"

FONT = "Aptos"
FONT_DISPLAY = "Aptos Display"


def color(value: str) -> RGBColor:
    return RGBColor.from_string(value)


def set_background(slide, fill: str) -> None:
    background = slide.background
    background.fill.solid()
    background.fill.fore_color.rgb = color(fill)


def add_text(
    slide,
    text: str,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    size: float = 18,
    fill: str = INK,
    bold: bool = False,
    font: str = FONT,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    margin: float = 0.03,
    line_spacing: float = 1.0,
):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = Inches(margin)
    frame.margin_right = Inches(margin)
    frame.margin_top = Inches(margin)
    frame.margin_bottom = Inches(margin)
    frame.vertical_anchor = valign
    paragraph = frame.paragraphs[0]
    paragraph.alignment = align
    paragraph.line_spacing = line_spacing
    run = paragraph.add_run()
    run.text = text
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color(fill)
    return box


def add_multiline(
    slide,
    lines: list[tuple[str, float, str, bool]],
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    margin: float = 0.05,
    gap_after: float = 4,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = Inches(margin)
    frame.margin_right = Inches(margin)
    frame.margin_top = Inches(margin)
    frame.margin_bottom = Inches(margin)
    frame.vertical_anchor = valign
    for index, (text, size, fill, bold) in enumerate(lines):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.space_after = Pt(gap_after)
        paragraph.line_spacing = 1.0
        run = paragraph.add_run()
        run.text = text
        run.font.name = FONT_DISPLAY if bold else FONT
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color(fill)
    return box


def add_rect(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fill: str,
    line: str | None = None,
    radius: bool = False,
    line_width: float = 1.0,
):
    shape_type = MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE if radius else MSO_AUTO_SHAPE_TYPE.RECTANGLE
    shape = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color(fill)
    shape.line.color.rgb = color(line or fill)
    shape.line.width = Pt(line_width)
    return shape


def add_line(slide, x1: float, y1: float, x2: float, y2: float, *, fill: str = LINE, width: float = 1.0):
    line = slide.shapes.add_connector(1, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    line.line.color.rgb = color(fill)
    line.line.width = Pt(width)
    return line


def add_chevron(slide, x: float, y: float, w: float = 0.25, h: float = 0.55, *, fill: str = CYAN):
    shape = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.CHEVRON, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color(fill)
    shape.line.color.rgb = color(fill)
    return shape


def add_circle(slide, x: float, y: float, diameter: float, *, fill: str, line: str | None = None):
    shape = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.OVAL, Inches(x), Inches(y), Inches(diameter), Inches(diameter))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color(fill)
    shape.line.color.rgb = color(line or fill)
    return shape


def add_header(slide, number: int, title: str, subtitle: str | None = None, *, dark: bool = False) -> None:
    title_fill = WHITE if dark else NAVY
    muted_fill = "A9BCC7" if dark else MUTED
    add_text(slide, f"{number:02d}", 0.55, 0.33, 0.55, 0.30, size=10, fill=CYAN, bold=True)
    add_text(slide, title, 1.10, 0.25, 10.65, 0.52, size=26, fill=title_fill, bold=True, font=FONT_DISPLAY)
    if subtitle:
        add_text(slide, subtitle, 1.10, 0.77, 10.7, 0.38, size=11.5, fill=muted_fill)
    add_rect(slide, 12.15, 0.33, 0.62, 0.08, fill=CYAN)
    add_rect(slide, 12.77, 0.33, 0.22, 0.08, fill=GOLD)


def add_footer(slide, number: int, *, dark: bool = False) -> None:
    line_fill = "25445D" if dark else LINE
    text_fill = "8EA6B5" if dark else MUTED
    add_line(slide, 0.55, 7.12, 12.78, 7.12, fill=line_fill, width=0.8)
    add_text(
        slide,
        "INWO · Integrated Nile Water Observatory   |   NRIAG · ADMiR   |   ASRIC Center of Excellence",
        0.58,
        7.18,
        11.45,
        0.20,
        size=7.5,
        fill=text_fill,
    )
    add_text(slide, str(number), 12.25, 7.17, 0.50, 0.20, size=8, fill=text_fill, align=PP_ALIGN.RIGHT)


def add_card(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    *,
    accent: str = CYAN,
    fill: str = WHITE,
    title_size: float = 15,
    body_size: float = 10.5,
):
    add_rect(slide, x, y, w, h, fill=fill, line=LINE, radius=True)
    add_rect(slide, x, y, 0.08, h, fill=accent, line=accent, radius=True)
    add_text(slide, title, x + 0.24, y + 0.18, w - 0.42, 0.34, size=title_size, fill=NAVY, bold=True)
    add_text(slide, body, x + 0.24, y + 0.60, w - 0.42, h - 0.78, size=body_size, fill=MUTED)


def add_logo_lockup(slide, *, y: float, white_panel: bool = True) -> None:
    if white_panel:
        add_rect(slide, 0.0, y - 0.14, 13.333, 1.45, fill=WHITE, line=WHITE)
    slide.shapes.add_picture(str(NRIAG_LOGO), Inches(1.10), Inches(y), height=Inches(0.96))
    slide.shapes.add_picture(str(ADMIR_LOGO), Inches(3.02), Inches(y + 0.16), width=Inches(2.62))
    slide.shapes.add_picture(str(ASRIC_LOGO), Inches(8.05), Inches(y), width=Inches(2.60))
    add_line(slide, 6.45, y + 0.08, 6.45, y + 0.91, fill=LINE, width=1.2)
    add_text(slide, "NRIAG", 0.93, y + 0.98, 1.25, 0.20, size=8, fill=MUTED, bold=True, align=PP_ALIGN.CENTER)
    add_text(slide, "ADMiR", 3.02, y + 0.98, 2.62, 0.20, size=8, fill=MUTED, bold=True, align=PP_ALIGN.CENTER)
    add_text(
        slide,
        "ASRIC Center of Excellence initiative",
        7.30,
        y + 1.10,
        4.10,
        0.20,
        size=8,
        fill=MUTED,
        bold=True,
        align=PP_ALIGN.CENTER,
    )


def add_picture_cover(
    slide,
    path: Path,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    frame: str = WHITE,
    frame_width: float = 0.08,
):
    """Add a picture cropped to cover a fixed frame without distortion."""
    if frame_width:
        add_rect(
            slide,
            x - frame_width,
            y - frame_width,
            w + 2 * frame_width,
            h + 2 * frame_width,
            fill=frame,
            line=frame,
            radius=True,
        )
    picture = slide.shapes.add_picture(str(path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))
    with Image.open(path) as source:
        source_ratio = source.width / source.height
    target_ratio = w / h
    if source_ratio > target_ratio:
        visible_fraction = target_ratio / source_ratio
        crop = (1.0 - visible_fraction) / 2.0
        picture.crop_left = crop
        picture.crop_right = crop
    elif source_ratio < target_ratio:
        visible_fraction = source_ratio / target_ratio
        crop = (1.0 - visible_fraction) / 2.0
        picture.crop_top = crop
        picture.crop_bottom = crop
    return picture


def add_image_label(slide, text: str, x: float, y: float, w: float, *, accent: str = CYAN) -> None:
    add_rect(slide, x, y, w, 0.38, fill=NAVY, line=NAVY, radius=True)
    add_rect(slide, x, y, 0.10, 0.38, fill=accent, line=accent, radius=True)
    add_text(slide, text, x + 0.22, y + 0.10, w - 0.35, 0.18, size=8.5, fill=WHITE, bold=True)


def slide_title(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide, NAVY)
    add_rect(slide, 0.0, 0.0, 0.18, 5.98, fill=CYAN)
    add_circle(slide, 10.45, -1.20, 4.35, fill=NAVY_2, line=NAVY_2)
    add_circle(slide, 11.20, -0.42, 2.15, fill="0B3851", line="0B3851")
    add_rect(slide, 9.10, 1.10, 3.55, 2.55, fill="18364C", line="31536A", radius=True)
    add_picture_cover(slide, SPATIAL_DASHBOARD, 9.22, 1.22, 3.31, 2.20, frame="18364C", frame_width=0.0)
    add_image_label(slide, "LIVE SPATIAL INTELLIGENCE", 9.42, 3.18, 2.91, accent=GREEN)
    add_rect(slide, 0.75, 0.70, 1.10, 0.11, fill=CYAN)
    add_text(slide, "INWO", 0.75, 1.08, 4.10, 0.72, size=48, fill=WHITE, bold=True, font=FONT_DISPLAY)
    add_text(
        slide,
        "Open Data to Trusted Water Decisions",
        0.75,
        1.83,
        9.95,
        0.72,
        size=31,
        fill=WHITE,
        bold=True,
        font=FONT_DISPLAY,
    )
    add_text(
        slide,
        "Integrating multisensor Earth observation, cloud computing and governed AI",
        0.78,
        2.75,
        9.50,
        0.60,
        size=17,
        fill="B9CCD6",
    )
    add_rect(slide, 0.77, 3.62, 5.00, 0.58, fill="0B304A", line="24506A", radius=True)
    add_text(
        slide,
        "A decision-support platform for the Nile Basin — designed to scale across Africa",
        1.00,
        3.77,
        4.55,
        0.28,
        size=11.5,
        fill=CYAN_LIGHT,
        bold=True,
        align=PP_ALIGN.CENTER,
    )
    add_text(slide, "Integrated Nile Water Observatory", 0.78, 4.55, 5.50, 0.25, size=10, fill=GOLD, bold=True)
    add_logo_lockup(slide, y=6.03)


def slide_challenge(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide, PALE)
    add_header(slide, 2, "The decision challenge", "Water managers do not lack data; they lack integrated, timely and trusted evidence.")

    add_rect(slide, 0.75, 1.42, 4.15, 4.88, fill=NAVY, line=NAVY, radius=True)
    add_text(slide, "More observations\ndo not guarantee\nbetter decisions.", 1.10, 1.92, 3.45, 1.64, size=27, fill=WHITE, bold=True, font=FONT_DISPLAY)
    add_text(
        slide,
        "The real task is to connect measurements, quality controls, uncertainty and context into one defensible view.",
        1.10,
        4.05,
        3.40,
        1.05,
        size=14,
        fill="C5D6DE",
    )
    add_rect(slide, 1.10, 5.55, 1.12, 0.10, fill=CYAN)
    add_rect(slide, 2.22, 5.55, 0.45, 0.10, fill=GOLD)

    add_card(slide, 5.25, 1.42, 3.35, 1.42, "Data volume", "Many sensors, years, revisits and areas of interest multiply the processing load.", accent=CYAN)
    add_card(slide, 8.85, 1.42, 3.35, 1.42, "Fragmentation", "Radar, optical, altimetry and climate products arrive in different formats and timelines.", accent=GREEN)
    add_card(slide, 5.25, 3.12, 3.35, 1.42, "Scientific risk", "Clouds, terrain, datums, gaps and sensor disagreement can change the answer.", accent=GOLD)
    add_card(slide, 8.85, 3.12, 3.35, 1.42, "Decision time", "Operational teams need concise evidence while observations are still relevant.", accent=RED)
    add_rect(slide, 5.25, 4.92, 6.95, 1.38, fill=WHITE, line=LINE, radius=True)
    add_text(slide, "INWO response", 5.55, 5.16, 1.45, 0.30, size=12, fill=CYAN, bold=True)
    add_text(slide, "One governed chain from open observations to decision-ready indicators.", 5.55, 5.55, 6.15, 0.45, size=19, fill=NAVY, bold=True, font=FONT_DISPLAY)
    add_footer(slide, 2)


def slide_value_chain(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide, WHITE)
    add_header(slide, 3, "INWO turns open observations into decision evidence", "A repeatable value chain combines open data, open-source software and scientific governance.")

    stages = [
        ("01", "Observe", "Access satellite and climate archives", CYAN),
        ("02", "Integrate", "Align space, time, units and metadata", GREEN),
        ("03", "Validate", "Apply quality, physics and lineage checks", GOLD),
        ("04", "Explain", "Show uncertainty and sensor agreement", "4D89C5"),
        ("05", "Decide", "Publish indicators, alerts and briefs", RED),
    ]
    x = 0.72
    for index, (number, title, body, accent) in enumerate(stages):
        add_rect(slide, x, 1.72, 2.15, 3.52, fill=PALE, line=LINE, radius=True)
        add_circle(slide, x + 0.70, 1.98, 0.75, fill=accent, line=accent)
        add_text(slide, number, x + 0.70, 2.18, 0.75, 0.22, size=10, fill=WHITE, bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, title, x + 0.25, 2.98, 1.65, 0.38, size=18, fill=NAVY, bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, body, x + 0.25, 3.60, 1.65, 0.90, size=11, fill=MUTED, align=PP_ALIGN.CENTER)
        if index < len(stages) - 1:
            add_chevron(slide, x + 2.23, 3.12, 0.23, 0.58, fill=CYAN)
        x += 2.50

    add_rect(slide, 1.05, 5.68, 11.20, 0.86, fill=NAVY, line=NAVY, radius=True)
    add_text(
        slide,
        "Outcome: consistent evidence that can be reproduced, challenged and improved.",
        1.30,
        5.94,
        10.70,
        0.30,
        size=16,
        fill=WHITE,
        bold=True,
        align=PP_ALIGN.CENTER,
    )
    add_footer(slide, 3)


def slide_sensor_ecosystem(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide, PALE)
    add_header(slide, 4, "One system, many sensors and platforms", "Each source contributes what it measures best; fusion does not erase disagreement.")

    cards = [
        (0.75, 1.40, "Radar", "Sentinel-1", "All-weather water extent and shoreline change", CYAN),
        (4.35, 1.40, "Optical", "Sentinel-2 · Landsat", "Water extent, surface condition and spectral indices", GREEN),
        (7.95, 1.40, "Altimetry", "DAHITI · ICESat-2 · Hydroweb", "Independent water-level evidence", GOLD),
        (0.75, 3.65, "Thermal", "Landsat surface temperature", "Water-surface temperature and evaporation context", RED),
        (4.35, 3.65, "Climate", "ERA5-Land · CHIRPS · IMERG", "Rainfall, energy and atmospheric drivers", "4D89C5"),
        (7.95, 3.65, "Gravity & reference", "GRACE · JRC · DEM", "Storage context, historical water and terrain", "7259A5"),
    ]
    for x, y, family, sources, body, accent in cards:
        add_rect(slide, x, y, 3.25, 1.86, fill=WHITE, line=LINE, radius=True)
        add_rect(slide, x, y, 3.25, 0.14, fill=accent, line=accent, radius=True)
        add_text(slide, family.upper(), x + 0.25, y + 0.35, 2.70, 0.24, size=9.5, fill=accent, bold=True)
        add_text(slide, sources, x + 0.25, y + 0.75, 2.70, 0.34, size=15, fill=NAVY, bold=True)
        add_text(slide, body, x + 0.25, y + 1.20, 2.70, 0.45, size=10.2, fill=MUTED)

    add_rect(slide, 11.48, 1.40, 1.12, 4.11, fill=NAVY, line=NAVY, radius=True)
    add_text(slide, "MULTI\nSENSOR\nFUSION", 11.66, 2.15, 0.76, 1.75, size=15, fill=WHITE, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_text(slide, "One evidence model", 11.72, 4.45, 0.64, 0.64, size=8.5, fill=CYAN_LIGHT, bold=True, align=PP_ALIGN.CENTER)
    add_footer(slide, 4)


def slide_data_volume_gee(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide, NAVY)
    add_header(slide, 5, "Data volume makes cloud-side processing essential", "Google Earth Engine brings computation to the archive and exports only the evidence INWO needs.", dark=True)

    add_text(slide, "A representative GERD analytical-boundary run", 0.80, 1.35, 5.35, 0.35, size=13, fill=GOLD, bold=True)
    metrics = [
        ("599", "Landsat records", CYAN),
        ("843", "Sentinel-1 records", GREEN),
        ("1,975", "Sentinel-2 records", GOLD),
        ("57.2M", "aligned pixels / layer", "4D89C5"),
    ]
    positions = [(0.78, 1.90), (3.38, 1.90), (0.78, 3.48), (3.38, 3.48)]
    for (metric, label, accent), (x, y) in zip(metrics, positions, strict=True):
        add_rect(slide, x, y, 2.27, 1.28, fill=NAVY_2, line="254760", radius=True)
        add_text(slide, metric, x + 0.20, y + 0.20, 1.88, 0.48, size=28, fill=accent, bold=True, font=FONT_DISPLAY)
        add_text(slide, label, x + 0.20, y + 0.80, 1.88, 0.24, size=9.5, fill="BDCED7", bold=True)
    add_text(
        slide,
        "3,417 radar and optical catalog records in this run",
        0.80,
        5.18,
        4.88,
        0.45,
        size=16,
        fill=WHITE,
        bold=True,
    )
    add_text(slide, "Run-specific example, 2020–2026; not a basin total.", 0.80, 5.72, 4.88, 0.28, size=8.5, fill="8FA7B5")

    add_rect(slide, 6.28, 1.35, 6.15, 4.88, fill=WHITE, line=WHITE, radius=True)
    add_text(slide, "Move compute to data", 6.72, 1.70, 4.80, 0.42, size=23, fill=NAVY, bold=True, font=FONT_DISPLAY)
    steps = [
        ("1", "Query", "Select area, time and sensor metadata"),
        ("2", "Process", "Mask, composite and calculate in the cloud"),
        ("3", "Reduce", "Keep aligned metrics, quality layers and provenance"),
        ("4", "Export", "Download compact, decision-ready outputs"),
    ]
    yy = 2.35
    for number, title, body in steps:
        add_circle(slide, 6.72, yy, 0.50, fill=CYAN, line=CYAN)
        add_text(slide, number, 6.72, yy + 0.14, 0.50, 0.18, size=9, fill=NAVY, bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, title, 7.48, yy - 0.02, 1.20, 0.26, size=13, fill=NAVY, bold=True)
        add_text(slide, body, 8.65, yy - 0.02, 3.25, 0.40, size=10.2, fill=MUTED)
        if number != "4":
            add_line(slide, 6.97, yy + 0.50, 6.97, yy + 0.82, fill=LINE, width=2.0)
        yy += 0.93
    add_rect(slide, 6.72, 5.70, 5.12, 0.42, fill=CYAN_LIGHT, line=CYAN_LIGHT, radius=True)
    add_text(slide, "Minimize downloads · preserve traceability", 6.91, 5.82, 4.75, 0.18, size=10, fill=NAVY, bold=True, align=PP_ALIGN.CENTER)
    add_footer(slide, 5, dark=True)


def slide_architecture(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide, WHITE)
    add_header(slide, 6, "Multisensor integration: from pixels to decisions", "INWO combines cloud-scale processing with local scientific controls and a versioned evidence store.")

    columns = [
        (0.65, 2.52, "OPEN ARCHIVES", "Radar\nOptical\nAltimetry\nThermal\nClimate", CYAN),
        (3.28, 2.52, "PROCESSING", "GEE filtering\nCloud / terrain masks\nIndices & composites\nLocal calibration", GREEN),
        (6.24, 2.52, "EVIDENCE STORE", "Aligned observations\nQuality flags\nUncertainty\nProvenance & versions", GOLD),
        (9.45, 2.52, "DECISION LAYER", "API & dashboard\nTime series\nMaps & indicators\nAlerts & briefs", RED),
    ]
    widths = [2.10, 2.35, 2.55, 2.75]
    for (x, y, title, body, accent), width in zip(columns, widths, strict=True):
        add_rect(slide, x, y, width, 2.95, fill=PALE, line=LINE, radius=True)
        add_rect(slide, x, y, width, 0.16, fill=accent, line=accent, radius=True)
        add_text(slide, title, x + 0.20, y + 0.45, width - 0.40, 0.30, size=10, fill=accent, bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, body, x + 0.25, y + 1.10, width - 0.50, 1.30, size=12, fill=NAVY, bold=True, align=PP_ALIGN.CENTER)
    add_chevron(slide, 2.90, 3.65, 0.25, 0.58, fill=CYAN)
    add_chevron(slide, 5.83, 3.65, 0.25, 0.58, fill=CYAN)
    add_chevron(slide, 9.02, 3.65, 0.25, 0.58, fill=CYAN)
    add_rect(slide, 1.30, 1.43, 10.75, 0.63, fill=NAVY, line=NAVY, radius=True)
    add_text(
        slide,
        "Incremental updates · no casual rebuilds · every result linked to source and method",
        1.55,
        1.64,
        10.25,
        0.22,
        size=12,
        fill=WHITE,
        bold=True,
        align=PP_ALIGN.CENTER,
    )
    add_rect(slide, 1.65, 5.88, 10.05, 0.58, fill=GREEN_LIGHT, line=GREEN_LIGHT, radius=True)
    add_text(slide, "The architecture supports basin monitoring today and reusable regional nodes tomorrow.", 1.90, 6.07, 9.55, 0.23, size=12.5, fill=NAVY, bold=True, align=PP_ALIGN.CENTER)
    add_footer(slide, 6)


def slide_products(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide, NAVY)
    add_header(
        slide,
        7,
        "INWO in operation: one observatory, multiple views",
        "Interactive dashboards connect basin status, spatial evidence, quantity trends and shoreline history.",
        dark=True,
    )

    add_picture_cover(slide, SPATIAL_DASHBOARD, 0.62, 1.38, 7.55, 4.88, frame="24475D")
    add_image_label(slide, "SPATIAL GIS / RASTER · CLICKABLE MULTISENSOR EVIDENCE", 0.88, 1.62, 4.08, accent=CYAN)

    add_picture_cover(slide, QUANTITY_DASHBOARD, 8.48, 1.38, 4.22, 2.30, frame="24475D")
    add_image_label(slide, "QUANTITY & STORAGE", 8.72, 1.62, 2.04, accent=GREEN)

    add_picture_cover(slide, SHORELINE_DASHBOARD, 8.48, 3.96, 4.22, 2.30, frame="24475D")
    add_image_label(slide, "SHORELINE HISTORY", 8.72, 4.20, 1.96, accent=GOLD)

    add_rect(slide, 1.70, 6.52, 9.92, 0.38, fill="0D3048", line="20475E", radius=True)
    add_text(
        slide,
        "Maps reveal where · time series reveal when · scientific controls explain confidence",
        1.98,
        6.62,
        9.36,
        0.18,
        size=9.5,
        fill=CYAN_LIGHT,
        bold=True,
        align=PP_ALIGN.CENTER,
    )
    add_footer(slide, 7)


def slide_trust(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide, PALE)
    add_header(slide, 8, "Operational transparency is part of scientific trust", "The interface shows scientific stops, stale sources and missing estimates instead of hiding them.")

    trust_items = [
        ("Scientific gates", "Boundary, datum and physical checks are visible before release.", GOLD),
        ("Scoped data health", "Basin and lake operations report freshness independently.", RED),
        ("Traceable lineage", "Rejected candidates remain available for expert review.", CYAN),
    ]
    yy = 1.46
    for title, body, accent in trust_items:
        add_rect(slide, 0.68, yy, 3.16, 1.30, fill=WHITE, line=LINE, radius=True)
        add_rect(slide, 0.68, yy, 0.09, 1.30, fill=accent, line=accent, radius=True)
        add_text(slide, title, 0.95, yy + 0.22, 2.60, 0.30, size=14, fill=NAVY, bold=True)
        add_text(slide, body, 0.95, yy + 0.67, 2.55, 0.40, size=9.8, fill=MUTED)
        yy += 1.51

    add_picture_cover(slide, BASIN_DASHBOARD, 4.18, 1.46, 8.47, 4.83, frame=WHITE)
    add_image_label(slide, "BASIN KINEMATICS · STATUS, FRESHNESS & SCIENTIFIC GATES", 4.43, 1.70, 4.28, accent=CYAN)

    add_rect(slide, 0.68, 6.52, 11.97, 0.40, fill=RED_LIGHT, line=RED_LIGHT, radius=True)
    add_text(slide, "No synthetic observations: a gap remains a gap, and a rejected result remains rejected.", 0.98, 6.63, 11.37, 0.18, size=9.8, fill=RED, bold=True, align=PP_ALIGN.CENTER)
    add_footer(slide, 8)


def slide_ai_opportunities(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide, PALE)
    add_header(slide, 9, "AI can strengthen every layer — with scientific control", "INWO's governed observations provide the foundation for responsible AI.")

    opportunities = [
        (0.75, 1.42, "Earth-observation AI", "Water segmentation, cloud-quality screening and feature extraction.", CYAN),
        (6.78, 1.42, "Time-series AI", "Anomaly detection, change attribution and forecast ensembles.", GREEN),
        (0.75, 3.30, "LLM copilot", "Ask questions, compare sources and draft traceable decision briefs.", GOLD),
        (6.78, 3.30, "AI agents", "Discover, prepare, validate and document new datasets under policy.", "4D89C5"),
    ]
    for x, y, title, body, accent in opportunities:
        add_rect(slide, x, y, 5.80, 1.48, fill=WHITE, line=LINE, radius=True)
        add_circle(slide, x + 0.28, y + 0.38, 0.70, fill=accent, line=accent)
        add_text(slide, title, x + 1.22, y + 0.28, 4.20, 0.35, size=16, fill=NAVY, bold=True)
        add_text(slide, body, x + 1.22, y + 0.79, 4.15, 0.42, size=11, fill=MUTED)

    add_rect(slide, 0.75, 5.28, 11.83, 1.00, fill=NAVY, line=NAVY, radius=True)
    add_text(slide, "Human authority remains essential", 1.10, 5.52, 3.10, 0.26, size=14, fill=GOLD, bold=True)
    add_text(slide, "AI may recommend and explain; experts approve scientific assumptions and high-impact decisions.", 4.00, 5.48, 8.05, 0.40, size=12.5, fill=WHITE, bold=True)
    add_footer(slide, 9)


def slide_agents(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide, WHITE)
    add_header(slide, 10, "Way forward: LLM copilots and governed AI agents", "Agents should accelerate the workflow while preserving evidence, approvals and auditability.")

    steps = [
        (0.68, "PLAN", "Read the registry\nand define scope", CYAN),
        (3.33, "ACQUIRE", "Query catalogs\nand stage candidates", GREEN),
        (5.98, "VALIDATE", "Run quality, physics\nand lineage checks", GOLD),
        (8.63, "PUBLISH", "Update products, health\nand decision briefs", RED),
    ]
    for index, (x, title, body, accent) in enumerate(steps):
        add_rect(slide, x, 2.02, 2.20, 2.38, fill=PALE, line=LINE, radius=True)
        add_text(slide, title, x + 0.22, 2.38, 1.76, 0.28, size=11, fill=accent, bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, body, x + 0.22, 3.05, 1.76, 0.72, size=12, fill=NAVY, bold=True, align=PP_ALIGN.CENTER)
        if index < len(steps) - 1:
            add_chevron(slide, x + 2.28, 2.90, 0.25, 0.58, fill=CYAN)
    add_rect(slide, 11.28, 2.02, 1.38, 2.38, fill=NAVY, line=NAVY, radius=True)
    add_text(slide, "EXPERT\nAPPROVAL", 11.46, 2.73, 1.02, 0.70, size=13, fill=WHITE, bold=True, align=PP_ALIGN.CENTER)

    add_rect(slide, 1.00, 5.02, 11.30, 1.12, fill=CYAN_LIGHT, line=CYAN_LIGHT, radius=True)
    guardrails = "Guardrails: approved tools · least-privilege access · source citations · confidence labels · complete logs · human stop"
    add_text(slide, guardrails, 1.32, 5.38, 10.65, 0.35, size=12, fill=NAVY, bold=True, align=PP_ALIGN.CENTER)
    add_footer(slide, 10)


def slide_training_data(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide, PALE)
    add_header(slide, 11, "Build an African AI training-data factory", "The strongest AI asset is not a model; it is a trusted, diverse and well-documented dataset.")

    layers = [
        (0.78, 1.48, 2.18, "DISCOVER", "Open archives + local reference data", CYAN),
        (3.14, 1.48, 2.18, "HARMONIZE", "Common grids, dates, units and metadata", GREEN),
        (5.50, 1.48, 2.18, "LABEL", "Expert masks, events, classes and negative cases", GOLD),
        (7.86, 1.48, 2.18, "QUALITY", "Consensus review, uncertainty and versioning", RED),
        (10.22, 1.48, 2.18, "BENCHMARK", "Open splits, tasks and reproducible scores", "4D89C5"),
    ]
    for index, (x, y, w, title, body, accent) in enumerate(layers):
        add_rect(slide, x, y, w, 2.14, fill=WHITE, line=LINE, radius=True)
        add_rect(slide, x, y, w, 0.14, fill=accent, line=accent, radius=True)
        add_text(slide, title, x + 0.18, y + 0.46, w - 0.36, 0.28, size=10, fill=accent, bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, body, x + 0.22, y + 1.02, w - 0.44, 0.80, size=10.5, fill=NAVY, bold=True, align=PP_ALIGN.CENTER)
        if index < len(layers) - 1:
            add_chevron(slide, x + w + 0.04, y + 0.82, 0.20, 0.52, fill=CYAN)

    add_text(slide, "Training packages should contain", 0.82, 4.18, 3.30, 0.35, size=16, fill=NAVY, bold=True)
    items = [
        "imagery chips + masks",
        "time series + events",
        "climate and terrain context",
        "quality flags + uncertainty",
        "source and licensing metadata",
        "representative negative examples",
    ]
    xx, yy = 0.82, 4.80
    for index, item in enumerate(items):
        add_rect(slide, xx, yy, 3.55, 0.52, fill=WHITE, line=LINE, radius=True)
        add_circle(slide, xx + 0.17, yy + 0.16, 0.20, fill=GREEN, line=GREEN)
        add_text(slide, item, xx + 0.52, yy + 0.13, 2.78, 0.24, size=10.2, fill=NAVY, bold=True)
        if index == 2:
            xx, yy = 4.70, 4.80
        else:
            yy += 0.68

    add_rect(slide, 8.62, 4.18, 3.78, 1.98, fill=NAVY, line=NAVY, radius=True)
    add_text(slide, "Continental advantage", 8.94, 4.52, 3.14, 0.32, size=15, fill=GOLD, bold=True, align=PP_ALIGN.CENTER)
    add_text(slide, "Diverse climates, reservoirs and sensing conditions produce more robust African models.", 9.02, 5.12, 2.98, 0.70, size=12, fill=WHITE, bold=True, align=PP_ALIGN.CENTER)
    add_footer(slide, 11)


def slide_scale_africa(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide, WHITE)
    add_header(slide, 12, "Scale from the Nile Basin to a continental network", "A shared architecture can support local ownership while maintaining common standards.")
    add_rect(slide, 9.70, 0.70, 2.65, 0.78, fill=WHITE, line=LINE, radius=True)
    slide.shapes.add_picture(str(ASRIC_LOGO), Inches(9.96), Inches(0.85), width=Inches(2.14))

    tiers = [
        (0.78, 1.75, 11.75, 1.18, NAVY, WHITE, "ASRIC CENTER OF EXCELLENCE", "Standards · governance · shared cloud services · training · benchmarks"),
        (1.30, 3.15, 10.70, 1.18, CYAN_LIGHT, NAVY, "REGIONAL HUBS", "Adapt methods to river basins and climate zones · support cross-border analysis"),
        (1.82, 4.55, 9.65, 1.18, GREEN_LIGHT, NAVY, "NATIONAL & RESEARCH NODES", "Validate locally · connect institutions · deliver country-specific decision workflows"),
    ]
    for x, y, w, h, fill, text_fill, title, body in tiers:
        add_rect(slide, x, y, w, h, fill=fill, line=fill, radius=True)
        add_text(slide, title, x + 0.35, y + 0.24, 3.20, 0.28, size=11, fill=GOLD if fill == NAVY else GREEN, bold=True)
        add_text(slide, body, x + 3.62, y + 0.24, w - 3.98, 0.48, size=12, fill=text_fill, bold=True)

    add_rect(slide, 3.08, 6.00, 7.15, 0.50, fill=GOLD_LIGHT, line=GOLD_LIGHT, radius=True)
    add_text(slide, "Shared core · local science · interoperable outputs", 3.35, 6.15, 6.60, 0.20, size=11.5, fill=NAVY, bold=True, align=PP_ALIGN.CENTER)
    add_footer(slide, 12)


def slide_roadmap(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide, PALE)
    add_header(slide, 13, "A practical roadmap for partnership", "Start with governed foundations, prove value in priority basins, then scale through shared capacity.")

    phases = [
        (0.72, "0–6 MONTHS", "FOUNDATION", ["Stabilize daily observatory health", "Define AI and data governance", "Select priority training tasks"], CYAN),
        (4.43, "6–18 MONTHS", "EXPANSION", ["Add reservoirs and national partners", "Pilot LLM copilot and dataset agents", "Publish benchmark datasets"], GREEN),
        (8.14, "18–36 MONTHS", "CONTINENTAL NETWORK", ["Deploy regional and national nodes", "Operate ASRIC training programs", "Share interoperable African indicators"], GOLD),
    ]
    for x, period, title, bullets, accent in phases:
        add_rect(slide, x, 1.55, 3.42, 4.20, fill=WHITE, line=LINE, radius=True)
        add_rect(slide, x, 1.55, 3.42, 0.16, fill=accent, line=accent, radius=True)
        add_text(slide, period, x + 0.28, 1.98, 2.86, 0.25, size=9.5, fill=accent, bold=True)
        add_text(slide, title, x + 0.28, 2.42, 2.86, 0.55, size=18, fill=NAVY, bold=True, font=FONT_DISPLAY)
        yy = 3.24
        for bullet in bullets:
            add_circle(slide, x + 0.30, yy + 0.06, 0.18, fill=accent, line=accent)
            add_text(slide, bullet, x + 0.68, yy, 2.36, 0.48, size=10.5, fill=MUTED, bold=True)
            yy += 0.72
    add_rect(slide, 1.45, 6.03, 10.44, 0.52, fill=NAVY, line=NAVY, radius=True)
    add_text(slide, "Success depends on open standards, sustained validation, local expertise and trusted partnerships.", 1.72, 6.18, 9.90, 0.20, size=11.2, fill=WHITE, bold=True, align=PP_ALIGN.CENTER)
    add_footer(slide, 13)


def slide_closing(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_background(slide, NAVY)
    add_rect(slide, 0.0, 0.0, 0.18, 5.98, fill=GREEN)
    add_circle(slide, 10.30, -1.20, 4.50, fill=NAVY_2, line=NAVY_2)
    add_rect(slide, 0.78, 0.75, 1.10, 0.10, fill=CYAN)
    add_text(slide, "From open data to", 0.78, 1.38, 7.70, 0.58, size=31, fill=WHITE, bold=True, font=FONT_DISPLAY)
    add_text(slide, "trusted African water intelligence", 0.78, 2.02, 10.45, 0.72, size=34, fill=CYAN, bold=True, font=FONT_DISPLAY)
    add_text(
        slide,
        "INWO offers a practical foundation: integrate what already exists, process efficiently, preserve scientific trust and build the next generation of African AI together.",
        0.80,
        3.10,
        8.75,
        1.05,
        size=17,
        fill="C5D6DE",
    )
    add_rect(slide, 0.78, 4.65, 4.90, 0.55, fill="0B304A", line="244B64", radius=True)
    add_text(slide, "NRIAG · ADMiR · ASRIC Center of Excellence", 1.02, 4.82, 4.42, 0.20, size=10.5, fill=GOLD, bold=True, align=PP_ALIGN.CENTER)
    add_logo_lockup(slide, y=6.03)


SPEAKER_NOTES = [
    ("1. Open data to trusted water decisions", "Introduce INWO as an integration and decision-support platform, not a single-reservoir application. Emphasize the partnership vision with NRIAG, ADMiR and the ASRIC Center of Excellence."),
    ("2. The decision challenge", "Explain that satellite and climate data are abundant but fragmented. The value lies in combining them with scientific quality controls quickly enough to support decisions."),
    ("3. The INWO value chain", "Walk through the five stages. Stress that validation, uncertainty and explanation are required before publication."),
    ("4. Multisensor ecosystem", "Show how radar, optical, altimetry, thermal, climate, gravity and reference datasets complement one another. No sensor is treated as universally correct."),
    ("5. Data volume and GEE", "Use the real GERD run example to make the scale tangible. Clarify that the counts are run-specific. GEE reduces transfer by performing selection and processing close to the archive."),
    ("6. Integration architecture", "Describe the hybrid architecture: cloud-scale catalog processing, local scientific controls, a versioned evidence store and clear delivery channels."),
    ("7. INWO in operation", "Use the real interface views to show the observatory as a connected experience: spatial evidence, reservoir quantity trends and shoreline history. The screenshots are illustrative operational views captured in July and August 2026."),
    ("8. Operational transparency", "The basin-status interface exposes scientific stops, source freshness and missing estimates. Emphasize that rejected and missing observations remain visible. Separating scope-specific health is an example of operational honesty."),
    ("9. AI opportunities", "Position AI as an accelerator for interpretation and quality, not as an ungoverned decision-maker. Human authority remains central."),
    ("10. LLM and agent roadmap", "Present a governed agent cycle. Agents can plan, acquire, validate and publish within approved tools; expert approval remains an explicit gate."),
    ("11. AI training-data factory", "Explain that models depend on diverse, documented and expertly reviewed data. Include negative examples and uncertainty so models learn real African conditions."),
    ("12. Continental operating model", "Propose a hub-and-node model: ASRIC provides common standards and capacity, regional hubs adapt methods, and national teams validate and use the results."),
    ("13. Partnership roadmap", "Start with operational reliability and governance, move to pilots and benchmark datasets, then scale through training and interoperable nodes."),
    ("14. Closing", "Conclude with the central message: Africa can convert open Earth observation into trusted water intelligence by combining shared infrastructure, local science and responsible AI."),
]


def validate_inputs() -> None:
    required = [
        NRIAG_LOGO,
        ADMIR_LOGO,
        ASRIC_LOGO,
        BASIN_DASHBOARD,
        SPATIAL_DASHBOARD,
        QUANTITY_DASHBOARD,
        SHORELINE_DASHBOARD,
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required presentation assets: {', '.join(missing)}")


def validate_layout(prs: Presentation) -> None:
    errors: list[str] = []
    for slide_number, slide in enumerate(prs.slides, start=1):
        for shape in slide.shapes:
            if shape.left < 0 or shape.top < 0:
                # Intentional off-slide circles are used as decorative crops.
                continue
            if shape.left + shape.width > SLIDE_W + Inches(0.01):
                errors.append(f"slide {slide_number}: shape exceeds right edge")
            if shape.top + shape.height > SLIDE_H + Inches(0.01):
                errors.append(f"slide {slide_number}: shape exceeds bottom edge")
    if errors:
        raise ValueError("; ".join(errors))


def write_notes() -> None:
    lines = [
        "# INWO — Open Data to Trusted Water Decisions",
        "",
        "Speaker notes for the NRIAG · ADMiR · ASRIC Center of Excellence presentation.",
        "",
    ]
    for title, note in SPEAKER_NOTES:
        lines.extend([f"## Slide {title}", "", note, ""])
    OUTPUT_NOTES.write_text("\n".join(lines), encoding="utf-8")


def build() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    validate_inputs()
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    prs.core_properties.title = "INWO — Open Data to Trusted Water Decisions"
    prs.core_properties.subject = "Multisensor Earth observation, GEE and governed AI for African water decisions"
    prs.core_properties.author = "NRIAG · ADMiR · ASRIC Center of Excellence"
    prs.core_properties.keywords = "INWO, Nile Basin, Africa, Earth observation, GEE, AI, LLM, decision support"

    slide_title(prs)
    slide_challenge(prs)
    slide_value_chain(prs)
    slide_sensor_ecosystem(prs)
    slide_data_volume_gee(prs)
    slide_architecture(prs)
    slide_products(prs)
    slide_trust(prs)
    slide_ai_opportunities(prs)
    slide_agents(prs)
    slide_training_data(prs)
    slide_scale_africa(prs)
    slide_roadmap(prs)
    slide_closing(prs)

    validate_layout(prs)
    prs.save(OUTPUT_PPTX)
    write_notes()
    print(f"Created {OUTPUT_PPTX}")
    print(f"Created {OUTPUT_NOTES}")


if __name__ == "__main__":
    build()
