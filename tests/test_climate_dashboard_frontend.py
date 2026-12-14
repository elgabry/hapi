"""Browser-contract tests for the interactive climate time-series chart."""

from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
HTML = ROOT / "core" / "api" / "static" / "climate.html"


def test_climate_chart_has_calendar_range_and_zoom_controls():
    html = HTML.read_text(encoding="utf-8")

    for months, label in ((12, "1Y"), (24, "2Y"), (60, "5Y"), (0, "All")):
        assert f'data-climate-range="{months}">{label}</button>' in html
    assert 'id="climateZoomIn"' in html
    assert 'id="climateZoomOut"' in html
    assert 'id="climateZoomReset"' in html
    assert "function setClimateRange(months)" in html
    assert "function zoomClimate(factor,anchorValue=null)" in html


def test_climate_axis_adapts_to_visible_date_range():
    html = HTML.read_text(encoding="utf-8")

    assert '<script src="/quantity-seasonal.js?v=interactive-curves-v3"></script>' in html
    assert 'window.QuantitySeasonal?.timeAxisTicks(xmin,xmax,"en")' in html
    assert "const domain=visibleDomain(datasets)" in html
    assert "climateRangeMonths-1" in html


def test_climate_points_show_date_value_and_provenance_on_hover():
    html = HTML.read_text(encoding="utf-8")

    assert 'id="climateTooltip"' in html
    assert 'class:"curve-point-hit"' in html
    assert "`Date: ${point.month}`" in html
    assert "`Value: ${Number(point.value)" in html
    assert "`Provider: ${dataset.provider}`" in html
    assert "`Source class: ${dataset.sourceClass}`" in html
    assert "`Dataset: ${dataset.datasetId}`" in html
    assert "`Coverage: ${(point.coverage*100).toFixed(1)}%`" in html
    assert "`Uncertainty: ±${Number(point.uncertainty)" in html
    assert 'hit.addEventListener("mouseenter"' in html
    assert 'hit.addEventListener("mousemove",moveClimateTooltip)' in html


def test_climate_chart_supports_wheel_and_drag_zoom_without_filling_gaps():
    html = HTML.read_text(encoding="utf-8")

    assert "svg.onwheel=event=>" in html
    assert "svg.onpointerdown=event=>" in html
    assert "svg.onpointerup=event=>" in html
    assert 'class:"zoom-selection"' in html
    assert "if(p.value==null){started=false;return;}" in html
    assert "if(point.value==null)return;" in html


def test_climate_data_request_remains_bound_to_selected_region_and_variable():
    html = HTML.read_text(encoding="utf-8")

    assert "/api/v1/climate/region/${curRegion.region_id}/series" in html
    assert "variable=${encodeURIComponent(curVar)}" in html
    assert "activeChart={datasets,unit:j.unit,label:j.label,regionName:j.region_name}" in html


def test_climate_same_month_dashboard_tracks_selected_region_variable_and_products():
    html = HTML.read_text(encoding="utf-8")

    assert 'id="climateSameMonthPanel"' in html
    assert 'id="climateSameMonthSelect"' in html
    assert 'id="climateSameMonthChart"' in html
    assert 'QS.sameMonthPoints(dataset.pts,climateSameMonth' in html
    assert "QS.splitYearPoints(dataset.yearPoints)" in html
    assert "QS.yearAxisTicks(first,last)" in html
    assert "activeChart.regionName" in html
    assert "activeChart.label" in html
    assert "products are not merged or interpolated" in html
    assert "pointTooltip(dataset,point,activeChart.unit)" in html
