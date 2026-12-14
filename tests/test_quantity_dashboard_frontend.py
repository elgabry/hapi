"""Static/browser-logic contracts for the focused quantity-dashboard enhancement."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
HTML = ROOT / "core" / "api" / "static" / "quantity.html"
HELPERS = ROOT / "core" / "api" / "static" / "quantity-seasonal.js"


def _node(expression):
    if not shutil.which("node"):
        pytest.skip("node is not available")
    script = (
        f"const q=require({json.dumps(str(HELPERS))});"
        f"process.stdout.write(JSON.stringify({expression}));"
    )
    return json.loads(subprocess.check_output(["node", "-e", script], text=True))


def test_three_comparison_cards_and_ordinary_labels_are_present():
    html = HTML.read_text()
    assert 'id="comparisonCards"' in html
    assert '["previous_month","same_month_last_year","same_month_reference_average"]' in html
    labels = _node(
        "['previous_month','same_month_last_year','same_month_reference_average']"
        ".map(k=>q.comparisonLabel(k,'previous_five_years_same_month','en'))"
    )
    assert labels == [
        "Change from previous month",
        "Change from same month last year",
        "Change from five-year same-month average",
    ]


def test_gerd_and_partial_reference_labels_are_bilingual():
    gerd = _node(
        "[q.comparisonLabel('same_month_reference_average','same_month_since_reference_date','en'),"
        "q.comparisonLabel('same_month_reference_average','same_month_since_reference_date','ar')]"
    )
    partial = _node("[q.availabilityText(3,5,'en'),q.availabilityText(3,5,'ar')]")
    single = _node("[q.availabilityText(1,1,'en'),q.availabilityText(1,1,'ar')]")
    assert gerd == [
        "Change from average for the same month since completion of the fourth and final filling",
        "التغير عن متوسط الشهر نفسه منذ اكتمال الملء الرابع والأخير",
    ]
    assert partial == ["3 of 5 years available", "متاح 3 أعوام من أصل 5"]
    assert single == ["1 reference observation", "مشاهدة مرجعية واحدة"]


def test_storage_and_level_charts_fix_axis_to_january_through_december():
    html = HTML.read_text()
    assert 'id="storageSeasonalChart"' in html
    assert 'id="levelSeasonalChart"' in html
    months = _node("[q.MONTHS.en,q.MONTHS.ar]")
    assert months[0] == ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    assert months[1][0] == "يناير" and months[1][-1] == "ديسمبر"


def test_latest_year_draw_order_highlight_and_legend_order():
    result = _node(
        "({draw:q.orderedForDrawing([{year:2026},{year:2024},{year:2025}]).map(x=>x.year),"
        "legend:q.orderedForLegend([{year:2026},{year:2024},{year:2025}]).map(x=>x.year)})"
    )
    assert result["draw"] == [2024, 2025, 2026]
    assert result["legend"] == [2026, 2025, 2024]
    html = HTML.read_text()
    assert "const latest=series.is_latest_year" in html
    assert 'width=latest?3:1.35' in html
    assert "QS.orderedForDrawing(visible)" in html


def test_missing_months_split_lines_and_future_nulls_are_not_connected():
    segments = _node("q.splitAtMissing([1.0,2.0,null,4.0,null,null]).map(s=>s.map(p=>p.month))")
    assert segments == [[1, 2], [4]]
    html = HTML.read_text()
    assert "QS.splitAtMissing(series.values)" in html
    assert "point.value!=null" in html
    assert "curveBasis" not in html
    assert "smoothing" not in html.lower()


def test_year_visibility_controls_and_individual_legend_toggles_exist():
    html = HTML.read_text()
    assert 'data-seasonal-mode="3"' in html
    assert 'data-seasonal-mode="6"' in html
    assert 'data-seasonal-mode="all"' in html
    assert 'button.setAttribute("aria-pressed",String(!hidden))' in html
    assert "hiddenYears[metric]" in html


def test_arabic_rtl_and_tooltip_quality_unit_source_are_exposed():
    html = HTML.read_text()
    assert 'document.documentElement.dir=LANG==="ar"?"rtl":"ltr"' in html
    assert "seasonalTooltip" in html
    assert "unitLabel(data.unit)" in html
    assert "point.quality_status||point.status" in html
    assert "point.source" in html
    assert "point.observation_date" in html


def test_level_percentage_is_only_rendered_when_backend_supplies_it():
    html = HTML.read_text()
    assert 'item.percentage_change==null?"":' in html
    assert "comparisonMetric=\"storage\"" in html
    assert 'data-comparison-metric="level"' in html


def test_scaffolded_reservoir_still_loads_explicit_no_data_comparison_contracts():
    html = HTML.read_text()
    assert "CURRENT={name:selected?.name||id,series:[]};" in html
    assert 'await Promise.all([loadComparison("storage"),loadComparison("level")' in html
    assert 'seasonalCache={storage:null,level:null}' in html


def test_gerd_post_filling_helper_and_provenance_dates_are_visible():
    html = HTML.read_text()
    assert (
        "The GERD comparison represents the average observed value for the same calendar month "
        "during the post-filling period. The current year is excluded."
    ) in html
    assert (
        "تمثل مقارنة سد النهضة متوسط القيمة المرصودة للشهر نفسه خلال فترة ما بعد اكتمال الملء الرابع "
        "والأخير، مع استبعاد العام الحالي."
    ) in html
    assert 'average.event_date||"—"' in html
    assert 'average.reference_start_date||"—"' in html


def test_quantity_uses_shared_bottom_right_product_date_panel():
    html = HTML.read_text()
    assert '<body data-product-page="quantity">' in html
    assert '<script src="/product-dates.js?v=1"></script>' in html
    assert 'id="latestDataStamp"' not in html


def test_history_ranges_use_calendar_appropriate_x_axis_ticks():
    ticks = _node(
        "({one:q.timeAxisTicks('2025-08-01','2026-08-01','en'),"
        "two:q.timeAxisTicks('2024-08-01','2026-08-01','en'),"
        "five:q.timeAxisTicks('2021-08-01','2026-08-01','en'),"
        "all:q.timeAxisTicks('1990-01-01','2026-08-01','en')})"
    )
    assert {tick["granularity"] for tick in ticks["one"]} == {"bimonthly"}
    assert {tick["granularity"] for tick in ticks["two"]} == {"quarterly"}
    assert {tick["granularity"] for tick in ticks["five"]} == {"yearly"}
    assert len(ticks["one"]) <= 7
    assert len(ticks["two"]) <= 9
    assert [tick["label"] for tick in ticks["five"]] == ["2022", "2023", "2024", "2025", "2026"]
    assert len(ticks["all"]) <= 9
    html = HTML.read_text()
    assert "QS.timeAxisTicks(xmin,xmax,LANG)" in html


def test_historical_and_seasonal_curves_show_visible_date_value_tooltips():
    html = HTML.read_text()
    assert 'id="curveTooltip"' in html
    assert 'class:"curve-point-hit"' in html
    assert 'point.observation_date||point.date' in html
    assert 'hit.addEventListener("mouseenter"' in html
    assert 'hit.addEventListener("mousemove",moveCurveTooltip)' in html


def test_selected_month_dashboard_uses_all_year_level_endpoint_and_hover_details():
    html = HTML.read_text()
    assert 'id="monthHistorySelect"' in html
    assert 'id="monthHistoryChart"' in html
    assert "/quantity/month-history?month=${month}" in html
    assert "monthHistoryTooltip" in html
    assert 'point.observation_date||"—"' in html
    assert 'point.source||"—"' in html
    assert "point.uncertainty" in html


def test_selected_month_dashboard_breaks_missing_years_and_uses_readable_year_ticks():
    segments = _node(
        "q.splitYearPoints([{year:2021,value:1},{year:2022,value:null},"
        "{year:2023,value:3},{year:2024,value:4}]).map(s=>s.map(p=>p.year))"
    )
    ticks = _node("q.yearAxisTicks(1984,2026)")

    assert segments == [[2021], [2023, 2024]]
    assert ticks[0] == 1984
    assert ticks[-1] == 2026
    assert len(ticks) <= 12
    html = HTML.read_text()
    assert "QS.splitYearPoints(data.points)" in html
    assert "QS.yearAxisTicks(first,last)" in html


def test_shared_same_month_helper_normalizes_multiple_dashboard_date_shapes():
    result = _node(
        "({quality:q.sameMonthPoints([{date:'2020-07-01',ndci:0.1},"
        "{date:'2022-07-01',ndci:0.3}],7,{dateKey:'date',valueKey:'ndci'}),"
        "climate:q.sameMonthPoints([{month:'2021-08',value:12}],8,"
        "{dateKey:'month',valueKey:'value'})})"
    )

    assert [point["value"] for point in result["quality"]] == [0.1, None, 0.3]
    assert [point["year"] for point in result["quality"]] == [2020, 2021, 2022]
    assert result["quality"][1]["selected_month"] == 7
    assert result["climate"][0]["month"] == "2021-08"
