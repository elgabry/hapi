"""Browser contracts for Water Quality same-month comparisons."""

from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
HTML = ROOT / "core" / "api" / "static" / "quality.html"
API = ROOT / "core" / "api" / "quality.py"


def test_quality_same_month_dashboard_is_asset_and_indicator_specific():
    html = HTML.read_text(encoding="utf-8")

    assert '<script src="/quantity-seasonal.js?v=interactive-curves-v3"></script>' in html
    assert 'id="qualitySameMonthMetric"' in html
    assert 'id="qualitySameMonthSelect"' in html
    assert 'id="qualitySameMonthChart"' in html
    assert "QS.sameMonthPoints(CURRENT.series,qualitySameMonth" in html
    assert "dateKey:\"date\",valueKey:key" in html
    assert "QS.splitYearPoints(points)" in html
    assert "QS.yearAxisTicks(first,last)" in html
    assert "CURRENT.name" in html


def test_quality_same_month_hover_exposes_observation_provenance_without_filling_gaps():
    html = HTML.read_text(encoding="utf-8")
    api = API.read_text(encoding="utf-8")

    assert 'id="qualityTooltip"' in html
    assert "point.source" in html
    assert "point.n_scenes" in html
    assert "missing year(s) remain explicit gaps" in html
    assert 'hit.addEventListener("mouseenter"' in html
    assert "source: Optional[str]" in api
    assert "n_scenes: Optional[int]" in api


def test_clms_turbidity_validation_overlay_is_wired():
    html = HTML.read_text(encoding="utf-8")
    api = API.read_text(encoding="utf-8")
    # dual-axis external-validation panel + its fetch/render wiring
    assert 'id="lwqValidChart"' in html
    assert "renderLwqValidation" in html
    assert "loadLwqTurbidity" in html
    assert "/lwq_turbidity" in html
    assert "spearman_vs_red_mean" in html          # the rho is surfaced in the UI
    assert "MERIS" in html and "OLCI" in html       # both sensor eras labelled
    # endpoint: reads the EXTERNAL lwq_dekadal turbidity (never the in-house
    # water_quality as the source), and stays light-build-safe (numpy, no scipy)
    assert "/reservoir/{asset_id}/lwq_turbidity" in api
    assert "lwq_dekadal" in api
    assert "import scipy" not in api and "from scipy" not in api


def test_spearman_is_numpy_only_and_correct():
    from core.api.quality import _spearman
    # monotonic but non-linear -> Spearman = 1.0 (rank-perfect)
    x = [1, 2, 3, 4, 5, 6, 7, 8]
    y = [1, 4, 9, 16, 25, 36, 49, 64]
    assert _spearman(x, y) == 1.0
    assert _spearman(x, list(reversed(y))) == -1.0
    assert _spearman([1, 2, 3], [1, 2, 3]) is None        # < 8 pairs -> no score
    assert _spearman([5] * 8, list(range(8))) is None      # zero variance -> no score
