"""GEOGloWS v2 MODEL discharge adapter -- network-free unit tests."""
from pathlib import Path

import yaml

from core.ingestion import geoglows as G

ROOT = Path(__file__).resolve().parent.parent


def test_model_source_class_is_binding():
    assert G.SOURCE_CLASS == "MODEL"
    assert "never" in G.__doc__.lower() and "assimilated" in G.__doc__


def test_seconds_in_month_real_lengths():
    assert G.seconds_in_month("2024-02") == 29 * 86400     # leap
    assert G.seconds_in_month("2026-02") == 28 * 86400
    assert G.seconds_in_month("2026-10") == 31 * 86400


def test_to_monthly_rows_volume_and_trailing_preliminary():
    payload = {"123": [1540.0, None, 900.0, 1200.0],
               "datetime": ["2026-06-01", "2026-07-01", "2026-08-01", "2026-09-01"]}
    rows = G.to_monthly_rows(payload, 123)
    assert [r.month for r in rows] == ["2026-06", "2026-08", "2026-09"]  # None absent
    assert abs(rows[0].volume_km3 - 1540.0 * 30 * 86400 / 1e9) < 1e-9
    assert [r.revision_state for r in rows] == ["final", "preliminary", "preliminary"]


def test_reaches_config_integrity():
    cfg = yaml.safe_load((ROOT / "config" / "geoglows_reaches.yaml").read_text())
    for r in cfg["reaches"]:
        assert r["role"] in ("inflow_proxy", "outflow_proxy")
        assert r["naturalization"] in ("near_natural", "operation_contaminated")
        if r.get("reach_id"):
            # every resolved reach carries its discharge-fingerprint evidence
            assert r.get("verified_mean_km3_yr") is not None, r["asset"]
        else:
            assert r.get("notes"), f"{r['asset']}: absence must be documented"
