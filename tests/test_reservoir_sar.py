"""Basin-wide SAR evidence tests; no live Earth Engine access required."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from core.analytics.reservoir_sar import (
    PROCESSING_VERSION,
    PRODUCT_ID,
    load_reservoir_context,
    month_bounds,
    publish_result,
)
from core.api import sar as sar_api
from core.update.registry import load_update_registry

ROOT = Path(__file__).resolve().parents[1]


def _database(path: Path) -> Path:
    with sqlite3.connect(path) as conn:
        conn.executescript(
            """
            CREATE TABLE derived_product_state(
              product_id TEXT NOT NULL, scope_key TEXT NOT NULL, period_start TEXT NOT NULL,
              processing_version TEXT NOT NULL, dependency_hash TEXT NOT NULL,
              status TEXT NOT NULL, output_ref TEXT, source_run_id TEXT, updated_at TEXT,
              PRIMARY KEY(product_id,scope_key,period_start,processing_version));
            CREATE TABLE derived_product_revision(
              revision_id INTEGER PRIMARY KEY, product_id TEXT NOT NULL,
              scope_key TEXT NOT NULL, period_start TEXT NOT NULL,
              processing_version TEXT NOT NULL, dependency_hash TEXT NOT NULL,
              output_json TEXT NOT NULL, status TEXT NOT NULL, source_run_id TEXT,
              is_current INTEGER NOT NULL, supersedes_id INTEGER, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
              UNIQUE(product_id,scope_key,period_start,processing_version,dependency_hash));
            """
        )
    return path


def _result(area: float = 900.0) -> dict:
    return {
        "status": "COMPLETED",
        "reservoir_id": "MEROWE",
        "month": "2026-08",
        "period_start": "2026-08-01",
        "period_end_exclusive": "2026-09-01",
        "period_status": "PRELIMINARY",
        "processing_version": PROCESSING_VERSION,
        "latest_acquisition_time": "2026-08-21T03:30:00Z",
        "passes": [{"orbit_pass": "ASCENDING", "area_km2": area}],
        "eligible_for_level_estimation": False,
        "eligible_for_operational_state": False,
    }


def test_month_bounds_rejects_invalid_month():
    assert month_bounds("2026-08") == ("2026-08-01", "2026-09-01")
    assert month_bounds("2026-12") == ("2026-12-01", "2027-01-01")
    with pytest.raises(ValueError, match="YYYY-MM"):
        month_bounds("2026-13")


def test_registry_schedules_generic_sar_for_every_configured_reservoir():
    registry = load_update_registry(ROOT / "config" / "update_registry.yaml")
    definition = next(
        item
        for item in registry.datasets
        if item.dataset_id == "reservoir_sentinel1_sar_evidence"
    )
    assert definition.config.get("reservoirs") is None
    assert definition.config["aoi_scope"] == "reservoir"
    assert definition.config["command"][0] == "scripts/update_reservoir_sar.py"
    assert definition.config["processor_json_status"] is True
    assert definition.config["earth_engine_filters"] == [
        {"operator": "eq", "property": "instrumentMode", "value": "IW"},
        {
            "operator": "list_contains",
            "property": "transmitterReceiverPolarisation",
            "value": "VV",
        },
    ]

    contexts = {
        reservoir_id: load_reservoir_context(ROOT, reservoir_id)
        for reservoir_id in ("GERD", "MEROWE", "NASSER_NUBIA", "ROSEIRES", "TANA")
    }
    assert set(contexts) == {"GERD", "MEROWE", "NASSER_NUBIA", "ROSEIRES", "TANA"}
    assert all(item["aoi_role"] == "SOURCE_QUERY_AND_PROVISIONAL_ANALYSIS_AOI" for item in contexts.values())


def test_sar_publication_is_idempotent_and_append_only(tmp_path):
    database = _database(tmp_path / "sar.sqlite")
    first = publish_result(
        database,
        _result(),
        daily_run_id=None,
        upstream_input_hash="scenes-a",
    )
    unchanged = publish_result(
        database,
        _result(),
        daily_run_id=None,
        upstream_input_hash="scenes-a",
    )
    revised = publish_result(
        database,
        _result(905.0),
        daily_run_id=None,
        upstream_input_hash="scenes-b",
    )

    assert first["inserted"] == 1
    assert unchanged["unchanged"] == 1
    assert revised["revised"] == 1
    with sqlite3.connect(database) as conn:
        rows = conn.execute(
            "SELECT is_current,supersedes_id,output_json FROM derived_product_revision ORDER BY revision_id"
        ).fetchall()
        state = conn.execute(
            "SELECT status,output_ref FROM derived_product_state WHERE product_id=?",
            (PRODUCT_ID,),
        ).fetchone()
    assert [row[0] for row in rows] == [0, 1]
    assert rows[1][1] == 1
    assert json.loads(rows[1][2])["eligible_for_level_estimation"] is False
    assert state == (
        "PRELIMINARY",
        "/api/v1/reservoir/MEROWE/sar?month=2026-08",
    )


def test_sar_api_returns_governed_evidence(tmp_path, monkeypatch):
    database = _database(tmp_path / "sar.sqlite")
    publish_result(
        database,
        _result(),
        daily_run_id=None,
        upstream_input_hash="scenes-a",
    )
    monkeypatch.setattr(sar_api, "DB_PATH", database)

    payload = sar_api.reservoir_sar("MEROWE", "2026-08")

    assert payload["status"] == "AVAILABLE"
    assert payload["latest_month"] == "2026-08"
    assert payload["eligible_for_level_estimation"] is False
    assert payload["results"][0]["passes"][0]["area_km2"] == 900.0
