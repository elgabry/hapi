"""Contracts for the page-level scientific product-date display."""

import json
import sqlite3
from pathlib import Path

import pytest
from fastapi import HTTPException

from core.api import system

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "core" / "api" / "static"

PAGE_FILES = {
    "index.html": "kinematics",
    "quantity.html": "quantity",
    "quality.html": "quality",
    "alarms.html": "alarms",
    "gis.html": "gis",
    "basin_storage.html": "basin_storage",
    "climate.html": "climate",
    "northern_lakes.html": "northern_lakes",
}


def _create_product_date_database(path: Path) -> None:
    with sqlite3.connect(path) as conn:
        conn.executescript(
            """
            CREATE TABLE altimetry_readings(date TEXT);
            CREATE TABLE reservoir_kinematics(timestamp TEXT);
            CREATE TABLE water_quality(date TEXT);
            CREATE TABLE climate_monthly(dataset_id TEXT, date TEXT);
            CREATE TABLE grace_regional(date TEXT);

            INSERT INTO altimetry_readings VALUES ('2026-07-05');
            INSERT INTO reservoir_kinematics VALUES ('2026-07-01');
            INSERT INTO water_quality VALUES ('2026-06-01');
            INSERT INTO climate_monthly VALUES ('era5_land_monthly', '2026-06-01');
            -- the 'Primary rainfall' card reads chirps3 since the 2026-11-12 flip
            INSERT INTO climate_monthly VALUES ('chirps3_precip_monthly', '2026-06-01');
            INSERT INTO climate_monthly VALUES ('chirps_precip_monthly', '2026-05-01');
            INSERT INTO climate_monthly VALUES ('imerg_precip_monthly', '2025-09-01');
            INSERT INTO grace_regional VALUES ('2026-05-01');
            """
        )


def test_every_dashboard_page_loads_the_shared_product_date_panel():
    for filename, page in PAGE_FILES.items():
        html = (STATIC / filename).read_text(encoding="utf-8")
        assert f'<body data-product-page="{page}">' in html
        assert '<script src="/product-dates.js?v=1"></script>' in html


def test_product_date_panel_is_bottom_right_and_separate_from_brand():
    css = (STATIC / "brand.css").read_text(encoding="utf-8")
    script = (STATIC / "product-dates.js").read_text(encoding="utf-8")

    assert ".inwo-product-dates{position:fixed;right:14px;bottom:14px" in css
    assert 'panel.className = "inwo-product-dates"' in script
    assert "document.body.appendChild(panel)" in script
    assert "Observation date · not update time" in script
    assert "latestDataStamp" not in css


def test_quantity_product_dates_report_each_input_period(tmp_path, monkeypatch):
    database = tmp_path / "observatory.sqlite"
    _create_product_date_database(database)
    monkeypatch.setattr(system, "DB_PATH", database)

    payload = system.product_dates("quantity")

    assert payload["date_semantics"] == "latest observation/product period; not database update time"
    assert [
        (product["product_id"], product["observation_date"], product["status"])
        for product in payload["products"]
    ] == [
        ("altimetry", "2026-07-05", "AVAILABLE"),
        ("kinematics", "2026-07-01", "AVAILABLE"),
        ("sentinel2_quality", "2026-06-01", "AVAILABLE"),
    ]


def test_product_dates_report_snapshot_refresh_time(tmp_path, monkeypatch):
    """The footer carries the site's own refresh time (DB mtime), distinct from
    the lagging per-source observation dates, so a maintained site never reads as
    stale."""
    database = tmp_path / "observatory.sqlite"
    _create_product_date_database(database)
    monkeypatch.setattr(system, "DB_PATH", database)

    payload = system.product_dates("quantity")

    assert payload["refresh_cadence"] == "daily"
    assert payload["last_updated"] and payload["last_updated"].endswith("Z")
    # Refresh time (file mtime = today) is newer than the lagging altimetry obs.
    assert payload["last_updated"][:10] > "2026-07-05"


def test_product_date_panel_shows_daily_refresh_reassurance():
    script = (STATIC / "product-dates.js").read_text(encoding="utf-8")
    assert "inwo-product-dates__updated" in script
    assert "refreshed daily" in script
    assert "last_updated" in script


def test_each_scientific_page_uses_its_own_products(tmp_path, monkeypatch):
    database = tmp_path / "observatory.sqlite"
    _create_product_date_database(database)
    monkeypatch.setattr(system, "DB_PATH", database)

    climate = system.product_dates("climate")
    basin = system.product_dates("basin_storage")

    assert [product["product_id"] for product in climate["products"]] == ["era5", "chirps", "imerg"]
    assert [product["observation_date"] for product in climate["products"]] == [
        "2026-06-01",
        "2026-06-01",
        "2025-09-01",
    ]
    assert basin["products"][0]["product_id"] == "grace"
    assert basin["products"][0]["observation_date"] == "2026-05-01"


def test_unknown_page_is_rejected():
    with pytest.raises(HTTPException) as error:
        system.product_dates("not-a-dashboard")

    assert error.value.status_code == 404


def test_data_health_defaults_to_basin_and_does_not_read_manzala(tmp_path, monkeypatch):
    database = tmp_path / "observatory.sqlite"
    with sqlite3.connect(database) as conn:
        conn.executescript(
            """CREATE TABLE daily_update_run(
                   daily_run_id TEXT,started_at TEXT,completed_at TEXT,status TEXT,
                   publication_time TEXT
               );
               CREATE TABLE dataset_update_run(
                   daily_run_id TEXT,dataset_id TEXT,status TEXT
               );"""
        )
    health_dir = tmp_path / "health"
    health_dir.mkdir()
    basin_path = health_dir / "latest_basin_update.json"
    manzala_path = health_dir / "latest_manzala_update.json"
    basin_path.write_text(json.dumps({
        "scope": {"type": "basin"},
        "daily_run_id": "basin-run",
        "last_daily_run": {"daily_run_id": "basin-run"},
        "overall_status": "STALE_DATA",
    }))
    manzala_path.write_text(json.dumps({
        "scope": {"type": "lake", "lake_ids": ["manzala"]},
        "daily_run_id": "manzala-run",
        "last_daily_run": {"daily_run_id": "manzala-run"},
        "overall_status": "HEALTHY",
    }))
    monkeypatch.setattr(system, "DB_PATH", database)
    monkeypatch.setattr(system, "HEALTH_PATHS", {
        "basin": basin_path,
        "manzala": manzala_path,
    })

    assert system.data_health()["daily_run_id"] == "basin-run"
    assert system.data_health("manzala")["daily_run_id"] == "manzala-run"
