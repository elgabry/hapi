"""Admin ops-status dashboard: auth isolation, fail-closed, payload contract.

The /admin page + /api/v1/admin/status endpoint are operator-only: their own
HAPI_ADMIN_PASSWORD (realm "Hapi admin"), fail CLOSED when unset, and the
visitor HAPI_LIGHT_PASSWORD must never open them. Nothing public links to them.
"""
from __future__ import annotations

import base64
import re
import sqlite3
from pathlib import Path

import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

import core.api.admin_status as admin

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "core" / "api" / "static"


def _basic(password: str, user: str = "ops") -> dict[str, str]:
    token = base64.b64encode(f"{user}:{password}".encode()).decode()
    return {"Authorization": f"Basic {token}"}


def _fixture_db(path: Path) -> None:
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE altimetry_readings(station_id TEXT, reservoir_id TEXT,
          date TEXT, level_m REAL, uncertainty_m REAL, source TEXT);
        CREATE TABLE reservoir_kinematics(asset_id TEXT, timestamp TEXT);
        CREATE TABLE water_quality(reservoir_id TEXT, date TEXT);
        CREATE TABLE daily_update_run(
          daily_run_id TEXT PRIMARY KEY, started_at TEXT, completed_at TEXT,
          status TEXT, records_inserted INTEGER, records_revised INTEGER,
          failures INTEGER);
        CREATE TABLE dataset_update_run(
          daily_run_id TEXT, dataset_id TEXT, status TEXT, error TEXT);
        CREATE TABLE alarm_event(event_id INTEGER PRIMARY KEY,
          event_key TEXT, state TEXT);
        """
    )
    conn.execute("INSERT INTO altimetry_readings VALUES('s','GERD','2026-11-01T19:34:49',625.0,0.1,'DAHITI')")
    conn.execute("INSERT INTO reservoir_kinematics VALUES('GERD','2026-11-01T00:00:00')")
    conn.execute("INSERT INTO water_quality VALUES('GERD','2020-01-01')")  # STALE on purpose
    conn.execute("INSERT INTO daily_update_run VALUES('daily-x','2026-11-08T01:25:00Z',"
                 "'2026-11-08T02:00:00Z','SUCCESS',3,5,0)")
    conn.execute("INSERT INTO dataset_update_run VALUES('daily-x','sar_evidence','FAILED','boom')")
    # alarm history: one key cleared, one still active
    conn.executemany("INSERT INTO alarm_event(event_key,state) VALUES(?,?)", [
        ("GERD:hydraulic:HIGH_STAGE", "NEW"), ("GERD:hydraulic:HIGH_STAGE", "CLEARED"),
        ("TANA:hydraulic:RAPID_DRAWDOWN", "NEW")])
    conn.commit()
    conn.close()


@pytest.fixture
def admin_client(tmp_path, monkeypatch):
    db = tmp_path / "obs.sqlite"
    _fixture_db(db)
    monkeypatch.setattr(admin, "DB_PATH", db)
    monkeypatch.setenv("HAPI_ADMIN_PASSWORD", "secret-admin")
    app = FastAPI()
    app.include_router(admin.router)
    return TestClient(app)


def test_fails_closed_when_password_unset(tmp_path, monkeypatch):
    monkeypatch.setattr(admin, "DB_PATH", tmp_path / "missing.sqlite")
    monkeypatch.delenv("HAPI_ADMIN_PASSWORD", raising=False)
    app = FastAPI()
    app.include_router(admin.router)
    client = TestClient(app)
    for url in ("/admin", "/api/v1/admin/status"):
        response = client.get(url, headers=_basic("anything"))
        assert response.status_code == 503, url          # disabled, never open


def test_requires_the_admin_password(admin_client):
    assert admin_client.get("/api/v1/admin/status").status_code == 401
    wrong = admin_client.get("/api/v1/admin/status", headers=_basic("visitor-pw"))
    assert wrong.status_code == 401
    assert wrong.headers["WWW-Authenticate"] == 'Basic realm="Hapi admin"'
    assert admin_client.get(
        "/api/v1/admin/status", headers=_basic("secret-admin")).status_code == 200


def test_status_payload_contract(admin_client):
    data = admin_client.get("/api/v1/admin/status",
                            headers=_basic("secret-admin")).json()
    assert {"generated_at", "overall", "db", "sources", "nightly",
            "integrity", "alarms"} <= set(data)
    by_id = {s["id"]: s for s in data["sources"]}
    assert by_id["altimetry"]["status"] in ("OK", "STALE")   # real verdict
    assert by_id["water_quality"]["status"] == "STALE"       # 2020 fixture row
    assert by_id["era5"]["status"] == "ABSENT"               # table missing -> honest
    assert data["nightly"]["last_runs"][0]["status"] == "SUCCESS"
    assert data["nightly"]["failing_datasets"][0]["dataset_id"] == "sar_evidence"
    assert data["alarms"] == {"available": True, "active": 1}
    # a stale source + failing dataset -> DEGRADED, not silently OK
    assert data["overall"] == "DEGRADED"
    assert "water_quality" in data["stale_sources"]


def test_admin_page_served_behind_gate(admin_client):
    page = admin_client.get("/admin", headers=_basic("secret-admin"))
    assert page.status_code == 200
    assert "Hapi — operations status" in page.text
    assert "/api/v1/admin/status" in page.text
    assert "noindex" in page.text                            # never indexed
    assert page.headers["Cache-Control"] == "no-store"


def test_light_gate_layering(monkeypatch, tmp_path):
    """Visitor password opens public endpoints but NEVER /admin; the admin
    password opens both layers with one browser credential."""
    import core.api.app_light as AL
    db = tmp_path / "obs.sqlite"
    _fixture_db(db)
    monkeypatch.setattr(admin, "DB_PATH", db)
    monkeypatch.setattr(AL, "LIGHT_PASSWORD", "visitor-pw")
    monkeypatch.setattr(AL, "ADMIN_PASSWORD", "secret-admin")
    monkeypatch.setenv("HAPI_ADMIN_PASSWORD", "secret-admin")
    client = TestClient(AL.app)
    # visitor password: public OK, admin refused with the ADMIN realm
    assert client.get("/api/v1/deployment").status_code == 200   # exempt stays open
    denied = client.get("/admin", headers=_basic("visitor-pw"))
    assert denied.status_code == 401
    assert denied.headers["WWW-Authenticate"] == 'Basic realm="Hapi admin"'
    # admin password: passes the site gate AND the admin gate
    assert client.get("/admin", headers=_basic("secret-admin")).status_code == 200
    assert client.get("/api/v1/reservoirs",
                      headers=_basic("secret-admin")).status_code == 200
    # no credential at all: both layers refuse
    assert client.get("/admin").status_code == 401


def test_fk_check_ignores_slim_emptied_parents_but_catches_real_orphans(tmp_path):
    """On the slim tier, child rows referencing an ENTIRELY EMPTY parent table
    are the deliberate publish --slim shape (not corruption); a dangling row
    under a POPULATED parent is a real violation and must still be caught."""
    db = tmp_path / "slim.sqlite"
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        PRAGMA foreign_keys=OFF;
        CREATE TABLE ingestion_run(run_id TEXT PRIMARY KEY);
        CREATE TABLE daily_update_run(daily_run_id TEXT PRIMARY KEY);
        CREATE TABLE altimetry_observation_version(
          observation_id INTEGER PRIMARY KEY, ingestion_run_id TEXT, daily_run_id TEXT,
          FOREIGN KEY(ingestion_run_id) REFERENCES ingestion_run(run_id),
          FOREIGN KEY(daily_run_id) REFERENCES daily_update_run(daily_run_id));
        -- slim shape: ingestion_run emptied, children keep their references
        INSERT INTO altimetry_observation_version VALUES(1,'run-emptied','daily-ok');
        -- real orphan: daily_update_run is POPULATED yet this reference dangles
        INSERT INTO daily_update_run VALUES('daily-ok');
        INSERT INTO altimetry_observation_version VALUES(2,'run-emptied','daily-MISSING');
        """
    )
    conn.commit()
    result = admin._integrity(conn)
    conn.close()
    assert result["parents_emptied_by_slim"] == ["ingestion_run"]
    # only the genuinely dangling daily_run_id reference counts
    assert result["foreign_key_violations"] == {"altimetry_observation_version": 1}


def test_no_public_tab_links_to_admin():
    """The dashboard tabs must not reveal the admin page to visitors."""
    pattern = re.compile(r"""(href|src)=["']/?admin""", re.IGNORECASE)
    for page in STATIC.glob("*.html"):
        assert not pattern.search(page.read_text(encoding="utf-8")), page.name
