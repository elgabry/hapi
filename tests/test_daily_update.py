"""Production daily-update safety tests (isolated SQLite; no live providers)."""
from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import core.update.orchestrator as orchestrator_module
from core.analytics.evaporation_incremental import update_evaporation_periods
from core.analytics.kinematics_incremental import update_reservoir_kinematics
from core.ingestion import grace_podaac
from core.ingestion.altimetry_incremental import (
    AltimetryRecord,
    classify_records,
    ingest_records,
)
from core.update import store
from core.update.adapters import (
    AltimetryAdapter,
    EarthEngineCommandAdapter,
    GraceSnapshotAdapter,
    UpdateContext,
)
from core.update.alarms import update_alarm_events
from core.update.health import build_health_report, write_health_report
from core.update.models import SourceCheck, SourceItem, SourceUnavailableError
from core.update.orchestrator import DailyUpdateOrchestrator
from core.update.registry import REQUIRED_FIELDS, DatasetDefinition, load_update_registry
from src.utils.pipeline_lock import PipelineLockError, acquire_lock, release_lock

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = ROOT / "core" / "db" / "schema.sql"
CURRENT_MONTH = datetime.now(timezone.utc).strftime("%Y-%m")
CURRENT_OBSERVATION = f"{CURRENT_MONTH}-01T12:00:00"


def _registry_row(conn: sqlite3.Connection, dataset_id: str) -> None:
    conn.execute(
        """INSERT INTO dataset_registry(
               dataset_id,title,provider,variable,unit,source_class,native_support,
               temporal_res,is_anomaly,requires_baseline,storage_kind)
           VALUES(?,?,?,?,?,'SATELLITE_RETRIEVAL','point','irregular',0,0,'tabular')""",
        (dataset_id, dataset_id, "provider", "water_level", "m"),
    )


@pytest.fixture
def update_db(tmp_path):
    database = tmp_path / "update.sqlite"
    conn = sqlite3.connect(database)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA.read_text(encoding="utf-8"))
    conn.execute(
        "INSERT INTO reservoir_assets(id,name) VALUES('GERD','Grand Ethiopian Renaissance Dam')"
    )
    conn.execute(
        """INSERT INTO insitu_stations(
               id,reservoir_id,station_class,station_type,status,fusion_role,provider)
           VALUES('gerd_alti_dahiti_27208','GERD','satellite','altimetry',
                  'verified','assimilation','DAHITI')"""
    )
    _registry_row(conn, "altimetry_water_level")
    _registry_row(conn, "scene_test")
    conn.execute(
        """INSERT INTO daily_update_run(
               daily_run_id,started_at,status,mode,code_commit,configuration_hash,
               host,scheduler)
           VALUES('daily-test','2026-07-30T00:00:00Z','RUNNING','RUN','abc','cfg',
                  'test','pytest')"""
    )
    curve = [
        ("GERD", "gerd_test_v1", 600.0, 500.0, 20.0, 3),
        ("GERD", "gerd_test_v1", 620.0, 1000.0, 45.0, 3),
        ("GERD", "gerd_test_v1", 640.0, 1800.0, 74.0, 3),
    ]
    conn.executemany("INSERT INTO hypsometry_curve VALUES(?,?,?,?,?,?)", curve)
    conn.commit()
    try:
        yield conn, database
    finally:
        conn.close()


def _record(date: str, level: float, uncertainty: float | None = 0.1) -> AltimetryRecord:
    return AltimetryRecord(
        station_id="gerd_alti_dahiti_27208",
        reservoir_id="GERD",
        observation_date=date,
        level_m=level,
        uncertainty_m=uncertainty,
        provider="DAHITI",
        provider_record_id=f"27208:{date}",
        provider_version="api-v2",
    )


def _reservoir_config() -> dict:
    return {
        "hypsometry": {
            "curve_version": "gerd_test_v1",
            "gross_capacity_km3": 74.0,
            "dead_storage_km3": 14.0,
        }
    }


def _sentinel2_fallback_config() -> dict:
    config = _reservoir_config()
    config["hypsometry"]["area_level_fallback"] = {
        "enabled": True,
        "sources": [
            {
                "type": "sentinel2_cross_calibrated_area",
                "minimum_calibration_pairs": 6,
                "maximum_calibration_rmse_m": 3.0,
                "relative_area_uncertainty": 0.05,
                "minimum_level_uncertainty_m": 0.5,
            }
        ],
    }
    return config


def _sentinel1_fallback_config() -> dict:
    config = _sentinel2_fallback_config()
    config["hypsometry"]["area_level_fallback"]["sources"].append(
        {
            "type": "sentinel1_cross_calibrated_area",
            "minimum_calibration_pairs": 6,
            "maximum_calibration_rmse_m": 3.0,
            "relative_area_uncertainty": 0.05,
            "minimum_level_uncertainty_m": 0.5,
        }
    )
    return config


def test_registry_declares_every_required_update_field():
    registry = load_update_registry(ROOT / "config" / "update_registry.yaml")
    assert registry.datasets
    for definition in registry.datasets:
        assert not (REQUIRED_FIELDS - set(definition.config)), definition.dataset_id
        assert definition.unique_key
        assert definition.destination_tables
        assert definition.latest_source_query


def test_registry_lake_scope_selects_only_manzala_adapters():
    registry = load_update_registry(ROOT / "config" / "update_registry.yaml")
    selected = registry.select(lake_ids={"manzala"})
    assert {item.dataset_id for item in selected} == {
        "northern_lakes_configuration",
        "lake_sentinel1_water_extent",
        "lake_sentinel2_condition",
        "lake_landsat_history_thermal",
        "lake_era5_context",
        "lake_imerg_rainfall",
        "lake_jrc_reference",
    }
    assert all(item.config.get("aoi_scope") == "lake" for item in selected)
    assert all("manzala" in item.config.get("lakes", ()) for item in selected)


def test_registry_basin_scope_excludes_separately_scheduled_lake_adapters():
    registry = load_update_registry(ROOT / "config" / "update_registry.yaml")
    selected = registry.select(scope="basin")

    assert "dahiti_altimetry" in {item.dataset_id for item in selected}
    assert all(item.config.get("aoi_scope") != "lake" for item in selected)


def test_registry_rejects_global_dataset_inside_lake_scope():
    registry = load_update_registry(ROOT / "config" / "update_registry.yaml")
    with pytest.raises(ValueError, match="outside requested lake scope"):
        registry.select(["sentinel2_water_quality"], lake_ids={"manzala"})


def test_new_altimetry_insert_is_versioned_and_legacy_projection_is_current(update_db):
    conn, _ = update_db
    result = ingest_records(
        conn,
        [_record(CURRENT_OBSERVATION, 625.0)],
        daily_run_id="daily-test",
        git_commit="abc",
    )
    conn.commit()
    assert result["inserted"] == 1 and result["revised"] == 0
    assert result["affected_periods"] == {"GERD": {CURRENT_MONTH}}
    current = conn.execute(
        "SELECT level_m,revision_state,is_current FROM altimetry_observation_version"
    ).fetchone()
    assert tuple(current) == (625.0, "preliminary", 1)
    assert conn.execute(
        "SELECT level_m FROM altimetry_readings WHERE station_id='gerd_alti_dahiti_27208'"
    ).fetchone()[0] == 625.0


def test_identical_altimetry_rerun_is_noop_and_does_not_duplicate(update_db):
    conn, _ = update_db
    record = _record("2026-07-10T12:00:00", 625.0)
    ingest_records(conn, [record], daily_run_id="daily-test", git_commit="abc")
    first_count = conn.execute("SELECT COUNT(*) FROM altimetry_observation_version").fetchone()[0]
    second = ingest_records(conn, [record], daily_run_id="daily-test", git_commit="abc")
    conn.commit()
    assert second == {
        "inserted": 0,
        "revised": 0,
        "unchanged": 1,
        "affected_periods": {},
        "latest": "2026-07-10T12:00:00",
    }
    assert conn.execute("SELECT COUNT(*) FROM altimetry_observation_version").fetchone()[0] == first_count
    assert conn.execute(
        """SELECT COUNT(*) FROM (
               SELECT station_id,observation_date,COUNT(*) n
               FROM altimetry_observation_version WHERE is_current=1
               GROUP BY station_id,observation_date HAVING n>1)"""
    ).fetchone()[0] == 0


def test_altimetry_ingestion_metadata_does_not_create_false_revision(update_db, tmp_path):
    conn, database = update_db
    definition = DatasetDefinition(
        "dahiti_altimetry",
        {
            **_scene_definition().config,
            "provider": "DAHITI",
            "version": "api-v2",
            "ingestion_adapter": "dahiti_altimetry",
        },
    )
    adapter = AltimetryAdapter(definition, _scene_context(tmp_path, database))
    station = {
        "station_id": "gerd_alti_dahiti_27208",
        "reservoir_id": "GERD",
    }
    first = adapter._from_dataframe(
        station,
        pd.DataFrame([{
            "date": "2026-07-10T12:00:00Z",
            "level_m": 625.0,
            "uncertainty_m": 0.1,
            "downloaded_at": "2026-08-01T00:00:00Z",
        }]),
    )[0]
    second = adapter._from_dataframe(
        station,
        pd.DataFrame([{
            "date": "2026-07-10T12:00:00Z",
            "level_m": 625.0,
            "uncertainty_m": 0.1,
            "downloaded_at": "2026-08-09T00:00:00Z",
        }]),
    )[0]
    ingest_records(conn, [first], daily_run_id="daily-test", git_commit="abc")
    new, revised, unchanged = classify_records(conn, [second])
    assert first.provider_record_id == second.provider_record_id
    assert first.record_hash == second.record_hash
    assert (new, revised, unchanged) == ([], [], 1)


def test_revised_altimetry_supersedes_but_preserves_old_value(update_db):
    conn, _ = update_db
    ingest_records(
        conn,
        [_record(CURRENT_OBSERVATION, 625.0)],
        daily_run_id="daily-test",
        git_commit="abc",
    )
    result = ingest_records(
        conn,
        [_record(CURRENT_OBSERVATION, 625.4)],
        daily_run_id="daily-test",
        git_commit="abc",
    )
    conn.commit()
    rows = conn.execute(
        """SELECT level_m,revision_state,is_current,supersedes_id
           FROM altimetry_observation_version ORDER BY observation_id"""
    ).fetchall()
    assert result["revised"] == 1
    assert [tuple(row[:3]) for row in rows] == [
        (625.0, "superseded", 0),
        (625.4, "preliminary", 1),
    ]
    assert rows[1]["supersedes_id"] is not None
    assert conn.execute("SELECT level_m FROM altimetry_readings").fetchone()[0] == 625.4


def _add_daily_run(conn, daily_run_id: str) -> None:
    conn.execute(
        """INSERT INTO daily_update_run(
               daily_run_id,started_at,status,mode,code_commit,configuration_hash,
               host,scheduler)
           VALUES(?,'2026-07-30T00:00:00Z','RUNNING','RUN','abc','cfg','test','pytest')""",
        (daily_run_id,),
    )


def test_altimetry_reversion_appends_re_release_version(update_db):
    """DAHITI reprocessing that REVERTS an observation to a previously published
    value must append a NEW version row (ordinal-suffixed source_version), never
    reuse the historical row -- row reuse cycles the supersedes chain and
    falsifies provenance. Value A -> B -> A."""
    conn, _ = update_db
    ingest_records(conn, [_record(CURRENT_OBSERVATION, 625.0)],
                   daily_run_id="daily-test", git_commit="abc")      # A current
    ingest_records(conn, [_record(CURRENT_OBSERVATION, 625.4)],
                   daily_run_id="daily-test", git_commit="abc")      # B current, A superseded
    # Revert to A (identical value -> identical value-hash as the first row).
    result = ingest_records(conn, [_record(CURRENT_OBSERVATION, 625.0)],
                            daily_run_id="daily-test", git_commit="abc")
    conn.commit()
    rows = conn.execute(
        """SELECT level_m,source_version,record_hash,is_current,supersedes_id,observation_id
           FROM altimetry_observation_version ORDER BY observation_id"""
    ).fetchall()
    # Append-only: THREE immutable rows (A, B, A-re-release).
    assert [(r["level_m"], r["is_current"]) for r in rows] == [
        (625.0, 0), (625.4, 0), (625.0, 1)]
    # The re-release carries the ordinal suffix; the pure value hash is shared.
    assert rows[2]["source_version"] == f"{rows[0]['source_version']}#2"
    assert rows[2]["record_hash"] == rows[0]["record_hash"]
    # Supersedes chain is a straight line (no cycle): A#2 -> B -> A -> None.
    assert rows[2]["supersedes_id"] == rows[1]["observation_id"]
    assert rows[1]["supersedes_id"] == rows[0]["observation_id"]
    assert rows[0]["supersedes_id"] is None
    assert result["revised"] == 1
    assert conn.execute("SELECT level_m FROM altimetry_readings").fetchone()[0] == 625.0


def test_altimetry_cross_run_reversion_survives_and_stays_acyclic(update_db):
    """The canonical production reversion -- each ingest under its OWN daily
    run -- must not collide on ux_run_idempotent (a content-only param_hash
    reproduces an earlier batch's hash when DAHITI reverts) and must leave an
    acyclic supersedes chain with per-run provenance."""
    conn, _ = update_db
    _add_daily_run(conn, "daily-test-2")
    _add_daily_run(conn, "daily-test-3")
    ingest_records(conn, [_record(CURRENT_OBSERVATION, 625.0)],
                   daily_run_id="daily-test", git_commit="abc")
    ingest_records(conn, [_record(CURRENT_OBSERVATION, 625.4)],
                   daily_run_id="daily-test-2", git_commit="abc")
    # Day 3: provider reverts to the day-1 value -- the changed-set content
    # (hence a content-only checksum) exactly reproduces day 1's batch.
    result = ingest_records(conn, [_record(CURRENT_OBSERVATION, 625.0)],
                            daily_run_id="daily-test-3", git_commit="abc")
    conn.commit()
    rows = conn.execute(
        """SELECT observation_id,level_m,is_current,supersedes_id,daily_run_id
           FROM altimetry_observation_version ORDER BY observation_id"""
    ).fetchall()
    assert [r["level_m"] for r in rows] == [625.0, 625.4, 625.0]
    # Each version row is attributed to the run that actually wrote it.
    assert [r["daily_run_id"] for r in rows] == [
        "daily-test", "daily-test-2", "daily-test-3"]
    # Chain terminates (no cycle) when walked from the current row.
    seen, cursor = set(), rows[-1]
    by_id = {r["observation_id"]: r for r in rows}
    while cursor is not None:
        assert cursor["observation_id"] not in seen, "supersedes chain cycles"
        seen.add(cursor["observation_id"])
        nxt = cursor["supersedes_id"]
        cursor = by_id[nxt] if nxt is not None else None
    assert len(seen) == 3
    # Three distinct ingest events -> three ingestion_run ledger rows.
    assert conn.execute(
        "SELECT COUNT(*) FROM ingestion_run WHERE dataset_id='altimetry_water_level'"
    ).fetchone()[0] == 3
    assert result["revised"] == 1


def test_altimetry_duplicate_rows_in_one_batch_collapse(update_db):
    """An identical provider row delivered twice in one batch is ONE observation:
    it must yield a single version row (no self-superseding, honest counts)."""
    conn, _ = update_db
    result = ingest_records(
        conn,
        [_record(CURRENT_OBSERVATION, 625.0), _record(CURRENT_OBSERVATION, 625.0)],
        daily_run_id="daily-test",
        git_commit="abc",
    )
    conn.commit()
    rows = conn.execute(
        "SELECT observation_id,supersedes_id,is_current FROM altimetry_observation_version"
    ).fetchall()
    assert len(rows) == 1
    assert rows[0]["supersedes_id"] is None            # never supersedes itself
    assert rows[0]["is_current"] == 1
    assert result["inserted"] == 1


def test_altimetry_transaction_rolls_back_logical_batch(update_db):
    conn, _ = update_db
    try:
        conn.execute("BEGIN")
        ingest_records(
            conn,
            [_record("2026-07-10T12:00:00", 625.0)],
            daily_run_id="daily-test",
            git_commit="abc",
        )
        raise RuntimeError("simulated publication failure")
    except RuntimeError:
        conn.rollback()
    assert conn.execute("SELECT COUNT(*) FROM altimetry_readings").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM altimetry_observation_version").fetchone()[0] == 0


def test_kinematics_updates_only_affected_month_and_marks_current_preliminary(update_db):
    conn, _ = update_db
    ingest_records(
        conn,
        [
            _record("2026-06-20T12:00:00", 620.0),
            _record("2026-07-10T12:00:00", 625.0),
        ],
        daily_run_id="daily-test",
        git_commit="abc",
    )
    june = update_reservoir_kinematics(
        conn,
        "GERD",
        {"2026-06"},
        _reservoir_config(),
        source_run_id="daily-test",
        now=datetime(2026, 7, 30, tzinfo=timezone.utc),
    )
    july = update_reservoir_kinematics(
        conn,
        "GERD",
        {"2026-07"},
        _reservoir_config(),
        source_run_id="daily-test",
        now=datetime(2026, 7, 30, tzinfo=timezone.utc),
    )
    conn.commit()
    assert june["updated_months"] == ["2026-06", "2026-07"]
    assert july["updated_months"] == []
    rows = conn.execute(
        """SELECT substr(timestamp,1,7),period_status,latest_observation_date,
                  estimated_inflow_cms,estimated_outflow_cms
           FROM reservoir_kinematics ORDER BY timestamp"""
    ).fetchall()
    assert [tuple(row) for row in rows] == [
        ("2026-06", "FINAL", "2026-06-20T12:00:00", None, None),
        ("2026-07", "PRELIMINARY", "2026-07-10T12:00:00", None, None),
    ]
    assert conn.execute(
        "SELECT net_flow_cms FROM reservoir_kinematics WHERE timestamp LIKE '2026-07%'"
    ).fetchone()[0] is not None


def test_kinematics_second_identical_run_is_noop_and_preserves_rows(update_db):
    conn, _ = update_db
    ingest_records(
        conn,
        [_record("2026-07-10T12:00:00", 625.0)],
        daily_run_id="daily-test",
        git_commit="abc",
    )
    first = update_reservoir_kinematics(
        conn,
        "GERD",
        {"2026-07"},
        _reservoir_config(),
        source_run_id="daily-test",
        now=datetime(2026, 7, 30, tzinfo=timezone.utc),
    )
    second = update_reservoir_kinematics(
        conn,
        "GERD",
        {"2026-07"},
        _reservoir_config(),
        source_run_id="daily-test",
        now=datetime(2026, 7, 30, tzinfo=timezone.utc),
    )
    conn.commit()
    assert first["updated_months"] == ["2026-07"]
    assert second["updated_months"] == []
    assert second["statuses"] == {"2026-07": "SKIPPED_UNCHANGED"}
    assert conn.execute("SELECT COUNT(*) FROM reservoir_kinematics").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM reservoir_kinematics_revision").fetchone()[0] == 1


def test_revision_recomputes_changed_month_and_exact_next_month_only(update_db):
    conn, _ = update_db
    ingest_records(
        conn,
        [
            _record("2026-06-20T12:00:00", 620.0),
            _record("2026-07-10T12:00:00", 625.0),
        ],
        daily_run_id="daily-test",
        git_commit="abc",
    )
    update_reservoir_kinematics(
        conn,
        "GERD",
        {"2026-06", "2026-07"},
        _reservoir_config(),
        source_run_id="daily-test",
        now=datetime(2026, 7, 30, tzinfo=timezone.utc),
    )
    ingest_records(
        conn,
        [_record("2026-06-20T12:00:00", 621.0)],
        daily_run_id="daily-test",
        git_commit="abc",
    )
    changed = update_reservoir_kinematics(
        conn,
        "GERD",
        {"2026-06"},
        _reservoir_config(),
        source_run_id="daily-test",
        now=datetime(2026, 7, 30, tzinfo=timezone.utc),
    )
    conn.commit()
    assert changed["updated_months"] == ["2026-06", "2026-07"]
    assert conn.execute("SELECT COUNT(*) FROM reservoir_kinematics").fetchone()[0] == 2
    assert conn.execute(
        "SELECT COUNT(*) FROM reservoir_kinematics_revision WHERE is_current=1"
    ).fetchone()[0] == 2
    assert conn.execute(
        "SELECT COUNT(*) FROM reservoir_kinematics_revision WHERE is_current=0"
    ).fetchone()[0] == 2


def test_sentinel2_area_is_cross_calibrated_when_direct_level_is_absent(update_db):
    conn, _ = update_db
    calibration = []
    for index, month in enumerate(range(1, 7), start=1):
        level = 601.0 + index * 5.0
        expected_area = float(
            np.interp(level, [600.0, 620.0, 640.0], [500.0, 1000.0, 1800.0])
        )
        date = f"2025-{month:02d}-15T12:00:00"
        calibration.append(_record(date, level))
        conn.execute(
            """INSERT INTO water_quality(
                   reservoir_id,date,n_scenes,water_km2,source)
               VALUES('GERD',?,?,?,'Sentinel-2 SR')""",
            (f"2025-{month:02d}-01", 8, expected_area * 1.1),
        )
    ingest_records(
        conn,
        calibration,
        daily_run_id="daily-test",
        git_commit="abc",
    )
    conn.execute(
        """INSERT INTO water_quality(
               reservoir_id,date,n_scenes,water_km2,source)
           VALUES('GERD','2026-07-01',12,1100.0,'Sentinel-2 SR')"""
    )

    result = update_reservoir_kinematics(
        conn,
        "GERD",
        {"2026-07"},
        _sentinel2_fallback_config(),
        source_run_id="daily-test",
        now=datetime(2026, 7, 20, tzinfo=timezone.utc),
    )
    row = conn.execute(
        """SELECT fused_elevation_masl,period_status,estimate_method,
                  level_uncertainty_m,source_area_km2,elevation_provenance
           FROM reservoir_kinematics WHERE asset_id='GERD' AND timestamp LIKE '2026-07%'"""
    ).fetchone()

    assert result["updated_months"] == ["2026-07"]
    assert row["fused_elevation_masl"] == pytest.approx(620.0, abs=0.01)
    assert row["period_status"] == "PRELIMINARY"
    assert row["estimate_method"] == "CALIBRATED_OPTICAL_AREA"
    assert row["level_uncertainty_m"] > 0
    assert row["source_area_km2"] == 1100.0
    assert "cross_sensor_scale=1.100000" in row["elevation_provenance"]


def test_direct_altimetry_has_priority_over_area_estimate(update_db):
    conn, _ = update_db
    ingest_records(
        conn,
        [_record("2026-07-18T12:00:00", 625.0)],
        daily_run_id="daily-test",
        git_commit="abc",
    )
    conn.execute(
        """INSERT INTO water_quality(
               reservoir_id,date,n_scenes,water_km2,source)
           VALUES('GERD','2026-07-01',12,1100.0,'Sentinel-2 SR')"""
    )

    update_reservoir_kinematics(
        conn,
        "GERD",
        {"2026-07"},
        _sentinel2_fallback_config(),
        source_run_id="daily-test",
        now=datetime(2026, 7, 20, tzinfo=timezone.utc),
    )
    row = conn.execute(
        """SELECT fused_elevation_masl,estimate_method,source_area_km2
           FROM reservoir_kinematics WHERE asset_id='GERD'"""
    ).fetchone()

    assert tuple(row) == (625.0, "DIRECT_ALTIMETRY", None)


def test_sentinel1_area_is_cross_calibrated_when_optical_is_absent(update_db):
    conn, _ = update_db
    calibration = []
    for index, month in enumerate(range(1, 7), start=1):
        level = 601.0 + index * 5.0
        expected_area = float(
            np.interp(level, [600.0, 620.0, 640.0], [500.0, 1000.0, 1800.0])
        )
        calibration.append(_record(f"2025-{month:02d}-15T12:00:00", level))
        conn.execute(
            """INSERT INTO water_area_sar(
                   reservoir_id,date,n_scenes,water_km2,source)
               VALUES('GERD',?,?,?,'Sentinel-1 GRD')""",
            (f"2025-{month:02d}-01", 6, expected_area * 0.9),
        )
    ingest_records(
        conn,
        calibration,
        daily_run_id="daily-test",
        git_commit="abc",
    )
    conn.execute(
        """INSERT INTO water_area_sar(
               reservoir_id,date,n_scenes,water_km2,source)
           VALUES('GERD','2026-07-01',10,900.0,'Sentinel-1 GRD')"""
    )

    result = update_reservoir_kinematics(
        conn,
        "GERD",
        {"2026-07"},
        _sentinel1_fallback_config(),
        source_run_id="daily-test",
        now=datetime(2026, 7, 20, tzinfo=timezone.utc),
    )
    row = conn.execute(
        """SELECT fused_elevation_masl,period_status,estimate_method,
                  level_uncertainty_m,source_area_km2,elevation_provenance
           FROM reservoir_kinematics WHERE asset_id='GERD' AND timestamp LIKE '2026-07%'"""
    ).fetchone()

    assert result["updated_months"] == ["2026-07"]
    assert row["fused_elevation_masl"] == pytest.approx(620.0, abs=0.01)
    assert row["estimate_method"] == "CALIBRATED_SAR_AREA"
    assert row["level_uncertainty_m"] > 0
    assert row["source_area_km2"] == 900.0
    assert "CALIBRATED_SAR_AREA:Sentinel-1" in row["elevation_provenance"]
    assert "cross_sensor_scale=0.900000" in row["elevation_provenance"]


def test_optical_area_has_priority_over_sar_area(update_db):
    conn, _ = update_db
    calibration = []
    for index, month in enumerate(range(1, 7), start=1):
        level = 601.0 + index * 5.0
        expected_area = float(
            np.interp(level, [600.0, 620.0, 640.0], [500.0, 1000.0, 1800.0])
        )
        calibration.append(_record(f"2025-{month:02d}-15T12:00:00", level))
        conn.execute(
            """INSERT INTO water_quality(
                   reservoir_id,date,n_scenes,water_km2,source)
               VALUES('GERD',?,?,?,'Sentinel-2 SR')""",
            (f"2025-{month:02d}-01", 8, expected_area * 1.1),
        )
        conn.execute(
            """INSERT INTO water_area_sar(
                   reservoir_id,date,n_scenes,water_km2,source)
               VALUES('GERD',?,?,?,'Sentinel-1 GRD')""",
            (f"2025-{month:02d}-01", 6, expected_area * 0.9),
        )
    ingest_records(
        conn,
        calibration,
        daily_run_id="daily-test",
        git_commit="abc",
    )
    conn.execute(
        """INSERT INTO water_quality(
               reservoir_id,date,n_scenes,water_km2,source)
           VALUES('GERD','2026-07-01',12,1100.0,'Sentinel-2 SR')"""
    )
    conn.execute(
        """INSERT INTO water_area_sar(
               reservoir_id,date,n_scenes,water_km2,source)
           VALUES('GERD','2026-07-01',10,900.0,'Sentinel-1 GRD')"""
    )

    update_reservoir_kinematics(
        conn,
        "GERD",
        {"2026-07"},
        _sentinel1_fallback_config(),
        source_run_id="daily-test",
        now=datetime(2026, 7, 20, tzinfo=timezone.utc),
    )
    row = conn.execute(
        """SELECT estimate_method,source_area_km2
           FROM reservoir_kinematics WHERE asset_id='GERD'"""
    ).fetchone()

    assert row["estimate_method"] == "CALIBRATED_OPTICAL_AREA"
    assert row["source_area_km2"] == 1100.0


def test_gerd_multisensor_area_estimate_uses_stored_uncertainty(update_db, tmp_path):
    conn, _ = update_db
    monitoring = tmp_path / "data" / "gerd_monitoring.db"
    monitoring.parent.mkdir()
    with sqlite3.connect(monitoring) as source:
        source.execute(
            """CREATE TABLE monthly_records(
                   date TEXT,year INTEGER,month INTEGER,corrected_area_km2 REAL,
                   water_level_m REAL,level_uncertainty_m REAL,fusion_method TEXT,
                   storage_curve TEXT,curve_version TEXT,quality_flag TEXT,
                   sensors_used TEXT,updated_utc TEXT)"""
        )
        source.execute(
            """INSERT INTO monthly_records VALUES(
                   '2026-07-20',2026,7,1165.0,625.0,4.7,'minimum','calibrated',
                   'v6','wet_season_sar_preferred','SAR,Optical',
                   '2026-07-20T12:00:00Z')"""
        )
    config = _reservoir_config()
    config["hypsometry"]["area_level_fallback"] = {
        "enabled": True,
        "sources": [
            {
                "type": "gerd_multisensor_monitoring",
                "database": "data/gerd_monitoring.db",
                "fusion_method": "minimum",
                "storage_curve": "calibrated",
                "source_curve_version": "v6",
            }
        ],
    }

    result = update_reservoir_kinematics(
        conn,
        "GERD",
        {"2026-07"},
        config,
        source_run_id="daily-test",
        now=datetime(2026, 7, 20, tzinfo=timezone.utc),
        root=tmp_path,
    )
    row = conn.execute(
        """SELECT fused_elevation_masl,estimate_method,level_uncertainty_m,
                  source_area_km2,elevation_provenance
           FROM reservoir_kinematics WHERE asset_id='GERD'"""
    ).fetchone()

    assert result["updated_months"] == ["2026-07"]
    assert row["fused_elevation_masl"] == 625.0
    assert row["estimate_method"] == "CALIBRATED_MULTISENSOR_AREA"
    assert row["level_uncertainty_m"] == 4.7
    assert row["source_area_km2"] == 1165.0
    assert "SAR,Optical" in row["elevation_provenance"]


def test_gerd_multisensor_recovered_sensor_collapse_is_preliminary(update_db, tmp_path):
    conn, _ = update_db
    monitoring = tmp_path / "data" / "gerd_monitoring.db"
    monitoring.parent.mkdir()
    with sqlite3.connect(monitoring) as source:
        source.execute(
            """CREATE TABLE monthly_records(
                   date TEXT,year INTEGER,month INTEGER,corrected_area_km2 REAL,
                   water_level_m REAL,level_uncertainty_m REAL,fusion_method TEXT,
                   storage_curve TEXT,curve_version TEXT,quality_flag TEXT,
                   sensors_used TEXT,updated_utc TEXT)"""
        )
        source.execute(
            """INSERT INTO monthly_records VALUES(
                   '2026-08-15',2026,8,1191.5,625.97,11.0,'minimum','calibrated',
                   'v6','sensor_collapse_recovered','SAR,Optical',
                   '2026-08-15T08:10:46Z')"""
        )
    config = _reservoir_config()
    config["hypsometry"]["area_level_fallback"] = {
        "enabled": True,
        "sources": [
            {
                "type": "gerd_multisensor_monitoring",
                "database": "data/gerd_monitoring.db",
                "fusion_method": "minimum",
                "storage_curve": "calibrated",
                "source_curve_version": "v6",
            }
        ],
    }

    result = update_reservoir_kinematics(
        conn,
        "GERD",
        {"2026-08"},
        config,
        source_run_id="daily-test",
        now=datetime(2026, 8, 15, tzinfo=timezone.utc),
        root=tmp_path,
    )
    row = conn.execute(
        """SELECT fused_elevation_masl,period_status,estimate_method,
                  level_uncertainty_m,elevation_provenance
           FROM reservoir_kinematics WHERE asset_id='GERD'"""
    ).fetchone()

    assert result["updated_months"] == ["2026-08"]
    assert row["fused_elevation_masl"] == 625.97
    assert row["period_status"] == "PRELIMINARY"
    assert row["estimate_method"] == "CALIBRATED_MULTISENSOR_AREA"
    assert row["level_uncertainty_m"] == 11.0
    assert "quality=sensor_collapse_recovered" in row["elevation_provenance"]


def _scene_definition() -> DatasetDefinition:
    return DatasetDefinition(
        "scene_test",
        {
            "provider": "test",
            "version": "v1",
            "ingestion_adapter": "earth_engine_command",
            "processing_version": "p1",
            "aoi_scope": "reservoir",
            "command": ["processor.py", "{reservoir}", "{month}"],
        },
    )


def _scene_context(tmp_path, database) -> UpdateContext:
    return UpdateContext(
        root=tmp_path,
        database=database,
        daily_run_id="daily-test",
        git_commit="abc",
        python="python",
    )


def test_scene_query_includes_current_month_for_preliminary_refresh(tmp_path):
    definition = DatasetDefinition(
        "sentinel1_water_extent",
        {
            **_scene_definition().config,
            "revision_lookback_months": 2,
        },
    )
    adapter = EarthEngineCommandAdapter(
        definition,
        _scene_context(tmp_path, tmp_path / "unused.sqlite"),
    )

    assert adapter._query_month_bounds("2026-08") == ("2026-06", "2026-08")


def test_scene_query_honors_earlier_explicit_end(tmp_path):
    definition = DatasetDefinition(
        "sentinel1_water_extent",
        {
            **_scene_definition().config,
            "revision_lookback_months": 2,
        },
    )
    context = replace(
        _scene_context(tmp_path, tmp_path / "unused.sqlite"),
        from_date="2026-04-01",
        to_date="2026-06-30",
    )
    adapter = EarthEngineCommandAdapter(definition, context)

    assert adapter._query_month_bounds("2026-08") == ("2026-04", "2026-06")


def test_scene_query_caps_explicit_future_end_at_current_month(tmp_path):
    definition = DatasetDefinition(
        "sentinel1_water_extent",
        {
            **_scene_definition().config,
            "revision_lookback_months": 2,
        },
    )
    context = replace(
        _scene_context(tmp_path, tmp_path / "unused.sqlite"),
        from_date="2026-08-01",
        to_date="2026-10-31",
    )
    adapter = EarthEngineCommandAdapter(definition, context)

    assert adapter._query_month_bounds("2026-08") == ("2026-08", "2026-08")


def test_scene_registry_skips_existing_and_supersedes_revised_scene(update_db, monkeypatch, tmp_path):
    conn, database = update_db
    definition = _scene_definition()
    adapter = EarthEngineCommandAdapter(definition, _scene_context(tmp_path, database))
    calls = []
    monkeypatch.setattr(adapter, "_run_command", lambda argv: calls.append(argv))
    first_item = SourceItem(
        "GERD:S1/scene", "v1:a", "2026-07-02T00:00:00Z", "hash-a", "GERD",
        {"image_id": "S1/scene", "acquisition_time": "2026-07-02T00:00:00Z"},
    )
    first = SourceCheck("scene_test", "now", "2026-07-02", None, [first_item], 0)
    result = adapter.run(conn, first)
    conn.commit()
    assert result.outputs_recomputed == 1 and len(calls) == 1
    assert store.classify_source_item(conn, "scene_test", first_item) == "unchanged"

    revised_item = SourceItem(
        "GERD:S1/scene", "v1:b", "2026-07-02T00:00:00Z", "hash-b", "GERD",
        {"image_id": "S1/scene", "acquisition_time": "2026-07-02T00:00:00Z"},
        "revised",
    )
    adapter.run(
        conn,
        SourceCheck("scene_test", "later", "2026-07-02", "2026-07-02", [revised_item], 0),
    )
    conn.commit()
    assert len(calls) == 2
    statuses = [
        row[0]
        for row in conn.execute(
            "SELECT status FROM processed_scene ORDER BY processed_scene_id"
        )
    ]
    assert statuses == ["SUPERSEDED", "COMPLETED"]


def test_reservoir_scene_processor_preserves_no_valid_observation_status(
    update_db, monkeypatch, tmp_path
):
    conn, database = update_db
    definition = DatasetDefinition(
        "scene_test",
        {
            **_scene_definition().config,
            "processor_json_status": True,
        },
    )
    adapter = EarthEngineCommandAdapter(definition, _scene_context(tmp_path, database))
    monkeypatch.setattr(
        adapter,
        "_run_command",
        lambda _argv: json.dumps({"status": "NO_VALID_OBSERVATION"}),
    )
    item = SourceItem(
        "MEROWE:S1/scene",
        "v1:a",
        "2026-08-02T00:00:00Z",
        "hash-a",
        "MEROWE",
        {"image_id": "S1/scene", "acquisition_time": "2026-08-02T00:00:00Z"},
    )

    adapter.run(
        conn,
        SourceCheck("scene_test", "now", item.source_time, None, [item], 0),
    )
    conn.commit()

    status = conn.execute(
        "SELECT status FROM processed_scene WHERE dataset_id='scene_test'"
    ).fetchone()[0]
    assert status == "NO_VALID_OBSERVATION"


def test_cloud_rejected_sentinel2_scene_records_no_valid_observation(
    update_db, monkeypatch, tmp_path
):
    conn, database = update_db
    definition = DatasetDefinition(
        "sentinel2_water_quality",
        {
            **_scene_definition().config,
            "aoi_scope": "reservoir",
        },
    )
    adapter = EarthEngineCommandAdapter(definition, _scene_context(tmp_path, database))
    monkeypatch.setattr(adapter, "_run_command", lambda argv: None)
    item = SourceItem(
        "GERD:S2/cloudy",
        "v1:a",
        "2026-07-02T00:00:00Z",
        "hash-cloudy",
        "GERD",
        {
            "image_id": "S2/cloudy",
            "acquisition_time": "2026-07-02T00:00:00Z",
        },
    )
    result = adapter.run(
        conn,
        SourceCheck("sentinel2_water_quality", "now", "2026-07-02", None, [item], 0),
    )
    conn.commit()
    assert result.outputs_recomputed == 1
    assert conn.execute("SELECT status FROM processed_scene").fetchone()[0] == (
        "NO_VALID_OBSERVATION"
    )
    assert conn.execute("SELECT COUNT(*) FROM water_quality").fetchone()[0] == 0


def test_source_record_identity_skips_unchanged_and_versions_revision(update_db):
    conn, _ = update_db
    item = SourceItem("r1", "v1:a", "2026-07-01", "a")
    assert store.record_source_items(
        conn, dataset_id="scene_test", daily_run_id="daily-test", items=[item]
    ) == (1, 0, 0)
    assert store.record_source_items(
        conn, dataset_id="scene_test", daily_run_id="daily-test", items=[item]
    ) == (0, 0, 1)
    revised = SourceItem("r1", "v1:b", "2026-07-01", "b")
    assert store.record_source_items(
        conn, dataset_id="scene_test", daily_run_id="daily-test", items=[revised]
    ) == (0, 1, 0)
    assert [
        tuple(row)
        for row in conn.execute("SELECT input_hash,status FROM source_record ORDER BY 1")
    ] == [("a", "SUPERSEDED"), ("b", "ACTIVE")]


def test_source_check_is_null_safe_when_provider_times_are_missing(update_db, monkeypatch, tmp_path):
    conn, database = update_db
    definition = _scene_definition()
    adapter = EarthEngineCommandAdapter(definition, _scene_context(tmp_path, database))
    monkeypatch.setattr(adapter, "_query_items", lambda: [
        SourceItem("one", "v1", None, "hash-one"),
        SourceItem("two", "v1", None, "hash-two"),
    ])
    check = adapter.check(conn)
    assert check.latest_upstream is None
    assert check.freshness_status == "SOURCE_METADATA_INCOMPLETE"
    assert check.new_count == 2


def test_grace_uses_snapshot_latest_and_reports_missing_provider_time(
    update_db, monkeypatch, tmp_path
):
    conn, database = update_db
    definition = DatasetDefinition(
        "grace_podaac",
        {**_scene_definition().config, "ingestion_adapter": "grace_snapshot"},
    )
    adapter = GraceSnapshotAdapter(definition, _scene_context(tmp_path, database))
    monkeypatch.setattr(adapter, "_query_items", lambda: [
        SourceItem("grace-cri", "v1", None, "stable-granule-hash")
    ])
    monkeypatch.setattr(adapter, "_local_latest", lambda _conn: "2026-05")
    check = adapter.check(conn)
    assert check.latest_local == "2026-05"
    assert check.latest_upstream is None
    assert check.freshness_status == "SOURCE_METADATA_INCOMPLETE"
    assert check.local_state_source == "grace_source_snapshot"


def test_grace_umm_size_avoids_deprecated_size_method():
    class Granule:
        umm = {
            "DataGranule": {
                "ArchiveAndDistributionInformation": [
                    {"Size": 2, "SizeUnit": "MB"}
                ]
            },
            "ProviderDates": [{"Date": "2026-08-01T00:00:00Z"}],
        }

        def size(self):
            raise AssertionError("deprecated size() must not be called when UMM size exists")

    granule = Granule()
    assert grace_podaac._granule_size_bytes(granule) == 2 * 1024 * 1024
    assert grace_podaac._granule_source_time(granule) == "2026-08-01T00:00:00Z"


def test_resume_store_skips_completed_dataset_and_retries_failed(update_db):
    conn, _ = update_db
    run_id, done = store.start_dataset_run(
        conn,
        daily_run_id="daily-test",
        dataset_id="scene_test",
        latest_local_before=None,
        checked_at="now",
        latest_upstream="2026-07",
    )
    assert done is False
    store.finish_dataset_run(conn, ingestion_run_id=run_id, status="COMPLETED")
    _, done = store.start_dataset_run(
        conn,
        daily_run_id="daily-test",
        dataset_id="scene_test",
        latest_local_before=None,
        checked_at="later",
        latest_upstream="2026-07",
    )
    assert done is True
    conn.execute("UPDATE dataset_update_run SET status='FAILED' WHERE ingestion_run_id=?", (run_id,))
    _, done = store.start_dataset_run(
        conn,
        daily_run_id="daily-test",
        dataset_id="scene_test",
        latest_local_before=None,
        checked_at="retry",
        latest_upstream="2026-07",
    )
    assert done is False
    assert conn.execute(
        "SELECT attempt FROM dataset_update_run WHERE ingestion_run_id=?", (run_id,)
    ).fetchone()[0] == 2


def test_lock_prevents_overlap_and_reclaims_stale_lock(tmp_path):
    lock = tmp_path / "daily.lock"
    acquire_lock(str(lock), owner_token="one")
    try:
        with pytest.raises(PipelineLockError):
            acquire_lock(str(lock), owner_token="two")
    finally:
        release_lock(str(lock))
    lock.write_text(json.dumps({"pid": 99999999, "started": "old"}))
    acquire_lock(str(lock), owner_token="new")
    assert json.loads(lock.read_text())["token"] == "new"
    release_lock(str(lock))


def test_alarm_event_is_not_duplicated_when_input_is_unchanged(update_db, tmp_path):
    conn, _ = update_db
    conn.execute(
        """INSERT INTO reservoir_kinematics(
               asset_id,timestamp,fused_elevation_masl,calculated_volume_km3,
               percent_filled,net_flow_cms,estimated_inflow_cms,
               estimated_outflow_cms,elevation_provenance)
           VALUES('GERD','2026-07-01T00:00:00',640,74,100,NULL,NULL,NULL,'DAHITI')"""
    )
    config = tmp_path / "reservoirs.yaml"
    config.write_text(
        "reservoirs:\n  GERD:\n    display_name: GERD\n"
        "    hypsometry: {gross_capacity_km3: 74, fsl_m: 640}\n"
    )
    first = update_alarm_events(
        conn, reservoirs_path=config, reservoir_ids={"GERD"}, daily_run_id="daily-test"
    )
    second = update_alarm_events(
        conn, reservoirs_path=config, reservoir_ids={"GERD"}, daily_run_id="daily-test"
    )
    conn.commit()
    assert first["transition_count"] >= 1
    assert second["transition_count"] == 0
    assert conn.execute("SELECT COUNT(*) FROM alarm_event").fetchone()[0] == first["transition_count"]


def test_health_outputs_all_formats_and_exposes_failure(update_db, tmp_path):
    conn, _ = update_db
    run_id, _ = store.start_dataset_run(
        conn,
        daily_run_id="daily-test",
        dataset_id="dahiti_altimetry",
        latest_local_before="2026-06-02",
        checked_at="2026-07-30",
        latest_upstream=None,
    )
    store.finish_dataset_run(
        conn,
        ingestion_run_id=run_id,
        status="FAILED",
        error="provider DNS failure",
    )
    conn.commit()
    report = build_health_report(
        conn,
        daily_run_id="daily-test",
        registry=load_update_registry(ROOT / "config" / "update_registry.yaml"),
        verification={"valid": True},
    )
    paths = write_health_report(report, tmp_path)
    assert report["last_daily_run"]["daily_run_id"] == "daily-test"
    assert report["overall_status"] == "PARTIAL_FAILURE"
    assert report["failed_datasets"] == ["dahiti_altimetry"]
    assert all(path.exists() for path in paths.values())
    assert "provider DNS failure" in paths["markdown"].read_text()


def test_health_outputs_are_isolated_by_operational_scope(tmp_path):
    basin = {
        "scope": {"type": "basin"},
        "daily_run_id": "basin-run",
        "daily_run_status": "SUCCESS",
        "overall_status": "STALE_DATA",
        "generated_at": "2026-08-13T00:00:00Z",
        "datasets": [],
    }
    manzala = {
        "scope": {"type": "lake", "lake_ids": ["manzala"]},
        "daily_run_id": "manzala-run",
        "daily_run_status": "SUCCESS",
        "overall_status": "HEALTHY",
        "generated_at": "2026-08-13T01:00:00Z",
        "datasets": [],
    }

    basin_paths = write_health_report(basin, tmp_path)
    manzala_paths = write_health_report(manzala, tmp_path)

    assert basin_paths["json"].name == "latest_basin_update.json"
    assert manzala_paths["json"].name == "latest_manzala_update.json"
    assert json.loads(basin_paths["json"].read_text())["daily_run_id"] == "basin-run"
    assert json.loads(manzala_paths["json"].read_text())["daily_run_id"] == "manzala-run"


def test_health_reports_cutover_backlog_separately_from_current_and_provider_lag(
    update_db,
):
    conn, _ = update_db
    current_run, _ = store.start_dataset_run(
        conn,
        daily_run_id="daily-test",
        dataset_id="lake_sentinel1_water_extent",
        latest_local_before="2026-07-01",
        checked_at="2026-08-10",
        latest_upstream="2026-08-08",
        backlog_pending_records=3,
        source_plan=[{"execution_classification": "BACKLOG_PENDING"}],
    )
    store.finish_dataset_run(
        conn,
        ingestion_run_id=current_run,
        status="COMPLETED",
        latest_local_after="2026-08-08",
        new_records=3,
    )
    lag_run, _ = store.start_dataset_run(
        conn,
        daily_run_id="daily-test",
        dataset_id="lake_imerg_rainfall",
        latest_local_before=None,
        checked_at="2026-08-10",
        latest_upstream=None,
        source_freshness_status="UPSTREAM_DATA_NOT_AVAILABLE",
    )
    store.finish_dataset_run(
        conn,
        ingestion_run_id=lag_run,
        status="SKIPPED_UNCHANGED",
    )
    conn.commit()

    report = build_health_report(
        conn,
        daily_run_id="daily-test",
        registry=load_update_registry(ROOT / "config" / "update_registry.yaml"),
        verification={"valid": True},
    )
    by_id = {row["dataset_id"]: row for row in report["datasets"]}

    sentinel1 = by_id["lake_sentinel1_water_extent"]
    assert sentinel1["freshness_status"] == "CURRENT"
    assert sentinel1["backlog_status"] == "BACKLOG_PENDING"
    assert sentinel1["backlog_pending_records"] == 3
    assert "lake_sentinel1_water_extent" in report["datasets_with_backlog"]
    assert by_id["lake_imerg_rainfall"]["freshness_status"] == "EXPECTED_PROVIDER_LAG"


def test_scoped_health_excludes_unrelated_global_datasets(update_db):
    conn, _ = update_db
    run_id, _ = store.start_dataset_run(
        conn,
        daily_run_id="daily-test",
        dataset_id="lake_jrc_reference",
        latest_local_before="2025-06-05T20:36:52Z",
        checked_at="2026-08-10",
        latest_upstream="2025-06-05T20:36:52Z",
    )
    store.finish_dataset_run(
        conn,
        ingestion_run_id=run_id,
        status="SKIPPED_UNCHANGED",
        latest_local_after="2025-06-05T20:36:52Z",
        unchanged_records=1,
    )
    conn.commit()

    report = build_health_report(
        conn,
        daily_run_id="daily-test",
        registry=load_update_registry(ROOT / "config" / "update_registry.yaml"),
        verification={"valid": True},
        dataset_ids={"lake_jrc_reference"},
    )

    assert [item["dataset_id"] for item in report["datasets"]] == ["lake_jrc_reference"]
    assert report["datasets_not_checked"] == []
    assert report["overall_status"] == "HEALTHY"


def test_database_verification_detects_no_duplicates_or_synthetic_flow(update_db):
    conn, _ = update_db
    verification = store.database_verification(conn)
    assert verification["valid"]
    assert not any(verification["duplicates"].values())
    assert conn.execute(
        """SELECT COUNT(*) FROM reservoir_kinematics
           WHERE estimated_inflow_cms IS NOT NULL OR estimated_outflow_cms IS NOT NULL"""
    ).fetchone()[0] == 0


def test_evaporation_dependency_hash_updates_changed_period_and_skips_identical_run(
    update_db, tmp_path
):
    conn, _ = update_db
    _registry_row(conn, "era5_land_monthly")
    _registry_row(conn, "penman_open_water_evap")
    forcing = {
        "net_radiation": (140.0, "W/m2"),
        "air_temperature_2m": (27.0, "degC"),
        "dewpoint_temperature_2m": (18.0, "degC"),
        "wind_speed_10m": (3.0, "m/s"),
        "surface_pressure": (980.0, "hPa"),
    }
    conn.executemany(
        """INSERT INTO climate_monthly(
               region_id,region_kind,dataset_id,dataset_version,date,month,
               variable,value,unit,source_class,coverage,uncertainty,
               revision_state,provider)
           VALUES('GERD','reservoir','era5_land_monthly','v1','2026-07-01',
                  '2026-07',?,?,?,'REANALYSIS',1.0,NULL,'preliminary','ECMWF')""",
        [(variable, value, unit) for variable, (value, unit) in forcing.items()],
    )
    conn.execute(
        """INSERT INTO water_quality(
               reservoir_id,date,n_scenes,water_km2,source)
           VALUES('GERD','2026-07-01',1,1200.0,'Sentinel-2 SR')"""
    )
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "evaporation.yaml").write_text(
        (ROOT / "config" / "evaporation.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    arguments = {
        "root": tmp_path,
        "affected_periods": {"GERD": {"2026-07"}},
        "daily_run_id": "daily-test",
        "git_commit": "abc",
        "publish_csv": False,
        "now": datetime(2026, 7, 30, tzinfo=timezone.utc),
    }
    first = update_evaporation_periods(conn, **arguments)
    second = update_evaporation_periods(conn, **arguments)
    conn.execute(
        """UPDATE climate_monthly SET value=145.0
           WHERE region_id='GERD' AND month='2026-07'
             AND variable='net_radiation'"""
    )
    revised = update_evaporation_periods(conn, **arguments)
    conn.commit()
    assert first["updated"] == 1
    assert second["updated"] == 0 and second["skipped_unchanged"] == 1
    assert revised["updated"] == 1
    assert conn.execute("SELECT COUNT(*) FROM reservoir_evaporation").fetchone()[0] == 1
    assert conn.execute(
        """SELECT COUNT(*) FROM derived_product_revision
           WHERE product_id='reservoir_evaporation' AND is_current=1"""
    ).fetchone()[0] == 1
    assert conn.execute(
        """SELECT COUNT(*) FROM derived_product_revision
           WHERE product_id='reservoir_evaporation' AND is_current=0"""
    ).fetchone()[0] == 1


def test_controlled_gerd_current_month_end_to_end_and_second_run_noop(
    update_db, tmp_path, monkeypatch
):
    conn, database = update_db
    conn.close()
    (tmp_path / "data").mkdir(exist_ok=True)
    (tmp_path / "outputs").mkdir(exist_ok=True)
    (tmp_path / "reservoirs.yaml").write_text(
        "reservoirs:\n"
        "  GERD:\n"
        "    display_name: GERD\n"
        "    hypsometry:\n"
        "      curve_version: gerd_test_v1\n"
        "      gross_capacity_km3: 74.0\n"
        "      dead_storage_km3: 14.0\n"
        "      fsl_m: 640.0\n"
        "    quality: {}\n"
    )

    class FakeDahiti:
        def get_water_level_timeseries(self, target_id):
            assert target_id == 27208
            import pandas as pd

            return pd.DataFrame(
                [
                    {
                        "date": f"{CURRENT_MONTH}-01T14:26:15",
                        "level_m": 625.0,
                        "uncertainty_m": 0.1,
                    }
                ]
            )

    registry = load_update_registry(ROOT / "config" / "update_registry.yaml")
    original_definition = next(
        item for item in registry.datasets if item.dataset_id == "dahiti_altimetry"
    )
    gerd_definition = DatasetDefinition(
        original_definition.dataset_id,
        {
            **original_definition.config,
            "stations": [original_definition.stations[0]],
        },
    )
    registry = replace(registry, datasets=(gerd_definition,))

    monkeypatch.setattr(
        orchestrator_module,
        "build_adapter",
        lambda definition, context: AltimetryAdapter(
            definition, context, provider_factory=FakeDahiti
        ),
    )
    orchestrator = DailyUpdateOrchestrator(
        root=tmp_path,
        database=database,
        registry=registry,
        python=".venv/bin/python",
        git_commit="abc",
        scheduler="pytest",
    )
    first = orchestrator.run(
        dataset_ids=["dahiti_altimetry"], reservoir_ids={"GERD"}
    )
    second = orchestrator.run(
        dataset_ids=["dahiti_altimetry"], reservoir_ids={"GERD"}
    )
    with sqlite3.connect(database) as verification:
        assert verification.execute(
            "SELECT COUNT(*) FROM altimetry_readings"
        ).fetchone()[0] == 1
        assert verification.execute(
            "SELECT COUNT(*) FROM reservoir_kinematics"
        ).fetchone()[0] == 1
        assert verification.execute(
            "SELECT period_status FROM reservoir_kinematics"
        ).fetchone()[0] == "PRELIMINARY"
        assert verification.execute(
            "SELECT COUNT(*) FROM altimetry_observation_version"
        ).fetchone()[0] == 1
    assert first["datasets"][0]["inserted"] == 1
    assert first["derived"]["kinematics"] == {"GERD": [CURRENT_MONTH]}
    assert second["datasets"][0]["status"] == "SKIPPED_UNCHANGED"
    assert second["derived"]["kinematics"] == {}


def test_source_failure_does_not_corrupt_independent_dataset_and_resume_retries_only_failure(
    update_db, tmp_path, monkeypatch
):
    conn, database = update_db
    conn.close()
    (tmp_path / "data").mkdir(exist_ok=True)
    (tmp_path / "outputs").mkdir(exist_ok=True)

    registry = load_update_registry(ROOT / "config" / "update_registry.yaml")
    base = next(
        item for item in registry.datasets if item.dataset_id == "hydroweb_altimetry"
    )
    retry_once = {
        **base.config,
        "retry_policy": {"max_attempts": 1, "backoff_seconds": 0},
    }
    failed_definition = DatasetDefinition("failed_source", retry_once)
    healthy_definition = DatasetDefinition("healthy_source", retry_once)
    registry = replace(
        registry,
        datasets=(failed_definition, healthy_definition),
    )

    class FailedAdapter:
        def check(self, conn):
            del conn
            raise SourceUnavailableError("simulated provider outage")

    class HealthyAdapter:
        def __init__(self, dataset_id):
            self.dataset_id = dataset_id

        def check(self, conn):
            del conn
            return SourceCheck(
                self.dataset_id,
                "2026-07-30T00:00:00Z",
                "2026-07-01",
                "2026-07-01",
                [],
                1,
            )

    monkeypatch.setattr(
        orchestrator_module,
        "build_adapter",
        lambda definition, context: (
            FailedAdapter()
            if definition.dataset_id == "failed_source"
            else HealthyAdapter(definition.dataset_id)
        ),
    )
    orchestrator = DailyUpdateOrchestrator(
        root=tmp_path,
        database=database,
        registry=registry,
        python=".venv/bin/python",
        git_commit="abc",
        scheduler="pytest",
    )
    first = orchestrator.run()
    assert first["status"] == "PARTIAL_FAILURE"
    assert first["publication"]["publication_status"] == "PUBLISHED_PARTIAL"

    monkeypatch.setattr(
        orchestrator_module,
        "build_adapter",
        lambda definition, context: HealthyAdapter(definition.dataset_id),
    )
    resumed = orchestrator.run(resume_run_id=first["daily_run_id"])
    assert resumed["status"] == "SUCCESS"
    assert resumed["publication"]["publication_status"] == "PUBLISHED"
    assert any(
        item["status"] == "RESUME_SKIPPED_COMPLETED"
        and item["dataset_id"] == "healthy_source"
        for item in resumed["datasets"]
    )
    with sqlite3.connect(database) as verification:
        attempts = verification.execute(
            """SELECT dataset_id,attempt,status FROM dataset_update_run
               ORDER BY dataset_id"""
        ).fetchall()
        assert attempts == [
            ("failed_source", 2, "SKIPPED_UNCHANGED"),
            ("healthy_source", 1, "SKIPPED_UNCHANGED"),
        ]
        assert verification.execute(
            "SELECT COUNT(*) FROM altimetry_readings"
        ).fetchone()[0] == 0
