"""Focused contracts for the independent Northern Lakes domain."""
from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest
import yaml

import core.analytics.lakes.processor as lake_processor
import core.api.lakes as lakes_api
from core.analytics.lakes.boundary import record_visual_qc, validate_materialized_boundary
from core.analytics.lakes.comparisons import build_monthly_comparisons, build_seasonal_matrix
from core.analytics.lakes.indices import (
    awei_nsh,
    classify_above,
    fai,
    mndwi,
    ndci,
    ndvi,
    water_mask_area_km2,
)
from core.lakes.config import load_lake_zones, load_lakes
from core.lakes.repository import LakeRepository, sync_configuration
from core.lakes.service import LakeService
from core.update import store as update_store
from core.update.adapters import LakeEarthEngineAdapter, UpdateContext
from core.update.models import SourceCheck, SourceItem
from core.update.registry import DatasetDefinition, load_update_registry

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = ROOT / "core" / "db" / "schema.sql"
HTML = ROOT / "core" / "api" / "static" / "northern_lakes.html"


@pytest.fixture
def lake_database(tmp_path):
    database = tmp_path / "lakes.sqlite"
    with sqlite3.connect(database) as conn:
        conn.row_factory = sqlite3.Row
        conn.executescript(SCHEMA.read_text(encoding="utf-8"))
        sync_configuration(conn, load_lakes(), load_lake_zones())
        conn.commit()
    return database


def _observation(value=500.0, *, time="2026-07-01", source_version="v1"):
    return {
        "lake_id": "manzala",
        "zone_id": "WHOLE_LAKE",
        "variable": "open_water_area_km2",
        "value": value,
        "unit": "km2",
        "observation_time": time,
        "source_dataset": "sentinel2",
        "source_class": "SATELLITE_RETRIEVAL",
        "source_scene_ids_json": '["S2_TEST"]',
        "product_version": source_version,
        "processing_method": "approved-test-method",
        "processing_version": "lake-test-v1",
        "valid_fraction": 0.8,
        "uncertainty": None,
        "quality_state": "VALID",
        "period_status": "PRELIMINARY",
        "processing_time": "2026-07-03T00:00:00Z",
    }


def test_manzala_configuration_has_staged_spatial_governance():
    lakes = load_lakes()
    assert [lake.lake_id for lake in lakes] == ["manzala"]
    manzala = lakes[0]
    assert manzala.asset_type == "coastal_lagoon"
    assert manzala.geometry.query_aoi_status == "QUERY_AOI_ONLY"
    assert manzala.geometry.provisional_status == "AUTHORIZED_FOR_MVP_DEVELOPMENT"
    assert manzala.geometry.authoritative_status == "PENDING_EXTERNAL_APPROVAL"
    assert manzala.analysis["whole_lake_mvp_status"] == "AUTHORIZED"
    assert manzala.processing_ready is manzala.geometry.provisional_available
    assert manzala.daily_processing_enabled is manzala.processing_ready
    assert manzala.update["production_activation_status"] == "DAILY_INCREMENTAL_ENABLED"
    activation = manzala.update["production_activation"]
    assert activation == {
        "status": "DAILY_INCREMENTAL_ENABLED",
        "cutover_date": date(2026, 8, 1),
        "process_pre_cutover_backlog": False,
    }
    deactivated = replace(
        manzala,
        update={
            **manzala.update,
            "production_activation_status": "CONTROLLED_PILOT_PENDING",
            "production_activation": {
                **activation,
                "status": "CONTROLLED_PILOT_PENDING",
            },
        },
    )
    assert deactivated.daily_processing_enabled is False
    assert "authoritative_manzala_boundary" in manzala.scientific_decisions_required


def test_manzala_historical_monthly_policy_starts_with_landsat_in_1984():
    manzala = load_lakes()[0]
    policy = manzala.update["historical_monthly"]

    assert manzala.monitoring_start["landsat"] == "1984-03-16"
    assert policy == {
        "start_month": "1984-03",
        "end_policy": "CURRENT_MONTH",
        "primary_source": "LANDSAT_COLLECTION_2_LEVEL_2",
        "current_month_fallback_source": "COPERNICUS/S2_SR_HARMONIZED",
        "selection_method": "BEST_AVAILABLE_VALID_OBSERVATION_BY_MONTH",
        "gap_policy": "EXPLICIT_NULL_NO_INTERPOLATION",
        "materialize_historical_rasters": False,
    }


def test_manzala_sentinel2_history_starts_in_2015_with_separate_level_provenance():
    manzala = load_lakes()[0]
    policy = manzala.update["historical_sentinel2_monthly"]

    assert manzala.monitoring_start["sentinel2"] == "2015-06-27"
    assert policy["start_month"] == "2015-06"
    assert policy["early_source"] == "COPERNICUS/S2_HARMONIZED"
    assert policy["early_source_level"] == "L1C_TOA"
    assert policy["early_source_end_month"] == "2017-03"
    assert policy["primary_source"] == "COPERNICUS/S2_SR_HARMONIZED"
    assert policy["primary_source_level"] == "L2A_SURFACE_REFLECTANCE"
    assert policy["output_variables"] == ["ndci", "aquatic_vegetation_candidate_area_km2"]
    assert policy["gap_policy"] == "EXPLICIT_NULL_NO_INTERPOLATION"


def test_sentinel2_monthly_source_switch_preserves_product_level_provenance():
    assert lake_processor._sentinel2_collection_spec("2015-06") == (
        "COPERNICUS/S2_HARMONIZED",
        "L1C_TOA",
    )
    assert lake_processor._sentinel2_collection_spec("2017-03") == (
        "COPERNICUS/S2_HARMONIZED",
        "L1C_TOA",
    )
    assert lake_processor._sentinel2_collection_spec("2017-04") == (
        "COPERNICUS/S2_SR_HARMONIZED",
        "L2A_SURFACE_REFLECTANCE",
    )


def test_manzala_jrc_is_static_reference_not_current_observation():
    lake = load_lakes()[0]
    assert lake.datasets["jrc"]["source_class"] == "STATIC_REFERENCE"
    assert lake.datasets["jrc"]["current_observation_use"] is False
    definition = next(
        item
        for item in load_update_registry(ROOT / "config" / "update_registry.yaml").datasets
        if item.dataset_id == "lake_jrc_reference"
    )
    assert definition.config["source_class"] == "STATIC_REFERENCE"


def _cutover_test_item(record_key: str, source_time: str, change_kind: str) -> SourceItem:
    return SourceItem(
        record_key=record_key,
        source_version="provider-v1",
        source_time=source_time,
        input_hash=f"hash-{record_key}",
        scope_key="manzala",
        metadata={"image_id": record_key, "acquisition_time": source_time},
        change_kind=change_kind,
    )


def _cutover_test_plan(item: SourceItem, classification: str) -> dict:
    return {
        "dataset_id": "lake_sentinel1_water_extent",
        "lake_id": "manzala",
        "source_scene_id": item.record_key,
        "source_record_id": item.record_key,
        "acquisition_time": item.source_time,
        "classification": classification,
        "execution_classification": "PROCESS",
    }


def test_manzala_cutover_retains_backlog_and_executes_only_post_cutover(tmp_path):
    definition = next(
        item
        for item in load_update_registry(ROOT / "config" / "update_registry.yaml").datasets
        if item.dataset_id == "lake_sentinel1_water_extent"
    )
    adapter = LakeEarthEngineAdapter(
        definition,
        UpdateContext(ROOT, tmp_path / "unused.sqlite", "test", "abc", sys.executable),
    )
    june = _cutover_test_item("S1_JUNE", "2026-06-20T00:00:00Z", "new")
    august_new = _cutover_test_item("S1_AUG_NEW", "2026-08-02T00:00:00Z", "new")
    august_revised = _cutover_test_item(
        "S1_AUG_REVISED", "2026-08-03T00:00:00Z", "revised"
    )
    july_completed = _cutover_test_item(
        "S1_JULY_COMPLETED", "2026-07-20T00:00:00Z", "new"
    )
    check = SourceCheck(
        definition.dataset_id,
        "now",
        august_revised.source_time,
        july_completed.source_time,
        [june, august_new, august_revised],
        unchanged_count=1,
        identity_plan=[
            _cutover_test_plan(june, "NEW"),
            _cutover_test_plan(august_new, "NEW"),
            _cutover_test_plan(august_revised, "REVISED"),
            {
                **_cutover_test_plan(july_completed, "UNCHANGED"),
                "execution_classification": "UNCHANGED",
            },
        ],
    )

    result = adapter._apply_production_cutover(check, static=False)

    assert [item.record_key for item in result.items] == ["S1_AUG_NEW", "S1_AUG_REVISED"]
    assert result.new_count == 1
    assert result.revised_count == 1
    assert result.new_after_cutover_count == 1
    assert result.revised_after_cutover_count == 1
    assert result.backlog_pending_count == 1
    assert result.unchanged_count == 1
    assert result.identity_plan[0]["classification"] == "NEW"
    assert result.identity_plan[0]["execution_classification"] == "BACKLOG_PENDING"
    assert result.identity_plan[3]["execution_classification"] == "UNCHANGED"


def test_explicit_bounded_backfill_makes_pre_cutover_identity_actionable(tmp_path):
    definition = next(
        item
        for item in load_update_registry(ROOT / "config" / "update_registry.yaml").datasets
        if item.dataset_id == "lake_sentinel1_water_extent"
    )
    adapter = LakeEarthEngineAdapter(
        definition,
        UpdateContext(
            ROOT,
            tmp_path / "unused.sqlite",
            "test",
            "abc",
            sys.executable,
            from_date="2026-06-01",
            to_date="2026-06-30",
            include_backlog=True,
        ),
    )
    june = _cutover_test_item("S1_JUNE", "2026-06-20T00:00:00Z", "new")
    check = SourceCheck(
        definition.dataset_id,
        "now",
        june.source_time,
        None,
        [june],
        identity_plan=[_cutover_test_plan(june, "NEW")],
    )

    result = adapter._apply_production_cutover(check, static=False)

    assert result.items == [june]
    assert result.backlog_pending_count == 0
    assert result.identity_plan[0]["execution_classification"] == "PROCESS"
    assert result.identity_plan[0]["execution_reason"] == "EXPLICIT_BOUNDED_BACKFILL"


def test_static_jrc_version_change_is_not_filtered_by_observational_cutover(tmp_path):
    definition = next(
        item
        for item in load_update_registry(ROOT / "config" / "update_registry.yaml").datasets
        if item.dataset_id == "lake_jrc_reference"
    )
    adapter = LakeEarthEngineAdapter(
        definition,
        UpdateContext(ROOT, tmp_path / "unused.sqlite", "test", "abc", sys.executable),
    )
    jrc = _cutover_test_item("JRC_GSW1_4", "2021-09-16T00:00:00Z", "revised")
    check = SourceCheck(
        definition.dataset_id,
        "now",
        jrc.source_time,
        None,
        [jrc],
        identity_plan=[
            {
                **_cutover_test_plan(jrc, "REVISED"),
                "dataset_id": definition.dataset_id,
            }
        ],
    )

    result = adapter._apply_production_cutover(check, static=True)

    assert result.items == [jrc]
    assert result.backlog_pending_count == 0
    assert result.identity_plan[0]["execution_classification"] == "PROCESS"
    assert result.identity_plan[0]["execution_reason"] == "STATIC_REFERENCE_VERSION_CHANGE"


def test_literature_extent_is_explicitly_prohibited_for_analysis():
    document = yaml.safe_load((ROOT / "config" / "northern_lakes.yaml").read_text())
    extent = document["lakes"][0]["geometry"]["query_aoi"]
    assert extent["status"] == "QUERY_AOI_ONLY"
    assert extent["analytical_area_use"] == "PROHIBITED"
    assert extent["doi"] == "10.1038/s41598-026-45115-x"


def test_query_aoi_cannot_be_authorized_for_area_analysis(tmp_path):
    document = yaml.safe_load((ROOT / "config" / "northern_lakes.yaml").read_text())
    document["lakes"][0]["geometry"]["query_aoi"]["analytical_area_use"] = "AUTHORIZED"
    path = tmp_path / "lakes.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    with pytest.raises(ValueError, match="must be prohibited"):
        load_lakes(path, root=tmp_path)


def test_boundary_generation_is_pending_without_fabricated_outputs(tmp_path):
    document = yaml.safe_load((ROOT / "config" / "northern_lakes.yaml").read_text())
    path = tmp_path / "lakes.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")

    report = validate_materialized_boundary(load_lakes(path, root=tmp_path)[0])

    assert report["status"] == "PENDING_GENERATION"
    assert report["missing"]


def test_provisional_boundary_method_and_dates_are_configuration_driven():
    lake = load_lakes()[0]
    geometry = lake.geometry
    assert geometry.provisional_method_id == "MANZALA_MULTIYEAR_WATER_WETLAND_ENVELOPE_V1"
    assert geometry.approved_geometry_checksum == (
        "305d077daaf20d5f1c8418c926ab14aeb04be6c3d1a402af5599073aaeb5b701"
    )
    assert geometry.baseline_start == "2017-01-01"
    assert geometry.baseline_end == "2025-12-31"
    assert len(geometry.input_datasets) >= 4
    assert "official lake area" in geometry.not_approved_for


def test_visual_qc_cannot_be_activated_without_multi_season_evidence():
    with pytest.raises(ValueError, match="at least four"):
        record_visual_qc(
            load_lakes()[0],
            {
                "reviewer": "test",
                "reviewed_at": "2026-08-03T00:00:00Z",
                "status": "PASSED",
                "scenes": [],
                "published_map_comparison": "reviewed",
            },
        )


def test_no_monitoring_zones_are_invented():
    zones = load_lake_zones()
    assert zones == {"manzala": ()}


def test_spectral_indices_preserve_missing_and_zero_denominators():
    assert ndci(0.3, 0.1) == pytest.approx(0.5)
    assert mndwi(0.4, 0.2) == pytest.approx(1 / 3)
    assert ndvi(0.5, 0.1) == pytest.approx(2 / 3)
    assert ndci(None, 0.1) is None
    assert mndwi(0.0, 0.0) is None


def test_fai_and_awei_are_proxies_not_concentrations():
    assert fai(0.1, 0.2, 0.3) is not None
    assert awei_nsh(0.4, 0.1, 0.2, 0.05) == pytest.approx(1.0125)
    assert "proxy" in ndci.__doc__.lower()


def test_classification_requires_an_explicit_threshold():
    with pytest.raises(ValueError, match="SCIENTIFIC_DECISION_REQUIRED"):
        classify_above(0.2, threshold=None)
    assert classify_above(0.2, threshold=0.1) is True


def test_water_mask_area_excludes_invalid_pixels_without_filling():
    result = water_mask_area_km2(
        [True, False, None, True], pixel_area_m2=100.0, valid_mask=[True, True, False, True]
    )
    assert result == {
        "water_area_km2": 0.0002,
        "valid_fraction": 0.75,
        "valid_pixel_count": 3,
        "water_pixel_count": 2,
    }


def test_monthly_comparisons_use_exact_calendar_references():
    rows = [
        {"observation_time": "2025-07-01", "value": 480.0},
        {"observation_time": "2026-06-01", "value": 490.0},
        {"observation_time": "2026-07-01", "value": 500.0},
    ]
    result = build_monthly_comparisons(rows, minimum_reference_years=1)
    assert result["comparisons"]["previous_month"]["absolute_change"] == 10.0
    assert result["comparisons"]["same_month_last_year"]["absolute_change"] == 20.0


def test_unapproved_reference_minimum_blocks_comparison_claim():
    result = build_monthly_comparisons(
        [{"observation_time": "2026-07-01", "value": 500.0}],
        minimum_reference_years=None,
    )
    assert result["status"] == "SCIENTIFIC_DECISION_REQUIRED"


def test_five_year_reference_is_labelled_partial():
    rows = [
        {"observation_time": "2024-07-01", "value": 480.0},
        {"observation_time": "2025-07-01", "value": 490.0},
        {"observation_time": "2026-07-01", "value": 500.0},
    ]
    result = build_monthly_comparisons(rows, minimum_reference_years=3)
    five = result["comparisons"]["previous_five_same_months"]
    assert five["status"] == "PARTIAL_REFERENCE_PERIOD"
    assert five["observation_count"] == 2


def test_seasonal_matrix_preserves_gaps_and_marks_latest_year():
    result = build_seasonal_matrix(
        [
            {"observation_time": "2025-01-01", "value": 1.0},
            {"observation_time": "2026-03-01", "value": 3.0},
        ]
    )
    assert result["series"][0]["values"][1] is None
    assert result["series"][-1]["is_latest_year"] is True
    assert result["series"][-1]["values"][2] == 3.0


def test_configuration_projection_is_idempotent(lake_database):
    processing_ready = load_lakes()[0].processing_ready
    with sqlite3.connect(lake_database) as conn:
        conn.row_factory = sqlite3.Row
        first = sync_configuration(conn, load_lakes(), load_lake_zones())
        second = sync_configuration(conn, load_lakes(), load_lake_zones())
        conn.commit()
        assert first["lakes"] == second["lakes"] == 1
        assert conn.execute("SELECT COUNT(*) FROM lake").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM lake_geometry").fetchone()[0] == int(processing_ready)
        row = conn.execute(
            "SELECT mvp_processing_status,boundary_status FROM lake WHERE lake_id='manzala'"
        ).fetchone()
        expected_mvp_status = "MVP_READY" if processing_ready else "MVP_BOUNDARY_PENDING"
        assert tuple(row) == (expected_mvp_status, "SCIENTIFIC_DECISION_REQUIRED")


def test_provisional_governance_schema_and_empty_field_template(lake_database):
    with sqlite3.connect(lake_database) as conn:
        tables = {
            row[0] for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        observation_columns = {
            row[1] for row in conn.execute("PRAGMA table_info(lake_observation)")
        }
    assert {"lake_drain_outlet_feature", "lake_research_indicator"} <= tables
    assert {
        "geometry_role", "geometry_version", "geometry_checksum",
        "calibration_status", "operational_status",
    } <= observation_columns
    template = ROOT / "data" / "lakes" / "manzala" / "templates" / "field_samples_import_template.csv"
    lines = template.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert "detection_limit" in lines[0]


def test_observation_rerun_is_noop_and_revision_preserves_old_value(lake_database):
    repository = LakeRepository(lake_database)
    with repository.connect() as conn:
        first = repository.upsert_observation(conn, _observation())
        duplicate = repository.upsert_observation(conn, _observation())
        revised = repository.upsert_observation(conn, _observation(505.0))
        conn.commit()
        rows = conn.execute(
            "SELECT value,is_current,revision_state FROM lake_observation ORDER BY observation_id"
        ).fetchall()
    assert first[0] == "INSERTED"
    assert duplicate[0] == "SKIPPED_UNCHANGED"
    assert revised[0] == "REVISED"
    assert [tuple(row) for row in rows] == [
        (500.0, 0, "SUPERSEDED"),
        (505.0, 1, "ACTIVE"),
    ]


def test_raster_registry_is_idempotent_and_tile_renderer_is_bounded(lake_database, tmp_path):
    import mercantile
    import numpy as np
    import rasterio
    from rasterio.transform import from_bounds

    raster = tmp_path / "water.tif"
    with rasterio.open(
        raster,
        "w",
        driver="GTiff",
        width=10,
        height=10,
        count=1,
        dtype="uint8",
        crs="EPSG:4326",
        transform=from_bounds(31.9, 31.15, 32.1, 31.35, 10, 10),
        nodata=255,
    ) as dataset:
        dataset.write(np.ones((1, 10, 10), dtype="uint8"))
    record = {
        "lake_id": "manzala",
        "zone_id": "WHOLE_LAKE",
        "layer_id": "sentinel2_water_mndwi",
        "period_start": "2026-07-01",
        "source_dataset": "sentinel2",
        "source_class": "SATELLITE_RETRIEVAL",
        "source_scene_ids_json": '["S2_TEST"]',
        "geometry_role": "PROVISIONAL_MONITORING_BOUNDARY",
        "geometry_version": "v1",
        "geometry_checksum": "abc",
        "product_version": "v1",
        "processing_method": "test",
        "processing_version": "test-v1",
        "dependency_hash": "dep",
        "asset_uri": str(raster),
        "checksum": "raster-checksum",
        "status": "PROVISIONAL",
    }
    repository = LakeRepository(lake_database)
    with repository.connect() as conn:
        first = repository.upsert_raster_asset(conn, record)
        second = repository.upsert_raster_asset(conn, record)
        conn.commit()
    assert first[0] == "INSERTED"
    assert second[0] == "SKIPPED_UNCHANGED"
    tile = mercantile.tile(32.0, 31.25, 9)
    png = lakes_api._render_lake_tile(raster, record["layer_id"], tile.z, tile.x, tile.y)
    assert png.startswith(b"\x89PNG\r\n\x1a\n")


def test_service_reports_no_data_as_null_not_zero(lake_database):
    summary = LakeService(lake_database).summary("manzala")
    assert summary["data_status"] == "NO_OPERATIONAL_OBSERVATIONS"
    assert summary["latest_observation_date"] is None
    assert summary["metrics"] == {}


def test_api_exposes_no_data_and_unavailable_salinity(lake_database, monkeypatch):
    monkeypatch.setattr(lakes_api, "DB_PATH", lake_database)
    summary = lakes_api.lake_summary("manzala")
    quality = lakes_api.lake_water_quality("manzala", "WHOLE_LAKE")
    expected_processing_status = "MVP_READY" if load_lakes()[0].processing_ready else "MVP_BOUNDARY_PENDING"
    assert summary["processing_status"] == expected_processing_status
    assert summary["whole_lake_mvp_status"] == "AUTHORIZED"
    assert quality["status"] == "NO_DATA"
    assert quality["calibration_status"] == "NOT_FIELD_CALIBRATED"
    assert summary["calibration"]["salinity_operational_product"] == "DISABLED"
    zones = lakes_api.lake_zones("manzala")
    assert zones["status"] == "WHOLE_LAKE_ONLY"
    assert zones["zones"][0]["zone_id"] == "WHOLE_LAKE"
    drains = lakes_api.lake_drains_outlets("manzala")
    assert drains["status"] == "SCHEMA_READY_DATA_PENDING"
    assert drains["operational_analytics"] == "DISABLED"


def test_lake_scene_adapter_uses_query_aoi_and_honors_enabled_publication_gate(tmp_path):
    definition = DatasetDefinition(
        "lake-test",
        {
            "version": "v1",
            "collections": ["COPERNICUS/S2_SR_HARMONIZED"],
            "aoi_scope": "lake",
            "lakes": ["manzala"],
        },
    )
    context = UpdateContext(
        root=ROOT,
        database=tmp_path / "unused.sqlite",
        daily_run_id="test",
        git_commit="abc",
        python="python",
    )
    adapter = LakeEarthEngineAdapter(definition, context)
    assert adapter._lake_bboxes() == {
        "manzala": [31.795889, 31.117556, 32.243056, 31.39825]
    }
    expected = [] if load_lakes()[0].processing_ready else ["manzala"]
    assert adapter._blocked() == expected


def test_lake_scene_adapter_accepts_case_normalized_lake_filter(tmp_path):
    definition = DatasetDefinition(
        "lake-test",
        {
            "version": "v1",
            "collections": ["COPERNICUS/S2_SR_HARMONIZED"],
            "aoi_scope": "lake",
            "lakes": ["manzala"],
        },
    )
    adapter = LakeEarthEngineAdapter(
        definition,
        UpdateContext(
            root=ROOT,
            database=tmp_path / "unused.sqlite",
            daily_run_id="test",
            git_commit="abc",
            python="python",
            reservoir_ids={"MANZALA"},
        ),
    )
    assert "manzala" in adapter._lake_bboxes()


def test_daily_registry_contains_incremental_lake_sources():
    registry = load_update_registry(ROOT / "config" / "update_registry.yaml")
    definitions = {item.dataset_id: item for item in registry.datasets}
    expected = {
        "northern_lakes_configuration",
        "lake_sentinel1_water_extent",
        "lake_sentinel2_condition",
        "lake_landsat_history_thermal",
        "lake_era5_context",
        "lake_imerg_rainfall",
        "lake_jrc_reference",
    }
    assert expected <= definitions.keys()
    for dataset_id in expected - {"northern_lakes_configuration"}:
        definition = definitions[dataset_id]
        assert definition.ingestion_adapter == "lake_earth_engine"
        assert definition.aoi_scope == "lake"
        assert definition.revision_policy.startswith("supersede") or "invalidates" in definition.revision_policy
        assert "{source_input_hash}" in definition.command


def _install_fake_month_processor(monkeypatch, tmp_path):
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin

    calls = {"analysis": 0, "download": 0}
    metadata = {"geometry_checksum": "approved-boundary-checksum"}
    source_identities = [{
        "scene_id": "S2_TEST_SCENE",
        "system_id": "COPERNICUS/S2_SR_HARMONIZED/S2_TEST_SCENE",
        "system_time_start": 1782864000000,
        "system_version": 1,
    }]
    monkeypatch.setattr(
        lake_processor,
        "_boundary_context",
        lambda lake: (object(), object(), metadata),
    )
    monkeypatch.setattr(
        lake_processor,
        "_discover_source_inputs",
        lambda ee, region, dataset, month: (["S2_TEST_SCENE"], source_identities),
    )

    def fake_sentinel2(lake, ee, region, boundary_metadata, month, daily_run_id):
        calls["analysis"] += 1
        observation = lake_processor._observation(
            lake,
            boundary_metadata,
            month=month,
            variable="open_water_area_km2",
            value=500.0,
            unit="km2",
            source_dataset="COPERNICUS/S2_SR_HARMONIZED",
            source_class="SATELLITE_RETRIEVAL",
            scene_ids=["S2_TEST_SCENE"],
            method="S2_MNDWI_AWEI_PROVISIONAL_V1",
            processing_version=lake_processor.PROCESSING_VERSIONS["sentinel2"],
            valid_fraction=0.9,
            daily_run_id=daily_run_id,
        )
        return [observation], {"sentinel2_water_mndwi": object()}, ["S2_TEST_SCENE"]

    def write_binary_raster(output):
        output.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(
            output,
            "w",
            driver="GTiff",
            width=2,
            height=2,
            count=1,
            dtype="uint8",
            crs="EPSG:32636",
            transform=from_origin(400000, 3460000, 20, 20),
            nodata=255,
        ) as dataset:
            dataset.write(np.array([[[0, 1], [0, 1]]], dtype="uint8"))
            dataset.set_band_description(1, "water")

    def fake_download(image, *, region, output, scale):
        calls["download"] += 1
        write_binary_raster(output)

    def fake_drive(*args, **kwargs):
        calls["download"] += 1
        write_binary_raster(kwargs["provider_output"])
        lake_processor.normalize_raster_to_cog(
            kwargs["provider_output"],
            kwargs["output"],
            nodata=255,
            expected_bands=("water",),
            embedded_nodata=255,
        )
        kwargs["manifest"].update(
            "VALIDATED",
            local_sha256=lake_processor._sha256_file(kwargs["output"]),
        )
        return dict(kwargs["manifest"].data)

    monkeypatch.setattr(lake_processor, "_sentinel2", fake_sentinel2)
    monkeypatch.setattr(lake_processor, "_prepare_transport_image", lambda ee, image, contract: image)
    monkeypatch.setattr(lake_processor, "_download_geotiff", fake_download)
    monkeypatch.setattr(lake_processor, "transfer_large_raster_via_drive", fake_drive)
    return calls


def test_month_processor_skips_completed_unchanged_dependency_before_analysis(
    lake_database, tmp_path, monkeypatch
):
    calls = _install_fake_month_processor(monkeypatch, tmp_path)
    lake = load_lakes()[0]
    first = lake_processor.process_month(
        lake,
        dataset="sentinel2",
        month="2026-07",
        database=lake_database,
        daily_run_id=None,
        upstream_input_hash="daily-source-set-v1",
    )
    second = lake_processor.process_month(
        lake,
        dataset="sentinel2",
        month="2026-07",
        database=lake_database,
        daily_run_id=None,
        upstream_input_hash="daily-source-set-v1",
    )

    assert first["status"] == "COMPLETED"
    assert first["inserted"] == 2
    assert second["status"] == "SKIPPED_UNCHANGED"
    assert second["inserted"] == second["revised"] == second["outputs_recomputed"] == 0
    assert calls == {"analysis": 1, "download": 1}


def test_month_processor_scalar_only_mode_publishes_observation_without_raster(
    lake_database, tmp_path, monkeypatch
):
    calls = _install_fake_month_processor(monkeypatch, tmp_path)
    result = lake_processor.process_month(
        load_lakes()[0],
        dataset="sentinel2",
        month="2026-07",
        database=lake_database,
        daily_run_id=None,
        upstream_input_hash="scalar-only-source-set",
        materialize_rasters=False,
    )

    assert result["status"] == "COMPLETED"
    assert result["materialize_rasters"] is False
    assert result["inserted"] == 1
    assert result["rasters"] == 0
    assert calls == {"analysis": 1, "download": 0}


def test_landsat_month_below_approved_coverage_is_an_explicit_null_gap(monkeypatch):
    class FakeValue:
        @staticmethod
        def getInfo():
            return ["LANDSAT_TEST_SCENE"]

    class FakeImage:
        def clip(self, _region):
            return self

        def select(self, _band):
            return self

    class FakeCollection:
        def map(self, _function):
            return self

        def merge(self, _other):
            return self

        def aggregate_array(self, _property):
            return FakeValue()

        def median(self):
            return FakeImage()

    collection = FakeCollection()
    monkeypatch.setattr(
        lake_processor,
        "_landsat_collections",
        lambda ee, region, start, end: (collection, collection),
    )
    monkeypatch.setattr(lake_processor, "_coverage", lambda *args: 0.19)

    observations, rasters, scene_ids = lake_processor._landsat(
        load_lakes()[0],
        object(),
        object(),
        {"geometry_checksum": "test-boundary"},
        "2025-01",
        None,
    )

    assert scene_ids == ["LANDSAT_TEST_SCENE"]
    assert rasters == {}
    assert {row["variable"] for row in observations} == {
        "landsat_open_water_area_km2",
        "wst_mean_c",
    }
    assert all(row["value"] is None for row in observations)
    assert all(row["quality_state"] == "INSUFFICIENT_VALID_COVERAGE" for row in observations)
    assert all(row["period_status"] == "NO_VALID_OBSERVATION" for row in observations)


def test_sentinel2_month_below_approved_coverage_nulls_all_condition_variables(monkeypatch):
    class FakeValue:
        @staticmethod
        def getInfo():
            return ["S2_TEST_SCENE"]

    class FakeImage:
        def clip(self, _region):
            return self

        def select(self, _band):
            return self

    class FakeCollection:
        def filterBounds(self, _region):
            return self

        def filterDate(self, _start, _end):
            return self

        def map(self, _function):
            return self

        def aggregate_array(self, _property):
            return FakeValue()

        def median(self):
            return FakeImage()

    class FakeEE:
        @staticmethod
        def ImageCollection(_collection_id):
            return FakeCollection()

    monkeypatch.setattr(lake_processor, "_coverage", lambda *args: 0.19)

    observations, rasters, scene_ids = lake_processor._sentinel2(
        load_lakes()[0],
        FakeEE(),
        object(),
        {"geometry_checksum": "test-boundary"},
        "2025-01",
        None,
    )

    assert scene_ids == ["S2_TEST_SCENE"]
    assert rasters == {}
    assert {row["variable"] for row in observations} == {
        "open_water_area_km2",
        "ndci",
        "fai",
        "turbidity_proxy",
        "aquatic_vegetation_candidate_area_km2",
    }
    assert all(row["value"] is None for row in observations)
    assert all(row["quality_state"] == "INSUFFICIENT_VALID_COVERAGE" for row in observations)
    assert all(row["period_status"] == "NO_VALID_OBSERVATION" for row in observations)


def test_best_available_monthly_water_series_prefers_valid_sentinel2_then_landsat(
    lake_database,
):
    repository = LakeRepository(lake_database)
    with repository.connect() as conn:
        conn.execute("BEGIN")
        for month, sentinel_value, landsat_value in (
            ("2025-01", None, 490.0),
            ("2025-02", 505.0, 495.0),
        ):
            repository.upsert_observation(conn, {
                **_observation(value=sentinel_value, time=f"{month}-01"),
                "quality_state": "VALID" if sentinel_value is not None else "INSUFFICIENT_VALID_COVERAGE",
                "period_status": "FINAL" if sentinel_value is not None else "NO_VALID_OBSERVATION",
            })
            repository.upsert_observation(conn, {
                **_observation(value=landsat_value, time=f"{month}-01"),
                "variable": "landsat_open_water_area_km2",
                "source_dataset": "LANDSAT_COLLECTION_2_LEVEL_2",
                "processing_version": lake_processor.PROCESSING_VERSIONS["landsat"],
            })
        conn.commit()

    rows = repository.timeseries("manzala", "open_water_area_km2")

    assert [(row["observation_time"][:7], row["value"]) for row in rows] == [
        ("2025-01", 490.0),
        ("2025-02", 505.0),
    ]
    assert rows[0]["native_variable"] == "landsat_open_water_area_km2"
    assert rows[0]["source_dataset"] == "LANDSAT_COLLECTION_2_LEVEL_2"
    assert rows[1]["native_variable"] == "open_water_area_km2"
    assert rows[1]["source_dataset"] == "sentinel2"
    assert {row["selection_method"] for row in rows} == {
        "BEST_AVAILABLE_VALID_OBSERVATION_BY_MONTH"
    }

    payload = LakeService(lake_database).timeseries(
        "manzala", "open_water_area_km2", "WHOLE_LAKE"
    )
    assert payload["coverage"]["start_month"] == "1984-03"
    assert payload["coverage"]["observed_months"] == 2
    assert payload["coverage"]["valid_months"] == 2
    assert payload["coverage"]["gap_policy"] == "EXPLICIT_NULL_NO_INTERPOLATION"
    assert payload["series"][0]["is_gap"] is True
    assert next(
        row for row in payload["series"] if row["observation_time"].startswith("2025-01")
    )["is_gap"] is False

    ndci_payload = LakeService(lake_database).timeseries("manzala", "ndci", "WHOLE_LAKE")
    assert ndci_payload["coverage"]["start_month"] == "2015-06"
    assert ndci_payload["coverage"]["gap_policy"] == "EXPLICIT_NULL_NO_INTERPOLATION"


def test_month_processor_recomputes_changed_upstream_dependency(
    lake_database, tmp_path, monkeypatch
):
    calls = _install_fake_month_processor(monkeypatch, tmp_path)
    lake = load_lakes()[0]
    common = {
        "dataset": "sentinel2",
        "month": "2026-07",
        "database": lake_database,
        "daily_run_id": None,
    }
    first = lake_processor.process_month(lake, **common, upstream_input_hash="daily-source-set-v1")
    revised = lake_processor.process_month(lake, **common, upstream_input_hash="daily-source-set-v2")

    assert first["status"] == revised["status"] == "COMPLETED"
    assert revised["revised"] == 2
    assert calls == {"analysis": 2, "download": 2}


def test_month_processor_rebuilds_missing_recorded_raster(
    lake_database, tmp_path, monkeypatch
):
    calls = _install_fake_month_processor(monkeypatch, tmp_path)
    lake = load_lakes()[0]
    options = {
        "dataset": "sentinel2",
        "month": "2026-07",
        "database": lake_database,
        "daily_run_id": None,
        "upstream_input_hash": "daily-source-set-v1",
    }
    lake_processor.process_month(lake, **options)
    with sqlite3.connect(lake_database) as conn:
        raster_path = Path(conn.execute(
            "SELECT asset_uri FROM lake_raster_asset WHERE is_current=1"
        ).fetchone()[0])
    raster_path.unlink()
    rebuilt = lake_processor.process_month(lake, **options)

    assert rebuilt["status"] == "COMPLETED"
    assert rebuilt["outputs_recomputed"] == 2
    assert raster_path.is_file()
    assert calls == {"analysis": 2, "download": 1}


def test_failed_large_transfer_publishes_no_partial_sentinel2_rows(
    lake_database, tmp_path, monkeypatch
):
    _install_fake_month_processor(monkeypatch, tmp_path)
    lake = load_lakes()[0]

    def fail_transfer(*args, **kwargs):
        raise RuntimeError("Earth Engine Drive export failed")

    monkeypatch.setattr(lake_processor, "_transfer_raster", fail_transfer)
    with pytest.raises(RuntimeError, match="Drive export failed"):
        lake_processor.process_month(
            lake,
            dataset="sentinel2",
            month="2026-07",
            database=lake_database,
            daily_run_id=None,
            upstream_input_hash="daily-source-set-v1",
        )

    with sqlite3.connect(lake_database) as conn:
        observations = conn.execute(
            "SELECT COUNT(*) FROM lake_observation WHERE source_dataset='COPERNICUS/S2_SR_HARMONIZED'"
        ).fetchone()[0]
        rasters = conn.execute(
            "SELECT COUNT(*) FROM lake_raster_asset WHERE processing_version=?",
            (lake_processor.PROCESSING_VERSIONS["sentinel2"],),
        ).fetchone()[0]
        run = conn.execute(
            "SELECT status,error FROM lake_processing_run WHERE dataset_id='sentinel2' AND period_start='2026-07'"
        ).fetchone()
    assert observations == rasters == 0
    assert run == ("FAILED", "Earth Engine Drive export failed")


def test_jrc_is_static_reference_and_repeated_run_skips_unchanged(
    lake_database, monkeypatch
):
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin

    lake = load_lakes()[0]
    metadata = {"geometry_checksum": lake.geometry.approved_geometry_checksum}
    calls = {"analysis": 0, "transfer": 0}
    monkeypatch.setattr(lake_processor, "_boundary_context", lambda lake: (object(), object(), metadata))
    monkeypatch.setattr(
        lake_processor,
        "_discover_source_inputs",
        lambda ee, region, dataset, month: (
            ["JRC/GSW1_4/GlobalSurfaceWater"],
            [{"scene_id": "JRC/GSW1_4/GlobalSurfaceWater", "system_version": "1.4"}],
        ),
    )

    def fake_jrc(*args):
        calls["analysis"] += 1
        return [], {
            "jrc_historical_water_occurrence": object(),
            "jrc_historical_water_envelope": object(),
        }, ["JRC/GSW1_4/GlobalSurfaceWater"]

    def fake_transfer(*args, output, layer_id, **kwargs):
        calls["transfer"] += 1
        output.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(
            output,
            "w",
            driver="GTiff",
            width=2,
            height=2,
            count=1,
            dtype="uint8",
            crs="EPSG:32636",
            transform=from_origin(400000, 3460000, 30, 30),
            nodata=255,
        ) as dataset:
            dataset.write(np.array([[0, 1], [100, 255]], dtype="uint8"), 1)
            dataset.set_band_description(1, layer_id)
        return {"status": "VALIDATED"}

    monkeypatch.setattr(lake_processor, "_jrc", fake_jrc)
    monkeypatch.setattr(lake_processor, "_transfer_raster", fake_transfer)
    options = {
        "dataset": "jrc",
        "month": "2026-07",
        "database": lake_database,
        "daily_run_id": None,
    }
    first = lake_processor.process_month(lake, **options)
    second = lake_processor.process_month(lake, **options)

    assert first["status"] == "COMPLETED"
    assert second["status"] == "SKIPPED_UNCHANGED"
    assert calls == {"analysis": 1, "transfer": 2}
    with sqlite3.connect(lake_database) as conn:
        assert conn.execute(
            "SELECT COUNT(*) FROM lake_observation WHERE processing_version=?",
            (lake_processor.PROCESSING_VERSIONS["jrc"],),
        ).fetchone()[0] == 0
        source_classes = {
            row[0]
            for row in conn.execute(
                "SELECT source_class FROM lake_raster_asset WHERE processing_version=?",
                (lake_processor.PROCESSING_VERSIONS["jrc"],),
            )
        }
        output = conn.execute(
            "SELECT output_json FROM lake_processing_run WHERE dataset_id='jrc'"
        ).fetchone()[0]
    assert source_classes == {"STATIC_REFERENCE"}
    assert '"source_observation_period_start": "1984-03-16"' in output
    assert '"source_observation_period_end": "2021-12-31"' in output


def test_imerg_empty_month_is_explicit_and_idempotent_without_publication(
    lake_database, monkeypatch
):
    lake = load_lakes()[0]
    metadata = {"geometry_checksum": lake.geometry.approved_geometry_checksum}
    monkeypatch.setattr(lake_processor, "_boundary_context", lambda lake: (object(), object(), metadata))
    monkeypatch.setattr(
        lake_processor,
        "_discover_source_inputs",
        lambda ee, region, dataset, month: ([], []),
    )
    options = {
        "dataset": "imerg",
        "month": "2026-07",
        "database": lake_database,
        "daily_run_id": None,
    }

    first = lake_processor.process_month(lake, **options)
    second = lake_processor.process_month(lake, **options)

    assert first["status"] == "UPSTREAM_DATA_NOT_AVAILABLE"
    assert second["status"] == "SKIPPED_UNCHANGED"
    assert second["source_status"] == "UPSTREAM_DATA_NOT_AVAILABLE"
    with sqlite3.connect(lake_database) as conn:
        assert conn.execute(
            "SELECT COUNT(*) FROM lake_observation WHERE processing_version=?",
            (lake_processor.PROCESSING_VERSIONS["imerg"],),
        ).fetchone()[0] == 0
        run = conn.execute(
            "SELECT status,output_json FROM lake_processing_run WHERE dataset_id='imerg'"
        ).fetchone()
    assert run[0] == "UPSTREAM_DATA_NOT_AVAILABLE"
    assert '"observation_count": 0' in run[1]


def test_lake_daily_command_passes_group_source_identity(tmp_path):
    definition = next(
        item
        for item in load_update_registry(ROOT / "config" / "update_registry.yaml").datasets
        if item.dataset_id == "lake_sentinel2_condition"
    )
    adapter = LakeEarthEngineAdapter(
        definition,
        UpdateContext(
            root=ROOT,
            database=tmp_path / "unused.sqlite",
            daily_run_id="daily-test",
            git_commit="abc",
            python=sys.executable,
        ),
    )
    command = adapter._command(
        month="2026-07",
        reservoir="manzala",
        source_input_hash="group-hash",
    )
    assert command[command.index("--upstream-input-hash") + 1] == "group-hash"


@pytest.mark.parametrize(
    ("registry_dataset", "processor_dataset", "scene_id", "catalog_index", "source_time"),
    [
        (
            "lake_sentinel1_water_extent",
            "sentinel1",
            "S1_TEST",
            "S1_TEST",
            "2026-07-10T00:00:00Z",
        ),
        (
            "lake_sentinel2_condition",
            "sentinel2",
            "S2_TEST",
            "S2_TEST",
            "2026-07-11T00:00:00Z",
        ),
        (
            "lake_landsat_history_thermal",
            "landsat",
            "1_1_LC09_176038_20260714",
            "LC09_176038_20260714",
            "2026-07-14T00:00:00Z",
        ),
        (
            "lake_era5_context",
            "era5",
            "202607",
            "202607",
            "2026-07-01T00:00:00Z",
        ),
        (
            "lake_jrc_reference",
            "jrc",
            "JRC/GSW1_4/GlobalSurfaceWater",
            "GlobalSurfaceWater",
            "2021-09-16T00:00:00Z",
        ),
    ],
)
def test_daily_planner_reconciles_controlled_lake_scientific_state(
    lake_database,
    monkeypatch,
    registry_dataset,
    processor_dataset,
    scene_id,
    catalog_index,
    source_time,
):
    lake = load_lakes()[0]
    definition = next(
        item
        for item in load_update_registry(ROOT / "config" / "update_registry.yaml").datasets
        if item.dataset_id == registry_dataset
    )
    processor_identity = {
        "scene_id": scene_id,
        "system_id": (
            "projects/earthengine-public/assets/JRC/GSW1_4/GlobalSurfaceWater"
            if processor_dataset == "jrc"
            else f"{definition.collections[0]}/{catalog_index}"
        ),
        "system_time_start": None if processor_dataset == "jrc" else 1783728000000,
        "system_version": (
            "2021-09-16T00:00:00Z" if processor_dataset == "jrc" else 1
        ),
    }
    boundary_metadata = json.loads(
        lake.geometry.provisional_metadata_path.read_text(encoding="utf-8")
    )
    dependency_hash = lake_processor._dependency_hash(
        lake,
        boundary_metadata,
        dataset=processor_dataset,
        month="2026-07",
        source_identities=[processor_identity],
        upstream_input_hash=None,
    )
    repository = LakeRepository(lake_database)
    output = {
        "boundary_checksum": lake.geometry.approved_geometry_checksum,
        "dependency_hash": dependency_hash,
        "observation_count": 0 if processor_dataset == "jrc" else 1,
        "raster_count": 1 if processor_dataset == "jrc" else 0,
        "scene_count": 1,
        "scene_ids": [scene_id],
        "source_identities": [processor_identity],
    }
    with repository.connect() as conn:
        conn.execute("BEGIN")
        if processor_dataset == "jrc":
            repository.upsert_raster_asset(conn, {
                "lake_id": "manzala",
                "zone_id": "WHOLE_LAKE",
                "layer_id": "jrc_historical_water_occurrence",
                "period_start": "2026-07-01",
                "source_dataset": "JRC/GSW1_4/GlobalSurfaceWater",
                "source_class": "STATIC_REFERENCE",
                "source_scene_ids_json": json.dumps([scene_id]),
                "geometry_role": lake.geometry.provisional_role,
                "geometry_version": lake.geometry.provisional_version,
                "geometry_checksum": lake.geometry.approved_geometry_checksum,
                "product_version": "GSW1_4",
                "processing_method": "STATIC_REFERENCE",
                "processing_version": definition.processing_version,
                "dependency_hash": dependency_hash,
                "asset_uri": "/tmp/jrc-test.tif",
                "checksum": "jrc-test",
                "status": "PROVISIONAL",
            })
        else:
            repository.upsert_observation(conn, {
                **_observation(),
                "variable": f"{processor_dataset}_test",
                "source_dataset": definition.collection_product_id,
                "source_scene_ids_json": json.dumps([scene_id]),
                "processing_version": definition.processing_version,
                "geometry_role": lake.geometry.provisional_role,
                "geometry_version": lake.geometry.provisional_version,
                "geometry_checksum": lake.geometry.approved_geometry_checksum,
                "dependency_hash": dependency_hash,
            })
        conn.execute(
            """INSERT INTO lake_processing_run(
                   lake_processing_run_id,lake_id,dataset_id,period_start,
                   dependency_hash,status,started_at,completed_at,output_json)
               VALUES(?,?,?,?,?,'COMPLETED','2026-08-09T00:00:00Z',
                      '2026-08-09T00:01:00Z',?)""",
            (
                f"test-{processor_dataset}",
                "manzala",
                processor_dataset,
                "2026-07",
                dependency_hash,
                json.dumps(output),
            ),
        )
        conn.commit()

    image_id = (
        "JRC/GSW1_4/GlobalSurfaceWater"
        if processor_dataset == "jrc"
        else f"{definition.collections[0]}/{catalog_index}"
    )
    item = SourceItem(
        record_key=f"manzala:{image_id}",
        source_version="provider-v1",
        source_time=source_time,
        input_hash="governed-source-identity",
        scope_key="manzala",
        metadata={
            "image_id": image_id,
            "index": catalog_index,
            "acquisition_time": source_time,
            "processor_source_identity": processor_identity,
        },
    )
    adapter = LakeEarthEngineAdapter(
        definition,
        UpdateContext(
            root=ROOT,
            database=lake_database,
            daily_run_id="read-only",
            git_commit="test",
            python=sys.executable,
        ),
    )
    monkeypatch.setattr(adapter, "_query_items", lambda: [item])
    with update_store.connect(lake_database) as conn:
        check = adapter.check(conn)

    assert check.items == []
    assert check.unchanged_count == 1
    assert check.latest_local == source_time
    assert check.local_state_source == "lake_processing_run+current_lake_products"
    assert check.identity_plan[0]["classification"] == "UNCHANGED"
    assert check.identity_plan[0]["local_dependency_hash"] == dependency_hash
    assert check.identity_plan[0]["local_match"] is True


def test_processing_dependency_change_does_not_become_upstream_lake_revision(
    lake_database, monkeypatch
):
    definition = next(
        item
        for item in load_update_registry(ROOT / "config" / "update_registry.yaml").datasets
        if item.dataset_id == "lake_sentinel2_condition"
    )
    lake = load_lakes()[0]
    scene_id = "S2_LEGACY_COMPLETED"
    legacy_dependency_hash = "legacy-transport-processing-hash"
    repository = LakeRepository(lake_database)
    with repository.connect() as conn:
        conn.execute("BEGIN")
        repository.upsert_observation(conn, {
            **_observation(),
            "variable": "sentinel2_legacy_test",
            "source_dataset": definition.collection_product_id,
            "source_scene_ids_json": json.dumps([scene_id]),
            "processing_version": definition.processing_version,
            "geometry_role": lake.geometry.provisional_role,
            "geometry_version": lake.geometry.provisional_version,
            "geometry_checksum": lake.geometry.approved_geometry_checksum,
        })
        conn.execute(
            """INSERT INTO lake_processing_run(
                   lake_processing_run_id,lake_id,dataset_id,period_start,
                   dependency_hash,status,started_at,completed_at,output_json)
               VALUES('legacy-s2','manzala','sentinel2','2026-07',?,'COMPLETED',
                      '2026-08-09T00:00:00Z','2026-08-09T00:01:00Z',?)""",
            (
                legacy_dependency_hash,
                json.dumps({
                    "boundary_checksum": lake.geometry.approved_geometry_checksum,
                    "dependency_hash": legacy_dependency_hash,
                    "observation_count": 1,
                    "raster_count": 0,
                    "scene_ids": [scene_id],
                }),
            ),
        )
        conn.commit()
    item = SourceItem(
        record_key=f"manzala:{definition.collection_product_id}/{scene_id}",
        source_version="provider-v1",
        source_time="2026-07-11T00:00:00Z",
        input_hash="provider-source-hash",
        scope_key="manzala",
        metadata={
            "image_id": f"{definition.collection_product_id}/{scene_id}",
            "index": scene_id,
            "provider_version": 1,
            "source_hash": "provider-source-hash",
            "processor_source_identity": {
                "scene_id": scene_id,
                "system_id": f"{definition.collection_product_id}/{scene_id}",
                "system_time_start": 1783728000000,
                "system_version": 1,
            },
        },
    )
    adapter = LakeEarthEngineAdapter(
        definition,
        UpdateContext(ROOT, lake_database, "read-only", "test", sys.executable),
    )
    monkeypatch.setattr(adapter, "_query_items", lambda: [item])
    with update_store.connect(lake_database) as conn:
        check = adapter.check(conn)
    assert check.items == []
    assert check.unchanged_count == 1
    assert check.revised_count == 0
    assert check.identity_plan[0]["classification"] == "UNCHANGED"
    assert (
        check.identity_plan[0]["local_match_basis"]
        == "COMPLETED_SCENE_ID_MATCH_PROCESSING_DEPENDENCY_DIFF_IGNORED"
    )


def test_provider_version_change_is_a_genuine_lake_revision(lake_database, monkeypatch):
    definition = next(
        item
        for item in load_update_registry(ROOT / "config" / "update_registry.yaml").datasets
        if item.dataset_id == "lake_sentinel1_water_extent"
    )
    lake = load_lakes()[0]
    scene_id = "S1_PROVIDER_REVISED"
    dependency_hash = "old-provider-dependency"
    old_identity = {
        "scene_id": scene_id,
        "system_id": f"{definition.collection_product_id}/{scene_id}",
        "system_time_start": 1783728000000,
        "system_version": 1,
    }
    repository = LakeRepository(lake_database)
    with repository.connect() as conn:
        conn.execute("BEGIN")
        repository.upsert_observation(conn, {
            **_observation(time="2026-08-01"),
            "variable": "sentinel1_revision_test",
            "source_dataset": definition.collection_product_id,
            "source_scene_ids_json": json.dumps([scene_id]),
            "processing_version": definition.processing_version,
            "geometry_role": lake.geometry.provisional_role,
            "geometry_version": lake.geometry.provisional_version,
            "geometry_checksum": lake.geometry.approved_geometry_checksum,
        })
        conn.execute(
            """INSERT INTO lake_processing_run(
                   lake_processing_run_id,lake_id,dataset_id,period_start,
                   dependency_hash,status,started_at,completed_at,output_json)
               VALUES('revised-s1','manzala','sentinel1','2026-08',?,'COMPLETED',
                      '2026-08-09T00:00:00Z','2026-08-09T00:01:00Z',?)""",
            (
                dependency_hash,
                json.dumps({
                    "boundary_checksum": lake.geometry.approved_geometry_checksum,
                    "dependency_hash": dependency_hash,
                    "observation_count": 1,
                    "raster_count": 0,
                    "scene_ids": [scene_id],
                    "source_identities": [old_identity],
                }),
            ),
        )
        conn.commit()
    item = SourceItem(
        f"manzala:{definition.collection_product_id}/{scene_id}",
        "provider-v2",
        "2026-08-10T00:00:00Z",
        "new-provider-source-hash",
        "manzala",
        {
            "image_id": f"{definition.collection_product_id}/{scene_id}",
            "index": scene_id,
            "provider_version": 2,
            "source_hash": "new-provider-source-hash",
            "processor_source_identity": {**old_identity, "system_version": 2},
        },
    )
    adapter = LakeEarthEngineAdapter(
        definition,
        UpdateContext(ROOT, lake_database, "read-only", "test", sys.executable),
    )
    monkeypatch.setattr(adapter, "_query_items", lambda: [item])
    with update_store.connect(lake_database) as conn:
        check = adapter.check(conn)
    assert check.revised_count == 1
    assert check.identity_plan[0]["classification"] == "REVISED"
    assert check.identity_plan[0]["local_match_basis"] == "UPSTREAM_PROVIDER_IDENTITY_CHANGED"


def test_failed_lake_run_is_retry_required_not_completed(lake_database, monkeypatch):
    definition = next(
        item
        for item in load_update_registry(ROOT / "config" / "update_registry.yaml").datasets
        if item.dataset_id == "lake_sentinel2_condition"
    )
    lake = load_lakes()[0]
    with update_store.connect(lake_database) as conn:
        conn.execute(
            """INSERT INTO lake_processing_run(
                   lake_processing_run_id,lake_id,dataset_id,period_start,
                   dependency_hash,status,started_at,completed_at,output_json,error)
               VALUES('failed-s2','manzala','sentinel2','2026-08','failed-hash',
                      'FAILED','2026-08-09T00:00:00Z','2026-08-09T00:01:00Z',?,
                      'transfer failed')""",
            (json.dumps({
                "boundary_checksum": lake.geometry.approved_geometry_checksum,
                "scene_ids": ["S2_FAILED"],
            }),),
        )
        conn.commit()
    item = SourceItem(
        "manzala:COPERNICUS/S2_SR_HARMONIZED/S2_FAILED",
        "v1",
        "2026-08-01T00:00:00Z",
        "hash",
        "manzala",
        {
            "image_id": "COPERNICUS/S2_SR_HARMONIZED/S2_FAILED",
            "index": "S2_FAILED",
            "acquisition_time": "2026-08-01T00:00:00Z",
        },
    )
    adapter = LakeEarthEngineAdapter(
        definition,
        UpdateContext(ROOT, lake_database, "read-only", "test", sys.executable),
    )
    monkeypatch.setattr(adapter, "_query_items", lambda: [item])
    with update_store.connect(lake_database) as conn:
        check = adapter.check(conn)
    assert check.retry_required_count == 1
    assert check.items[0].change_kind == "retry_required"


def test_lake_imerg_absence_is_explicit_provider_lag_state(lake_database, monkeypatch):
    definition = next(
        item
        for item in load_update_registry(ROOT / "config" / "update_registry.yaml").datasets
        if item.dataset_id == "lake_imerg_rainfall"
    )
    lake = load_lakes()[0]
    with update_store.connect(lake_database) as conn:
        conn.execute(
            """INSERT INTO lake_processing_run(
                   lake_processing_run_id,lake_id,dataset_id,period_start,
                   dependency_hash,status,started_at,completed_at,output_json)
               VALUES('missing-imerg','manzala','imerg','2026-07','empty-hash',
                      'UPSTREAM_DATA_NOT_AVAILABLE','2026-08-09T00:00:00Z',
                      '2026-08-09T00:01:00Z',?)""",
            (json.dumps({
                "boundary_checksum": lake.geometry.approved_geometry_checksum,
                "scene_ids": [],
                "availability_status": "UPSTREAM_DATA_NOT_AVAILABLE",
            }),),
        )
        conn.commit()
    adapter = LakeEarthEngineAdapter(
        definition,
        UpdateContext(ROOT, lake_database, "read-only", "test", sys.executable),
    )
    monkeypatch.setattr(adapter, "_query_items", lambda: [])
    with update_store.connect(lake_database) as conn:
        check = adapter.check(conn)
    assert check.changed is False
    assert check.latest_upstream is None
    assert check.freshness_status == "UPSTREAM_DATA_NOT_AVAILABLE"
    assert check.local_state_source == "lake_processing_run"


def test_daily_gate_inventories_scene_but_leaves_it_pending_when_gate_is_closed(
    lake_database, monkeypatch
):
    definition = next(
        item
        for item in load_update_registry(ROOT / "config" / "update_registry.yaml").datasets
        if item.dataset_id == "lake_sentinel2_condition"
    )
    daily_run_id = "daily-test-lake-gate"
    with update_store.connect(lake_database) as conn:
        update_store.create_daily_run(
            conn,
            run_id=daily_run_id,
            mode="RUN",
            code_commit="test",
            configuration_hash="test",
            scheduler="test",
        )
        conn.commit()
    adapter = LakeEarthEngineAdapter(
        definition,
        UpdateContext(
            root=ROOT,
            database=lake_database,
            daily_run_id=daily_run_id,
            git_commit="test",
            python=sys.executable,
            reservoir_ids={"MANZALA"},
        ),
    )
    source = SourceItem(
        record_key="manzala:COPERNICUS/S2_SR_HARMONIZED/S2_TEST",
        source_version="v1",
        source_time="2026-08-01T00:00:00Z",
        input_hash="scene-hash",
        scope_key="manzala",
        metadata={
            "image_id": "COPERNICUS/S2_SR_HARMONIZED/S2_TEST",
            "acquisition_time": "2026-08-01T00:00:00Z",
        },
    )
    monkeypatch.setattr(adapter, "_query_items", lambda: [source])
    monkeypatch.setattr(
        adapter,
        "_publication_blocks",
        lambda: {"manzala": "CONTROLLED_PILOT_PENDING"},
    )
    with update_store.connect(lake_database) as conn:
        first_check = adapter.check(conn)
        result = adapter.run(conn, first_check)
        conn.commit()
        second_check = adapter.check(conn)
        source_count = conn.execute(
            "SELECT COUNT(*) FROM source_record WHERE dataset_id=?",
            (definition.dataset_id,),
        ).fetchone()[0]
        processed_count = conn.execute(
            "SELECT COUNT(*) FROM processed_scene WHERE dataset_id=?",
            (definition.dataset_id,),
        ).fetchone()[0]

    assert result.inserted == 1
    assert result.outputs_recomputed == 0
    assert "CONTROLLED_PILOT_PENDING" in result.warning
    assert source_count == 1
    assert processed_count == 0
    assert second_check.items[0].change_kind == "retry_required"
    assert second_check.identity_plan[0]["classification"] == "RETRY_REQUIRED"


def test_frontend_is_map_first_bilingual_and_honest():
    html = HTML.read_text(encoding="utf-8")
    assert '<body data-product-page="northern_lakes">' in html
    assert 'id="map"' in html
    assert "مرصد <span>INWO للبحيرات الشمالية</span>" in html
    assert "document.documentElement.dir=lang==='ar'?'rtl':'ltr'" in html
    assert "NO DATA · not zero" in html
    assert "No causation" not in html  # limitation is stated in plain language instead
    assert "do not prove pollution sources" in html
    assert "Provisional satellite-derived monitoring boundary" in html
    assert "حدود رصد أولية مشتقة من بيانات الأقمار الصناعية" in html
    assert '<script src="/product-dates.js?v=1"></script>' in html


def test_frontend_loads_every_section_for_the_selected_lake():
    html = HTML.read_text(encoding="utf-8")

    assert "Promise.allSettled" in html
    assert "if(!response.ok)throw new Error" in html
    assert "fetchJson('/api/v1/lakes')" in html
    assert "selectLake(event.target.value)" in html
    assert "`/api/v1/lakes/${encodedLake}/summary`" in html
    assert "`/api/v1/lakes/${encodedLake}/comparisons`" in html
    assert "`/api/v1/lakes/${encodedLake}/geometry`" in html
    assert "`/api/v1/lakes/${encodedLake}/rasters/availability`" in html
    assert "`/api/v1/tiles/lakes/${encodedLake}/${encodedLayer}/${encodedDate}/" in html
    assert "/api/v1/lakes/manzala/" not in html
    assert "/api/v1/tiles/lakes/manzala/" not in html
    assert "Observations for {lake} could not be loaded." in html
    assert "Whole-lake monitoring status for {lake}" in html
    assert "Boundary generation and visual QC are pending" not in html


def test_frontend_uses_valid_carto_style_and_reports_map_runtime_failures():
    html = HTML.read_text(encoding="utf-8")

    assert "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json" in html
    assert "https://basemaps.cartocdn.com/gl/dark-matter-gl-style.json" not in html
    assert "mapRuntimeUnavailable" in html
    assert "map.on('error'" in html


def test_frontend_seasonal_curve_exposes_date_value_hover_tooltips():
    html = HTML.read_text(encoding="utf-8")

    assert 'id="seasonalTooltip"' in html
    assert "point.observation_time" in html
    assert "showLakeSeasonalTooltip" in html
    assert "hit.addEventListener('mouseenter'" in html
    assert "hit.addEventListener('mousemove',moveLakeSeasonalTooltip)" in html


def test_frontend_monthly_history_has_adaptive_ranges_sources_and_gap_disclosure():
    html = HTML.read_text(encoding="utf-8")

    assert 'id="history"' in html
    assert 'data-years="all"' in html
    assert 'data-years="20"' in html
    assert 'data-years="10"' in html
    assert 'data-years="5"' in html
    assert 'data-years="1"' in html
    assert "tickStep=historyRange==='1'?2" in html
    assert "point.source_dataset" in html
    assert "showLakeHistoryTooltip" in html
    assert "gaps are not interpolated" in html
    assert "`/api/v1/lakes/${encodedLake}/timeseries?variable=${seasonalVariable}`" in html


def test_frontend_same_month_dashboard_uses_selected_lake_metric_and_preserves_gaps():
    html = HTML.read_text(encoding="utf-8")

    assert '<script src="/quantity-seasonal.js?v=interactive-curves-v3"></script>' in html
    assert 'id="lakeSameMonthSelect"' in html
    assert 'id="lakeSameMonthChart"' in html
    assert "QS.sameMonthPoints(data?.series||[],lakeSameMonth" in html
    assert "dateKey:'observation_time'" in html
    assert "QS.splitYearPoints(points)" in html
    assert "QS.yearAxisTicks(first,last)" in html
    assert "showLakeHistoryTooltip(event,data,point)" in html
    assert "values are not interpolated" in html
    assert "الشهر نفسه عبر جميع الأعوام" in html


def test_every_existing_dashboard_links_to_northern_lakes():
    pages = [
        "index.html",
        "quantity.html",
        "quality.html",
        "alarms.html",
        "gis.html",
        "basin_storage.html",
        "climate.html",
    ]
    for page in pages:
        html = (ROOT / "core" / "api" / "static" / page).read_text(encoding="utf-8")
        assert 'href="/northern_lakes.html"' in html, page


def test_lake_domain_never_references_reservoir_kinematics():
    source = "\n".join(
        path.read_text(encoding="utf-8")
        for path in (ROOT / "core" / "lakes").glob("*.py")
    )
    assert "reservoir_kinematics" not in source
    assert "DELETE FROM lake" not in source.upper()


def test_processor_gate_exits_before_scientific_processing():
    result = subprocess.run(
        [
            sys.executable,
            "scripts/update_lake_satellite.py",
            "--lake",
            "manzala",
            "--dataset",
            "sentinel2",
            "--month",
            "2026-07",
            "--check",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    processing_ready = load_lakes()[0].processing_ready
    assert result.returncode == (0 if processing_ready else 4)
    expected_status = "READY" if processing_ready else "PROVISIONAL_BOUNDARY_GENERATION_PENDING"
    assert f'"status": "{expected_status}"' in result.stdout
    assert '"named_zones_block_whole_lake_mvp": false' in result.stdout
    assert "authoritative_manzala_boundary" in result.stdout


def test_lake_service_root_is_passed_to_registry_loaders(monkeypatch, tmp_path):
    """Another app on this engine (KNIGHT) resolves boundary paths against its own root."""
    from core.lakes import service as lake_service

    seen = {}

    def fake_lakes(path, *, root):
        seen["lakes"] = (Path(path), Path(root))
        return ()

    def fake_zones(path, *, root):
        seen["zones"] = (Path(path), Path(root))
        return {}

    monkeypatch.setattr(lake_service, "load_lakes", fake_lakes)
    monkeypatch.setattr(lake_service, "load_lake_zones", fake_zones)
    lake_service.LakeService(tmp_path / "db.sqlite", lakes_path=tmp_path / "l.yaml",
                             zones_path=tmp_path / "z.yaml", root=tmp_path)
    assert seen == {"lakes": (tmp_path / "l.yaml", tmp_path), "zones": (tmp_path / "z.yaml", tmp_path)}

    lake_service.LakeService(tmp_path / "db.sqlite")
    assert seen["lakes"][1] == lake_service.ROOT  # HAPI default unchanged


def test_landsat_condition_product_is_registered_consistently():
    """Pre-2015 Landsat turbidity/FAI/vegetation: own versions, layers and transfer contracts."""
    from core.analytics.lakes import processor

    assert processor.PROCESSING_VERSIONS["landsat_condition"].startswith("inwo-lake-landsat-condition-")
    layers = processor.RASTER_LAYERS["landsat_condition"]
    assert layers == {"landsat_turbidity_proxy", "landsat_fai_proxy", "landsat_aquatic_vegetation_candidate"}
    assert all(layer in processor.RASTER_TRANSFER_SPECS for layer in layers)
    variables = [row[0] for row in processor.LANDSAT_CONDITION_VARIABLES]
    # A separate record from Sentinel-2: every variable carries the landsat_ prefix.
    assert all(variable.startswith("landsat_") for variable in variables)
    assert not any("ndci" in variable for variable in variables)  # no red-edge band on Landsat
    for red, nir, swir in processor.LANDSAT_FAI_WAVELENGTHS.values():
        assert red < nir < swir
