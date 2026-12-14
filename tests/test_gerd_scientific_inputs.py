"""Regression tests for GERD design, datum, collectors, and boundary candidate."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest

# Heavy optional dep, absent from the GEE-free CI env (pattern:
# tests/test_grace_raster_api.py) -- skip the module, never interrupt collection.
h5py = pytest.importorskip("h5py")
import rasterio  # noqa: E402
import yaml  # noqa: E402
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from shapely.geometry import LineString, box

from core.analytics import gerd_boundary_inputs
from core.analytics.gerd_boundary import (
    build_connected_boundary_candidate,
    build_observed_connected_candidate,
)
from core.analytics.gerd_boundary_inputs import (
    CommonGrid,
    align_raster_to_grid,
    derive_common_grid,
    derive_dam_cut_line_candidate,
    derive_upstream_seed_candidates,
    prepare_boundary_inputs_live,
    validate_common_alignment,
)
from core.analytics.gerd_discovery import (
    discovery_convergence,
    edge_contact_counts,
    expand_bounds_directionally,
    observational_uncertainty_classes,
)
from core.analytics.reservoir_governance import (
    DatumAudit,
    audit_vertical_datum,
    load_datum_registry,
    select_operating_phase,
)
from core.analytics.reservoir_state_v2 import (
    EvidenceCandidate,
    analytical_boundary_gate,
    constraints_from_config,
    evaluate_candidate,
    fast_answer,
    load_config,
)
from core.db.migrations import migrate_database
from core.ingestion.reservoir_altimetry_collectors import (
    ATL13V7Collector,
    CollectedLevelEvidence,
    Dahiti27208Collector,
    SWOTLakeSPDCollector,
)
from core.ingestion.reservoir_source_lineage import (
    ReservoirSourceIdentity,
    assess_lineage_independence,
    classify_lineage,
)
from core.integrations.earth_engine_transfer import compact_manifest_validation_arrays, raster_contract
from scripts.build_gerd_analytical_boundary_candidate import build_candidate
from scripts.build_gerd_boundary_qc import build_package as build_boundary_qc_package
from scripts.build_gerd_scientific_decision_package import build_package as build_decision_package
from scripts.build_gerd_threshold_evidence import build_report as build_threshold_report
from scripts.resolve_gerd_v2_scientific_inputs import constraints_report

ROOT = Path(__file__).resolve().parents[1]


def test_discovery_transport_failure_is_not_reported_as_success(tmp_path, monkeypatch, capsys):
    from scripts import resolve_gerd_v2_scientific_inputs as resolver

    database = tmp_path / "observatory.sqlite"
    migrate_database(database)
    monkeypatch.setattr(resolver, "OUTPUT", tmp_path / "outputs")
    monkeypatch.setattr(
        resolver,
        "prepare_discovery_aoi_live",
        lambda: {
            "status": "DISCOVERY_AOI_EXPANSION_REQUIRED",
            "failure": {
                "error_type": "DriveDownloadFailed",
                "error": "DRIVE_DOWNLOAD_FAILED: read timed out",
                "provider_state": "INFRASTRUCTURE_OR_PROVIDER_ACCESS_FAILURE",
            },
        },
    )
    monkeypatch.setattr(
        "sys.argv",
        ["resolve_gerd_v2_scientific_inputs.py", "--database", str(database), "--expand-discovery-aoi"],
    )
    assert resolver.main() == 2
    report = json.loads(capsys.readouterr().out)
    assert report["stage_failures"] == [
        {
            "stage": "discovery_aoi",
            "error_type": "DriveDownloadFailed",
            "error": "DRIVE_DOWNLOAD_FAILED: read timed out",
        }
    ]


def test_official_gerd_design_anchors_are_separate_from_calibration_domain():
    config = load_config()
    gerd = config["reservoirs"]["GERD"]
    design = gerd["design_metadata"]
    assert design["full_supply_level_m"] == 640
    assert design["minimum_operating_level_m"] == 590
    assert design["design_storage_km3"] == 74
    assert design["design_full_supply_area_km2"] == 1874
    assert gerd["physical_constraints"]["maximum_area_km2"] == 1874
    assert gerd["physical_constraints"]["calibrated_hypsometry_area_domain_km2"] == [538.33, 1396.41]
    assert gerd["constraint_classes"]["CALIBRATED_HYPSOMETRY_DOMAIN"]["approval_state"] == (
        "PROVISIONAL_CALIBRATED_DOMAIN"
    )
    assert gerd["constraint_classes"]["DESIGN_LIMIT"]["rules"]["design_full_supply_area_km2"]["value"] == 1874


def test_reservoir_registry_uses_official_minimum_operating_level():
    registry = yaml.safe_load((ROOT / "reservoirs.yaml").read_text())
    gerd = registry["reservoirs"]["GERD"]["hypsometry"]
    assert gerd["min_operating_level_masl"] == 590
    assert gerd["design_full_supply_area_km2"] == 1874


def test_phase_aware_constraints_do_not_apply_operating_floor_during_filling():
    config = load_config()
    gerd = config["reservoirs"]["GERD"]
    historical = select_operating_phase(gerd, "2022-09-01T00:00:00Z", explicit_phase="STAGED_FILLING")
    operational = select_operating_phase(gerd, "2026-08-01T00:00:00Z", explicit_phase="OPERATIONAL")
    assert historical.phase_id == "STAGED_FILLING"
    assert not historical.minimum_operating_area_applies
    assert not historical.operational_minimum_level_applies
    assert operational.phase_id == "OPERATIONAL"
    assert operational.operational_minimum_level_applies
    constraints = constraints_from_config(
        config,
        "GERD",
        observation_time="2022-09-01T00:00:00Z",
        explicit_phase="STAGED_FILLING",
    )
    assert not constraints.enforce_minimum_operating_level
    assert not constraints.enforce_minimum_operating_area

    candidate = EvidenceCandidate(
        reservoir_id="GERD",
        source_family="DIRECT_SATELLITE_ALTIMETRY",
        source_name="icesat2",
        source_role="inventory",
        source_record_id="pre-operational",
        provider_version="007",
        acquisition_time="2022-09-01T00:00:00Z",
        processing_time="2026-08-11T00:00:00Z",
        processing_version="test",
        constraint_version=constraints.constraint_version,
        source_hash="hash",
        level_m=580.0,
        vertical_datum=constraints.vertical_datum,
        metadata={"datum_validation_status": "APPROVED"},
    )
    qc = evaluate_candidate(candidate, constraints)
    assert "LEVEL_OUT_OF_RANGE" not in qc.reasons


def test_datum_registry_has_no_silent_zero_offset():
    registry = load_datum_registry(ROOT / "config/reservoir_vertical_datums.yaml")
    # The only approved transforms are the datum-audit-ratified empirical
    # harmonizations (2026-11 SWOT/C3S/Hydroweb -> DAHITI promotions). Every one
    # must carry a real, non-zero offset with an explicit empirical basis -- a
    # zero offset would be a silent "no-op" transform masquerading as approved.
    transforms = registry["transformations"]
    assert transforms, "expected the ratified empirical harmonizations, not an empty block"
    for t in transforms:
        assert t["offset_m"] != 0.0, f"silent zero-offset transform: {t}"
        assert t["basis"] == "empirical_inter_source_audit"
        assert t["reservoir"] in {"NASSER_NUBIA", "TANA", "VICTORIA"}
    # GERD itself has NO promoted source yet -- its altimetry stays reference-pending.
    for key in ("dahiti_27208", "atl13_v007_ht_ortho", "swot_lakesp_d_wse"):
        audit = audit_vertical_datum(registry, reservoir_id="GERD", source_datum_key=key)
        assert audit.status == "REFERENCE_PENDING_DATUM_VALIDATION"
        assert not audit.eligible_for_verification


def test_dahiti_27208_incremental_identity_preserves_target_and_revision():
    frame = pd.DataFrame([{"date": "2026-06-02T19:33:57Z", "level_m": 623.844, "uncertainty_m": 0.02}])
    collector = Dahiti27208Collector()
    record = collector.records_from_frame(frame)[0]
    identity = collector.identities([record])[0]
    assert record.provider_record_id.startswith("gerd_alti_dahiti_27208:")
    assert identity.provider_record_id.startswith("27208:")
    assert identity.collection_product_id == "DAHITI_API_V2_WATER_LEVEL"
    assert identity.content_checksum == record.record_hash


def _identity(version: str, checksum: str) -> ReservoirSourceIdentity:
    return ReservoirSourceIdentity(
        source_family="DIRECT_SATELLITE_ALTIMETRY",
        provider="NASA",
        collection_product_id="COLLECTION",
        provider_record_id="record-A",
        acquisition_time="2026-08-01T00:00:00Z",
        provider_version=version,
        content_checksum=checksum,
        reservoir_id="GERD",
    )


def test_source_lineage_deduplicates_and_only_calls_provider_changes_revisions():
    previous = _identity("v1", "aaa")
    current = {previous.logical_key: previous}
    unchanged = classify_lineage([previous], current)[0]
    revised = classify_lineage([_identity("v2", "bbb")], current)[0]
    duplicate = classify_lineage([previous, previous], {})
    assert unchanged.classification == "UNCHANGED"
    assert revised.classification == "REVISED"
    assert revised.reason == "PROVIDER_VERSION_CHANGED"
    assert [item.classification for item in duplicate] == ["NEW", "UNCHANGED"]


def _atl13_evidence(checksum: str, path: str, *, level_m: float = 631.1) -> CollectedLevelEvidence:
    return CollectedLevelEvidence(
        identity=ReservoirSourceIdentity(
            source_family="DIRECT_SATELLITE_ALTIMETRY",
            provider="NASA NSIDC",
            collection_product_id="ATL13-v007",
            provider_record_id="ATL13_20260309005412_12933001_007_01:2026-03-09",
            acquisition_time="2026-03-09T00:00:00Z",
            provider_version="ATL13-v007-revision-01",
            content_checksum=checksum,
            reservoir_id="GERD",
        ),
        level_m=level_m,
        uncertainty_m=0.03,
        vertical_datum="EGM2008_MEAN_TIDE",
        datum_audit=DatumAudit(
            source_datum_id="EGM2008_MEAN_TIDE",
            target_datum_id="GERD_PENDING",
            compatible=False,
            eligible_for_verification=False,
            status="REFERENCE_PENDING_DATUM_VALIDATION",
        ),
        quality_flags={"source_qc_pass": True, "point_count": 34},
        metadata={
            "granule_path": path,
            "granule_sha256": checksum,
            "orthometric_height_m": level_m,
            "along_track_sample_count": 34,
        },
    )


def test_atl13_duplicate_subset_wrappers_are_lineage_deduplicated():
    records = ATL13V7Collector._deduplicate_provider_artifacts(
        [_atl13_evidence("raw-a", "request-a.h5"), _atl13_evidence("raw-b", "request-b.h5")]
    )
    assert len(records) == 1
    assert records[0].metadata["source_lineage_deduplication"] == (
        "IDENTICAL_SCIENCE_SAME_PROVIDER_GRANULE_VERSION"
    )
    assert [item["sha256"] for item in records[0].metadata["duplicate_provider_artifacts"]] == [
        "raw-a",
        "raw-b",
    ]


def test_atl13_same_provider_version_with_different_science_fails_closed():
    with pytest.raises(ValueError, match="ATL13_PROVIDER_IDENTITY_CONTENT_CONFLICT"):
        ATL13V7Collector._deduplicate_provider_artifacts(
            [_atl13_evidence("raw-a", "request-a.h5"), _atl13_evidence("raw-b", "request-b.h5", level_m=632.0)]
        )


def test_mission_lineage_overlap_prevents_false_independence():
    assert (
        assess_lineage_independence(
            {"contributing_missions": ["SWOT"], "contributing_track_or_pass": "p12"},
            {"mission": "SWOT", "track_or_pass": "p12"},
        )
        == "SHARED_SOURCE_LINEAGE"
    )
    assert assess_lineage_independence({"contributing_missions": None}, {"mission": "ICESAT-2"}) == "LINEAGE_UNKNOWN"
    assert (
        assess_lineage_independence({"contributing_missions": ["CryoSat-2"]}, {"mission": "ICESAT-2"})
        == "INDEPENDENCE_CONFIRMED"
    )


def test_atl13_v7_collector_preserves_egm2008_mean_tide_and_granule_lineage(tmp_path):
    path = tmp_path / "ATL13_20260801000000_00000000_007_01.h5"
    with h5py.File(path, "w") as target:
        target.attrs["identifier_product_doi"] = b"doi:10.5067/ATLAS/ATL13.007"
        beam = target.create_group("gt1l")
        heights = np.array([631.0 + index * 0.01 for index in range(12)], dtype="float32")
        beam.create_dataset("ht_ortho", data=heights)
        beam.create_dataset("ht_water_surf", data=heights + 20.0)
        beam.create_dataset("delta_time", data=np.arange(12, dtype="float64") + 270_000_000)
        beam.create_dataset("qf_iwp", data=np.zeros(12, dtype="int8"))
    registry = load_datum_registry(ROOT / "config/reservoir_vertical_datums.yaml")
    evidence = ATL13V7Collector(registry).collect_file(path)
    assert len(evidence) == 1
    assert evidence[0].vertical_datum == "EGM2008_MEAN_TIDE"
    assert evidence[0].quality_flags["source_qc_pass"] is True
    assert not evidence[0].eligible_for_verification
    assert evidence[0].identity.content_checksum == hashlib.sha256(path.read_bytes()).hexdigest()
    assert evidence[0].metadata["orthometric_height_m"] != evidence[0].metadata["ellipsoidal_height_m"]
    assert evidence[0].metadata["along_track_sample_count"] == 12


def test_swot_lakesp_d_collector_is_datum_pending(tmp_path):
    path = tmp_path / "SWOT_L2_HR_LakeSP_001_D.shp"
    frame = gpd.GeoDataFrame(
        [{"lake_id": "GERD", "wse": 632.1, "wse_u": 0.1, "time_str": "2026-08-01T00:00:00Z", "quality_f": 0}],
        geometry=[box(34.9, 10.5, 35.0, 10.6)],
        crs="EPSG:4326",
    )
    frame.to_file(path)
    registry = load_datum_registry(ROOT / "config/reservoir_vertical_datums.yaml")
    evidence = SWOTLakeSPDCollector(registry).collect_shapefile(path)
    assert len(evidence) == 1
    assert evidence[0].identity.collection_product_id == "C3233944983-POCLOUD"
    assert evidence[0].datum_audit.status == "REFERENCE_PENDING_DATUM_VALIDATION"
    assert not evidence[0].eligible_for_verification
    assert evidence[0].metadata["reservoir_association_status"] == "AMBIGUOUS_RESERVOIR_ASSOCIATION"


def test_swot_requires_geometry_and_approved_identifier(tmp_path):
    path = tmp_path / "SWOT_L2_HR_LakeSP_D.shp"
    frame = gpd.GeoDataFrame(
        [{"lake_id": "GERD-APPROVED", "wse": 632.1, "time_str": "2026-08-01T00:00:00Z", "quality_f": 0}],
        geometry=[box(34.9, 10.5, 35.0, 10.6)],
        crs="EPSG:4326",
    )
    frame.to_file(path)
    registry = load_datum_registry(ROOT / "config/reservoir_vertical_datums.yaml")
    collector = SWOTLakeSPDCollector(registry, approved_feature_ids=["GERD-APPROVED"])
    evidence = collector.collect_shapefile(path, query_geometry=box(34.8, 10.4, 35.1, 10.7))
    assert evidence[0].metadata["reservoir_association_status"] == ("APPROVED_GEOMETRY_AND_IDENTIFIER_MATCH")
    assert evidence[0].quality_flags["source_qc_pass"]


def test_connected_boundary_excludes_disconnected_lowland():
    shape_grid = (12, 16)
    dem = np.full(shape_grid, 700.0)
    dem[2:10, 2:8] = 630.0
    dem[2:6, 11:15] = 620.0
    observed = np.zeros(shape_grid, dtype=bool)
    observed[3:9, 3:7] = True
    observed[3:5, 12:14] = True
    evidence = observed.astype(float)
    barrier = np.zeros(shape_grid, dtype=bool)
    barrier[9, 2:8] = True
    result = build_connected_boundary_candidate(
        dem_m=dem,
        sentinel1_frequency=evidence,
        sentinel2_frequency=evidence,
        landsat_frequency=evidence,
        jrc_occurrence=evidence * 100,
        observed_envelope=observed,
        dam_barrier=barrier,
        upstream_seed=(4, 4),
        evidence_support_buffer_pixels=0,
        uncertainty_width_pixels=1,
    )
    assert result.candidate[4, 4]
    assert not result.candidate[3, 12]
    assert result.excluded_disconnected[3, 12]


def test_query_aoi_remains_ineligible_until_human_boundary_approval():
    result = analytical_boundary_gate(load_config(), "GERD")
    assert not result["eligible_for_imagery_publication"]
    assert result["status"] == "SCIENTIFIC_DECISION_REQUIRED_ANALYTICAL_BOUNDARY"


def test_threshold_evidence_package_never_self_approves(tmp_path):
    report = build_threshold_report(ROOT / "calibration/hypsometry_v6_pairs.csv", tmp_path)
    decision = yaml.safe_load((tmp_path / "scientific_threshold_decision.template.yaml").read_text())
    assert report["status"] == "SCIENTIFIC_THRESHOLD_DECISION_REQUIRED"
    assert report["candidate_evidence_row_count"] > 0
    assert report["fully_governed_accepted_row_count"] == 0
    assert decision["approval_state"] == "PENDING_HUMAN_SCIENTIFIC_REVIEW"
    assert decision["minimum_valid_coverage"] is None


def test_constraint_candidate_record_is_idempotent_and_classified(tmp_path):
    database = tmp_path / "observatory.sqlite"
    migrate_database(database, backup=False)
    with sqlite3.connect(database) as conn:
        conn.execute(
            "INSERT INTO reservoir_assets(id,name,fsl_m,dead_m,hypsometry_json,geom_wkt) "
            "VALUES('GERD','GERD',640,590,'{}','POLYGON EMPTY')"
        )
    first = constraints_report(database, apply_record=True)
    second = constraints_report(database, apply_record=True)
    assert first["record_inserted"] is True
    assert second["record_inserted"] is False
    assert first["legacy_1396_41_classification"].startswith("PROVISIONAL_CALIBRATED_DOMAIN")


def test_fast_answer_exposes_pending_reference_without_verifying_it(tmp_path):
    database = tmp_path / "observatory.sqlite"
    migrate_database(database, backup=False)
    with sqlite3.connect(database) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute(
            "INSERT INTO reservoir_assets(id,name,fsl_m,dead_m,hypsometry_json,geom_wkt) "
            "VALUES('GERD','GERD',640,590,'{}','POLYGON EMPTY')"
        )
        conn.commit()
        constraints_report(database, apply_record=True)
        conn.execute(
            """INSERT INTO reservoir_evidence(
                 reservoir_id,source_family,source_name,source_role,source_record_id,provider_version,
                 acquisition_time,processing_time,level_m,vertical_datum,constraint_version,
                 processing_version,source_hash,qc_state,qc_reasons_json,eligible_for_current_state,
                 eligible_for_verification,metadata_json)
               VALUES('GERD','REFERENCE_ALTIMETRY','dahiti','reference','27208:x','api-v2',
                 '2026-08-01T00:00:00Z','2026-08-11T00:00:00Z',632,
                 'DAHITI_PROVIDER_SPECIFIC_REFERENCE_27208','candidate','test','hash',
                 'REJECTED_PHYSICAL_CONSTRAINT','{}',0,0,?)""",
            (
                json.dumps(
                    {
                        "scientific_status": "LATEST_REFERENCE_OBSERVATION",
                        "datum_validation_status": "REFERENCE_PENDING_DATUM_VALIDATION",
                    }
                ),
            ),
        )
        state = fast_answer(conn, "GERD")
    assert state["current_best_estimate"] is None
    assert state["last_verified_value"] is None
    assert state["latest_reference_observation"]["level_m"] == 632
    assert "target datum pending" in state["warnings"]


def test_boundary_candidate_is_review_only_and_does_not_claim_design_envelope(tmp_path):
    input_path = tmp_path / "water.geojson"
    source = gpd.GeoDataFrame(
        [{"date": "2025-09", "area_km2": 1.0}, {"date": "2026-03", "area_km2": 1.0}],
        geometry=[box(34.9, 10.5, 34.91, 10.51), box(34.905, 10.5, 34.915, 10.51)],
        crs="EPSG:4326",
    )
    source.to_file(input_path, driver="GeoJSON")
    result = build_candidate(input_path, tmp_path / "out")
    assert result["status"] == "OBSERVED_WATER_ENVELOPE_EVIDENCE_ONLY_NOT_ANALYTICAL_BOUNDARY"
    assert result["production_registry_modified"] is False
    assert result["area_km2"] < result["official_design_full_supply_area_km2"]
    assert Path(result["output_path"]).exists()


def _small_grid() -> CommonGrid:
    return CommonGrid(
        crs="EPSG:32636",
        resolution=30.0,
        left=390000.0,
        bottom=1220000.0,
        right=390600.0,
        top=1220600.0,
        width=20,
        height=20,
        transform=from_origin(390000.0, 1220600.0, 30.0, 30.0),
        selection_method="TEST_DERIVATION",
        approval_state="CANDIDATE",
    )


def _write_test_raster(path: Path, grid: CommonGrid, values: np.ndarray, description: str, nodata) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=grid.height,
        width=grid.width,
        count=1,
        dtype=values.dtype,
        crs=grid.crs,
        transform=grid.transform,
        nodata=nodata,
    ) as target:
        target.write(values, 1)
        target.set_band_description(1, description)
        target.write_mask(np.full(values.shape, 255, dtype="uint8"))
    return path


def test_common_grid_is_derived_and_alignment_is_strict(tmp_path):
    config = yaml.safe_load((ROOT / "config/gerd_boundary_inputs.yaml").read_text())
    grid = derive_common_grid(config)
    assert grid.crs == "EPSG:32636"
    assert grid.selection_method == "UTM_ZONE_DERIVED_FROM_QUERY_AOI_CENTROID"
    assert grid.width > 0 and grid.height > 0
    assert len(grid.checksum) == 64

    small = _small_grid()
    source = _write_test_raster(
        tmp_path / "source.tif",
        small,
        np.full((20, 20), 0.5, dtype="float32"),
        "frequency",
        -9999.0,
    )
    destination = tmp_path / "aligned.tif"
    result = align_raster_to_grid(
        source,
        destination,
        small,
        resampling=Resampling.nearest,
        nodata=-9999.0,
        expected_bands=("frequency",),
    )
    assert result["grid_checksum"] == small.checksum
    assert validate_common_alignment({"frequency": destination}, small)["status"] == "ALIGNED"


def test_observed_connected_mode_never_applies_design_level_threshold():
    support = np.zeros((10, 12), dtype="float32")
    support[2:8, 2:9] = 0.8
    barrier = np.zeros_like(support, dtype=bool)
    barrier[8, 1:10] = True
    observed = support > 0
    result = build_observed_connected_candidate(
        sentinel1_frequency=support,
        sentinel2_frequency=support,
        landsat_frequency=support,
        jrc_occurrence=support * 100,
        observed_envelope=observed,
        dam_barrier=barrier,
        upstream_seed=(4, 4),
    )
    assert result.candidate[4, 4]
    assert not result.connected_terrain.any()


def test_dam_and_seed_candidates_remain_human_review_gated(tmp_path):
    grid = _small_grid()
    frequency = np.zeros((20, 20), dtype="float32")
    frequency[2:18, 7:13] = 0.8
    paths = tuple(
        _write_test_raster(tmp_path / f"frequency-{index}.tif", grid, frequency, "frequency", -9999.0)
        for index in range(3)
    )
    config = yaml.safe_load((ROOT / "config/gerd_boundary_inputs.yaml").read_text())
    transformer = __import__("pyproj").Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True)
    dam_lon, dam_lat = transformer.transform(390300.0, 1220060.0)
    config["dam_cut_line"]["dam_point_lonlat"] = [dam_lon, dam_lat]
    config["dam_cut_line"]["local_search_radius_m"] = 600
    config["dam_cut_line"]["line_half_length_m"] = 300
    dam = derive_dam_cut_line_candidate(
        frequency_paths=paths,
        grid=grid,
        config=config,
        destination=tmp_path / "dam.gpkg",
    )
    assert dam["status"] == "GERD_DAM_CUT_LINE_V1_CANDIDATE"
    assert dam["approval_state"] == "GENERATED_PENDING_HUMAN_SCIENTIFIC_REVIEW"
    observed = _write_test_raster(
        tmp_path / "observed.tif", grid, (frequency > 0).astype("uint8"), "observed_water_envelope", 255
    )
    seeds = derive_upstream_seed_candidates(
        observed_path=observed,
        frequency_paths=paths,
        dam_line_path=Path(dam["path"]),
        grid=grid,
        config=config,
        destination=tmp_path / "seeds.gpkg",
    )
    assert seeds["candidate_count"] >= 1
    assert seeds["approval_state"] == "PENDING_HUMAN_SCIENTIFIC_REVIEW"
    assert all(item["observed_water_support"] for item in seeds["candidates"])
    assert seeds["status"] == "UPSTREAM_SEED_CANDIDATES_READY_FOR_HUMAN_REVIEW"
    assert seeds["selected_candidate"] is None
    assert all(item["topological_equivalence_group"] for item in seeds["candidates"])


def test_upstream_seed_on_query_aoi_edge_is_never_auto_selected():
    grid = _small_grid()
    candidates = [
        {
            "candidate_rank": 1,
            "grid_row": grid.height - 1,
            "grid_column": grid.width // 2,
            "review_status": "PENDING_HUMAN_SCIENTIFIC_REVIEW",
        },
        {
            "candidate_rank": 2,
            "grid_row": grid.height // 2,
            "grid_column": grid.width // 2,
            "review_status": "PENDING_HUMAN_SCIENTIFIC_REVIEW",
        },
    ]

    annotated = gerd_boundary_inputs._annotate_seed_edge_qc(candidates, grid)

    assert annotated[0]["query_aoi_edge_clipped"] is True
    assert annotated[0]["grid_edge_distance_pixels"] == 0
    assert annotated[0]["review_status"] == "QUERY_AOI_EDGE_CLIPPED_SCIENTIFIC_REVIEW_REQUIRED"
    assert annotated[1]["query_aoi_edge_clipped"] is False


def test_boundary_input_preparation_routes_every_product_through_drive_and_aligns(
    tmp_path, monkeypatch
):
    config = yaml.safe_load((ROOT / "config/gerd_boundary_inputs.yaml").read_text())
    config["query_aoi"]["bounds_wgs84"] = [35.08, 11.20, 35.11, 11.23]
    config["common_grid"]["resolution_m"] = 1000
    config["dam_cut_line"]["dam_point_lonlat"] = [35.093, 11.215]
    config["dam_cut_line"]["local_search_radius_m"] = 5000
    config["dam_cut_line"]["line_half_length_m"] = 2000
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    grid = derive_common_grid(config)

    class FakeImage:
        def unmask(self, _value):
            return self

        def toUint8(self):
            return self

        def toFloat(self):
            return self

        def rename(self, _value):
            return self

    class FakeGeometry:
        @staticmethod
        def Rectangle(bounds, **_kwargs):
            return tuple(bounds)

    fake_ee = SimpleNamespace(Image=lambda value: value, Geometry=FakeGeometry)
    names = (
        "dem",
        "dem_height_error",
        "dem_editing_mask",
        "dem_fill_mask",
        "dem_water_body_mask",
        "sentinel1_frequency",
        "sentinel1_valid_count",
        "sentinel2_frequency",
        "sentinel2_valid_count",
        "landsat_frequency",
        "landsat_valid_count",
        "jrc_occurrence",
    )
    monkeypatch.setattr(
        gerd_boundary_inputs,
        "build_earth_engine_products",
        lambda *_args: ({name: FakeImage() for name in names}, {"test": "metadata"}),
    )
    calls = []

    def fake_transfer(_ee, **kwargs):
        calls.append(kwargs["plan"].method)
        contract = kwargs["contract"]
        dtype = contract.band_dtypes[0]
        name = contract.expected_bands[0]
        value = 0 if dtype == "uint8" else 1.0
        if name.endswith("frequency"):
            value = 0.8
        if name == "jrc_occurrence":
            value = 50
        values = np.full((grid.height, grid.width), value, dtype=dtype)
        _write_test_raster(kwargs["output"], grid, values, name, kwargs["config"]["nodata"])
        return {"status": "VALIDATED", "transfer_method": "drive_export"}

    result = prepare_boundary_inputs_live(
        config_path=config_path,
        output_directory=tmp_path / "outputs",
        ee_module=fake_ee,
        transfer=fake_transfer,
    )
    assert set(calls) == {"drive_export"}
    assert len(calls) == len(names)
    assert result["alignment_qc"]["status"] == "ALIGNED"
    assert result["design_level_terrain_gate"]["status"] == (
        "DEM_CONDITIONED_BOUNDARY_DEFERRED_DATUM_PENDING"
    )
    assert not result["design_level_terrain_gate"]["eligible"]

    reused = prepare_boundary_inputs_live(
        config_path=config_path,
        output_directory=tmp_path / "outputs",
        ee_module=object(),
        transfer=lambda *_args, **_kwargs: pytest.fail("reused inputs must not call the provider"),
    )
    assert reused["status"] == "SKIPPED_EXISTING_VALID"
    assert reused["external_provider_calls"] == 0


def test_continuous_raster_validation_uses_bounded_value_summary(tmp_path):
    grid = _small_grid()
    values = np.arange(grid.width * grid.height, dtype="float32").reshape(grid.height, grid.width)
    raster = _write_test_raster(tmp_path / "continuous.tif", grid, values, "dem", -9999.0)
    boundary = tmp_path / "boundary.geojson"
    gpd.GeoDataFrame(geometry=[box(*grid.bounds)], crs=grid.crs).to_crs("EPSG:4326").to_file(
        boundary,
        driver="GeoJSON",
    )
    report = raster_contract(
        raster,
        expected_crs=grid.crs,
        expected_scale=grid.resolution,
        expected_bands=("dem",),
        boundary_path=boundary,
        allow_nonfinite=False,
        expected_dtypes=("float32",),
        expected_nodata=-9999.0,
    )
    assert report["valid_unique_values"] is None
    assert report["valid_value_summary"] == {
        "count": grid.width * grid.height,
        "minimum": 0.0,
        "maximum": float(grid.width * grid.height - 1),
    }


def test_legacy_manifest_unique_float_array_compacts_to_summary(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps({"validation": {"valid_unique_values": list(range(400))}}, indent=2) + "\n",
        encoding="utf-8",
    )
    # Exercise the same streaming path as operational manifests without
    # requiring a multi-megabyte unit-test fixture.
    assert compact_manifest_validation_arrays(path, maximum_values=32, minimum_size_bytes=0)
    value = json.loads(path.read_text(encoding="utf-8"))
    assert value["validation"]["valid_unique_values"] is None
    assert value["validation"]["valid_unique_values_summary"] == {
        "count": 400,
        "maximum": 399.0,
        "minimum": 0.0,
    }


def test_consolidated_decision_package_never_self_approves(tmp_path):
    result = build_decision_package(tmp_path)
    package = yaml.safe_load(Path(result["consolidated_decision_package"]).read_text())
    governed = yaml.safe_load(Path(result["governed_approval_package"]).read_text())
    working = yaml.safe_load(Path(result["working_datum_candidates"]).read_text())
    datum = yaml.safe_load(Path(result["target_datum_template"]).read_text())
    assert result["status"] == "HUMAN_SCIENTIFIC_DECISIONS_REQUIRED"
    assert not package["activation_authorized"]
    assert package["decisions"]["analytical_boundary"]["decision"] is None
    assert package["decisions"]["thresholds"]["minimum_valid_coverage"] is None
    assert datum["selected_target_datum_id"] is None
    assert governed["package_status"] == "PENDING_HUMAN_SCIENTIFIC_REVIEW"
    assert governed["boundary"]["decision"] == "PENDING"
    assert governed["working_datum"]["scope"] == "SHADOW_ANALYSIS_ONLY"
    assert all(item["decision"] == "PENDING" for item in working["candidates"])
    assert not any(item["design_level_use"] for item in working["candidates"])


def test_dahiti_surface_area_payload_preserves_original_metadata(monkeypatch):
    from src.validation.dahiti import DAHITIClient

    client = object.__new__(DAHITIClient)
    payload = {
        "software_version": "v9",
        "data": [
            {
                "datetime": "2026-08-01T00:00:00Z",
                "surface_area": 1400.5,
                "surface_area_u": 2.5,
                "missions": ["Sentinel-2"],
            }
        ],
    }
    monkeypatch.setattr(client, "get_surface_area_payload", lambda _target: payload)
    frame = client.get_surface_area_timeseries(27208)
    assert frame.iloc[0]["surface_area_km2"] == 1400.5
    assert frame.iloc[0]["provider_version"] == "v9"
    assert frame.iloc[0]["provider_record_metadata"]["surface_area_u"] == 2.5


def test_observed_boundary_package_is_reproducible_and_design_mode_is_datum_gated(tmp_path):
    grid = _small_grid()
    support = np.zeros((20, 20), dtype="float32")
    support[2:17, 3:12] = 0.8
    support[2:6, 15:18] = 0.8
    dem = _write_test_raster(
        tmp_path / "dem.tif", grid, np.full((20, 20), 700, dtype="float32"), "dem", -9999.0
    )
    s1 = _write_test_raster(tmp_path / "s1.tif", grid, support, "sentinel1_frequency", -9999.0)
    s2 = _write_test_raster(tmp_path / "s2.tif", grid, support, "sentinel2_frequency", -9999.0)
    landsat = _write_test_raster(tmp_path / "landsat.tif", grid, support, "landsat_frequency", -9999.0)
    jrc = _write_test_raster(
        tmp_path / "jrc.tif", grid, (support * 100).astype("uint8"), "jrc_occurrence", 255
    )
    observed_geometry = box(390090, 1220090, 390360, 1220540)
    observed = gpd.GeoDataFrame(geometry=[observed_geometry], crs=grid.crs).to_crs("EPSG:4326")
    observed_path = tmp_path / "observed.geojson"
    observed.to_file(observed_path, driver="GeoJSON")
    dam = gpd.GeoDataFrame(
        geometry=[LineString([(390060, 1220060), (390390, 1220060)])],
        crs=grid.crs,
    ).to_crs("EPSG:4326")
    dam_path = tmp_path / "dam.gpkg"
    dam.to_file(dam_path, driver="GPKG")
    seed_x, seed_y = rasterio.transform.xy(grid.transform, 5, 5)
    seed_lon, seed_lat = __import__("pyproj").Transformer.from_crs(
        grid.crs, "EPSG:4326", always_xy=True
    ).transform(seed_x, seed_y)
    area_path = tmp_path / "dahiti-area.csv"
    pd.DataFrame([{"date": "2026-01-01", "surface_area_km2": 1400.0}]).to_csv(area_path, index=False)
    args = SimpleNamespace(
        output_directory=tmp_path / "qc",
        dem=dem,
        sentinel1=s1,
        sentinel2=s2,
        landsat=landsat,
        jrc=jrc,
        observed_envelope=observed_path,
        dam_cut_line=dam_path,
        dahiti_area=area_path,
        upstream_seed_lonlat=(seed_lon, seed_lat),
        dam_barrier_width_m=60.0,
        evidence_support_buffer_m=0.0,
        uncertainty_width_m=30.0,
        source_periods_json="{}",
        mode="OBSERVED_CONNECTED_ENVELOPE",
        dem_datum_compatible=False,
    )
    first = build_boundary_qc_package(args)
    second = build_boundary_qc_package(args)
    assert first["geometry_checksum"] == second["geometry_checksum"]
    assert first["candidate_mode"] == "OBSERVED_CONNECTED_ENVELOPE"
    assert first["design_level_threshold_applied"] is False
    assert len(list((args.output_directory / "figures").glob("*.png"))) == 25
    args.mode = "DESIGN_LEVEL_TERRAIN_CONDITIONED"
    with pytest.raises(ValueError, match="DEM_CONDITIONED_BOUNDARY_DEFERRED_DATUM_PENDING"):
        build_boundary_qc_package(args)


def test_dahiti_area_is_optional_for_observed_connected_boundary(tmp_path):
    grid = _small_grid()
    support = np.zeros((20, 20), dtype="float32")
    support[2:17, 3:12] = 0.8
    dem = _write_test_raster(
        tmp_path / "dem.tif", grid, np.full((20, 20), 700, dtype="float32"), "dem", -9999.0
    )
    paths = {
        name: _write_test_raster(
            tmp_path / f"{name}.tif",
            grid,
            (support * 100).astype("uint8") if name == "jrc" else support,
            "jrc_occurrence" if name == "jrc" else f"{name}_frequency",
            255 if name == "jrc" else -9999.0,
        )
        for name in ("sentinel1", "sentinel2", "landsat", "jrc")
    }
    observed = _write_test_raster(
        tmp_path / "observed.tif", grid, (support > 0).astype("uint8"), "observed_water_envelope", 255
    )
    dam = gpd.GeoDataFrame(
        geometry=[LineString([(390060, 1220060), (390390, 1220060)])], crs=grid.crs
    ).to_crs("EPSG:4326")
    dam_path = tmp_path / "dam.gpkg"
    dam.to_file(dam_path, driver="GPKG")
    x, y = rasterio.transform.xy(grid.transform, 5, 5)
    lon, lat = __import__("pyproj").Transformer.from_crs(
        grid.crs, "EPSG:4326", always_xy=True
    ).transform(x, y)
    args = SimpleNamespace(
        output_directory=tmp_path / "qc",
        dem=dem,
        sentinel1=paths["sentinel1"],
        sentinel2=paths["sentinel2"],
        landsat=paths["landsat"],
        jrc=paths["jrc"],
        observed_envelope=observed,
        dam_cut_line=dam_path,
        dahiti_area=None,
        upstream_seed_lonlat=(lon, lat),
        dam_barrier_width_m=60.0,
        evidence_support_buffer_m=0.0,
        uncertainty_width_m=30.0,
        source_periods_json="{}",
        mode="OBSERVED_CONNECTED_ENVELOPE",
        dem_datum_compatible=False,
        boundary_version="GERD_ANALYTICAL_BOUNDARY_V1_CANDIDATE_SEED_A",
    )
    result = build_boundary_qc_package(args)
    assert result["dahiti_area_status"] == "DAHITI_AREA_VALIDATION_PENDING"
    assert result["status"] == "GENERATED_PENDING_HUMAN_SCIENTIFIC_REVIEW"
    assert result["boundary_version"].endswith("SEED_A")


def test_directional_discovery_aoi_expands_only_contacted_edges():
    expanded = expand_bounds_directionally(
        [34.8, 10.3, 35.4, 11.25],
        {"north": 2, "south": 3, "east": 0, "west": 0},
        {"north": 0.15, "south": 0.15, "east": 0.15, "west": 0.15},
    )
    assert expanded == pytest.approx((34.8, 10.15, 35.4, 11.4))


def test_discovery_aoi_converges_only_after_two_stable_expansions_and_no_edge_contact():
    iterations = [
        {"edge_contact_pixels": {"north": 3}, "area_change_relative": None},
        {"edge_contact_pixels": {"north": 1}, "area_change_relative": 0.004},
        {
            "edge_contact_pixels": {edge: 0 for edge in ("north", "south", "east", "west")},
            "area_change_relative": 0.003,
        },
    ]
    result = discovery_convergence(
        iterations,
        relative_tolerance=0.005,
        successive_stable_expansions_required=2,
    )
    assert result["converged"]


def test_discovery_aoi_nonconvergence_and_maximum_expansion_fail_closed():
    result = discovery_convergence(
        [{"edge_contact_pixels": {"south": 5}, "area_change_relative": 0.0}],
        relative_tolerance=0.005,
        successive_stable_expansions_required=2,
    )
    assert not result["converged"]
    with pytest.raises(ValueError, match="DISCOVERY_AOI_CONVERGENCE_NOT_REACHED"):
        expand_bounds_directionally(
            [34.8, 10.15, 35.4, 11.25],
            {"south": 1},
            {"north": 0.15, "south": 0.15, "east": 0.15, "west": 0.15},
            original_bounds=[34.8, 10.3, 35.4, 11.25],
            maximum_directional_expansion_degrees=0.15,
        )


def test_common_grid_checksum_changes_after_discovery_expansion():
    config = yaml.safe_load((ROOT / "config/gerd_boundary_inputs.yaml").read_text())
    original = derive_common_grid(config)
    config["query_aoi"]["bounds_wgs84"][1] -= 0.15
    expanded = derive_common_grid(config)
    assert expanded.checksum != original.checksum
    assert expanded.height > original.height


def test_edge_contact_counts_rejects_touching_seed_support():
    mask = np.zeros((10, 10), dtype=bool)
    mask[-1, 4:7] = True
    assert edge_contact_counts(mask, edge_width_pixels=2)["south"] == 3


def test_observational_uncertainty_is_classified_without_design_datum():
    candidate = np.zeros((20, 20), dtype=bool)
    candidate[4:16, 4:16] = True
    s1 = candidate.astype("float32")
    s2 = s1.copy()
    s2[:, 10:] = 0
    landsat = s1.copy()
    result = observational_uncertainty_classes(
        candidate=candidate,
        frequencies=(s1, s2, landsat),
        jrc_occurrence=s1 * 100,
    )
    assert result.low_pixels > 0
    assert result.medium_pixels + result.high_pixels > 0
    assert set(np.unique(result.classes)).issubset({0, 1, 2, 3})


def test_fast_api_scientific_input_overlay_never_marks_candidate_approved(tmp_path, monkeypatch):
    from core.api import reservoir_state

    (tmp_path / "boundary_qc").mkdir(parents=True)
    (tmp_path / "boundary_discovery").mkdir(parents=True)
    (tmp_path / "boundary_qc/boundary_qc_manifest.json").write_text(
        json.dumps(
            {
                "status": "GERD_ANALYTICAL_BOUNDARY_VARIANTS_GENERATED_AWAITING_HUMAN_REVIEW",
                "candidate_variants": [
                    {
                        "boundary_version": "candidate-A",
                        "geometry_checksum": "abc",
                        "area_km2": 1500,
                        "perimeter_km": 600,
                        "approval_state": "GENERATED_PENDING_HUMAN_SCIENTIFIC_REVIEW",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "vertical_datum_audit.json").write_text(
        json.dumps({"status": "REFERENCE_PENDING_DATUM_VALIDATION"}), encoding="utf-8"
    )
    (tmp_path / "gerd_v2_scientific_approval_package.yaml").write_text(
        yaml.safe_dump(
            {
                "package_status": "PENDING_HUMAN_SCIENTIFIC_REVIEW",
                "boundary": {"decision": "PENDING"},
                "working_datum": {"decision": "PENDING"},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(reservoir_state, "GERD_GOVERNANCE", tmp_path)
    result = reservoir_state._gerd_scientific_input_overlay("GERD")
    assert result["boundary_candidate_status"].endswith("AWAITING_HUMAN_REVIEW")
    assert result["datum_decision_status"] == "REFERENCE_PENDING_DATUM_VALIDATION"
    assert result["remaining_scientific_decisions"] == ["boundary", "working_datum"]
    assert result["candidate_boundary_variants"][0]["approval_state"].startswith("GENERATED_PENDING")
