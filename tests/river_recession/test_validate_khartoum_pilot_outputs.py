from __future__ import annotations

import builtins
import csv
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from scripts.river_recession import validate_khartoum_pilot_outputs as pilot_qc


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture_bbox() -> tuple[float, float, float, float]:
    from pyproj import Transformer

    transform = Transformer.from_crs(32636, 4326, always_xy=True)
    points = [transform.transform(x, y) for x, y in (
        (440000, 1720000), (440120, 1720000), (440000, 1720120), (440120, 1720120)
    )]
    return (
        min(item[0] for item in points), min(item[1] for item in points),
        max(item[0] for item in points), max(item[1] for item in points),
    )


def _write_cog(path: Path, array: np.ndarray, scale: int) -> None:
    import rasterio
    from rasterio.shutil import copy as rio_copy
    from rasterio.transform import Affine

    path.parent.mkdir(parents=True, exist_ok=True)
    source_path = path.with_suffix(".source.tif")
    with rasterio.open(
        source_path, "w", driver="GTiff", width=array.shape[1], height=array.shape[0],
        count=1, dtype="uint8", crs="EPSG:32636",
        transform=Affine(scale, 0, 440000, 0, -scale, 1720120),
        nodata=255, tiled=True, compress="DEFLATE",
    ) as dataset:
        dataset.write(array, 1)
    rio_copy(source_path, path, driver="COG", compress="DEFLATE", overview_resampling="nearest")
    source_path.unlink()


def _arrays(scale: int, kind: str) -> np.ndarray:
    size = 120 // scale
    result = np.zeros((size, size), dtype=np.uint8)
    if kind == "valid":
        result[:] = 1
    elif kind == "mndwi":
        result[1:-1, 1:size // 2 + 1] = 1
    elif kind == "awei":
        result[1:-1, 2:size // 2 + 2] = 1
    elif kind == "xor":
        result = np.logical_xor(_arrays(scale, "mndwi") == 1, _arrays(scale, "awei") == 1).astype(np.uint8)
    else:
        result[1:-1, 1:-1] = 1
    return result


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _build_fixture(tmp_path: Path, *, manual: bool = True):
    from PIL import Image

    root = tmp_path / "pilot"
    downloads = []
    task_rows = []
    raster_by_key: dict[str, tuple[Path, np.ndarray, int]] = {}
    for sensor, method, artifact_type, scale, logical_key in pilot_qc.REQUIRED_ARTIFACTS:
        period = "1984_03_to_2021_12_june_only" if sensor == "JRC-GSW" else pilot_qc.PERIOD_ID
        if logical_key.endswith("valid"):
            kind = "valid"
        elif logical_key == "s2_mndwi":
            kind = "mndwi"
        elif logical_key == "s2_awei":
            kind = "awei"
        elif logical_key == "s2_disagreement":
            kind = "xor"
        else:
            kind = "water"
        array = _arrays(scale, kind)
        path = root / "rasters" / f"{logical_key}.tif"
        _write_cog(path, array, scale)
        job_id = f"fixture-{logical_key}"
        digest = _sha(path)
        downloads.append({
            "internal_job_id": job_id,
            "period": period,
            "sensor": sensor,
            "processing_method": method,
            "artifact_type": artifact_type,
            "output_path": str(path.relative_to(root)),
            "checksum": digest,
        })
        task_rows.append({
            "internal_job_id": job_id,
            "status": "COMPLETED",
            "output_checksum": digest,
            "time_start": pilot_qc.PERIOD_START if sensor != "JRC-GSW" else "1984-03-01",
            "time_end": pilot_qc.PERIOD_END_EXCLUSIVE if sensor != "JRC-GSW" else "2022-01-01",
        })
        raster_by_key[logical_key] = (path, array, scale)

    timestamp = int(datetime(2026, 6, 15, tzinfo=timezone.utc).timestamp() * 1000)
    preview_rows = []
    for method in sorted(pilot_qc.FULL_PREVIEW_METHODS):
        preview_path = root / "figures" / f"{method.lower()}.png"
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 24), (20, 80, 120)).save(preview_path, format="PNG")
        preview_rows.append({
            "period": pilot_qc.PERIOD_ID,
            "sensor": "fixture",
            "method_id": method,
            "output_path": str(preview_path.relative_to(root)),
            "checksum": _sha(preview_path),
            "width": 32,
            "height": 24,
        })
    manifest = {
        "status": "PILOT_EXECUTION_COMPLETE_PENDING_QC_REVIEW",
        "study_aoi_id": pilot_qc.AOI_ID,
        "periods": [pilot_qc.PERIOD_ID],
        "processing_version": "fixture-v1",
        "selected_s1_orbit": {
            "orbitProperties_pass": "DESCENDING",
            "relativeOrbitNumber_start": 21,
        },
        "s1_inventory": {pilot_qc.PERIOD_ID: [{
            "system:index": "S1_FIXTURE",
            "system:time_start": timestamp,
            "orbitProperties_pass": "DESCENDING",
            "relativeOrbitNumber_start": 21,
            "instrumentMode": "IW",
            "resolution_meters": 10,
            "transmitterReceiverPolarisation": ["VV", "VH"],
        }]},
        "s2_inventory": {pilot_qc.PERIOD_ID: {
            "source_image_ids": ["S2_FIXTURE"],
            "mgrs_tiles": ["36PWC"],
            "acquisition_times_ms": [timestamp],
            "scene_cloud_percentages": [5.0],
        }},
        "s1_threshold_metadata": {pilot_qc.PERIOD_ID: {
            "threshold": -16.2,
            "histogram_support": 1000,
            "histogram_pixel_count": 1000,
        }},
        "processing_metadata": {
            "Sentinel-1": {"threshold_method": "OTSU_PER_AOI_PERIOD", "morphology": "NONE"},
            "Sentinel-2": {
                "cloud_mask_method": "SCL_CLEAR_4_5_6_7_AND_QA60_BITS_10_11_CLEAR",
                "shadow_mask_applied": True,
            },
        },
        "downloads": downloads,
        "qc_previews": preview_rows,
    }
    manifest_path = root / "manifests" / "khartoum_area_pilot_run.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    task_log = root / "logs" / "earth_engine_tasks.csv"
    _write_csv(task_log, task_rows)

    metric_rows = []
    for sensor, method, key, threshold in (
        ("Sentinel-1", "VV_OTSU_PER_AOI_PRIMARY_ORBIT", "s1_water", -16.2),
        ("Sentinel-2", "SCL_QA60_MNDWI_THRESHOLD_0", "s2_mndwi", 0),
        ("Sentinel-2", "SCL_QA60_AWEI_SH_THRESHOLD_0", "s2_awei", 0),
    ):
        _path, array, scale = raster_by_key[key]
        water_area = float(np.count_nonzero(array == 1) * scale * scale / 1_000_000)
        valid_key = "s1_valid" if sensor == "Sentinel-1" else "s2_valid"
        valid_array = raster_by_key[valid_key][1]
        valid_area = float(np.count_nonzero(valid_array == 1) * scale * scale / 1_000_000)
        metric_rows.append({
            "period": pilot_qc.PERIOD_ID,
            "sensor": sensor,
            "processing_method": method,
            "water_surface_area_km2": water_area,
            "valid_area_km2": valid_area,
            "valid_fraction": 1,
            "water_fraction": water_area / valid_area,
            "area_method": "EE_PIXEL_AREA_SUM",
            "analysis_crs": "EPSG:32636",
            "analysis_scale_m": scale,
            "area_crs_scope": "KHARTOUM_PILOT_ONLY",
            "source_sensor": sensor,
            "source_mask_method": method,
            "source_scene_count": 1,
            "source_date_start": pilot_qc.PERIOD_START,
            "source_date_end_exclusive": pilot_qc.PERIOD_END_EXCLUSIVE,
            "threshold": threshold,
            "quality_flags": "PILOT_METHOD_NOT_FINAL",
            "source_class": "SATELLITE_RETRIEVAL",
            "processing_version": "fixture-v1",
            "orbit_or_tile": "fixture-orbit" if sensor == "Sentinel-1" else "36PWC",
            "cloud_fraction": "" if sensor == "Sentinel-1" else 0.05,
        })
    metrics_path = root / "tables" / "pilot_water_area_metrics.csv"
    _write_csv(metrics_path, metric_rows)

    comparison_rows = []
    comparison_methods = (
        ("S1_VV_OTSU", "S2_MNDWI"),
        ("S1_VV_OTSU", "S2_AWEI_SH"),
        ("S2_MNDWI", "S2_AWEI_SH"),
        ("S1_VV_OTSU", "JRC_JUNE_REFERENCE"),
        ("S2_MNDWI", "JRC_JUNE_REFERENCE"),
        ("S2_AWEI_SH", "JRC_JUNE_REFERENCE"),
        ("S1_VV_OTSU", "JRC_MAXIMUM_ENVELOPE"),
        ("S2_MNDWI", "JRC_MAXIMUM_ENVELOPE"),
        ("S2_AWEI_SH", "JRC_MAXIMUM_ENVELOPE"),
    )
    sensor_for = {
        "S1": "Sentinel-1", "S2": "Sentinel-2", "JRC": "JRC-GSW",
    }
    for candidate_method, reference_method in comparison_methods:
        comparison_scale = 30 if reference_method.startswith("JRC_") else 20
        comparison_rows.append({
            "period": pilot_qc.PERIOD_ID,
            "candidate_method": candidate_method,
            "reference_method": reference_method,
            "common_valid_area_km2": 0.0144,
            "intersection_area_km2": 0.004,
            "union_area_km2": 0.008,
            "disagreement_area_km2": 0.004,
            "jaccard_index": 0.5,
            "area_method": "EE_PIXEL_AREA_SUM",
            "analysis_crs": "EPSG:32636",
            "analysis_scale_m": comparison_scale,
            "area_crs_scope": "KHARTOUM_PILOT_ONLY",
            "comparison_crs": "EPSG:32636",
            "comparison_scale_m": comparison_scale,
            "source_sensor": "|".join((
                sensor_for[candidate_method.split("_", 1)[0]],
                sensor_for[reference_method.split("_", 1)[0]],
            )),
            "source_mask_method": f"{candidate_method}|{reference_method}",
            "valid_fraction": 1,
            "processing_version": "fixture-v2",
        })
    comparisons_path = root / "tables" / "pilot_sensor_comparison.csv"
    _write_csv(comparisons_path, comparison_rows)

    manual_path = None
    if manual:
        manual_path = root / "qc" / "manual_review.json"
        manual_path.parent.mkdir(parents=True, exist_ok=True)
        manual_path.write_text(json.dumps({
            "period_id": pilot_qc.PERIOD_ID,
            "status": "APPROVED_FOR_2025_PERIOD",
            "reviewed_by": "fixture-reviewer",
            "reviewed_at_utc": "2026-07-18T17:00:00Z",
            "reviews": {item: "PASS" for item in pilot_qc.MANUAL_REVIEW_ITEMS},
        }), encoding="utf-8")
    return root, manifest_path, metrics_path, comparisons_path, task_log, manual_path, raster_by_key


def _build_previous_fixture(tmp_path: Path):
    fixture = _build_fixture(tmp_path)
    root, reference_manifest_path, metrics_2026, comparisons_2026, task_log, _manual, _rasters = fixture
    reference = json.loads(reference_manifest_path.read_text(encoding="utf-8"))
    downloads = []
    task_rows = list(csv.DictReader(task_log.open(encoding="utf-8", newline="")))
    for item in reference["downloads"][:6]:
        source = root / item["output_path"]
        target = root / "rasters" / f"previous_{source.name}"
        shutil.copyfile(source, target)
        logical = item["internal_job_id"].removeprefix("fixture-")
        job_id = f"fixture-previous-{logical}"
        digest = _sha(target)
        downloads.append({
            **item,
            "internal_job_id": job_id,
            "period": pilot_qc.PREVIOUS_PERIOD_ID,
            "output_path": str(target.relative_to(root)),
            "checksum": digest,
        })
        task_rows.append({
            "internal_job_id": job_id,
            "status": "COMPLETED",
            "output_checksum": digest,
            "time_start": pilot_qc.PREVIOUS_PERIOD_START,
            "time_end": pilot_qc.PREVIOUS_PERIOD_END_EXCLUSIVE,
        })
    _write_csv(task_log, task_rows)
    previous_timestamp = int(datetime(2025, 6, 15, tzinfo=timezone.utc).timestamp() * 1000)
    previews = []
    for item in reference["qc_previews"]:
        source = root / item["output_path"]
        target = root / "figures" / f"previous_{source.name}"
        shutil.copyfile(source, target)
        previews.append({
            **item,
            "period": pilot_qc.PREVIOUS_PERIOD_ID,
            "output_path": str(target.relative_to(root)),
            "checksum": _sha(target),
        })
    previous = {
        "status": "PILOT_EXECUTION_COMPLETE_PENDING_QC_REVIEW",
        "execution_phase": "JUNE_2025_AFTER_2026_QC",
        "study_aoi_id": pilot_qc.AOI_ID,
        "periods": [pilot_qc.PREVIOUS_PERIOD_ID],
        "processing_version": "fixture-v1",
        "selected_s1_orbit": reference["selected_s1_orbit"],
        "s1_inventory": {pilot_qc.PREVIOUS_PERIOD_ID: [{
            **reference["s1_inventory"][pilot_qc.PERIOD_ID][0],
            "system:index": "S1_2025_FIXTURE",
            "system:time_start": previous_timestamp,
        }]},
        "s2_inventory": {pilot_qc.PREVIOUS_PERIOD_ID: {
            **reference["s2_inventory"][pilot_qc.PERIOD_ID],
            "source_image_ids": ["S2_2025_FIXTURE"],
            "acquisition_times_ms": [previous_timestamp],
        }},
        "s1_threshold_metadata": {pilot_qc.PREVIOUS_PERIOD_ID: {
            "threshold": -15.8,
            "histogram_support": 900,
            "histogram_pixel_count": 900,
        }},
        "processing_metadata": reference["processing_metadata"],
        "downloads": downloads,
        "qc_previews": previews,
    }
    previous_manifest = root / "manifests" / pilot_qc.DEFAULT_PREVIOUS_MANIFEST_NAME
    previous_manifest.write_text(json.dumps(previous), encoding="utf-8")
    metrics = list(csv.DictReader(metrics_2026.open(encoding="utf-8", newline="")))
    for row in metrics:
        row["period"] = pilot_qc.PREVIOUS_PERIOD_ID
        row["source_date_start"] = pilot_qc.PREVIOUS_PERIOD_START
        row["source_date_end_exclusive"] = pilot_qc.PREVIOUS_PERIOD_END_EXCLUSIVE
    metrics_path = root / "tables" / "pilot_water_area_metrics_2025_06.csv"
    _write_csv(metrics_path, metrics)
    comparisons = list(csv.DictReader(comparisons_2026.open(encoding="utf-8", newline="")))
    for row in comparisons:
        row["period"] = pilot_qc.PREVIOUS_PERIOD_ID
    comparisons_path = root / "tables" / "pilot_sensor_comparison_2025_06.csv"
    _write_csv(comparisons_path, comparisons)
    manual_path = root / "qc" / "manual_review_2025.json"
    manual_path.write_text(json.dumps({
        "period_id": pilot_qc.PREVIOUS_PERIOD_ID,
        "status": "REVIEW_COMPLETE_2025_PERIOD",
        "reviewed_by": "fixture-reviewer",
        "reviewed_at_utc": "2026-07-18T17:00:00Z",
        "reviews": {item: "PASS" for item in pilot_qc.PREVIOUS_MANUAL_REVIEW_ITEMS},
    }), encoding="utf-8")
    return (
        root, previous_manifest, reference_manifest_path, metrics_path,
        comparisons_path, task_log, manual_path,
    )


def _validate(fixture, *, stage: str = "full"):
    root, manifest, metrics, comparisons, tasks, manual, _rasters = fixture
    return pilot_qc.validate(
        root,
        manifest_paths=[manifest],
        reference_manifest_path=None,
        stage=stage,
        metrics_path=metrics if stage == "full" else None,
        comparisons_path=comparisons if stage == "full" else None,
        task_log_path=tasks,
        manual_review_path=manual,
        contact_sheet_path=root / "figures" / f"{stage}_contact_sheet.png",
        expected_bbox_wgs84=_fixture_bbox(),
    )


def test_fixture_passes_automated_and_manual_gate(tmp_path: Path):
    report, gate = _validate(_build_fixture(tmp_path))
    assert report["status"] == "QC_PASSED"
    assert report["failure_count"] == 0
    assert gate["status"] == "APPROVED_FOR_2025_PERIOD"
    assert gate["next_period_execution_allowed"] is True
    assert gate["earth_engine_tasks_submitted"] == 0
    assert len(report["local_qc_figures"]) == 8
    assert all(Path(item["output_path"]).is_file() for item in report["local_qc_figures"])
    assert report["visual_qc_scope"]["visual_review_automated"] is False


def test_canary_gate_uses_first_phase_contract(tmp_path: Path):
    fixture = _build_fixture(tmp_path)
    manual_path = fixture[5]
    assert manual_path is not None
    manual_path.write_text(json.dumps({
        "period_id": pilot_qc.PERIOD_ID,
        "status": "APPROVED_AFTER_FIRST_OUTPUT_QC",
        "reviewed_by": "fixture-reviewer",
        "reviewed_at_utc": "2026-07-18T17:00:00Z",
        "reviews": {item: "PASS" for item in pilot_qc.CANARY_MANUAL_REVIEW_ITEMS},
    }), encoding="utf-8")
    report, gate = _validate(fixture, stage="canary")
    assert report["status"] == "QC_PASSED"
    assert set(report["raster_summary"]) == {"s1_water"}
    assert gate["status"] == "APPROVED_AFTER_FIRST_OUTPUT_QC"
    assert gate["next_period_id"] == "2026_06_REMAINDER"
    assert gate["next_period_execution_allowed"] is True
    assert (fixture[0] / "figures" / "canary_contact_sheet.png").is_file()
    assert len(report["local_qc_figures"]) == 2


def test_previous_period_qc_has_six_current_cogs_and_no_next_gate(tmp_path: Path):
    (
        root, manifest, reference_manifest, metrics, comparisons, task_log,
        manual,
    ) = _build_previous_fixture(tmp_path)
    report, completion = pilot_qc.validate(
        root, manifest_paths=[manifest],
        reference_manifest_path=reference_manifest, stage="previous",
        metrics_path=metrics, comparisons_path=comparisons,
        task_log_path=task_log, manual_review_path=manual,
        contact_sheet_path=root / "figures" / "previous_mask_contact_sheet.png",
        expected_bbox_wgs84=_fixture_bbox(),
    )
    assert report["status"] == "QC_PASSED"
    assert report["period_id"] == pilot_qc.PREVIOUS_PERIOD_ID
    assert report["current_period_cog_count"] == 6
    assert report["fixed_jrc_visual_reference_cog_count"] == 3
    assert report["jrc_reference_use"] == "VISUAL_COMPARISON_ONLY_FROM_CHECKSUM_PINNED_JUNE_2026_OUTPUTS"
    assert len(report["local_qc_figures"]) == 8
    assert completion["status"] == "QC_COMPLETE_2025_PERIOD"
    assert completion["next_period_id"] is None
    assert completion["next_period_execution_allowed"] is None
    assert completion["no_next_period_gate"] is True


def test_automated_pass_does_not_replace_visual_review(tmp_path: Path):
    report, gate = _validate(_build_fixture(tmp_path, manual=False))
    assert report["status"] == "AUTOMATED_QC_PASSED_MANUAL_REVIEW_REQUIRED"
    assert report["automated_qc_passed"] is True
    assert gate["status"] == "BLOCKED_MANUAL_REVIEW_REQUIRED"
    assert gate["next_period_execution_allowed"] is False


def test_water_outside_valid_fails_closed(tmp_path: Path):
    fixture = _build_fixture(tmp_path)
    root, manifest_path, metrics, comparisons, tasks, manual, rasters = fixture
    path, array, scale = rasters["s1_valid"]
    array[:] = 0
    _write_cog(path, array, scale)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for item in manifest["downloads"]:
        if item["internal_job_id"] == "fixture-s1_valid":
            item["checksum"] = _sha(path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    rows = list(csv.DictReader(tasks.open(encoding="utf-8", newline="")))
    for row in rows:
        if row["internal_job_id"] == "fixture-s1_valid":
            row["output_checksum"] = _sha(path)
    _write_csv(tasks, rows)
    report, gate = pilot_qc.validate(
        root, manifest_paths=[manifest_path], reference_manifest_path=None,
        stage="full", metrics_path=metrics,
        comparisons_path=comparisons, task_log_path=tasks,
        manual_review_path=manual,
        contact_sheet_path=root / "figures" / "full_contact_sheet.png",
        expected_bbox_wgs84=_fixture_bbox(),
    )
    assert report["automated_qc_passed"] is False
    assert gate["status"] == "BLOCKED_AUTOMATED_QC_FAILED"
    assert gate["next_period_execution_allowed"] is False
    assert any(item["check_id"] == "water_within_valid" and item["status"] == "FAIL" for item in report["checks"])


def test_module_import_and_validation_never_import_earth_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    fixture = _build_fixture(tmp_path)
    real_import = builtins.__import__

    def guarded_import(name: str, *args, **kwargs):
        if name == "ee" or name.startswith("ee."):
            raise AssertionError("local QC must not import Earth Engine")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    report, gate = _validate(fixture)
    assert report["earth_engine_imported"] is False
    assert report["network_access_attempted"] is False
    assert gate["earth_engine_tasks_submitted"] == 0


def test_area_grid_metadata_mismatch_fails_closed(tmp_path: Path):
    fixture = _build_fixture(tmp_path)
    root, manifest, metrics, comparisons, tasks, manual, _rasters = fixture
    metric_rows = list(csv.DictReader(metrics.open(encoding="utf-8", newline="")))
    metric_rows[0]["analysis_scale_m"] = "20"
    _write_csv(metrics, metric_rows)
    comparison_rows = list(
        csv.DictReader(comparisons.open(encoding="utf-8", newline=""))
    )
    jrc_row = next(
        row for row in comparison_rows
        if row["reference_method"].startswith("JRC_")
    )
    jrc_row["comparison_scale_m"] = "20"
    _write_csv(comparisons, comparison_rows)

    report, gate = pilot_qc.validate(
        root,
        manifest_paths=[manifest],
        reference_manifest_path=None,
        stage="full",
        metrics_path=metrics,
        comparisons_path=comparisons,
        task_log_path=tasks,
        manual_review_path=manual,
        contact_sheet_path=root / "figures" / "invalid_grid_contact_sheet.png",
        expected_bbox_wgs84=_fixture_bbox(),
    )

    assert report["automated_qc_passed"] is False
    assert gate["status"] == "BLOCKED_AUTOMATED_QC_FAILED"
    assert any(
        item["check_id"] in {"metric_area_contract", "comparison_numeric_integrity"}
        and item["status"] == "FAIL"
        for item in report["checks"]
    )
