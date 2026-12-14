"""Reproducible provisional monitoring-boundary construction for coastal lakes.

The query AOI is used only to acquire pixels. The returned geometry is derived
from multi-source, multi-year water/wetland evidence and must pass independent
visual QC before :attr:`LakeDefinition.processing_ready` becomes true.
"""
from __future__ import annotations

import hashlib
import json
import tempfile
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from core.lakes.models import LakeDefinition

APPROVED_REVIEW_DECISIONS = {"APPROVED", "APPROVED_WITH_LIMITATIONS"}
WHOLE_LAKE_REVIEW_SCOPE = "PROVISIONAL_WHOLE_LAKE_MONITORING_ONLY"
WHOLE_LAKE_APPROVAL_STATUS = "PROVISIONAL_APPROVED_FOR_WHOLE_LAKE_MVP"
EXPECTED_REVIEW_FIGURES = {
    "acquisition_aoi",
    "sentinel2_true_colour",
    "sentinel1_reference",
    "jrc_water_occurrence",
    "landsat_historical_reference",
    "wet_season_reference",
    "dry_season_reference",
    "recent_detailed_reference",
    "candidate_mask",
    "boundary_uncertainty",
    "source_vote_fraction",
    "western_detail",
    "central_detail",
    "eastern_detail",
    "northern_margin",
    "southern_margin",
    "aquaculture_screening",
    "retained_components",
    "included_excluded_components",
    "pilot_full_difference",
}
REQUIRED_SPECIFIC_CHECKS = {
    "mediterranean_exclusion",
    "suez_canal_exclusion",
    "damietta_branch_exclusion",
    "aquaculture_exclusion",
    "retained_component_2",
    "retained_component_3",
    "internal_hole_treatment",
    "high_uncertainty_margins",
    "pilot_full_difference",
    "sentinel2_partial_coverage_handled",
}


def _end_exclusive(value: str) -> str:
    parsed = datetime.strptime(value, "%Y-%m-%d").date()
    return (parsed + timedelta(days=1)).isoformat()


def _ee_initialize():
    import os

    import ee

    project = os.getenv("GEE_PROJECT_ID") or os.getenv("EARTH_ENGINE_PROJECT")
    ee.Initialize(project=project) if project else ee.Initialize()
    return ee


def _mask_sentinel2(image):
    import ee

    source_image = ee.Image(image)
    scl = source_image.select("SCL")
    valid = (
        scl.neq(0)
        .And(scl.neq(1))
        .And(scl.neq(3))
        .And(scl.neq(8))
        .And(scl.neq(9))
        .And(scl.neq(10))
        .And(scl.neq(11))
    )
    scaled = source_image.select(["B2", "B3", "B4", "B5", "B8", "B11", "B12"]).multiply(0.0001)
    result = scaled.updateMask(valid).copyProperties(source_image, ["system:time_start", "system:index"])
    return ee.Image(result)


def _landsat_water(image):
    """Return one QA-masked Landsat Collection 2 MNDWI water candidate."""
    import ee

    source_image = ee.Image(image)
    zero_image = ee.Image.constant(0)
    qa = source_image.select("QA_PIXEL")
    valid = qa.bitwiseAnd(1 << 0).eq(zero_image).And(qa.bitwiseAnd(1 << 3).eq(zero_image)).And(
        qa.bitwiseAnd(1 << 4).eq(zero_image)
    )
    green = source_image.select("SR_B3").multiply(0.0000275).add(-0.2)
    swir = source_image.select("SR_B6").multiply(0.0000275).add(-0.2)
    threshold_image = ee.Image.constant(source_image.get("inwo:mndwi_threshold"))
    mndwi = green.subtract(swir).divide(green.add(swir))
    water = ee.Image(mndwi).gt(threshold_image).updateMask(valid).rename("water")
    result = ee.Image(water).copyProperties(source_image, ["system:time_start", "system:index"])
    return ee.Image(result)


def _download_geotiff(image, *, region, output: Path, scale: int = 30) -> None:
    import rasterio
    import requests
    from rasterio.shutil import copy as raster_copy

    url = image.getDownloadURL(
        {
            "name": output.stem,
            "region": region,
            "scale": scale,
            "crs": "EPSG:32636",
            "format": "GEO_TIFF",
        }
    )
    with tempfile.TemporaryDirectory(prefix="inwo-manzala-boundary-") as temp_dir:
        response = requests.get(url, timeout=300)
        response.raise_for_status()
        downloaded = Path(temp_dir) / "download"
        downloaded.write_bytes(response.content)
        source = downloaded
        if zipfile.is_zipfile(downloaded):
            with zipfile.ZipFile(downloaded) as archive:
                archive.extractall(temp_dir)
            source = next(Path(temp_dir).glob("*.tif"))
        output.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(source) as dataset:
            raster_copy(dataset, output, driver="COG", compress="DEFLATE", overview_resampling="nearest")


def materialize_boundary(
    lake: LakeDefinition,
    *,
    stage: str = "all",
    pilot: bool = False,
    resume: bool = False,
    export_destination: str | None = None,
    drive_folder: str | None = None,
    input_raster: Path | None = None,
    auto_download: bool = False,
    drive_token: Path | None = None,
    drive_client_secret: Path | None = None,
    drive_folder_id: str | None = None,
    download_directory: Path | None = None,
    drive_poll_interval: float | None = None,
    drive_appearance_timeout: float | None = None,
    redownload: bool = False,
    download_only: bool = False,
) -> dict[str, Any]:
    """Run the raster-first staged generator without synchronous vector fetches."""
    from core.analytics.lakes.boundary_staged import run_staged_boundary_generation

    return run_staged_boundary_generation(
        lake,
        stage=stage,
        pilot=pilot,
        resume=resume,
        export_destination=export_destination,
        drive_folder=drive_folder,
        input_raster=input_raster,
        auto_download=auto_download,
        drive_token=drive_token,
        drive_client_secret=drive_client_secret,
        drive_folder_id=drive_folder_id,
        download_directory=download_directory,
        drive_poll_interval=drive_poll_interval,
        drive_appearance_timeout=drive_appearance_timeout,
        redownload=redownload,
        download_only=download_only,
    )


def validate_materialized_boundary(lake: LakeDefinition) -> dict[str, Any]:
    """Validate files, metadata, lineage, geometry, and uncertainty coverage."""
    import geopandas as gpd
    import rasterio

    paths = (
        lake.geometry.provisional_path,
        lake.geometry.provisional_metadata_path,
        lake.geometry.provisional_uncertainty_path,
    )
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        return {"status": "PENDING_GENERATION", "missing": missing}
    frame = gpd.read_file(lake.geometry.provisional_path)
    metadata = json.loads(lake.geometry.provisional_metadata_path.read_text(encoding="utf-8"))
    geometry = frame.geometry.iloc[0]
    checksum = hashlib.sha256(geometry.normalize().wkb).hexdigest()
    with rasterio.open(lake.geometry.provisional_uncertainty_path) as raster:
        raster_valid = raster.count == 1 and raster.crs is not None and raster.width > 0 and raster.height > 0
    checks = {
        "one_geometry": len(frame) == 1,
        "polygon": geometry.geom_type in {"Polygon", "MultiPolygon"},
        "valid_geometry": bool(geometry.is_valid and not geometry.is_empty),
        "checksum_matches": checksum == metadata.get("geometry_checksum"),
        "approved_checksum_matches": (
            not lake.geometry.approved_geometry_checksum
            or checksum == lake.geometry.approved_geometry_checksum
        ),
        "method_matches": metadata.get("method_id") == lake.geometry.provisional_method_id,
        "baseline_matches": (
            metadata.get("baseline_start") == lake.geometry.baseline_start
            and metadata.get("baseline_end") == lake.geometry.baseline_end
        ),
        "uncertainty_raster_valid": raster_valid,
        "visual_qc_passed": metadata.get("visual_qc", {}).get("status") == "PASSED",
        "visual_qc_checksum_matches": (
            metadata.get("visual_qc", {}).get("geometry_checksum") == metadata.get("geometry_checksum")
        ),
        "whole_lake_scope_only": metadata.get("visual_qc", {}).get("review_scope") == WHOLE_LAKE_REVIEW_SCOPE,
        "provisional_mvp_approved": metadata.get("approval_status") == WHOLE_LAKE_APPROVAL_STATUS,
    }
    return {
        "status": "READY" if all(checks.values()) else "VALIDATION_PENDING",
        "checks": checks,
        "metadata": metadata,
    }


def _record_legacy_visual_qc(lake: LakeDefinition, qc_document: dict[str, Any]) -> dict[str, Any]:
    """Retain validation for the pre-figure-package visual-QC schema."""
    required = {"reviewer", "reviewed_at", "status", "scenes", "published_map_comparison"}
    missing = required - set(qc_document)
    if missing:
        raise ValueError(f"visual QC record missing: {', '.join(sorted(missing))}")
    scenes = qc_document["scenes"]
    if not isinstance(scenes, list) or len(scenes) < 4:
        raise ValueError("visual QC requires at least four reviewed scenes")
    seasons = {str(item.get("season", "")).lower() for item in scenes}
    years = {str(item.get("observation_date", ""))[:4] for item in scenes}
    if not {"dry", "wet"} <= seasons or len(years - {""}) < 2:
        raise ValueError("visual QC must cover dry and wet seasons in at least two years")
    if any(item.get("status") != "PASS" or not item.get("source_scene_id") for item in scenes):
        raise ValueError("every visual-QC scene requires source_scene_id and PASS status")
    if qc_document["status"] != "PASSED":
        raise ValueError("only an explicitly PASSED review can activate the boundary")

    metadata = json.loads(lake.geometry.provisional_metadata_path.read_text(encoding="utf-8"))
    metadata["visual_qc"] = qc_document
    lake.geometry.provisional_metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return metadata


def _validated_figure_review(
    lake: LakeDefinition,
    qc_document: dict[str, Any],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    required = {
        "boundary_version",
        "geometry_checksum",
        "reviewer",
        "review_date",
        "decision",
        "accepted_for_whole_lake_mvp",
        "requires_regeneration",
        "issues",
        "comments",
        "reviewed_figures",
        "review_scope",
        "specific_checks",
        "not_approved_for",
    }
    missing = required - set(qc_document)
    if missing:
        raise ValueError(f"visual QC record missing: {', '.join(sorted(missing))}")
    if qc_document["boundary_version"] != lake.geometry.provisional_path.stem:
        raise ValueError("visual QC boundary version does not match the generated boundary")
    if qc_document["geometry_checksum"] != metadata.get("geometry_checksum"):
        raise ValueError("visual QC geometry checksum does not match the generated boundary")
    if not str(qc_document["reviewer"]).strip():
        raise ValueError("visual QC reviewer is required")
    try:
        datetime.strptime(str(qc_document["review_date"]), "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError("visual QC review_date must be YYYY-MM-DD") from exc
    if qc_document["decision"] not in APPROVED_REVIEW_DECISIONS:
        raise ValueError("visual QC decision is not an approved decision")
    if qc_document["accepted_for_whole_lake_mvp"] is not True:
        raise ValueError("visual QC must explicitly accept the whole-lake MVP")
    if qc_document["requires_regeneration"] is not False:
        raise ValueError("visual QC requiring regeneration cannot activate the boundary")
    if qc_document["review_scope"] != WHOLE_LAKE_REVIEW_SCOPE:
        raise ValueError("visual QC scope must remain provisional whole-lake monitoring only")
    reviewed = set(qc_document["reviewed_figures"])
    if reviewed != EXPECTED_REVIEW_FIGURES:
        missing_figures = sorted(EXPECTED_REVIEW_FIGURES - reviewed)
        unexpected_figures = sorted(reviewed - EXPECTED_REVIEW_FIGURES)
        raise ValueError(
            f"visual QC figure inventory mismatch; missing={missing_figures}, unexpected={unexpected_figures}"
        )
    limitations = set(qc_document["not_approved_for"])
    required_limitations = set(metadata.get("not_approved_for") or lake.geometry.not_approved_for)
    if not required_limitations <= limitations:
        raise ValueError("visual QC removed one or more mandatory approval limitations")
    specific_checks = qc_document["specific_checks"]
    if not isinstance(specific_checks, dict) or not REQUIRED_SPECIFIC_CHECKS <= set(specific_checks):
        raise ValueError("visual QC specific checks are incomplete")
    if any(str(value).startswith(("REJECTED", "PENDING")) for value in specific_checks.values()):
        raise ValueError("visual QC contains a rejected or pending specific check")
    if qc_document["decision"] == "APPROVED_WITH_LIMITATIONS" and not qc_document["issues"]:
        raise ValueError("approval with limitations requires at least one documented issue")

    root = Path(__file__).resolve().parents[3]
    report_path = (
        root
        / "outputs"
        / "lakes"
        / lake.lake_id
        / "boundary_qc"
        / "manzala_boundary_qc_validation_report.json"
    )
    if not report_path.is_file():
        raise ValueError("human-review validation report is missing")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report_checksum = report.get("artifacts", {}).get("geometry", {}).get("geometry_checksum")
    if report_checksum != metadata.get("geometry_checksum"):
        raise ValueError("human-review report geometry checksum does not match")
    if report.get("missing_reference_rasters"):
        raise ValueError("human-review report still has missing reference rasters")
    figures = report.get("figures") or []
    if len(figures) != len(EXPECTED_REVIEW_FIGURES):
        raise ValueError("human-review report does not contain all 20 figures")
    if any(not Path(item.get("path", "")).is_file() for item in figures):
        raise ValueError("one or more reviewed figure files are missing")

    normalized = dict(qc_document)
    normalized.update(
        {
            "status": "PASSED",
            "reviewed_at": qc_document["review_date"],
            "validation_report": str(report_path),
            "validation_report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
            "review_document_sha256": hashlib.sha256(
                json.dumps(qc_document, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
        }
    )
    return normalized


def _write_json_atomic(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent) as stream:
        json.dump(document, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        temporary = Path(stream.name)
    temporary.replace(path)


def record_visual_qc(lake: LakeDefinition, qc_document: dict[str, Any]) -> dict[str, Any]:
    """Record an explicit human review without broadening its approved scope."""
    if "decision" not in qc_document:
        return _record_legacy_visual_qc(lake, qc_document)
    metadata = json.loads(lake.geometry.provisional_metadata_path.read_text(encoding="utf-8"))
    visual_qc = _validated_figure_review(lake, qc_document, metadata)
    metadata["visual_qc"] = visual_qc
    metadata["visual_qc_status"] = qc_document["decision"]
    metadata["approval_status"] = WHOLE_LAKE_APPROVAL_STATUS
    metadata["approved_scope"] = WHOLE_LAKE_REVIEW_SCOPE
    metadata["approval_limitations"] = list(qc_document["not_approved_for"])
    _write_json_atomic(lake.geometry.provisional_metadata_path, metadata)
    return metadata
