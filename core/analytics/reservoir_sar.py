"""Governed monthly Sentinel-1 evidence for every configured reservoir.

This module deliberately separates *measurement* from *level estimation*.
Registry bounding boxes are sufficient for source discovery and provisional
water-extent evidence, but they are not approved analytical shorelines.  The
published product therefore remains ineligible for operational level or
storage estimates until reservoir-specific boundary and calibration gates are
promoted elsewhere in the observatory.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import yaml

COLLECTION_ID = "COPERNICUS/S1_GRD"
PROCESSING_VERSION = "inwo-reservoir-s1-evidence-1.0.0"
PRODUCT_ID = "reservoir_sentinel1_water_extent"
DEFAULT_METHOD = {
    "instrument_mode": "IW",
    "polarization": "VV",
    "water_threshold_db": -16.5,
    "threshold_uncertainty_db": 1.0,
    "scale_m": 30,
    "support_dataset": "JRC/GSW1_4/GlobalSurfaceWater",
    "support_band": "max_extent",
    "support_dilation_m": 2000,
}


def canonical_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def month_bounds(month: str) -> tuple[str, str]:
    """Return an inclusive month start and exclusive next-month start."""
    try:
        year, number = map(int, month.split("-"))
    except (AttributeError, ValueError) as exc:
        raise ValueError("month must be YYYY-MM") from exc
    if not 1 <= number <= 12 or len(month) != 7:
        raise ValueError("month must be YYYY-MM")
    if number == 12:
        return f"{year:04d}-12-01", f"{year + 1:04d}-01-01"
    return f"{year:04d}-{number:02d}-01", f"{year:04d}-{number + 1:02d}-01"


def load_reservoir_context(
    root: Path,
    reservoir_id: str,
) -> dict[str, Any]:
    """Load one reservoir AOI plus explicit scientific-governance metadata."""
    registry = yaml.safe_load((root / "reservoirs.yaml").read_text(encoding="utf-8"))
    reservoirs = registry.get("reservoirs") or {}
    if reservoir_id not in reservoirs:
        raise ValueError(f"unknown reservoir {reservoir_id!r}")
    item = reservoirs[reservoir_id]
    bbox = item.get("bbox")
    if not isinstance(bbox, list) or len(bbox) != 4:
        raise ValueError(f"reservoir {reservoir_id!r} has no valid bbox")

    governance_path = root / "config" / "basin_kinematics_v2.yaml"
    governance_document = yaml.safe_load(governance_path.read_text(encoding="utf-8"))
    governance = (governance_document.get("reservoirs") or {}).get(reservoir_id) or {}
    method = {**DEFAULT_METHOD, **(item.get("sar_analysis") or {})}
    return {
        "reservoir_id": reservoir_id,
        "display_name": item.get("display_name", reservoir_id),
        "bbox": [float(value) for value in bbox],
        "aoi_role": "SOURCE_QUERY_AND_PROVISIONAL_ANALYSIS_AOI",
        "boundary_version": governance.get(
            "boundary_version", f"{reservoir_id.lower()}_registry_query_aoi_v1"
        ),
        "boundary_checksum": governance.get("boundary_checksum") or canonical_hash(bbox),
        "boundary_authorization": governance.get(
            "boundary_authorization", "QUERY_AOI_ONLY"
        ),
        "rollout_status": governance.get("rollout_status", "SCIENTIFIC_REVIEW_REQUIRED"),
        "method": method,
    }


def _number(value: Any) -> float | None:
    resolved = value.getInfo()
    return None if resolved is None else float(resolved)


def _area_km2(ee: Any, mask: Any, region: Any, scale: int) -> float | None:
    value = (
        ee.Image.pixelArea()
        .updateMask(ee.Image(mask))
        .reduceRegion(
            reducer=ee.Reducer.sum(),
            geometry=region,
            scale=scale,
            maxPixels=10_000_000_000,
            tileScale=4,
        )
        .get("area")
    )
    area_m2 = _number(value)
    return None if area_m2 is None else area_m2 / 1_000_000.0


def analyze_month(
    ee: Any,
    context: Mapping[str, Any],
    month: str,
) -> dict[str, Any]:
    """Measure ascending and descending monthly water extent independently."""
    start, end = month_bounds(month)
    method = dict(context["method"])
    region = ee.Geometry.Rectangle(
        list(context["bbox"]), proj="EPSG:4326", geodesic=False
    )
    base = (
        ee.ImageCollection(COLLECTION_ID)
        .filterBounds(region)
        .filterDate(start, end)
        .filter(ee.Filter.eq("instrumentMode", method["instrument_mode"]))
        .filter(
            ee.Filter.listContains(
                "transmitterReceiverPolarisation", method["polarization"]
            )
        )
        .select(method["polarization"])
    )
    support = (
        ee.Image(method["support_dataset"])
        .select(method["support_band"])
        .eq(1)
        .focalMax(radius=float(method["support_dilation_m"]), units="meters")
        .clip(region)
    )
    support_area = _area_km2(ee, support, region, int(method["scale_m"]))
    passes: list[dict[str, Any]] = []
    all_scene_ids: list[str] = []
    latest_acquisition: str | None = None
    threshold = float(method["water_threshold_db"])
    uncertainty_db = float(method["threshold_uncertainty_db"])

    for pass_name in ("ASCENDING", "DESCENDING"):
        collection = base.filter(ee.Filter.eq("orbitProperties_pass", pass_name))
        count = int(collection.size().getInfo())
        if count == 0:
            continue
        scene_ids = [
            str(value)
            for value in collection.aggregate_array("system:index").getInfo()
        ]
        times_ms = [
            int(value)
            for value in collection.aggregate_array("system:time_start").getInfo()
            if value is not None
        ]
        acquisitions = [
            datetime.fromtimestamp(value / 1000.0, tz=timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            )
            for value in times_ms
        ]
        if acquisitions:
            latest_acquisition = max(latest_acquisition or acquisitions[0], max(acquisitions))

        composite = collection.median().clip(region)
        valid_support = composite.mask().reduce(ee.Reducer.min()).And(support)
        valid_area = _area_km2(ee, valid_support, region, int(method["scale_m"]))
        valid_fraction = (
            valid_area / support_area
            if valid_area is not None and support_area not in (None, 0.0)
            else None
        )
        areas = []
        for candidate_threshold in (
            threshold - uncertainty_db,
            threshold,
            threshold + uncertainty_db,
        ):
            water = composite.lt(candidate_threshold).And(support).And(valid_support)
            areas.append(_area_km2(ee, water, region, int(method["scale_m"])))
        finite_areas = [value for value in areas if value is not None]
        central_area = areas[1]
        area_uncertainty = (
            (max(finite_areas) - min(finite_areas)) / 2.0
            if len(finite_areas) >= 2
            else None
        )
        passes.append(
            {
                "orbit_pass": pass_name,
                "scene_count": count,
                "scene_ids": scene_ids,
                "acquisition_times": acquisitions,
                "latest_acquisition_time": max(acquisitions, default=None),
                "area_km2": central_area,
                "area_uncertainty_km2": area_uncertainty,
                "threshold_ensemble_db": [
                    threshold - uncertainty_db,
                    threshold,
                    threshold + uncertainty_db,
                ],
                "threshold_ensemble_area_km2": areas,
                "valid_fraction_of_support": valid_fraction,
            }
        )
        all_scene_ids.extend(scene_ids)

    pass_areas = [item["area_km2"] for item in passes if item["area_km2"] is not None]
    return {
        "status": "COMPLETED" if passes else "NO_VALID_OBSERVATION",
        "reservoir_id": context["reservoir_id"],
        "month": month,
        "period_start": start,
        "period_end_exclusive": end,
        "latest_acquisition_time": latest_acquisition,
        "collection_id": COLLECTION_ID,
        "processing_version": PROCESSING_VERSION,
        "method": "MONTHLY_MEDIAN_VV_FIXED_THRESHOLD_WITH_JRC_DILATED_SUPPORT_V1",
        "method_parameters": method,
        "query_bbox_wgs84": list(context["bbox"]),
        "aoi_role": context["aoi_role"],
        "boundary_version": context["boundary_version"],
        "boundary_checksum": context["boundary_checksum"],
        "boundary_authorization": context["boundary_authorization"],
        "rollout_status": context["rollout_status"],
        "support_area_km2": support_area,
        "passes": passes,
        "pass_mean_area_km2": (
            sum(pass_areas) / len(pass_areas) if pass_areas else None
        ),
        "cross_pass_range_km2": (
            max(pass_areas) - min(pass_areas) if len(pass_areas) >= 2 else None
        ),
        "scene_count": len(set(all_scene_ids)),
        "scene_ids": sorted(set(all_scene_ids)),
        "period_status": (
            "PRELIMINARY"
            if month >= datetime.now(timezone.utc).strftime("%Y-%m")
            else "FINAL"
        ),
        "quality_flags": [
            "QUERY_AOI_NOT_APPROVED_ANALYTICAL_BOUNDARY",
            "PROVISIONAL_FIXED_SAR_THRESHOLD",
            "LEVEL_AND_STORAGE_ESTIMATION_DISABLED",
        ],
        "eligible_for_level_estimation": False,
        "eligible_for_operational_state": False,
    }


def publish_result(
    database: Path,
    result: Mapping[str, Any],
    *,
    daily_run_id: str | None,
    upstream_input_hash: str | None,
) -> dict[str, Any]:
    """Append one immutable result revision and refresh its current pointer."""
    if result.get("status") != "COMPLETED":
        return {"inserted": 0, "revised": 0, "unchanged": 0}
    dependency_hash = canonical_hash(
        {
            "result": result,
            "upstream_input_hash": upstream_input_hash,
        }
    )
    output = {
        **dict(result),
        "dependency_hash": dependency_hash,
        "upstream_input_hash": upstream_input_hash,
    }
    output_json = json.dumps(output, sort_keys=True, default=str)
    period_start = str(result["period_start"])
    scope = str(result["reservoir_id"])
    with sqlite3.connect(database) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("BEGIN IMMEDIATE")
        existing = conn.execute(
            """SELECT revision_id FROM derived_product_revision
               WHERE product_id=? AND scope_key=? AND period_start=?
                 AND processing_version=? AND dependency_hash=?""",
            (PRODUCT_ID, scope, period_start, PROCESSING_VERSION, dependency_hash),
        ).fetchone()
        if existing:
            conn.rollback()
            return {
                "inserted": 0,
                "revised": 0,
                "unchanged": 1,
                "dependency_hash": dependency_hash,
            }
        previous = conn.execute(
            """SELECT revision_id FROM derived_product_revision
               WHERE product_id=? AND scope_key=? AND period_start=?
                 AND processing_version=? AND is_current=1
               ORDER BY revision_id DESC LIMIT 1""",
            (PRODUCT_ID, scope, period_start, PROCESSING_VERSION),
        ).fetchone()
        if previous:
            conn.execute(
                "UPDATE derived_product_revision SET is_current=0 WHERE revision_id=?",
                (previous["revision_id"],),
            )
        product_status = str(result.get("period_status") or "PRELIMINARY")
        cursor = conn.execute(
            """INSERT INTO derived_product_revision(
                   product_id,scope_key,period_start,processing_version,
                   dependency_hash,output_json,status,source_run_id,is_current,supersedes_id)
               VALUES(?,?,?,?,?,?,?,?,1,?)""",
            (
                PRODUCT_ID,
                scope,
                period_start,
                PROCESSING_VERSION,
                dependency_hash,
                output_json,
                product_status,
                daily_run_id,
                previous["revision_id"] if previous else None,
            ),
        )
        output_ref = f"/api/v1/reservoir/{scope}/sar?month={str(result['month'])}"
        conn.execute(
            """INSERT INTO derived_product_state(
                   product_id,scope_key,period_start,processing_version,
                   dependency_hash,status,output_ref,source_run_id)
               VALUES(?,?,?,?,?,?,?,?)
               ON CONFLICT(product_id,scope_key,period_start,processing_version)
               DO UPDATE SET dependency_hash=excluded.dependency_hash,
                   status=excluded.status,output_ref=excluded.output_ref,
                   source_run_id=excluded.source_run_id,
                   updated_at=strftime('%Y-%m-%dT%H:%M:%SZ','now')""",
            (
                PRODUCT_ID,
                scope,
                period_start,
                PROCESSING_VERSION,
                dependency_hash,
                product_status,
                output_ref,
                daily_run_id,
            ),
        )
        conn.commit()
    return {
        "inserted": int(previous is None),
        "revised": int(previous is not None),
        "unchanged": 0,
        "revision_id": int(cursor.lastrowid),
        "dependency_hash": dependency_hash,
    }
