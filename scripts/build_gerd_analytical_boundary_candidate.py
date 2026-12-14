#!/usr/bin/env python3
"""Build maximum-observed-water envelope evidence from governed masks.

This spatial union is evidence for the connected multi-source boundary builder;
it is not itself an analytical boundary and can never authorize area products.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
from shapely import make_valid, to_wkb

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data/output_corrected/water_mask_polygons/water_mask_timeline_all.geojson"
DEFAULT_OUTPUT = ROOT / "outputs/basin_kinematics_v2/gerd/analytical_boundary_candidate"
DESIGN_FULL_SUPPLY_AREA_KM2 = 1874.0


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def geometry_checksum(geometry) -> str:
    normalized = geometry.normalize()
    return hashlib.sha256(to_wkb(normalized, byte_order=1, include_srid=False)).hexdigest()


def build_candidate(input_path: Path, output_directory: Path) -> dict:
    source = gpd.read_file(input_path)
    if source.empty or source.crs is None:
        raise ValueError("candidate input must contain georeferenced water polygons")
    if not source.geometry.notna().all() or source.geometry.is_empty.any():
        raise ValueError("candidate input contains null or empty geometry")
    invalid = ~source.geometry.is_valid
    invalid_count = int(invalid.sum())
    if invalid_count:
        # Preserve the governed inputs and repair only the review candidate.
        source = source.copy()
        source.loc[invalid, "geometry"] = source.loc[invalid, "geometry"].map(make_valid)
        source = source.explode(index_parts=False, ignore_index=True)
        source = source[source.geometry.geom_type.isin({"Polygon", "MultiPolygon"})].copy()
        if source.empty or not source.geometry.is_valid.all():
            raise ValueError("source geometry repair did not yield valid polygonal inputs")

    metric = source.to_crs("EPSG:32636")
    union_metric = metric.geometry.union_all()
    if union_metric.is_empty or not union_metric.is_valid:
        raise ValueError("candidate union is empty or invalid")
    area_km2 = float(union_metric.area / 1_000_000)
    candidate = gpd.GeoDataFrame(
        [
            {
                "evidence_version": "gerd_maximum_observed_water_envelope_v1",
                "approval_status": "EVIDENCE_ONLY_NOT_ANALYTICAL_BOUNDARY",
                "authorized_use": "ANALYTICAL_BOUNDARY_INPUT_EVIDENCE_ONLY",
                "source_count": int(len(source)),
                "area_km2": area_km2,
                "design_area_km2": DESIGN_FULL_SUPPLY_AREA_KM2,
                "design_coverage": area_km2 / DESIGN_FULL_SUPPLY_AREA_KM2,
                "geometry": union_metric,
            }
        ],
        crs="EPSG:32636",
    ).to_crs("EPSG:4326")
    if not candidate.geometry.is_valid.all():
        candidate = candidate.copy()
        candidate["geometry"] = candidate.geometry.map(make_valid)
        candidate = candidate.explode(index_parts=False, ignore_index=True)
        candidate = candidate[candidate.geometry.geom_type.isin({"Polygon", "MultiPolygon"})].copy()
        if candidate.empty or not candidate.geometry.is_valid.all():
            raise ValueError("WGS84 evidence geometry repair did not yield valid polygonal output")
        candidate = gpd.GeoDataFrame(
            [
                {
                    **candidate.iloc[0].drop(labels="geometry").to_dict(),
                    "geometry": candidate.geometry.union_all(),
                }
            ],
            crs="EPSG:4326",
        )
    checksum = geometry_checksum(candidate.geometry.iloc[0])
    output_directory.mkdir(parents=True, exist_ok=True)
    gpkg = output_directory / "gerd_maximum_observed_water_envelope_v1.gpkg"
    candidate.to_file(gpkg, layer="observed_water_envelope", driver="GPKG")

    source_inventory = []
    for index, row in source.iterrows():
        source_inventory.append(
            {
                "feature_index": int(index) if isinstance(index, int) else str(index),
                "date": str(row.get("date")) if row.get("date") is not None else None,
                "declared_area_km2": (
                    float(row.get("area_km2")) if row.get("area_km2") is not None else None
                ),
                "geometry_area_km2": float(metric.loc[index].geometry.area / 1_000_000),
            }
        )
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest = {
        "status": "OBSERVED_WATER_ENVELOPE_EVIDENCE_ONLY_NOT_ANALYTICAL_BOUNDARY",
        "generated_at": now,
        "input_path": str(input_path.resolve()),
        "input_sha256": sha256_file(input_path),
        "output_path": str(gpkg.resolve()),
        "geometry_checksum": checksum,
        "crs": "EPSG:4326",
        "geometry_valid": bool(candidate.geometry.is_valid.all()),
        "area_km2": area_km2,
        "official_design_full_supply_area_km2": DESIGN_FULL_SUPPLY_AREA_KM2,
        "observed_union_to_design_area_ratio": area_km2 / DESIGN_FULL_SUPPLY_AREA_KM2,
        "source_feature_count": int(len(source)),
        "source_invalid_geometry_count": invalid_count,
        "source_geometry_repair_method": "shapely.make_valid on candidate copy",
        "source_inventory": source_inventory,
        "limitations": [
            "Observed high-water union is smaller than the official full-supply design area.",
            "Historical mask lineage contains sensor-derived geometry and requires visual QC.",
            "This observed envelope is not an analytical, legal, or authoritative boundary candidate.",
            "A connected DEM, dam barrier, and multi-source evidence build is still required.",
        ],
        "production_registry_modified": False,
    }
    manifest_path = output_directory / "gerd_maximum_observed_water_envelope_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    review = {
        "evidence_version": "gerd_maximum_observed_water_envelope_v1",
        "geometry_checksum": checksum,
        "reviewer": None,
        "review_date": None,
        "decision": "EVIDENCE_ONLY",
        "approved_for_imagery_area": False,
        "requires_regeneration": None,
        "checks": {
            "dam_and_downstream_exclusion": "PENDING",
            "tributary_false_water_exclusion": "PENDING",
            "full_supply_envelope_coverage": "PENDING",
            "disconnected_components": "PENDING",
            "historical_mask_outliers": "PENDING",
            "design_area_difference": "PENDING",
        },
        "comments": None,
    }
    review_path = output_directory / "gerd_maximum_observed_water_envelope_review.json"
    review_path.write_text(json.dumps(review, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {**manifest, "manifest_path": str(manifest_path), "review_path": str(review_path)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-vector", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-directory", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = build_candidate(args.input_vector, args.output_directory)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
