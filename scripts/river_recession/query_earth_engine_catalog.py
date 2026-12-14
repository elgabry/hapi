#!/usr/bin/env python3
"""Inventory Earth Engine scene metadata for the ten river-recession AOIs.

This command performs catalog metadata queries only.  It creates no masks,
composites, exports, assets, thumbnails, or downloads.  Monthly counts are
aggregated server-side once per AOI/collection, avoiding one request per month.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import yaml

try:  # direct CLI execution and namespace-package imports are both supported
    from check_earth_engine_access import (
        DEFAULT_CONFIG,
        DEFAULT_STUDY_CONFIG,
        authentication_mode,
        classify_error,
        configured_project_id,
        initialize_existing_earth_engine,
        sanitize_error,
        utc_now,
    )
except ImportError:  # pragma: no cover - exercised when imported from repository root
    from scripts.river_recession.check_earth_engine_access import (
        DEFAULT_CONFIG,
        DEFAULT_STUDY_CONFIG,
        authentication_mode,
        classify_error,
        configured_project_id,
        initialize_existing_earth_engine,
        sanitize_error,
        utc_now,
    )


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ACCESS_QC = (
    ROOT / "outputs" / "river_recession" / "qc" / "earth_engine_access_qc.json"
)
DEFAULT_COVERAGE_OUTPUT = (
    ROOT / "outputs" / "river_recession" / "tables" / "earth_engine_catalog_coverage.csv"
)
DEFAULT_MONTHLY_OUTPUT = (
    ROOT / "outputs" / "river_recession" / "tables" / "earth_engine_monthly_availability.csv"
)
DEFAULT_CLOUD_LIMIT = 70.0


@dataclass(frozen=True)
class CollectionSpec:
    collection_id: str
    sensor: str
    start: str
    end: str | None = None  # end-exclusive; None means latest completed month
    quality_property: str | None = None
    quality_maximum: float | None = None
    orbit_properties: tuple[str, ...] = ()

    @property
    def quality_method(self) -> str:
        if self.quality_property and self.quality_maximum is not None:
            return f"scene_metadata:{self.quality_property}<={self.quality_maximum:g}"
        if self.sensor == "Sentinel-1_GRD":
            return "cloud_not_applicable;all_catalog_scenes_counted"
        if self.sensor == "JRC_GSW_MonthlyHistory":
            return "catalog_month_exists;pixel_validity_not_evaluated"
        return "all_catalog_scenes_counted"


def latest_completed_month_start(today: date | None = None) -> str:
    current = today or date.today()
    return date(current.year, current.month, 1).isoformat()


def collection_specs(cloud_limit: float = DEFAULT_CLOUD_LIMIT) -> tuple[CollectionSpec, ...]:
    end = latest_completed_month_start()
    return (
        CollectionSpec(
            "COPERNICUS/S1_GRD", "Sentinel-1_GRD", "2014-10-01", end,
            orbit_properties=("orbitProperties_pass", "relativeOrbitNumber_start"),
        ),
        CollectionSpec(
            "COPERNICUS/S2_SR_HARMONIZED", "Sentinel-2_MSI", "2015-06-23", end,
            "CLOUDY_PIXEL_PERCENTAGE", cloud_limit, ("MGRS_TILE",),
        ),
        CollectionSpec(
            "LANDSAT/LT04/C02/T1_L2", "Landsat-4_TM", "1984-01-01", end,
            "CLOUD_COVER", cloud_limit, ("WRS_PATH", "WRS_ROW"),
        ),
        CollectionSpec(
            "LANDSAT/LT05/C02/T1_L2", "Landsat-5_TM", "1984-03-01", end,
            "CLOUD_COVER", cloud_limit, ("WRS_PATH", "WRS_ROW"),
        ),
        CollectionSpec(
            "LANDSAT/LE07/C02/T1_L2", "Landsat-7_ETM+", "1999-05-28", end,
            "CLOUD_COVER", cloud_limit, ("WRS_PATH", "WRS_ROW"),
        ),
        CollectionSpec(
            "LANDSAT/LC08/C02/T1_L2", "Landsat-8_OLI-TIRS", "2013-03-18", end,
            "CLOUD_COVER", cloud_limit, ("WRS_PATH", "WRS_ROW"),
        ),
        CollectionSpec(
            "LANDSAT/LC09/C02/T1_L2", "Landsat-9_OLI-2-TIRS-2", "2021-10-31", end,
            "CLOUD_COVER", cloud_limit, ("WRS_PATH", "WRS_ROW"),
        ),
        CollectionSpec(
            "JRC/GSW1_4/MonthlyHistory", "JRC_GSW_MonthlyHistory",
            "1984-03-01", "2022-01-01",
        ),
    )


def _read_study_aois(path: Path) -> list[dict[str, Any]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    reaches = data.get("reaches", []) if isinstance(data, Mapping) else []
    if not isinstance(reaches, list):
        raise ValueError("study config reaches must be a list")
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in reaches:
        if not isinstance(item, Mapping):
            raise ValueError("each study reach must be a mapping")
        reach_id = str(item.get("reach_id", "")).strip()
        bbox = item.get("planning_bbox_wgs84")
        if not reach_id or reach_id in seen:
            raise ValueError(f"missing or duplicate reach_id: {reach_id!r}")
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise ValueError(f"invalid planning bbox for {reach_id}")
        values = [float(v) for v in bbox]
        xmin, ymin, xmax, ymax = values
        if not (-180 <= xmin < xmax <= 180 and -90 <= ymin < ymax <= 90):
            raise ValueError(f"out-of-range planning bbox for {reach_id}")
        result.append({"study_aoi_id": reach_id, "reach_id": reach_id, "bbox": values})
        seen.add(reach_id)
    if not result:
        raise ValueError("study config contains no reaches")
    return result


def _month_floor(value: str) -> date:
    parsed = date.fromisoformat(value)
    return date(parsed.year, parsed.month, 1)


def _next_month(value: date) -> date:
    return date(value.year + (value.month == 12), (value.month % 12) + 1, 1)


def monthly_windows(start: str, end_exclusive: str) -> list[tuple[str, str]]:
    """Return month windows intersecting [start, end), including partial months."""
    start_date, end_date = date.fromisoformat(start), date.fromisoformat(end_exclusive)
    if end_date <= start_date:
        return []
    cursor = _month_floor(start)
    windows: list[tuple[str, str]] = []
    while cursor < end_date:
        nxt = _next_month(cursor)
        windows.append((max(cursor, start_date).isoformat(), min(nxt, end_date).isoformat()))
        cursor = nxt
    return windows


def effective_period(
    spec: CollectionSpec,
    requested_start: str | None,
    requested_end: str | None,
) -> tuple[str, str]:
    start = max(date.fromisoformat(spec.start), date.fromisoformat(requested_start)) \
        if requested_start else date.fromisoformat(spec.start)
    declared_end = date.fromisoformat(spec.end or latest_completed_month_start())
    end = min(declared_end, date.fromisoformat(requested_end)) if requested_end else declared_end
    return start.isoformat(), end.isoformat()


def _milliseconds_to_date(value: Any) -> str:
    if value is None:
        return ""
    return datetime.fromtimestamp(float(value) / 1000.0, timezone.utc).date().isoformat()


def _normalize_histogram(value: Any) -> dict[str, int]:
    if not isinstance(value, Mapping):
        return {}
    return {str(key): int(count) for key, count in value.items()}


def _ee_collection_summary(
    ee_module: Any,
    spec: CollectionSpec,
    bbox: Sequence[float],
    start: str,
    end: str,
) -> dict[str, Any]:
    """Get one server-side metadata summary for an AOI/collection pair."""
    geometry = ee_module.Geometry.Rectangle([float(v) for v in bbox])
    collection = (
        ee_module.ImageCollection(spec.collection_id)
        .filterBounds(geometry)
        .filterDate(start, end)
    )

    def add_month(image: Any) -> Any:
        month = ee_module.Date(image.get("system:time_start")).format("YYYY-MM")
        return image.set("_rr_catalog_month", month)

    annotated = collection.map(add_month)
    usable = annotated
    if spec.quality_property and spec.quality_maximum is not None:
        usable = usable.filter(
            ee_module.Filter.lte(spec.quality_property, spec.quality_maximum)
        )
    payload: dict[str, Any] = {
        "image_count": annotated.size(),
        "first_time_ms": annotated.aggregate_min("system:time_start"),
        "last_time_ms": annotated.aggregate_max("system:time_start"),
        "monthly_counts": annotated.aggregate_histogram("_rr_catalog_month"),
        "estimated_usable_count": usable.size(),
        "monthly_usable_counts": usable.aggregate_histogram("_rr_catalog_month"),
        "orbit_or_path": {
            prop: annotated.aggregate_histogram(prop) for prop in spec.orbit_properties
        },
    }
    info = ee_module.Dictionary(payload).getInfo()
    if not isinstance(info, Mapping):
        raise TypeError("Earth Engine catalog summary was not a mapping")
    return {
        "image_count": int(info.get("image_count") or 0),
        "first_available_date": _milliseconds_to_date(info.get("first_time_ms")),
        "last_available_date": _milliseconds_to_date(info.get("last_time_ms")),
        "monthly_counts": _normalize_histogram(info.get("monthly_counts")),
        "estimated_usable_count": int(info.get("estimated_usable_count") or 0),
        "monthly_usable_counts": _normalize_histogram(info.get("monthly_usable_counts")),
        "orbit_or_path": {
            str(prop): _normalize_histogram(hist)
            for prop, hist in (info.get("orbit_or_path") or {}).items()
        },
    }


def _monthly_count_summary(counts: Sequence[int]) -> str:
    if not counts:
        summary = {"queried_months": 0, "nonzero_months": 0, "min": 0,
                   "median": 0, "max": 0}
    else:
        summary = {
            "queried_months": len(counts),
            "nonzero_months": sum(value > 0 for value in counts),
            "min": min(counts),
            "median": float(statistics.median(counts)),
            "max": max(counts),
        }
    return json.dumps(summary, sort_keys=True, separators=(",", ":"))


COVERAGE_FIELDS = (
    "study_aoi_id", "reach_id", "collection_id", "sensor", "query_start",
    "query_end", "first_available_date", "last_available_date", "image_count",
    "monthly_image_count", "estimated_cloud_usable_count",
    "orbit_or_path_information", "catalog_query_timestamp", "query_status",
)

MONTHLY_FIELDS = (
    "study_aoi_id", "reach_id", "collection_id", "sensor", "year", "month",
    "month_start", "month_end", "image_count", "estimated_cloud_usable_count",
    "estimated_usable_fraction", "quality_estimation_method",
    "orbit_or_path_information", "catalog_query_timestamp", "query_status",
)


def build_rows(
    *,
    aois: Sequence[Mapping[str, Any]],
    specs: Sequence[CollectionSpec],
    ee_module: Any,
    requested_start: str | None = None,
    requested_end: str | None = None,
    timestamp: str | None = None,
    query_fn: Callable[[Any, CollectionSpec, Sequence[float], str, str], Mapping[str, Any]]
    = _ee_collection_summary,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build deterministic coverage rows; query failures remain distinct from zero."""
    query_timestamp = timestamp or utc_now()
    coverage_rows: list[dict[str, Any]] = []
    monthly_rows: list[dict[str, Any]] = []
    for aoi in aois:
        for spec in specs:
            start, end = effective_period(spec, requested_start, requested_end)
            windows = monthly_windows(start, end)
            summary: Mapping[str, Any] | None = None
            error_type = ""
            if date.fromisoformat(end) <= date.fromisoformat(start):
                error_type = "OUTSIDE_COLLECTION_PERIOD"
            else:
                try:
                    summary = query_fn(ee_module, spec, aoi["bbox"], start, end)
                except Exception as exc:
                    # Do not serialize the message into CSV: only a safe class/status.
                    error_type = classify_error(exc)
            counts = _normalize_histogram(summary.get("monthly_counts")) if summary else {}
            usable_counts = (
                _normalize_histogram(summary.get("monthly_usable_counts")) if summary else {}
            )
            all_month_counts = [counts.get(window_start[:7], 0) for window_start, _ in windows]
            if error_type:
                query_status = error_type
            elif int(summary.get("image_count", 0)) == 0:
                query_status = "COMPLETE_NO_IMAGES"
            else:
                query_status = "COMPLETE"
            orbit = summary.get("orbit_or_path", {}) if summary else {}
            orbit_json = json.dumps(orbit, sort_keys=True, separators=(",", ":"))
            coverage_rows.append({
                "study_aoi_id": aoi["study_aoi_id"],
                "reach_id": aoi["reach_id"],
                "collection_id": spec.collection_id,
                "sensor": spec.sensor,
                "query_start": start,
                "query_end": end,
                "first_available_date": summary.get("first_available_date", "") if summary else "",
                "last_available_date": summary.get("last_available_date", "") if summary else "",
                "image_count": summary.get("image_count", "") if summary else "",
                "monthly_image_count": _monthly_count_summary(all_month_counts)
                if summary else "",
                "estimated_cloud_usable_count": summary.get("estimated_usable_count", "")
                if summary else "",
                "orbit_or_path_information": orbit_json if summary else "",
                "catalog_query_timestamp": query_timestamp,
                "query_status": query_status,
            })
            for month_start, month_end in windows:
                key = month_start[:7]
                count = counts.get(key, 0) if summary else ""
                usable = usable_counts.get(key, 0) if summary else ""
                fraction = (
                    round(usable / count, 6) if isinstance(count, int) and count > 0 else
                    (0.0 if isinstance(count, int) else "")
                )
                monthly_rows.append({
                    "study_aoi_id": aoi["study_aoi_id"],
                    "reach_id": aoi["reach_id"],
                    "collection_id": spec.collection_id,
                    "sensor": spec.sensor,
                    "year": int(key[:4]),
                    "month": int(key[5:7]),
                    "month_start": month_start,
                    "month_end": month_end,
                    "image_count": count,
                    "estimated_cloud_usable_count": usable,
                    "estimated_usable_fraction": fraction,
                    "quality_estimation_method": spec.quality_method,
                    "orbit_or_path_information": orbit_json if summary else "",
                    "catalog_query_timestamp": query_timestamp,
                    "query_status": query_status,
                })
    return coverage_rows, monthly_rows


def write_csv_atomic(path: Path, fields: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def verify_access_qc(path: Path, expected_project: str | None) -> None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise RuntimeError("EARTH_ENGINE_CONNECTION_TEST_REQUIRED") from exc
    except (json.JSONDecodeError, OSError) as exc:
        raise RuntimeError("EARTH_ENGINE_CONNECTION_QC_INVALID") from exc
    if not payload.get("initialized") or not payload.get("catalog_query_success"):
        raise RuntimeError("EARTH_ENGINE_CONNECTION_TEST_NOT_PASSED")
    if payload.get("project_id") != expected_project:
        raise RuntimeError("EARTH_ENGINE_CONNECTION_PROJECT_MISMATCH")


def select_items(
    aois: Sequence[dict[str, Any]], specs: Sequence[CollectionSpec],
    aoi_ids: Sequence[str], collection_ids: Sequence[str],
) -> tuple[list[dict[str, Any]], list[CollectionSpec]]:
    selected_aois = [aoi for aoi in aois if not aoi_ids or aoi["study_aoi_id"] in aoi_ids]
    selected_specs = [
        spec for spec in specs if not collection_ids or spec.collection_id in collection_ids
    ]
    missing_aois = sorted(set(aoi_ids) - {aoi["study_aoi_id"] for aoi in selected_aois})
    missing_collections = sorted(
        set(collection_ids) - {spec.collection_id for spec in selected_specs}
    )
    if missing_aois or missing_collections:
        raise ValueError(
            f"unknown filters; AOIs={missing_aois!r}, collections={missing_collections!r}"
        )
    return selected_aois, selected_specs


def dry_run_plan(
    aois: Sequence[Mapping[str, Any]], specs: Sequence[CollectionSpec],
    requested_start: str | None, requested_end: str | None,
) -> dict[str, Any]:
    return {
        "mode": "DRY_RUN_NO_CONNECTION",
        "operation": "server-side catalog metadata aggregation only",
        "aoi_count": len(aois),
        "collection_count": len(specs),
        "summary_query_count": len(aois) * len(specs),
        "exports": False,
        "downloads": False,
        "water_masks": False,
        "queries": [
            {
                "study_aoi_id": aoi["study_aoi_id"],
                "collection_id": spec.collection_id,
                "query_start": effective_period(spec, requested_start, requested_end)[0],
                "query_end_exclusive": effective_period(spec, requested_start, requested_end)[1],
            }
            for aoi in aois for spec in specs
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="run live metadata-only queries")
    mode.add_argument("--dry-run", action="store_true", help="show queries without importing ee")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--study-config", type=Path, default=DEFAULT_STUDY_CONFIG)
    parser.add_argument("--access-qc", type=Path, default=DEFAULT_ACCESS_QC)
    parser.add_argument("--coverage-output", type=Path, default=DEFAULT_COVERAGE_OUTPUT)
    parser.add_argument("--monthly-output", type=Path, default=DEFAULT_MONTHLY_OUTPUT)
    parser.add_argument("--aoi-id", action="append", default=[])
    parser.add_argument("--collection-id", action="append", default=[])
    parser.add_argument("--from-date")
    parser.add_argument("--to-date", help="exclusive query end")
    parser.add_argument("--cloud-limit", type=float, default=DEFAULT_CLOUD_LIMIT)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not 0 <= args.cloud_limit <= 100:
        raise SystemExit("--cloud-limit must be between 0 and 100")
    aois, specs = select_items(
        _read_study_aois(args.study_config), collection_specs(args.cloud_limit),
        args.aoi_id, args.collection_id,
    )
    if args.from_date:
        date.fromisoformat(args.from_date)
    if args.to_date:
        date.fromisoformat(args.to_date)

    if args.dry_run:
        print(json.dumps(
            dry_run_plan(aois, specs, args.from_date, args.to_date),
            ensure_ascii=False, indent=2, sort_keys=True,
        ))
        return 0

    project_id = configured_project_id(args.config)
    try:
        verify_access_qc(args.access_qc, project_id)
        import ee
        initialize_existing_earth_engine(ee, project_id)
    except Exception as exc:
        # Never print raw exception text; credential paths and tokens can occur there.
        print(json.dumps({
            "status": classify_error(exc),
            "error_message_sanitized": sanitize_error(exc),
            "project_id": project_id,
            "authentication_mode": authentication_mode(),
        }, ensure_ascii=False, indent=2, sort_keys=True))
        return 2

    coverage_rows, monthly_rows = build_rows(
        aois=aois,
        specs=specs,
        ee_module=ee,
        requested_start=args.from_date,
        requested_end=args.to_date,
    )
    write_csv_atomic(args.coverage_output, COVERAGE_FIELDS, coverage_rows)
    write_csv_atomic(args.monthly_output, MONTHLY_FIELDS, monthly_rows)
    failures = sum(
        not str(row["query_status"]).startswith("COMPLETE") for row in coverage_rows
    )
    print(json.dumps({
        "status": "COMPLETE" if failures == 0 else "COMPLETE_WITH_QUERY_FAILURES",
        "project_id": project_id,
        "aoi_count": len(aois),
        "collection_count": len(specs),
        "coverage_rows": len(coverage_rows),
        "monthly_rows": len(monthly_rows),
        "failed_queries": failures,
        "coverage_output": str(args.coverage_output),
        "monthly_output": str(args.monthly_output),
        "exports": False,
        "downloads": False,
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if failures == 0 else 3


if __name__ == "__main__":
    sys.exit(main())
