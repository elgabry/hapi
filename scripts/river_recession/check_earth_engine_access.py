#!/usr/bin/env python3
"""Bounded, non-exporting Earth Engine access check for river recession.

The checker deliberately reuses INWO's existing initialization convention:
``ee.Initialize(project=<configured project>)`` when ``gee.project_id`` is set,
otherwise ``ee.Initialize()``.  It never reads or prints credential files and it
does not create exports, assets, rasters, or downloads.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config.yaml"
DEFAULT_STUDY_CONFIG = ROOT / "config" / "river_recession_study.yaml"
DEFAULT_OUTPUT = (
    ROOT / "outputs" / "river_recession" / "qc" / "earth_engine_access_qc.json"
)
DEFAULT_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
DEFAULT_AOI = "white_nile_jebel_aulia_to_khartoum"
DEFAULT_START = "2024-01-01"
DEFAULT_END = "2024-02-01"  # end-exclusive; intentionally only one month
MAX_CHECK_DAYS = 62


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp without exposing local machine details."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _read_yaml(path: Path) -> Mapping[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, Mapping):
        raise ValueError(f"expected a YAML mapping: {path.name}")
    return data


def configured_project_id(config_path: Path = DEFAULT_CONFIG) -> str | None:
    """Resolve the same non-secret project setting used by INWO.

    ``config.yaml`` is INWO's central configuration and overrides the dataclass
    environment default.  If it has no project, the existing ``GEE_PROJECT_ID``
    convention is used.  No credential location or credential content is read.
    """
    project: object | None = None
    if config_path.exists():
        gee = _read_yaml(config_path).get("gee", {})
        if isinstance(gee, Mapping):
            project = gee.get("project_id")
    if not project:
        project = os.getenv("GEE_PROJECT_ID")
    if project is None:
        return None
    value = str(project).strip()
    return value or None


def authentication_mode() -> str:
    """Describe the verified existing INWO auth mode without exposing its path."""
    # Repository/environment preflight established that INWO uses Earth Engine's
    # existing OAuth user credentials stored outside Git.  Do not inspect their
    # file, emit its path, or add an ``ee.Authenticate`` fallback here.
    return "EXISTING_EARTH_ENGINE_OAUTH_USER_CREDENTIALS"


def study_aoi(
    study_config: Path = DEFAULT_STUDY_CONFIG,
    aoi_id: str = DEFAULT_AOI,
) -> tuple[float, float, float, float]:
    """Load one declared planning envelope for a metadata-only catalog check."""
    reaches = _read_yaml(study_config).get("reaches", [])
    if not isinstance(reaches, list):
        raise ValueError("study config reaches must be a list")
    for reach in reaches:
        if isinstance(reach, Mapping) and reach.get("reach_id") == aoi_id:
            bbox = reach.get("planning_bbox_wgs84")
            if not isinstance(bbox, list) or len(bbox) != 4:
                raise ValueError(f"invalid planning bbox for {aoi_id}")
            values = tuple(float(v) for v in bbox)
            xmin, ymin, xmax, ymax = values
            if not (-180 <= xmin < xmax <= 180 and -90 <= ymin < ymax <= 90):
                raise ValueError(f"out-of-range planning bbox for {aoi_id}")
            return values
    raise KeyError(f"unknown study AOI: {aoi_id}")


def validate_period(start: str, end: str, maximum_days: int = MAX_CHECK_DAYS) -> None:
    start_date, end_date = date.fromisoformat(start), date.fromisoformat(end)
    days = (end_date - start_date).days
    if days <= 0:
        raise ValueError("test period end must be later than start")
    if days > maximum_days:
        raise ValueError(f"access-check period exceeds bounded limit of {maximum_days} days")


_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]+"), r"\1[REDACTED]"),
    (
        re.compile(
            r"(?i)((?:access|refresh)[_-]?token|client[_-]?secret|private[_-]?key)"
            r"(\s*[:=]\s*)('[^']*'|\"[^\"]*\"|[^\s,;]+)"
        ),
        r"\1\2[REDACTED]",
    ),
    (re.compile(r"-----BEGIN [^-]+ PRIVATE KEY-----.*?-----END [^-]+ PRIVATE KEY-----", re.S),
     "[REDACTED_PRIVATE_KEY]"),
    (re.compile(r"(?i)https?://([^/?#\s]+)[^\s]*"), r"https://\1/[REDACTED_PATH]"),
    (re.compile(r"(?<!\w)/(?:home|Users|root|tmp|etc)/[^\s,;]+"), "[REDACTED_PATH]"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[REDACTED_ACCOUNT]"),
    (re.compile(r"(?<![A-Za-z0-9])[A-Za-z0-9_+/=-]{48,}(?![A-Za-z0-9])"), "[REDACTED_SECRET]"),
)


def sanitize_error(error: BaseException | str, maximum_length: int = 500) -> str:
    """Return a bounded message with common secret/path forms removed."""
    message = str(error).replace("\r", " ").replace("\n", " ")
    for pattern, replacement in _SECRET_PATTERNS:
        message = pattern.sub(replacement, message)
    message = re.sub(r"\s+", " ", message).strip()
    return message[:maximum_length]


def classify_error(error: BaseException | str) -> str:
    text = str(error).lower()
    if (
        "projection" in text
        and "crs" in text
        and any(term in text for term in ("parse", "parsed", "malformed"))
    ):
        return "EARTH_ENGINE_PROJECTION_PARSE_FAILED"
    if any(term in text for term in ("crstransform", "crs transform", "output grid")):
        return "EARTH_ENGINE_OUTPUT_GRID_CONFIGURATION_FAILED"
    if any(term in text for term in ("unauth", "credential", "authenticate", "401")):
        return "EARTH_ENGINE_AUTHENTICATION_FAILED"
    if any(term in text for term in ("permission", "forbidden", "not registered", "403")):
        return "EARTH_ENGINE_PERMISSION_DENIED"
    if any(term in text for term in ("nameresolutionerror", "name resolution", "failed to resolve", "dns")):
        return "EARTH_ENGINE_NETWORK_DNS_FAILED"
    if any(term in text for term in ("quota", "rate limit", "too many requests", "429")):
        return "EARTH_ENGINE_QUOTA_OR_RATE_LIMIT"
    if any(term in text for term in ("timed out", "timeout")):
        return "EARTH_ENGINE_NETWORK_TIMEOUT"
    return "EARTH_ENGINE_CATALOG_QUERY_FAILED"


def initialize_existing_earth_engine(ee_module: Any, project_id: str | None) -> None:
    """Initialize only through INWO's established project/credential convention."""
    if project_id:
        ee_module.Initialize(project=project_id)
    else:
        ee_module.Initialize()


def run_access_check(
    *,
    ee_module: Any,
    project_id: str | None,
    auth_mode: str,
    collection_id: str,
    aoi_id: str,
    bbox: Sequence[float],
    start: str,
    end: str,
    clock=time.perf_counter,
) -> dict[str, Any]:
    """Initialize and retrieve only a bounded collection count."""
    validate_period(start, end)
    started = clock()
    result: dict[str, Any] = {
        "initialized": False,
        "project_id": project_id,
        "authentication_mode": auth_mode,
        "catalog_query_success": False,
        "tested_collection": collection_id,
        "tested_aoi": aoi_id,
        "tested_period": {"start": start, "end_exclusive": end},
        "image_count": None,
        "execution_time": None,
        "error_type": None,
        "error_message_sanitized": None,
        "test_timestamp": utc_now(),
    }
    try:
        initialize_existing_earth_engine(ee_module, project_id)
        result["initialized"] = True
        geometry = ee_module.Geometry.Rectangle([float(v) for v in bbox])
        count = (
            ee_module.ImageCollection(collection_id)
            .filterBounds(geometry)
            .filterDate(start, end)
            .size()
            .getInfo()
        )
        result["image_count"] = int(count)
        result["catalog_query_success"] = True
    except Exception as exc:  # output is intentionally sanitized below
        result["error_type"] = classify_error(exc)
        result["error_message_sanitized"] = sanitize_error(exc)
    finally:
        result["execution_time"] = round(max(0.0, clock() - started), 3)
    return result


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def dry_run_payload(
    *, project_id: str | None, auth_mode: str, collection_id: str,
    aoi_id: str, bbox: Sequence[float], start: str, end: str,
) -> dict[str, Any]:
    validate_period(start, end)
    return {
        "mode": "DRY_RUN_NO_CONNECTION",
        "initialization_method": "ee.Initialize(project=configured_project)"
        if project_id else "ee.Initialize()",
        "project_id": project_id,
        "authentication_mode": auth_mode,
        "tested_collection": collection_id,
        "tested_aoi": aoi_id,
        "bbox_wgs84": list(bbox),
        "tested_period": {"start": start, "end_exclusive": end},
        "operation": "filterBounds + filterDate + size().getInfo()",
        "exports": False,
        "downloads": False,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="run the bounded live count check")
    mode.add_argument("--dry-run", action="store_true", help="show the check without importing ee")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--study-config", type=Path, default=DEFAULT_STUDY_CONFIG)
    parser.add_argument("--aoi-id", default=DEFAULT_AOI)
    parser.add_argument("--collection-id", default=DEFAULT_COLLECTION)
    parser.add_argument("--from-date", default=DEFAULT_START)
    parser.add_argument("--to-date", default=DEFAULT_END)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    project_id = configured_project_id(args.config)
    auth_mode = authentication_mode()
    bbox = study_aoi(args.study_config, args.aoi_id)
    validate_period(args.from_date, args.to_date)

    if args.dry_run:
        print(json.dumps(dry_run_payload(
            project_id=project_id,
            auth_mode=auth_mode,
            collection_id=args.collection_id,
            aoi_id=args.aoi_id,
            bbox=bbox,
            start=args.from_date,
            end=args.to_date,
        ), ensure_ascii=False, indent=2, sort_keys=True))
        return 0

    try:
        import ee  # imported only for the explicitly authorized --check
    except Exception as exc:
        result = {
            "initialized": False,
            "project_id": project_id,
            "authentication_mode": auth_mode,
            "catalog_query_success": False,
            "tested_collection": args.collection_id,
            "tested_aoi": args.aoi_id,
            "tested_period": {"start": args.from_date, "end_exclusive": args.to_date},
            "image_count": None,
            "execution_time": 0.0,
            "error_type": "EARTH_ENGINE_CLIENT_UNAVAILABLE",
            "error_message_sanitized": sanitize_error(exc),
            "test_timestamp": utc_now(),
        }
    else:
        result = run_access_check(
            ee_module=ee,
            project_id=project_id,
            auth_mode=auth_mode,
            collection_id=args.collection_id,
            aoi_id=args.aoi_id,
            bbox=bbox,
            start=args.from_date,
            end=args.to_date,
        )

    write_json_atomic(args.output, result)
    # Console output intentionally excludes sanitized detail as a second defense.
    print(json.dumps({
        "initialized": result["initialized"],
        "project_id": result["project_id"],
        "authentication_mode": result["authentication_mode"],
        "catalog_query_success": result["catalog_query_success"],
        "image_count": result["image_count"],
        "error_type": result["error_type"],
        "qc_output": str(args.output),
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if result["catalog_query_success"] else 2


if __name__ == "__main__":
    sys.exit(main())
