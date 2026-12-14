#!/usr/bin/env python3
"""Run a bounded host-side Earth Engine projection smoke test.

The check performs no batch export and does not download the bounded URL it
requests.  Earth Engine is imported lazily only after all CRS values and the
approved project identifier pass local validation.  The returned signed URL is
reduced immediately to a boolean and is never printed or persisted.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

try:  # Repository module and direct-script invocation are both supported.
    from scripts.river_recession.check_earth_engine_access import (
        configured_project_id,
        initialize_existing_earth_engine,
        sanitize_error,
        utc_now,
        write_json_atomic,
    )
    from scripts.river_recession.earth_engine_crs import (
        canonicalize_earth_engine_crs,
    )
except ModuleNotFoundError:  # pragma: no cover - direct script invocation
    from check_earth_engine_access import (  # type: ignore
        configured_project_id,
        initialize_existing_earth_engine,
        sanitize_error,
        utc_now,
        write_json_atomic,
    )
    from earth_engine_crs import canonicalize_earth_engine_crs  # type: ignore


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = (
    ROOT / "outputs" / "river_recession" / "pilot" / "qc"
    / "earth_engine_projection_smoke_qc.json"
)
PROJECT_ID = "gerd-498707"
SMALL_BBOX = (32.5500, 15.5900, 32.5510, 15.5910)
GEOMETRY_CRS = "EPSG:4326"
OUTPUT_CRS = "EPSG:32636"
KHARTOUM_ANALYSIS_CRS = "EPSG:32636"
LEGACY_AREA_CRS = "EPSG:6933"
MAX_REDUCTION_PIXELS = 10_000

GEOMETRY_CRS_FAILED = "GEOMETRY_CRS_FAILED"
PROJECTION_SERVER_PARSE_FAILED = "PROJECTION_SERVER_PARSE_FAILED"
OUTPUT_GRID_REQUEST_FAILED = "OUTPUT_GRID_REQUEST_FAILED"
AREA_REDUCTION_REQUEST_FAILED = "AREA_REDUCTION_REQUEST_FAILED"
EARTH_ENGINE_INITIALIZATION_FAILED = "EARTH_ENGINE_INITIALIZATION_FAILED"
LEGACY_AREA_CRS_UNSUPPORTED = "LEGACY_AREA_CRS_UNSUPPORTED"


def _base_result(project_id: str | None) -> dict[str, Any]:
    return {
        "initialized": False,
        "project_id": project_id,
        "geometry_bbox_evaluated": False,
        "epsg_4326_parsed": False,
        "epsg_32636_parsed": False,
        "epsg_6933_parsed": False,
        "legacy_epsg_6933_supported": None,
        "legacy_epsg_6933_error_type": None,
        "legacy_epsg_6933_error_message_sanitized": None,
        "bounded_download_url_generated": False,
        "signed_url_logged": False,
        "area_reduction_evaluated": False,
        "area_reduction_crs": None,
        "batch_tasks_submitted": 0,
        "error_type": None,
        "error_message_sanitized": None,
        "overall_status": "FAIL",
        "checked_at": utc_now(),
    }


def _fail(
    result: dict[str, Any],
    error_type: str,
    error: BaseException | str,
) -> dict[str, Any]:
    if result.get("error_type") is None:
        result["error_type"] = error_type
        result["error_message_sanitized"] = sanitize_error(error)
    result["overall_status"] = "FAIL"
    return result


def _canonical_inputs(
    *,
    result: dict[str, Any],
    geometry_crs: Any,
    output_crs: Any,
    area_crs: Any,
) -> tuple[str, str, str] | None:
    """Validate all CRS values locally before Earth Engine initialization."""
    try:
        canonical_geometry = canonicalize_earth_engine_crs(geometry_crs)
    except (TypeError, ValueError) as exc:
        _fail(result, GEOMETRY_CRS_FAILED, exc)
        return None
    try:
        canonical_output = canonicalize_earth_engine_crs(output_crs)
    except (TypeError, ValueError) as exc:
        _fail(result, OUTPUT_GRID_REQUEST_FAILED, exc)
        return None
    try:
        canonical_area = canonicalize_earth_engine_crs(area_crs)
    except (TypeError, ValueError) as exc:
        _fail(result, AREA_REDUCTION_REQUEST_FAILED, exc)
        return None
    return canonical_geometry, canonical_output, canonical_area


def _valid_bbox(bbox: Sequence[float]) -> tuple[float, float, float, float]:
    if len(bbox) != 4:
        raise ValueError("small BBox requires four coordinates")
    west, south, east, north = (float(value) for value in bbox)
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        raise ValueError("small BBox coordinates are invalid")
    if east - west > 0.05 or north - south > 0.05:
        raise ValueError("small BBox exceeds the smoke-test size limit")
    return west, south, east, north


def run_projection_smoke_test(
    *,
    ee_module: Any,
    project_id: str | None = PROJECT_ID,
    bbox: Sequence[float] = SMALL_BBOX,
    geometry_crs: Any = GEOMETRY_CRS,
    output_crs: Any = OUTPUT_CRS,
    area_crs: Any = KHARTOUM_ANALYSIS_CRS,
) -> dict[str, Any]:
    """Evaluate only bounded projection operations through an injected EE API."""
    result = _base_result(project_id)
    canonical = _canonical_inputs(
        result=result,
        geometry_crs=geometry_crs,
        output_crs=output_crs,
        area_crs=area_crs,
    )
    if canonical is None:
        return result
    geometry_crs_value, output_crs_value, area_crs_value = canonical
    if project_id != PROJECT_ID:
        return _fail(
            result,
            EARTH_ENGINE_INITIALIZATION_FAILED,
            "configured Earth Engine project does not match the approved project",
        )
    if geometry_crs_value != GEOMETRY_CRS:
        return _fail(result, GEOMETRY_CRS_FAILED, "BBox geometry must use EPSG:4326")
    try:
        checked_bbox = _valid_bbox(bbox)
    except (TypeError, ValueError) as exc:
        return _fail(result, GEOMETRY_CRS_FAILED, exc)

    try:
        initialize_existing_earth_engine(ee_module, project_id)
    except Exception as exc:
        return _fail(result, EARTH_ENGINE_INITIALIZATION_FAILED, exc)
    result["initialized"] = True

    geometry = None
    try:
        geometry = ee_module.Geometry.BBox(*checked_bbox)
        geometry.getInfo()
    except Exception as exc:
        _fail(result, GEOMETRY_CRS_FAILED, exc)
    else:
        result["geometry_bbox_evaluated"] = True

    for crs, field in (
        (geometry_crs_value, "epsg_4326_parsed"),
        (output_crs_value, "epsg_32636_parsed"),
    ):
        try:
            ee_module.Projection(crs).getInfo()
        except Exception as exc:
            _fail(result, PROJECTION_SERVER_PARSE_FAILED, exc)
        else:
            result[field] = True

    # EPSG:6933 is retained only as a non-blocking compatibility diagnostic.
    # It is not used by the Khartoum production output or area-reduction path.
    try:
        legacy_crs = canonicalize_earth_engine_crs(LEGACY_AREA_CRS)
        ee_module.Projection(legacy_crs).getInfo()
    except Exception as exc:
        result["legacy_epsg_6933_supported"] = False
        result["legacy_epsg_6933_error_type"] = LEGACY_AREA_CRS_UNSUPPORTED
        result["legacy_epsg_6933_error_message_sanitized"] = sanitize_error(exc)
    else:
        result["epsg_6933_parsed"] = True
        result["legacy_epsg_6933_supported"] = True

    try:
        if geometry is None:
            raise RuntimeError("bounded output-grid request requires BBox geometry")
        constant_image = ee_module.Image.constant(1).toUint8().clip(geometry)
        signed_url = constant_image.getDownloadURL({
            "region": geometry,
            "crs": output_crs_value,
            "scale": 10,
            "format": "GEO_TIFF",
        })
        url_was_generated = isinstance(signed_url, str) and bool(signed_url)
        del signed_url
        if not url_was_generated:
            raise RuntimeError("bounded output-grid URL was not generated")
    except Exception as exc:
        _fail(result, OUTPUT_GRID_REQUEST_FAILED, exc)
    else:
        result["bounded_download_url_generated"] = True

    try:
        if geometry is None:
            raise RuntimeError("area reduction requires BBox geometry")
        reduction = ee_module.Image.pixelArea().reduceRegion(
            reducer=ee_module.Reducer.sum(),
            geometry=geometry,
            crs=area_crs_value,
            scale=30,
            maxPixels=MAX_REDUCTION_PIXELS,
        )
        reduction.getInfo()
    except Exception as exc:
        _fail(result, AREA_REDUCTION_REQUEST_FAILED, exc)
    else:
        result["area_reduction_evaluated"] = True
        result["area_reduction_crs"] = area_crs_value

    if result_exit_code({**result, "overall_status": "PASS"}) == 0:
        result["overall_status"] = "PASS"
    return result


def result_exit_code(result: Mapping[str, Any]) -> int:
    required = (
        result.get("initialized") is True,
        result.get("project_id") == PROJECT_ID,
        result.get("geometry_bbox_evaluated") is True,
        result.get("epsg_4326_parsed") is True,
        result.get("epsg_32636_parsed") is True,
        result.get("bounded_download_url_generated") is True,
        result.get("signed_url_logged") is False,
        result.get("area_reduction_evaluated") is True,
        result.get("area_reduction_crs") == KHARTOUM_ANALYSIS_CRS,
        result.get("batch_tasks_submitted") == 0,
        result.get("error_type") is None,
        result.get("error_message_sanitized") is None,
        result.get("overall_status") == "PASS",
    )
    return 0 if all(required) else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser


def _safe_console_summary(result: Mapping[str, Any], output: Path) -> str:
    return json.dumps({
        "overall_status": result.get("overall_status"),
        "error_type": result.get("error_type"),
        "project_id": result.get("project_id"),
        "batch_tasks_submitted": result.get("batch_tasks_submitted"),
        "signed_url_logged": result.get("signed_url_logged"),
        "output": str(output),
    }, ensure_ascii=False, sort_keys=True)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    project_id = configured_project_id()
    local_result = _base_result(project_id)
    canonical = _canonical_inputs(
        result=local_result,
        geometry_crs=GEOMETRY_CRS,
        output_crs=OUTPUT_CRS,
        area_crs=KHARTOUM_ANALYSIS_CRS,
    )
    if canonical is None or project_id != PROJECT_ID:
        if canonical is not None:
            _fail(
                local_result,
                EARTH_ENGINE_INITIALIZATION_FAILED,
                "configured Earth Engine project does not match the approved project",
            )
        write_json_atomic(args.output, local_result)
        print(_safe_console_summary(local_result, args.output))
        return result_exit_code(local_result)

    try:
        import ee  # type: ignore  # host-only lazy import after local validation
    except Exception as exc:
        result = _fail(local_result, EARTH_ENGINE_INITIALIZATION_FAILED, exc)
    else:
        result = run_projection_smoke_test(
            ee_module=ee,
            project_id=project_id,
            geometry_crs=canonical[0],
            output_crs=canonical[1],
            area_crs=canonical[2],
        )
    write_json_atomic(args.output, result)
    print(_safe_console_summary(result, args.output))
    return result_exit_code(result)


if __name__ == "__main__":
    sys.exit(main())
