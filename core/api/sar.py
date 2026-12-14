"""Read-only basin-wide Sentinel-1 reservoir evidence API."""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import yaml
from fastapi import APIRouter, HTTPException, Query

from core.analytics.reservoir_sar import PRODUCT_ID

router = APIRouter(prefix="/api/v1", tags=["sar"])
ROOT = Path(__file__).resolve().parents[2]
DB_PATH = Path(os.getenv("INWO_DB", ROOT / "data" / "inwo_observatory.sqlite"))
RESERVOIRS_PATH = Path(os.getenv("INWO_RESERVOIRS", str(ROOT / "reservoirs.yaml")))


def _reservoirs() -> dict:
    return yaml.safe_load(RESERVOIRS_PATH.read_text(encoding="utf-8"))["reservoirs"]


@router.get("/reservoir/{reservoir_id}/sar")
def reservoir_sar(
    reservoir_id: str,
    month: str | None = Query(None, pattern=r"^\d{4}-(0[1-9]|1[0-2])$"),
) -> dict:
    """Return provisional monthly SAR evidence without implying a water level."""
    reservoirs = _reservoirs()
    if reservoir_id not in reservoirs:
        raise HTTPException(404, f"unknown reservoir '{reservoir_id}'")
    if not DB_PATH.exists():
        raise HTTPException(503, "observatory database is not available")
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='derived_product_revision'"
        ).fetchone()
        if table is None:
            raise HTTPException(503, "SAR evidence schema is not available")
        parameters: list[str] = [PRODUCT_ID, reservoir_id]
        period_filter = ""
        if month is not None:
            period_filter = " AND substr(period_start,1,7)=?"
            parameters.append(month)
        rows = conn.execute(
            f"""SELECT period_start,processing_version,dependency_hash,status,
                       output_json,created_at
                FROM derived_product_revision
                WHERE product_id=? AND scope_key=? AND is_current=1{period_filter}
                ORDER BY period_start""",  # noqa: S608 - fixed optional predicate
            parameters,
        ).fetchall()
    results = []
    for row in rows:
        try:
            payload = json.loads(row["output_json"])
        except (TypeError, ValueError):
            continue
        results.append(
            {
                **payload,
                "revision_status": row["status"],
                "published_at": row["created_at"],
            }
        )
    return {
        "reservoir_id": reservoir_id,
        "display_name": reservoirs[reservoir_id].get("display_name", reservoir_id),
        "product_id": PRODUCT_ID,
        "requested_month": month,
        "status": "AVAILABLE" if results else "NO_DATA",
        "latest_month": max((item["month"] for item in results), default=None),
        "eligible_for_level_estimation": False,
        "governance_note": (
            "SAR query-AOI evidence is retained for multisensor comparison and calibration. "
            "It is not an operational water level until the analytical boundary and "
            "reservoir-specific calibration are approved."
        ),
        "results": results,
    }


@router.get("/reservoir/{reservoir_id}/sar-area")
def reservoir_sar_area(
    reservoir_id: str,
    resolution: str = Query("monthly", pattern="^(monthly|observations)$"),
) -> dict:
    """Sentinel-1 water AREA series: monthly composite or per-pass observations.

    AREA ONLY -- the cloud-independent cross-check of the optical water_km2
    (CLAUDE guardrail: optical-vs-SAR disagreement is a signal to investigate,
    never to average away). ``observations`` serves the per-pass layer (schema
    v17): real acquisition instants, the monthly-stable thresholds applied per
    pass, with ``coverage_fraction``/flags marking partial-footprint passes
    whose area is NOT a whole-reservoir value. Defaults to ``monthly`` so
    existing clients are unchanged; ``observations_available`` tells the UI
    whether the per-pass layer exists in THIS database (a pre-v17 snapshot
    degrades gracefully to monthly).
    """
    resolution = resolution if isinstance(resolution, str) else "monthly"
    reservoirs = _reservoirs()
    if reservoir_id not in reservoirs:
        raise HTTPException(404, f"unknown reservoir '{reservoir_id}'")
    if not DB_PATH.exists():
        raise HTTPException(503, "observatory database is not available")
    with sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True) as conn:
        conn.row_factory = sqlite3.Row
        has_obs = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' "
            "AND name='water_area_sar_observation'").fetchone() is not None
        observations_available = bool(has_obs and conn.execute(
            "SELECT 1 FROM water_area_sar_observation WHERE reservoir_id=? LIMIT 1",
            (reservoir_id,)).fetchone())
        serve_observations = (resolution == "observations"
                              and observations_available)
        if serve_observations:
            series = [
                {"date": r["acquisition_time"], "water_km2": r["water_km2"],
                 "scene_id": r["scene_id"], "platform": r["platform"],
                 "orbit_pass": r["orbit_pass"],
                 "relative_orbit": r["relative_orbit"],
                 "coverage_fraction": r["coverage_fraction"],
                 "threshold_source": r["threshold_source"],
                 "quality_flags": r["quality_flags"],
                 "partial_coverage": "SAR_PARTIAL_COVERAGE" in (r["quality_flags"] or "")}
                for r in conn.execute(
                    "SELECT scene_id,acquisition_time,platform,orbit_pass,"
                    "relative_orbit,water_km2,coverage_fraction,threshold_source,"
                    "quality_flags FROM water_area_sar_observation "
                    "WHERE reservoir_id=? ORDER BY acquisition_time",
                    (reservoir_id,))]
        else:
            series = [
                {"date": r["date"], "water_km2": r["water_km2"],
                 "n_scenes": r["n_scenes"],
                 "vv_threshold_method": r["vv_threshold_method"],
                 "vv_otsu_quality": r["vv_otsu_quality"]}
                for r in conn.execute(
                    "SELECT date,n_scenes,water_km2,vv_threshold_method,"
                    "vv_otsu_quality FROM water_area_sar "
                    "WHERE reservoir_id=? ORDER BY date", (reservoir_id,))]
    latest = series[-1] if series else None
    return {
        "reservoir_id": reservoir_id,
        "display_name": reservoirs[reservoir_id].get("display_name", reservoir_id),
        "unit": "km2",
        "resolution": "observations" if serve_observations else "monthly",
        "observations_available": observations_available,
        "n": len(series),
        "latest": latest,
        "series": series,
        "governance_note": (
            "Sentinel-1 water AREA only (cloud-independent cross-check of the "
            "optical area). Partial-footprint passes are flagged and are not "
            "whole-reservoir values; this endpoint implies no water level."
        ),
    }

