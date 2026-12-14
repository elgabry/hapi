"""FastAPI router for the existing INWO Reservoir Quantity dashboard.

The original quantity series endpoint is preserved. Focused, read-only
endpoints add transparent monthly references, January..December year-overlay
matrices, and a selected-month history across all available years. All
calculations use persisted observations exactly as stored:
missing months remain null and no interpolation/backfill is performed.
"""
from __future__ import annotations

import os
import sqlite3
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
import yaml
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from core.analytics.reservoir_comparisons import (
    AVAILABLE,
    build_reservoir_comparison_summary,
    build_same_month_history,
    build_seasonal_year_matrix,
    observations_from_rows,
    previous_calendar_month,
)

router = APIRouter(prefix="/api/v1", tags=["quantity"])
ROOT = Path(__file__).resolve().parents[2]
DB_PATH = Path(os.getenv("INWO_DB", ROOT / "data" / "inwo_observatory.sqlite"))
YAML_PATH = Path(os.getenv("INWO_RESERVOIRS", str(ROOT / "reservoirs.yaml")))
BUILD_HINT = "observatory DB not built; run build_observatory_db.py + build_kinematics.py"


class QuantityPoint(BaseModel):
    date: str
    level_m: float
    volume_km3: float
    percent_filled: float
    area_km2: Optional[float] = None


class ReservoirQuantity(BaseModel):
    asset_id: str
    name: str
    river: Optional[str] = None
    fsl_m: Optional[float] = None
    dead_m: Optional[float] = None
    gross_capacity_km3: Optional[float] = None
    curve_version: Optional[str] = None
    latest: dict
    n: int
    series: list[QuantityPoint]
    # Resolution of the `series` actually served ("monthly" roll-up or per-pass
    # "observations"). `observations_available` tells the UI whether the
    # per-observation overlay exists for this reservoir, independent of what was
    # requested, so the toggle can be shown only when it is real.
    resolution: str = "monthly"
    observations_available: bool = False


class QuantityMetric(str, Enum):
    storage = "storage"
    level = "level"
    percent_filled = "percent_filled"
    surface_area = "surface_area"


class SeasonalMetric(str, Enum):
    storage = "storage"
    level = "level"


class CurrentValue(BaseModel):
    value: Optional[float] = None
    year: Optional[int] = None
    month: Optional[int] = None
    time_start: Optional[str] = None
    time_end: Optional[str] = None
    observation_date: Optional[str] = None
    quality_status: Optional[str] = None
    source: Optional[str] = None
    uncertainty: Optional[float] = None
    status: str


class ComparisonDetail(BaseModel):
    reference_value: Optional[float] = None
    absolute_change: Optional[float] = None
    percentage_change: Optional[float] = None
    percentage_status: str
    reference_period: Optional[str] = None
    reference_method: str
    reference_event: Optional[str] = None
    event_date: Optional[str] = None
    reference_start_date: Optional[str] = None
    reference_interpretation: Optional[str] = None
    reference_label: Optional[dict[str, str]] = None
    reference_helper_text: Optional[dict[str, str]] = None
    current_year_excluded: Optional[bool] = None
    minimum_reference_observations: Optional[int] = None
    contributing_years: list[int] = Field(default_factory=list)
    missing_years: list[int] = Field(default_factory=list)
    quality_rejected_years: list[int] = Field(default_factory=list)
    observation_count: int
    expected_observation_count: Optional[int] = None
    status: str
    configuration_status: Optional[str] = None


class ComparisonSet(BaseModel):
    previous_month: ComparisonDetail
    same_month_last_year: ComparisonDetail
    same_month_reference_average: ComparisonDetail


class ReservoirComparisonResponse(BaseModel):
    reservoir_id: str
    metric: str
    unit: str
    absolute_change_unit: str
    current: CurrentValue
    comparisons: ComparisonSet
    source_class: str
    processing_method: str
    quality_status: str


class SeasonalMonth(BaseModel):
    month: int
    label: str
    label_ar: str


class SeasonalPoint(BaseModel):
    month: int
    value: Optional[float] = None
    observation_date: Optional[str] = None
    quality_status: Optional[str] = None
    status: str
    source: Optional[str] = None
    uncertainty: Optional[float] = None
    quality_flags: list[str] = Field(default_factory=list)


class SeasonalSeries(BaseModel):
    year: int
    is_latest_year: bool
    is_partial_year: bool
    observed_month_count: int
    values: list[Optional[float]]
    points: list[SeasonalPoint]
    quality_flags: list[str] = Field(default_factory=list)


class ReservoirSeasonalResponse(BaseModel):
    reservoir_id: str
    metric: str
    unit: str
    months: list[SeasonalMonth]
    series: list[SeasonalSeries]
    available_years: list[int]
    latest_year: Optional[int] = None
    latest_available_date: Optional[str] = None
    latest_quality_status: Optional[str] = None
    quality_status: str
    level_datum: Optional[str] = None
    datum_status: str
    source_class: str
    processing_method: str
    reference_configuration_status: str
    reference_event: Optional[str] = None
    event_date: Optional[str] = None
    reference_start_date: Optional[str] = None
    reference_interpretation: Optional[str] = None
    reference_label: Optional[dict[str, str]] = None
    reference_helper_text: Optional[dict[str, str]] = None
    current_year_excluded: Optional[bool] = None
    minimum_reference_observations: Optional[int] = None


class MonthHistoryPoint(BaseModel):
    year: int
    month: int
    value: Optional[float] = None
    observation_date: Optional[str] = None
    quality_status: Optional[str] = None
    status: str
    source: Optional[str] = None
    uncertainty: Optional[float] = None
    quality_flags: list[str] = Field(default_factory=list)


class ReservoirMonthHistoryResponse(BaseModel):
    reservoir_id: str
    metric: str
    unit: str
    month: int
    month_label: str
    month_label_ar: str
    points: list[MonthHistoryPoint]
    available_years: list[int]
    missing_years: list[int]
    quality_rejected_years: list[int]
    first_year: Optional[int] = None
    last_year: Optional[int] = None
    observed_year_count: int
    latest_available_date: Optional[str] = None
    quality_status: str
    level_datum: Optional[str] = None
    datum_status: str
    source_class: str
    processing_method: str


def _conn() -> sqlite3.Connection:
    if not DB_PATH.exists():
        raise HTTPException(503, BUILD_HINT)
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def _table_exists(connection: sqlite3.Connection, name: str) -> bool:
    return connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (name,),
    ).fetchone() is not None


def _table_columns(connection: sqlite3.Connection, name: str) -> set[str]:
    return {row[1] for row in connection.execute(f"PRAGMA table_info({name})")}


def _config_document() -> dict:
    return yaml.safe_load(YAML_PATH.read_text())


def _reservoir_meta(asset_id: str, document: dict | None = None) -> tuple[dict, dict]:
    document = document or _config_document()
    reservoirs = document["reservoirs"]
    if asset_id not in reservoirs:
        raise HTTPException(404, f"unknown reservoir '{asset_id}'")
    return reservoirs[asset_id], document.get("quantity_comparisons") or {}


def _level_datum(connection: sqlite3.Connection, asset_id: str) -> str | None:
    """Datum of the approved assimilation station feeding kinematics.

    Validation/cross-check stations are deliberately excluded. If multiple
    assimilation datums are configured, their distinct names are retained so
    the seasonal calculator fails closed instead of silently combining them.
    """
    if not _table_exists(connection, "insitu_stations"):
        return None
    rows = connection.execute(
        "SELECT DISTINCT vertical_ref FROM insitu_stations "
        "WHERE reservoir_id=? AND status='verified' AND fusion_role='assimilation' "
        "AND vertical_ref IS NOT NULL ORDER BY vertical_ref",
        (asset_id,),
    ).fetchall()
    datums = [row["vertical_ref"] for row in rows]
    return datums[0] if len(datums) == 1 else "|".join(datums) if datums else None


def _altimetry_month_metadata(connection: sqlite3.Connection, asset_id: str) -> dict[str, dict]:
    if not _table_exists(connection, "altimetry_readings"):
        return {}
    rows = connection.execute(
        "SELECT substr(date,1,7) ym, MAX(date) observation_date, "
        "AVG(CASE WHEN uncertainty_m>0 THEN uncertainty_m END) uncertainty, "
        "GROUP_CONCAT(DISTINCT source) sources "
        "FROM altimetry_readings WHERE reservoir_id=? GROUP BY substr(date,1,7)",
        (asset_id,),
    ).fetchall()
    return {
        row["ym"]: {
            "observation_date": row["observation_date"],
            "uncertainty": row["uncertainty"],
            "source": row["sources"],
        }
        for row in rows
    }


def _load_metric_observations(
    connection: sqlite3.Connection,
    asset_id: str,
    metric: str,
) -> list:
    """Read persisted rows and adapt them to the pure analytics contract."""
    if metric == "surface_area":
        if not _table_exists(connection, "water_quality"):
            return []
        rows = []
        for row in connection.execute(
            "SELECT date, water_km2, n_scenes, source FROM water_quality "
            "WHERE reservoir_id=? ORDER BY date",
            (asset_id,),
        ):
            has_valid_area = row["water_km2"] is not None and (row["n_scenes"] or 0) > 0
            rows.append(
                {
                    "year": int(row["date"][:4]),
                    "month": int(row["date"][5:7]),
                    "value": row["water_km2"],
                    "observation_date": row["date"],
                    "quality_status": "VALID" if has_valid_area else "REJECTED",
                    "source": row["source"] or "Sentinel-2",
                    "uncertainty": None,
                    "quality_flags": () if (row["n_scenes"] or 0) > 0 else ("NO_VALID_SCENES",),
                }
            )
        return observations_from_rows(rows, reservoir_id=asset_id, metric_name=metric)

    columns = {
        "storage": "calculated_volume_km3",
        "level": "fused_elevation_masl",
        "percent_filled": "percent_filled",
    }
    if not _table_exists(connection, "reservoir_kinematics"):
        return []
    metadata = _altimetry_month_metadata(connection, asset_id)
    datum = _level_datum(connection, asset_id) if metric == "level" else None
    kinematics_columns = _table_columns(connection, "reservoir_kinematics")
    latest_observation_sql = (
        "latest_observation_date"
        if "latest_observation_date" in kinematics_columns
        else "NULL AS latest_observation_date"
    )
    uncertainty_sql = (
        "level_uncertainty_m"
        if "level_uncertainty_m" in kinematics_columns
        else "NULL AS level_uncertainty_m"
    )
    method_sql = (
        "estimate_method"
        if "estimate_method" in kinematics_columns
        else "'DIRECT_ALTIMETRY' AS estimate_method"
    )
    rows = []
    for row in connection.execute(
        f"SELECT timestamp, {columns[metric]} value, elevation_provenance, "  # noqa: S608 - fixed allowlist
        f"{latest_observation_sql}, {uncertainty_sql}, {method_sql} "
        "FROM reservoir_kinematics WHERE asset_id=? ORDER BY timestamp",
        (asset_id,),
    ):
        ym = row["timestamp"][:7]
        meta = metadata.get(ym) or {}
        is_direct = row["estimate_method"] == "DIRECT_ALTIMETRY"
        source = (
            meta.get("source") if is_direct else row["elevation_provenance"]
        ) or row["elevation_provenance"]
        if metric == "storage":
            source = f"{source} × hypsometry"
        rows.append(
            {
                "year": int(ym[:4]),
                "month": int(ym[5:7]),
                "value": row["value"],
                "observation_date": (
                    row["latest_observation_date"]
                    or (meta.get("observation_date") if is_direct else None)
                    or row["timestamp"][:10]
                ),
                "quality_status": "VALID" if row["value"] is not None else "REJECTED",
                "source": source,
                # Raw provider level uncertainty is useful for level tooltips.
                # It is not propagated through the curve, so storage stays NULL.
                "uncertainty": (
                    row["level_uncertainty_m"]
                    if metric == "level" and row["level_uncertainty_m"] is not None
                    else meta.get("uncertainty") if metric == "level" and is_direct
                    else None
                ),
                "quality_flags": (
                    () if is_direct else (row["estimate_method"], "PRELIMINARY_AREA_DERIVED")
                ),
            }
        )
    return observations_from_rows(rows, reservoir_id=asset_id, metric_name=metric, level_datum=datum)


@lru_cache(maxsize=64)
def _cached_metric_observations(
    database_path: str,
    database_mtime_ns: int,
    database_size: int,
    asset_id: str,
    metric: str,
) -> tuple:
    """Cache immutable source observations until the SQLite file changes."""
    del database_mtime_ns, database_size  # values are cache-key invalidators
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    try:
        return tuple(_load_metric_observations(connection, asset_id, metric))
    finally:
        connection.close()


def _metric_observations(asset_id: str, metric: str) -> list:
    if not DB_PATH.exists():
        raise HTTPException(503, BUILD_HINT)
    stat = DB_PATH.stat()
    return list(
        _cached_metric_observations(
            str(DB_PATH.resolve()),
            stat.st_mtime_ns,
            stat.st_size,
            asset_id,
            metric,
        )
    )


def _per_pass_quantity(
    connection: sqlite3.Connection,
    asset_id: str,
    meta: dict,
) -> list[QuantityPoint]:
    """Per-pass (sub-monthly) level/volume from raw altimetry, no resampling.

    This is the per-observation counterpart of the monthly ``reservoir_kinematics``
    series: the SAME assimilation-station altimetry and the SAME hypsometry curve
    that ``build_kinematics.monthly_volume`` uses, but WITHOUT the
    ``.resample("MS").mean()`` monthly collapse -- each real satellite pass keeps
    its own date. Only ``fusion_role='assimilation'`` stations speak for pool
    level (context river-stage VSs are excluded, per the kinematics guardrail).
    Volume is interpolated on the curve exactly as the monthly path does; areas
    have no per-pass source yet (a later SAR/S2 phase), so ``area_km2`` is NULL.
    Returns [] when there is no assimilation altimetry or no fitted curve.
    """
    hyps = meta.get("hypsometry") or {}
    version = hyps.get("curve_version")
    if not version:
        return []
    for table in ("altimetry_readings", "insitu_stations", "hypsometry_curve"):
        if not _table_exists(connection, table):
            return []
    curve = connection.execute(
        "SELECT level_m, volume_km3 FROM hypsometry_curve "
        "WHERE reservoir_id=? AND version=? ORDER BY level_m",
        (asset_id, version),
    ).fetchall()
    if not curve:
        return []
    curve_levels = [row["level_m"] for row in curve]
    curve_volumes = [row["volume_km3"] for row in curve]
    readings = connection.execute(
        "SELECT a.date, a.level_m + COALESCE(s.datum_offset_m, 0.0) AS level_m "
        "FROM altimetry_readings a "
        "JOIN insitu_stations s ON s.id=a.station_id "
        "WHERE a.reservoir_id=? AND s.fusion_role='assimilation' "
        "AND a.level_m IS NOT NULL ORDER BY a.date",
        (asset_id,),
    ).fetchall()
    if not readings:
        return []
    cap = hyps.get("gross_capacity_km3")
    dead = hyps.get("dead_storage_km3") or 0.0
    points: list[QuantityPoint] = []
    for row in readings:
        level = float(row["level_m"])
        # np.interp clamps outside the curve range to its endpoints -- it never
        # extrapolates a fabricated volume beyond the calibrated curve.
        volume = float(np.interp(level, curve_levels, curve_volumes))
        # Effective operational capacity % (usable volume / usable max), inlined
        # from hydrology_kinematics.calculate_percent_filled so the light app
        # does not pull pandas via that module. Clamped to [0, 100].
        usable_max = (cap - dead) if cap else 0.0
        percent = (
            min(100.0, max(0.0, volume - dead) / usable_max * 100.0)
            if usable_max > 0
            else 0.0
        )
        points.append(
            QuantityPoint(
                date=row["date"],
                level_m=round(level, 2),
                volume_km3=round(volume, 3),
                percent_filled=round(percent, 1),
                area_km2=None,
            )
        )
    return points


@router.get("/reservoirs")
def list_reservoirs():
    """Reservoir directory for the existing tab selector."""
    cfg = _config_document()["reservoirs"]
    return [
        {
            "asset_id": key,
            "name": value.get("display_name"),
            "river": value.get("river"),
            "gross_capacity_km3": value["hypsometry"].get("gross_capacity_km3"),
            "status": value.get("status"),
        }
        for key, value in cfg.items()
    ]


@router.get("/reservoir/{asset_id}/quantity", response_model=ReservoirQuantity)
def reservoir_quantity(
    asset_id: str,
    resolution: str = Query("monthly", pattern="^(monthly|observations)$"),
):
    """Preserved quantity-series contract, now with exact previous calendar month.

    ``resolution=observations`` replaces the monthly ``series`` with the per-pass
    altimetry level/volume overlay (real satellite-pass dates, no monthly mean)
    when one exists for this reservoir; ``latest`` and all summary metadata stay
    the authoritative monthly current state. Defaults to ``monthly`` so existing
    clients are unchanged.
    """
    # Coerce the FastAPI Query default when the route is called directly.
    resolution = resolution if isinstance(resolution, str) else "monthly"
    document = _config_document()
    meta, _ = _reservoir_meta(asset_id, document)
    connection = _conn()

    area = {
        row["ym"]: row["a"]
        for row in connection.execute(
            "SELECT substr(date,1,7) ym, water_km2 a FROM water_quality "
            "WHERE reservoir_id=? ORDER BY date",
            (asset_id,),
        )
    }
    area_row = connection.execute(
        "SELECT date, water_km2 FROM water_quality "
        "WHERE reservoir_id=? AND water_km2 IS NOT NULL ORDER BY date DESC LIMIT 1",
        (asset_id,),
    ).fetchone()
    area_latest = (
        {"date": area_row["date"][:10], "value": round(area_row["water_km2"], 1)}
        if area_row
        else None
    )

    kinematics_columns = _table_columns(connection, "reservoir_kinematics")
    estimate_method_sql = (
        "estimate_method"
        if "estimate_method" in kinematics_columns
        else "'DIRECT_ALTIMETRY' AS estimate_method"
    )
    uncertainty_sql = (
        "level_uncertainty_m"
        if "level_uncertainty_m" in kinematics_columns
        else "NULL AS level_uncertainty_m"
    )
    source_area_sql = (
        "source_area_km2"
        if "source_area_km2" in kinematics_columns
        else "NULL AS source_area_km2"
    )
    # Migration-4 columns are also absent from a fresh --force-rebuild DB
    # (builder stamps user_version=1); fall back like the migration-10 set.
    processing_version_sql = (
        "processing_version"
        if "processing_version" in kinematics_columns
        else "NULL AS processing_version"
    )
    source_run_sql = (
        "source_run_id"
        if "source_run_id" in kinematics_columns
        else "NULL AS source_run_id"
    )
    latest_observation_sql = (
        "latest_observation_date"
        if "latest_observation_date" in kinematics_columns
        else "NULL AS latest_observation_date"
    )
    period_status_sql = (
        "period_status"
        if "period_status" in kinematics_columns
        else "'FINAL' AS period_status"
    )
    rows = connection.execute(
        "SELECT timestamp, fused_elevation_masl, calculated_volume_km3, "
        "percent_filled, net_flow_cms, "
        f"{processing_version_sql}, {source_run_sql}, "
        f"{latest_observation_sql}, {period_status_sql}, elevation_provenance, "
        f"{estimate_method_sql}, {uncertainty_sql}, {source_area_sql} "
        "FROM reservoir_kinematics "
        "WHERE asset_id=? ORDER BY timestamp",
        (asset_id,),
    ).fetchall()
    if not rows:
        connection.close()
        raise HTTPException(503, f"no kinematics for {asset_id}; run build_kinematics.py")

    series = [
        QuantityPoint(
            date=row["timestamp"][:10],
            level_m=round(row["fused_elevation_masl"], 2),
            volume_km3=round(row["calculated_volume_km3"], 3),
            percent_filled=round(row["percent_filled"], 1),
            area_km2=area.get(row["timestamp"][:7]),
        )
        for row in rows
    ]
    last = rows[-1]
    last_year, last_month = int(last["timestamp"][:4]), int(last["timestamp"][5:7])
    previous_year, previous_month = previous_calendar_month(last_year, last_month)
    previous = connection.execute(
        "SELECT calculated_volume_km3 FROM reservoir_kinematics "
        "WHERE asset_id=? AND substr(timestamp,1,7)=?",
        (asset_id, f"{previous_year:04d}-{previous_month:02d}"),
    ).fetchone()
    storage_change = (
        last["calculated_volume_km3"] - previous["calculated_volume_km3"]
        if previous is not None
        else None
    )
    source_version = None
    if last["latest_observation_date"] and last["estimate_method"] == "DIRECT_ALTIMETRY":
        source_row = connection.execute(
            """SELECT source_version
               FROM altimetry_observation_version
               WHERE reservoir_id=? AND observation_date=? AND is_current=1
               ORDER BY observation_id DESC LIMIT 1""",
            (asset_id, last["latest_observation_date"]),
        ).fetchone()
        source_version = source_row["source_version"] if source_row else None

    observation_series = _per_pass_quantity(connection, asset_id, meta)
    connection.close()
    observations_available = bool(observation_series)
    serve_observations = resolution == "observations" and observations_available
    out_series = observation_series if serve_observations else series

    latest = {
        "date": last["timestamp"][:10],
        "observation_date": last["latest_observation_date"],
        "source": last["elevation_provenance"],
        "source_version": source_version,
        "processing_version": last["processing_version"],
        "source_run_id": last["source_run_id"],
        "period_status": last["period_status"],
        "preliminary": last["period_status"] == "PRELIMINARY",
        "estimate_method": last["estimate_method"],
        "level_uncertainty_m": last["level_uncertainty_m"],
        "level_m": round(last["fused_elevation_masl"], 2),
        "volume_km3": round(last["calculated_volume_km3"], 3),
        "percent_filled": round(last["percent_filled"], 1),
        "area_km2": (
            round(last["source_area_km2"], 1)
            if last["source_area_km2"] is not None
            else area_latest["value"] if area_latest else None
        ),
        "area_date": (
            last["latest_observation_date"]
            if last["source_area_km2"] is not None
            else area_latest["date"] if area_latest else None
        ),
        "area_source": (
            "calibrated multisensor area"
            if last["source_area_km2"] is not None
            else "Sentinel-2"
        ),
        "monthly_storage_change_km3": round(storage_change, 4) if storage_change is not None else None,
        "net_flow_cms": last["net_flow_cms"],
    }
    hypsometry = meta["hypsometry"]
    return ReservoirQuantity(
        asset_id=asset_id,
        name=meta.get("display_name"),
        river=meta.get("river"),
        fsl_m=hypsometry.get("fsl_m"),
        dead_m=hypsometry.get("dead_m"),
        gross_capacity_km3=hypsometry.get("gross_capacity_km3"),
        curve_version=hypsometry.get("curve_version"),
        latest=latest,
        n=len(out_series),
        series=out_series,
        resolution="observations" if serve_observations else "monthly",
        observations_available=observations_available,
    )


@router.get(
    "/reservoir/{asset_id}/quantity/comparisons",
    response_model=ReservoirComparisonResponse,
)
def reservoir_quantity_comparisons(
    asset_id: str,
    metric: QuantityMetric = Query(QuantityMetric.storage),
    year: Optional[int] = Query(None, ge=1900, le=2200),
    month: Optional[int] = Query(None, ge=1, le=12),
):
    """Three exact-calendar comparisons for the latest or requested valid month."""
    year = year if isinstance(year, int) else None
    month = month if isinstance(month, int) else None
    if (year is None) != (month is None):
        raise HTTPException(422, "year and month must be provided together")
    metric_value = metric.value if isinstance(metric, QuantityMetric) else str(metric)
    document = _config_document()
    meta, defaults = _reservoir_meta(asset_id, document)
    observations = _metric_observations(asset_id, metric_value)
    result = build_reservoir_comparison_summary(
        observations,
        reservoir_id=asset_id,
        metric_name=metric_value,
        year=year,
        month=month,
        comparison_reference=meta.get("comparison_reference"),
        minimum_valid_years_for_five_year_average=int(
            defaults.get("minimum_valid_years_for_five_year_average", 3)
        ),
    )
    return ReservoirComparisonResponse(**result)


@router.get(
    "/reservoir/{asset_id}/quantity/seasonal",
    response_model=ReservoirSeasonalResponse,
)
def reservoir_quantity_seasonal(
    asset_id: str,
    metric: SeasonalMetric = Query(SeasonalMetric.storage),
    from_year: Optional[int] = Query(None, ge=1900, le=2200),
    to_year: Optional[int] = Query(None, ge=1900, le=2200),
):
    """January..December observed values, newest-first, with null gaps preserved."""
    from_year = from_year if isinstance(from_year, int) else None
    to_year = to_year if isinstance(to_year, int) else None
    if from_year is not None and to_year is not None and from_year > to_year:
        raise HTTPException(422, "from_year must be less than or equal to to_year")
    metric_value = metric.value if isinstance(metric, SeasonalMetric) else str(metric)
    document = _config_document()
    meta, defaults = _reservoir_meta(asset_id, document)
    observations = _metric_observations(asset_id, metric_value)
    result = build_seasonal_year_matrix(
        observations,
        reservoir_id=asset_id,
        metric_name=metric_value,
        from_year=from_year,
        to_year=to_year,
        default_year_count=int(defaults.get("default_seasonal_year_count", 6)),
        comparison_reference=meta.get("comparison_reference"),
    )
    if result["quality_status"] == AVAILABLE and metric_value == "level" and not result["level_datum"]:
        # Missing metadata is exposed but not treated as contradictory. The UI
        # displays "datum unavailable" instead of inventing one.
        result["datum_status"] = "UNAVAILABLE"
    return ReservoirSeasonalResponse(**result)


@router.get(
    "/reservoir/{asset_id}/quantity/month-history",
    response_model=ReservoirMonthHistoryResponse,
)
def reservoir_quantity_month_history(
    asset_id: str,
    month: int = Query(..., ge=1, le=12),
):
    """One selected calendar month's observed levels across all available years."""
    _reservoir_meta(asset_id)
    month = month if isinstance(month, int) else int(month)
    result = build_same_month_history(
        _metric_observations(asset_id, "level"),
        reservoir_id=asset_id,
        month=month,
    )
    return ReservoirMonthHistoryResponse(**result)
