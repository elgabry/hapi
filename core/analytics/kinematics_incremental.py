"""Non-destructive, dependency-hashed reservoir kinematics updates."""
from __future__ import annotations

import calendar
import hashlib
import json
import math
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np

from core.analytics.hydrology_kinematics import calculate_percent_filled, net_flow_cms

PROCESSING_VERSION = "inwo-kinematics-incremental-2.1.1"


@dataclass(frozen=True)
class LevelEstimate:
    """One traceable level input selected by the governed source hierarchy."""

    source_observation_id: str
    observation_date: str
    level_m: float
    uncertainty_m: float | None
    provider: str
    source_version: str
    record_hash: str
    estimate_method: str
    source_area_km2: float | None
    quality_coverage: float | None
    provenance: str


def next_month(month: str) -> str:
    year, number = map(int, month.split("-"))
    return f"{year + (number == 12):04d}-{1 if number == 12 else number + 1:02d}"


def previous_month(month: str) -> str:
    year, number = map(int, month.split("-"))
    return f"{year - (number == 1):04d}-{12 if number == 1 else number - 1:02d}"


def _curve(conn: sqlite3.Connection, reservoir_id: str, version: str) -> list[tuple]:
    rows = conn.execute(
        """SELECT level_m,area_km2,volume_km3 FROM hypsometry_curve
           WHERE reservoir_id=? AND version=? ORDER BY level_m""",
        (reservoir_id, version),
    ).fetchall()
    if not rows:
        raise ValueError(
            f"no hypsometry curve {version!r} for reservoir {reservoir_id}"
        )
    return [(float(level), area, float(volume)) for level, area, volume in rows]


def _latest_approved_level(
    conn: sqlite3.Connection, reservoir_id: str, month: str
) -> sqlite3.Row | None:
    """Latest current reading from a verified assimilation station in the month."""
    return conn.execute(
        """SELECT a.observation_id,a.observation_date,a.level_m,a.uncertainty_m,
                  a.provider,a.record_hash,a.source_version,a.lineage_id
           FROM altimetry_observation_version a
           JOIN insitu_stations s ON s.id=a.station_id
           WHERE a.reservoir_id=? AND substr(a.observation_date,1,7)=?
             AND a.is_current=1 AND a.revision_state IN ('preliminary','final')
             AND s.status='verified' AND s.fusion_role='assimilation'
           ORDER BY a.observation_date DESC,a.observation_id DESC LIMIT 1""",
        (reservoir_id, month),
    ).fetchone()


def _direct_level_estimate(
    conn: sqlite3.Connection, reservoir_id: str, month: str
) -> LevelEstimate | None:
    row = _latest_approved_level(conn, reservoir_id, month)
    if row is None:
        return None
    uncertainty = row["uncertainty_m"]
    uncertainty = (
        float(uncertainty) if uncertainty is not None and float(uncertainty) > 0 else None
    )
    return LevelEstimate(
        source_observation_id=f"altimetry:{row['observation_id']}",
        observation_date=str(row["observation_date"]),
        level_m=float(row["level_m"]),
        uncertainty_m=uncertainty,
        provider=str(row["provider"]),
        source_version=str(row["source_version"]),
        record_hash=str(row["record_hash"]),
        estimate_method="DIRECT_ALTIMETRY",
        source_area_km2=None,
        quality_coverage=1.0,
        provenance=(
            f"DIRECT_ALTIMETRY:{row['provider']}:{row['source_version']}"
        ),
    )


def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone() is not None


def _latest_scene_time(
    conn: sqlite3.Connection, dataset_id: str, reservoir_id: str, month: str
) -> str | None:
    if not _table_exists(conn, "processed_scene"):
        return None
    row = conn.execute(
        """SELECT MAX(acquisition_time)
           FROM processed_scene
           WHERE dataset_id=? AND aoi_id=? AND substr(acquisition_time,1,7)=?
             AND status='COMPLETED'""",
        (dataset_id, reservoir_id, month),
    ).fetchone()
    return str(row[0]) if row and row[0] else None


def _gerd_multisensor_estimate(
    conn: sqlite3.Connection,
    *,
    root: Path | None,
    reservoir_id: str,
    month: str,
    source_config: dict,
    curve: list[tuple],
) -> LevelEstimate | None:
    """Read the calibrated GERD SAR/optical estimate without mutating its DB."""
    if root is None:
        return None
    relative_path = source_config.get("database", "data/gerd_monitoring.db")
    database = root / relative_path
    if not database.exists():
        return None
    year, number = map(int, month.split("-"))
    uri = f"file:{database.resolve()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as source:
        source.row_factory = sqlite3.Row
        columns = {
            row[1] for row in source.execute("PRAGMA table_info(monthly_records)")
        }
        required = {
            "date",
            "year",
            "month",
            "corrected_area_km2",
            "water_level_m",
            "level_uncertainty_m",
            "fusion_method",
            "storage_curve",
            "curve_version",
            "quality_flag",
            "sensors_used",
            "updated_utc",
        }
        if not required <= columns:
            return None
        row = source.execute(
            """SELECT * FROM monthly_records
               WHERE year=? AND month=? AND fusion_method=? AND storage_curve=?
                 AND curve_version=? AND water_level_m IS NOT NULL
                 AND corrected_area_km2 IS NOT NULL AND corrected_area_km2>0
               ORDER BY updated_utc DESC LIMIT 1""",
            (
                year,
                number,
                source_config.get("fusion_method", "minimum"),
                source_config.get("storage_curve", "calibrated"),
                source_config.get("source_curve_version", "v6"),
            ),
        ).fetchone()
    if row is None:
        return None
    quality_flag = str(row["quality_flag"] or "").lower()
    unrecovered_collapse = "collapse" in quality_flag and "collapse_recovered" not in quality_flag
    if any(token in quality_flag for token in ("no_data", "too_small")) or unrecovered_collapse:
        return None
    level = float(row["water_level_m"])
    area = float(row["corrected_area_km2"])
    levels = np.asarray([item[0] for item in curve], dtype=float)
    areas = np.asarray([item[1] for item in curve], dtype=float)
    if not (levels.min() <= level <= levels.max() and areas.min() <= area <= areas.max()):
        return None
    uncertainty = row["level_uncertainty_m"]
    uncertainty = float(uncertainty) if uncertainty is not None else None
    sensors = str(row["sensors_used"] or "SAR,Optical")
    source_curve = str(row["curve_version"])
    payload = {
        "date": row["date"],
        "area_km2": area,
        "level_m": level,
        "level_uncertainty_m": uncertainty,
        "fusion_method": row["fusion_method"],
        "source_curve_version": source_curve,
        "quality_flag": row["quality_flag"],
        "sensors_used": sensors,
        "updated_utc": row["updated_utc"],
    }
    record_hash = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    observation_date = _latest_scene_time(
        conn, "sentinel1_water_extent", reservoir_id, month
    ) or str(row["date"])
    return LevelEstimate(
        source_observation_id=f"gerd-multisensor:{month}:{record_hash[:16]}",
        observation_date=observation_date,
        level_m=level,
        uncertainty_m=uncertainty,
        provider="Google Earth Engine / ESA / USGS",
        source_version=f"GERD-{source_curve}",
        record_hash=record_hash,
        estimate_method="CALIBRATED_MULTISENSOR_AREA",
        source_area_km2=area,
        quality_coverage=1.0,
        provenance=(
            "CALIBRATED_MULTISENSOR_AREA:"
            f"{sensors}:fusion={row['fusion_method']}:curve={source_curve}:"
            f"quality={row['quality_flag']}:uncertainty_m={uncertainty}"
        ),
    )


# Cross-calibrated area->level sources share one estimator; each spec binds a
# source table (monthly water_km2 record) to its method/provenance identity.
# S2 strings are frozen: they feed record hashes and provenance of existing rows.
_AREA_SOURCE_SPECS = {
    "sentinel2_cross_calibrated_area": {
        "table": "water_quality",
        "estimate_method": "CALIBRATED_OPTICAL_AREA",
        "provenance_label": "CALIBRATED_OPTICAL_AREA:Sentinel-2",
        "scene_dataset_id": "sentinel2_water_quality",
        "default_provider": "Sentinel-2 SR",
        "observation_prefix": "sentinel2-area",
    },
    "sentinel1_cross_calibrated_area": {
        "table": "water_area_sar",
        "estimate_method": "CALIBRATED_SAR_AREA",
        "provenance_label": "CALIBRATED_SAR_AREA:Sentinel-1",
        "scene_dataset_id": "sentinel1_water_area",
        "default_provider": "Sentinel-1 GRD",
        "observation_prefix": "sentinel1-area",
    },
}


def _calibrated_area_rows(
    conn: sqlite3.Connection, reservoir_id: str, table: str
) -> list[sqlite3.Row]:
    if not _table_exists(conn, table):
        return []
    return conn.execute(
        f"""WITH ranked_altimetry AS (
               SELECT a.observation_date,a.level_m,a.record_hash,
                      ROW_NUMBER() OVER (
                        PARTITION BY substr(a.observation_date,1,7)
                        ORDER BY a.observation_date DESC,a.observation_id DESC
                      ) AS rank_in_month
               FROM altimetry_observation_version a
               JOIN insitu_stations s ON s.id=a.station_id
               WHERE a.reservoir_id=? AND a.is_current=1
                 AND a.revision_state IN ('preliminary','final')
                 AND s.status='verified' AND s.fusion_role='assimilation'
           )
           SELECT w.date,w.water_km2,w.n_scenes,w.source,
                  a.observation_date,a.level_m,a.record_hash
           FROM {table} w
           JOIN ranked_altimetry a
             ON substr(w.date,1,7)=substr(a.observation_date,1,7)
            AND a.rank_in_month=1
           WHERE w.reservoir_id=? AND w.water_km2 IS NOT NULL
             AND w.water_km2>0 AND w.n_scenes>0
           ORDER BY w.date""",
        (reservoir_id, reservoir_id),
    ).fetchall()


def _calibrated_area_estimate(
    conn: sqlite3.Connection,
    *,
    reservoir_id: str,
    month: str,
    source_config: dict,
    curve: list[tuple],
    spec: dict,
) -> LevelEstimate | None:
    """Cross-calibrate a sensor's area to the approved curve via direct-level overlaps."""
    if not _table_exists(conn, spec["table"]):
        return None
    current = conn.execute(
        f"""SELECT date,water_km2,n_scenes,source
           FROM {spec["table"]}
           WHERE reservoir_id=? AND substr(date,1,7)=?
             AND water_km2 IS NOT NULL AND water_km2>0 AND n_scenes>0
           ORDER BY date DESC LIMIT 1""",
        (reservoir_id, month),
    ).fetchone()
    if current is None:
        return None
    curve_levels = np.asarray([item[0] for item in curve], dtype=float)
    if any(item[1] is None for item in curve):
        return None
    curve_areas = np.asarray([item[1] for item in curve], dtype=float)
    if np.any(np.diff(curve_areas) <= 0):
        return None

    pairs = []
    for row in _calibrated_area_rows(conn, reservoir_id, spec["table"]):
        level = float(row["level_m"])
        if not curve_levels.min() <= level <= curve_levels.max():
            continue
        expected_area = float(np.interp(level, curve_levels, curve_areas))
        if expected_area <= 0:
            continue
        pairs.append(
            {
                "observed_area": float(row["water_km2"]),
                "level": level,
                "ratio": float(row["water_km2"]) / expected_area,
                "record_hash": str(row["record_hash"]),
                "date": str(row["date"]),
            }
        )
    minimum_pairs = int(source_config.get("minimum_calibration_pairs", 12))
    if len(pairs) < minimum_pairs:
        return None
    ratios = np.asarray([item["ratio"] for item in pairs], dtype=float)
    median = float(np.median(ratios))
    mad = float(np.median(np.abs(ratios - median)))
    if mad > 0:
        robust_sigma = 1.4826 * mad
        pairs = [
            item for item in pairs if abs(item["ratio"] - median) <= 3 * robust_sigma
        ]
    if len(pairs) < minimum_pairs:
        return None
    ratios = np.asarray([item["ratio"] for item in pairs], dtype=float)
    scale = float(np.median(ratios))
    if not math.isfinite(scale) or scale <= 0:
        return None

    residuals = []
    for index, item in enumerate(pairs):
        other = np.delete(ratios, index)
        if not len(other):
            continue
        loo_scale = float(np.median(other))
        corrected = item["observed_area"] / loo_scale
        if curve_areas.min() <= corrected <= curve_areas.max():
            predicted = float(np.interp(corrected, curve_areas, curve_levels))
            residuals.append(predicted - item["level"])
    if len(residuals) < minimum_pairs:
        return None
    calibration_rmse = float(np.sqrt(np.mean(np.square(residuals))))
    if calibration_rmse > float(source_config.get("maximum_calibration_rmse_m", 5.0)):
        return None

    observed_area = float(current["water_km2"])
    corrected_area = observed_area / scale
    if not curve_areas.min() <= corrected_area <= curve_areas.max():
        return None
    level = float(np.interp(corrected_area, curve_areas, curve_levels))
    upper = int(np.searchsorted(curve_areas, corrected_area, side="right"))
    upper = min(max(upper, 1), len(curve_areas) - 1)
    lower = upper - 1
    area_slope = (
        (curve_areas[upper] - curve_areas[lower])
        / (curve_levels[upper] - curve_levels[lower])
    )
    relative_area_uncertainty = float(
        source_config.get("relative_area_uncertainty", 0.05)
    )
    area_level_uncertainty = corrected_area * relative_area_uncertainty / abs(area_slope)
    uncertainty = max(
        float(source_config.get("minimum_level_uncertainty_m", 0.5)),
        float(math.hypot(calibration_rmse, area_level_uncertainty)),
    )
    calibration_payload = [
        (item["date"], item["record_hash"], round(item["observed_area"], 6))
        for item in pairs
    ]
    calibration_hash = hashlib.sha256(
        json.dumps(calibration_payload, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    payload = {
        "date": current["date"],
        "observed_area_km2": observed_area,
        "corrected_area_km2": corrected_area,
        "n_scenes": int(current["n_scenes"]),
        "source": current["source"],
        "cross_sensor_scale": scale,
        "calibration_hash": calibration_hash,
    }
    record_hash = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    observation_date = _latest_scene_time(
        conn, spec["scene_dataset_id"], reservoir_id, month
    ) or str(current["date"])
    return LevelEstimate(
        source_observation_id=(
            f"{spec['observation_prefix']}:{reservoir_id}:{month}:{record_hash[:16]}"
        ),
        observation_date=observation_date,
        level_m=level,
        uncertainty_m=uncertainty,
        provider=str(current["source"] or spec["default_provider"]),
        source_version=f"cross-calibration:{calibration_hash[:16]}",
        record_hash=record_hash,
        estimate_method=spec["estimate_method"],
        source_area_km2=observed_area,
        quality_coverage=1.0,
        provenance=(
            f"{spec['provenance_label']}:"
            f"pairs={len(pairs)}:cross_sensor_scale={scale:.6f}:"
            f"loo_rmse_m={calibration_rmse:.3f}:uncertainty_m={uncertainty:.3f}"
        ),
    )


def _selected_level_estimate(
    conn: sqlite3.Connection,
    *,
    reservoir_id: str,
    month: str,
    reservoir_config: dict,
    curve: list[tuple],
    root: Path | None,
) -> LevelEstimate | None:
    direct = _direct_level_estimate(conn, reservoir_id, month)
    if direct is not None:
        return direct
    fallback = (reservoir_config.get("hypsometry") or {}).get(
        "area_level_fallback"
    ) or {}
    if not fallback.get("enabled", False):
        return None
    for source_config in fallback.get("sources") or ():
        source_type = source_config.get("type")
        if source_type == "gerd_multisensor_monitoring":
            estimate = _gerd_multisensor_estimate(
                conn,
                root=root,
                reservoir_id=reservoir_id,
                month=month,
                source_config=source_config,
                curve=curve,
            )
        elif source_type in _AREA_SOURCE_SPECS:
            estimate = _calibrated_area_estimate(
                conn,
                reservoir_id=reservoir_id,
                month=month,
                source_config=source_config,
                curve=curve,
                spec=_AREA_SOURCE_SPECS[source_type],
            )
        else:
            estimate = None
        if estimate is not None:
            return estimate
    return None


def _previous_active(
    conn: sqlite3.Connection, reservoir_id: str, month: str
) -> sqlite3.Row | None:
    return conn.execute(
        """SELECT calculated_volume_km3,input_hash FROM reservoir_kinematics
           WHERE asset_id=? AND substr(timestamp,1,7)=?""",
        (reservoir_id, previous_month(month)),
    ).fetchone()


def _dependency_hash(
    *,
    observation: LevelEstimate,
    curve: list[tuple],
    curve_version: str,
    previous: sqlite3.Row | None,
    capacity_km3: float,
    dead_storage_km3: float,
    processing_version: str,
) -> str:
    payload = {
        "source_observation_id": observation.source_observation_id,
        "observation_hash": observation.record_hash,
        "estimate_method": observation.estimate_method,
        "level_uncertainty_m": observation.uncertainty_m,
        "source_area_km2": observation.source_area_km2,
        "curve_version": curve_version,
        "curve": curve,
        "previous_kinematics_hash": previous["input_hash"] if previous else None,
        "capacity_km3": capacity_km3,
        "dead_storage_km3": dead_storage_km3,
        "processing_version": processing_version,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _upsert_month(
    conn: sqlite3.Connection,
    *,
    reservoir_id: str,
    month: str,
    reservoir_config: dict,
    source_run_id: str | None,
    processing_version: str,
    now_month: str,
    root: Path | None,
) -> str:
    hypsometry = reservoir_config.get("hypsometry") or {}
    curve_version = hypsometry.get("curve_version")
    if not curve_version:
        return "NO_CONFIGURED_CURVE"
    curve = _curve(conn, reservoir_id, curve_version)
    observation = _selected_level_estimate(
        conn,
        reservoir_id=reservoir_id,
        month=month,
        reservoir_config=reservoir_config,
        curve=curve,
        root=root,
    )
    if observation is None:
        return "NO_VALID_LEVEL_INPUT"
    capacity = float(hypsometry["gross_capacity_km3"])
    dead = float(hypsometry.get("dead_storage_km3") or 0.0)
    previous = _previous_active(conn, reservoir_id, month)
    dependency_hash = _dependency_hash(
        observation=observation,
        curve=curve,
        curve_version=curve_version,
        previous=previous,
        capacity_km3=capacity,
        dead_storage_km3=dead,
        processing_version=processing_version,
    )
    active_revision = conn.execute(
        """SELECT revision_id,input_hash FROM reservoir_kinematics_revision
           WHERE asset_id=? AND observation_month=? AND is_current=1""",
        (reservoir_id, month),
    ).fetchone()
    if active_revision and active_revision["input_hash"] == dependency_hash:
        return "SKIPPED_UNCHANGED"

    level = observation.level_m
    curve_levels = np.asarray([row[0] for row in curve], dtype=float)
    curve_volumes = np.asarray([row[2] for row in curve], dtype=float)
    volume = float(np.interp(level, curve_levels, curve_volumes))
    percent = float(calculate_percent_filled(volume, capacity, dead))
    net = None
    if previous is not None:
        year, number = map(int, previous_month(month).split("-"))
        seconds = calendar.monthrange(year, number)[1] * 86400
        net = float(net_flow_cms(volume - float(previous["calculated_volume_km3"]), seconds))
    timestamp = f"{month}-01T00:00:00"
    period_status = (
        "PRELIMINARY"
        if month >= now_month or observation.estimate_method != "DIRECT_ALTIMETRY"
        else "FINAL"
    )
    provenance = f"{observation.provenance} × hypsometry:{curve_version}"
    if active_revision:
        conn.execute(
            "UPDATE reservoir_kinematics_revision SET is_current=0 "
            "WHERE revision_id=?",
            (active_revision["revision_id"],),
        )
    cursor = conn.execute(
        """INSERT INTO reservoir_kinematics_revision(
               asset_id,observation_month,timestamp,fused_elevation_masl,
               calculated_volume_km3,percent_filled,net_flow_cms,
               estimated_inflow_cms,estimated_outflow_cms,elevation_provenance,
               processing_version,input_hash,source_run_id,latest_observation_date,
               period_status,quality_coverage,estimate_method,level_uncertainty_m,
               source_observation_id,source_area_km2,is_current,supersedes_id)
           VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,1,?)""",
        (
            reservoir_id,
            month,
            timestamp,
            round(level, 3),
            round(volume, 4),
            round(percent, 2),
            round(net, 1) if net is not None else None,
            None,
            None,
            provenance,
            processing_version,
            dependency_hash,
            source_run_id,
            observation.observation_date,
            period_status,
            observation.quality_coverage,
            observation.estimate_method,
            observation.uncertainty_m,
            observation.source_observation_id,
            observation.source_area_km2,
            active_revision["revision_id"] if active_revision else None,
        ),
    )
    conn.execute(
        """INSERT INTO reservoir_kinematics(
               asset_id,timestamp,fused_elevation_masl,calculated_volume_km3,
               percent_filled,net_flow_cms,estimated_inflow_cms,
               estimated_outflow_cms,elevation_provenance,processing_version,
               input_hash,source_run_id,latest_observation_date,period_status,
               quality_coverage,estimate_method,level_uncertainty_m,
               source_observation_id,source_area_km2)
           VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(asset_id,timestamp) DO UPDATE SET
               fused_elevation_masl=excluded.fused_elevation_masl,
               calculated_volume_km3=excluded.calculated_volume_km3,
               percent_filled=excluded.percent_filled,
               net_flow_cms=excluded.net_flow_cms,
               estimated_inflow_cms=NULL,estimated_outflow_cms=NULL,
               elevation_provenance=excluded.elevation_provenance,
               processing_version=excluded.processing_version,
               input_hash=excluded.input_hash,source_run_id=excluded.source_run_id,
               latest_observation_date=excluded.latest_observation_date,
               period_status=excluded.period_status,
               quality_coverage=excluded.quality_coverage,
               estimate_method=excluded.estimate_method,
               level_uncertainty_m=excluded.level_uncertainty_m,
               source_observation_id=excluded.source_observation_id,
               source_area_km2=excluded.source_area_km2""",
        (
            reservoir_id,
            timestamp,
            round(level, 3),
            round(volume, 4),
            round(percent, 2),
            round(net, 1) if net is not None else None,
            None,
            None,
            provenance,
            processing_version,
            dependency_hash,
            source_run_id,
            observation.observation_date,
            period_status,
            observation.quality_coverage,
            observation.estimate_method,
            observation.uncertainty_m,
            observation.source_observation_id,
            observation.source_area_km2,
        ),
    )
    conn.execute(
        """INSERT INTO derived_product_state(
               product_id,scope_key,period_start,processing_version,
               dependency_hash,status,output_ref,source_run_id)
           VALUES('reservoir_kinematics',?,?,?,?,?,?,?)
           ON CONFLICT(product_id,scope_key,period_start,processing_version)
           DO UPDATE SET dependency_hash=excluded.dependency_hash,status=excluded.status,
               output_ref=excluded.output_ref,source_run_id=excluded.source_run_id,
               updated_at=strftime('%Y-%m-%dT%H:%M:%SZ','now')""",
        (
            reservoir_id,
            month,
            processing_version,
            dependency_hash,
            period_status,
            f"reservoir_kinematics_revision:{cursor.lastrowid}",
            source_run_id,
        ),
    )
    return "UPDATED"


def update_reservoir_kinematics(
    conn: sqlite3.Connection,
    reservoir_id: str,
    affected_months: Iterable[str],
    reservoir_config: dict,
    *,
    source_run_id: str | None,
    processing_version: str = PROCESSING_VERSION,
    now: datetime | None = None,
    root: str | Path | None = None,
) -> dict:
    """Update only changed months plus their exact next-month dependency."""
    requested = {str(month)[:7] for month in affected_months}
    candidates = set(requested)
    root_path = Path(root) if root is not None else None
    hypsometry = reservoir_config.get("hypsometry") or {}
    curve_version = hypsometry.get("curve_version")
    curve = _curve(conn, reservoir_id, curve_version) if curve_version else []
    for month in requested:
        following = next_month(month)
        if curve and _selected_level_estimate(
            conn,
            reservoir_id=reservoir_id,
            month=following,
            reservoir_config=reservoir_config,
            curve=curve,
            root=root_path,
        ):
            candidates.add(following)
    now_month = (now or datetime.now(timezone.utc)).strftime("%Y-%m")
    statuses: dict[str, str] = {}
    for month in sorted(candidates):
        statuses[month] = _upsert_month(
            conn,
            reservoir_id=reservoir_id,
            month=month,
            reservoir_config=reservoir_config,
            source_run_id=source_run_id,
            processing_version=processing_version,
            now_month=now_month,
            root=root_path,
        )
    return {
        "reservoir_id": reservoir_id,
        "requested_months": sorted(requested),
        "evaluated_months": sorted(candidates),
        "updated_months": sorted(
            month for month, status in statuses.items() if status == "UPDATED"
        ),
        "statuses": statuses,
    }
