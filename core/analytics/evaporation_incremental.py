"""Dependency-hashed, period-scoped publication of the approved evaporation baseline."""
from __future__ import annotations

import calendar
import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from core.analytics import evaporation as EV
from core.analytics import evaporation_store as ES

PROCESSING_VERSION = "inwo-evap-baseline-1.0.0"
FORCING_VARIABLES = (
    "net_radiation",
    "air_temperature_2m",
    "dewpoint_temperature_2m",
    "wind_speed_10m",
    "surface_pressure",
)


def _forcing_has_is_partial(conn: sqlite3.Connection) -> bool:
    """True if climate_monthly carries the month-to-date completeness column (v13+)."""
    return "is_partial" in {
        r[1] for r in conn.execute("PRAGMA table_info(climate_monthly)")}


def _inputs(
    conn: sqlite3.Connection, reservoir_id: str, month: str
) -> tuple[dict[str, float], float | None] | None:
    # COMPLETE forcing only: exclude a month-to-date PARTIAL ERA5 row
    # (is_partial=1), whose values are elapsed-day means/rates -- otherwise
    # penman_open_water_month would multiply them across the FULL calendar month
    # and publish a fabricated full-month evaporation for a month whose later
    # days do not exist yet (a no-infill violation). Mirrors
    # scripts/build_evaporation.load_forcing. Guarded for pre-v13 DBs.
    partial_clause = " AND is_partial=0" if _forcing_has_is_partial(conn) else ""
    forcing = {
        variable: float(value)
        for variable, value in conn.execute(
            f"""SELECT variable,value FROM climate_monthly
               WHERE dataset_id='era5_land_monthly' AND region_kind='reservoir'
                 AND region_id=? AND month=?{partial_clause}
                 AND variable IN (?,?,?,?,?)""",
            (reservoir_id, month, *FORCING_VARIABLES),
        )
    }
    if any(variable not in forcing for variable in FORCING_VARIABLES):
        return None
    area_row = conn.execute(
        """SELECT water_km2 FROM water_quality
           WHERE reservoir_id=? AND substr(date,1,7)=?
             AND water_km2 IS NOT NULL ORDER BY date DESC LIMIT 1""",
        (reservoir_id, month),
    ).fetchone()
    return forcing, (float(area_row[0]) if area_row else None)


def _row(
    reservoir_id: str,
    month: str,
    forcing: dict[str, float],
    area_km2: float | None,
    config: EV.EvapConfig,
) -> dict:
    year, number = map(int, month.split("-"))
    area_m2 = area_km2 * 1e6 if area_km2 is not None else None
    result = EV.penman_open_water_month(
        net_radiation_w_m2=forcing["net_radiation"],
        air_temperature_c=forcing["air_temperature_2m"],
        dewpoint_temperature_c=forcing["dewpoint_temperature_2m"],
        wind_speed_ms=forcing["wind_speed_10m"],
        surface_pressure_hpa=forcing["surface_pressure"],
        days_in_month=calendar.monthrange(year, number)[1],
        water_area_m2=area_m2,
        cfg=config,
    )
    time_start, time_end = ES._month_bounds(month)
    return {
        "reservoir_id": reservoir_id,
        "month": month,
        "date": f"{month}-01",
        "evaporation_depth_mm": round(result.depth_mm, 6),
        "evaporation_volume_m3": (
            round(result.volume_m3, 3) if result.volume_m3 is not None else None
        ),
        "evaporation_method": EV.METHOD_ID,
        "heat_storage_flux_w_m2": None,
        "heat_storage_status": EV.HEAT_STORAGE_STATUS,
        "net_radiation_w_m2": round(result.net_radiation_w_m2, 6),
        "aerodynamic_component_mm": round(result.aerodynamic_component_mm, 6),
        "energy_component_mm": round(result.energy_component_mm, 6),
        "water_surface_temperature_c": None,
        "wst_source": EV.WST_SOURCE,
        "wst_valid_fraction": None,
        "water_area_m2": round(area_m2, 3) if area_m2 is not None else None,
        "atmospheric_source": EV.ATMOSPHERIC_SOURCE,
        "source_class": EV.SOURCE_CLASS,
        "uncertainty_mm": None,
        "uncertainty_volume_m3": None,
        "quality_flags": result.quality_flags,
        "time_start": time_start,
        "time_end": time_end,
    }


def _dependency_hash(
    reservoir_id: str,
    month: str,
    forcing: dict[str, float],
    area_km2: float | None,
    config_path: Path,
) -> str:
    payload = {
        "reservoir_id": reservoir_id,
        "month": month,
        "forcing": forcing,
        "area_km2": area_km2,
        "method": EV.METHOD_ID,
        "processing_version": PROCESSING_VERSION,
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        # The approved baseline explicitly uses air temperature. Observed WST
        # is retained elsewhere but does not silently alter this method.
        "wst_source": EV.WST_SOURCE,
        "heat_storage_status": EV.HEAT_STORAGE_STATUS,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _lineage(
    conn: sqlite3.Connection,
    *,
    daily_run_id: str,
    git_commit: str,
    rows: list[dict],
    dependency_hashes: list[str],
) -> tuple[str, int]:
    checksum = hashlib.sha256("".join(sorted(dependency_hashes)).encode("ascii")).hexdigest()
    param_hash = hashlib.sha256(
        f"{PROCESSING_VERSION}|{checksum}".encode("utf-8")
    ).hexdigest()
    run_id = f"evaporation:{daily_run_id}:{param_hash[:12]}"
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    conn.execute(
        """INSERT INTO ingestion_run(
               run_id,dataset_id,dataset_version,processing_version,param_hash,status,
               attempt,started_at,finished_at,git_commit,n_expected,n_written)
           VALUES(?,'penman_open_water_evap',?,?,?,'completed',1,?,?,?,?,?)
           ON CONFLICT(run_id) DO UPDATE SET status='completed',
               finished_at=excluded.finished_at,n_written=excluded.n_written""",
        (
            run_id,
            EV.METHOD_ID,
            PROCESSING_VERSION,
            param_hash,
            now,
            now,
            git_commit,
            len(rows),
            len(rows),
        ),
    )
    current_month = datetime.now(timezone.utc).strftime("%Y-%m")
    state = "preliminary" if any(row["month"] >= current_month for row in rows) else "final"
    cursor = conn.execute(
        """INSERT INTO dataset_lineage(
               dataset_id,dataset_version,provider,variable,unit,time_start,time_end,
               spatial_support,source_class,processing_method,processing_version,
               baseline_period,quality_flags,coverage,uncertainty,revision_state,
               ingestion_run_id,checksum,git_commit,superseded_by)
           VALUES('penman_open_water_evap',?,'INWO','open_water_evaporation',
                  'mm/month','{}','{}','reservoir_polygon','DERIVED',?,?,NULL,?,
                  1.0,NULL,?,?,?, ?,NULL)""".format(
            min(row["time_start"] for row in rows),
            max(row["time_end"] for row in rows),
        ),
        (
            EV.METHOD_ID,
            (
                "Penman open-water engineering baseline; ERA5-Land monthly forcing "
                "x observed S2 area; G=0 and air-temperature WST fallback flagged"
            ),
            PROCESSING_VERSION,
            json.dumps(
                {
                    "heat_storage_status": EV.HEAT_STORAGE_STATUS,
                    "wst_source": EV.WST_SOURCE,
                    "interpolated": False,
                },
                sort_keys=True,
            ),
            state,
            run_id,
            checksum,
            git_commit,
        ),
    )
    return run_id, int(cursor.lastrowid)


def _publish_csv(root: Path, changed_rows: list[dict]) -> None:
    path = root / "data" / ES.EVAP_DIR_NAME / ES.csv_name()
    existing = ES._read_csv(path) if path.exists() else []
    merged = {(row["reservoir_id"], row["month"]): row for row in existing}
    merged.update(
        {(row["reservoir_id"], row["month"]): row for row in changed_rows}
    )
    ES.write_csv(path.parent, list(merged.values()))


def update_evaporation_periods(
    conn: sqlite3.Connection,
    *,
    root: Path,
    affected_periods: dict[str, set[str]],
    daily_run_id: str,
    git_commit: str,
    publish_csv: bool = True,
    now: datetime | None = None,
) -> dict:
    config_path = root / "config" / "evaporation.yaml"
    config = EV.load_config(config_path)
    candidates: list[tuple[dict, str, str]] = []
    skipped = missing_inputs = 0
    for reservoir_id, months in sorted(affected_periods.items()):
        for month in sorted(months):
            inputs = _inputs(conn, reservoir_id, month)
            if inputs is None:
                missing_inputs += 1
                continue
            forcing, area_km2 = inputs
            dependency = _dependency_hash(
                reservoir_id, month, forcing, area_km2, config_path
            )
            current = conn.execute(
                """SELECT dependency_hash FROM derived_product_revision
                   WHERE product_id='reservoir_evaporation' AND scope_key=?
                     AND period_start=? AND is_current=1""",
                (reservoir_id, month),
            ).fetchone()
            if current and current[0] == dependency:
                skipped += 1
                continue
            candidates.append(
                (_row(reservoir_id, month, forcing, area_km2, config), dependency, month)
            )
    if not candidates:
        return {
            "updated": 0,
            "skipped_unchanged": skipped,
            "missing_inputs": missing_inputs,
            "updated_periods": {},
        }

    rows = [item[0] for item in candidates]
    run_id, lineage_id = _lineage(
        conn,
        daily_run_id=daily_run_id,
        git_commit=git_commit,
        rows=rows,
        dependency_hashes=[item[1] for item in candidates],
    )
    now_month = (now or datetime.now(timezone.utc)).strftime("%Y-%m")
    updated_periods: dict[str, set[str]] = {}
    for row, dependency, month in candidates:
        old = conn.execute(
            """SELECT revision_id FROM derived_product_revision
               WHERE product_id='reservoir_evaporation' AND scope_key=?
                 AND period_start=? AND is_current=1""",
            (row["reservoir_id"], month),
        ).fetchone()
        if old:
            conn.execute(
                "UPDATE derived_product_revision SET is_current=0 WHERE revision_id=?",
                (old[0],),
            )
        status = "PRELIMINARY" if month >= now_month else "FINAL"
        cursor = conn.execute(
            """INSERT INTO derived_product_revision(
                   product_id,scope_key,period_start,processing_version,
                   dependency_hash,output_json,status,source_run_id,is_current,
                   supersedes_id)
               VALUES('reservoir_evaporation',?,?,?,?,?,?,?,1,?)""",
            (
                row["reservoir_id"],
                month,
                PROCESSING_VERSION,
                dependency,
                json.dumps(row, sort_keys=True, default=str),
                status,
                daily_run_id,
                old[0] if old else None,
            ),
        )
        conn.execute(
            """INSERT INTO reservoir_evaporation(
                   reservoir_id,month,date,evaporation_depth_mm,
                   evaporation_volume_m3,evaporation_method,heat_storage_flux_w_m2,
                   heat_storage_status,net_radiation_w_m2,
                   aerodynamic_component_mm,energy_component_mm,
                   water_surface_temperature_c,wst_source,wst_valid_fraction,
                   water_area_m2,atmospheric_source,source_class,uncertainty_mm,
                   uncertainty_volume_m3,quality_flags,time_start,time_end,
                   processing_version,ingestion_run_id,lineage_id)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(reservoir_id,month) DO UPDATE SET
                   date=excluded.date,evaporation_depth_mm=excluded.evaporation_depth_mm,
                   evaporation_volume_m3=excluded.evaporation_volume_m3,
                   evaporation_method=excluded.evaporation_method,
                   heat_storage_flux_w_m2=excluded.heat_storage_flux_w_m2,
                   heat_storage_status=excluded.heat_storage_status,
                   net_radiation_w_m2=excluded.net_radiation_w_m2,
                   aerodynamic_component_mm=excluded.aerodynamic_component_mm,
                   energy_component_mm=excluded.energy_component_mm,
                   water_surface_temperature_c=excluded.water_surface_temperature_c,
                   wst_source=excluded.wst_source,
                   wst_valid_fraction=excluded.wst_valid_fraction,
                   water_area_m2=excluded.water_area_m2,
                   atmospheric_source=excluded.atmospheric_source,
                   source_class=excluded.source_class,
                   uncertainty_mm=excluded.uncertainty_mm,
                   uncertainty_volume_m3=excluded.uncertainty_volume_m3,
                   quality_flags=excluded.quality_flags,time_start=excluded.time_start,
                   time_end=excluded.time_end,
                   processing_version=excluded.processing_version,
                   ingestion_run_id=excluded.ingestion_run_id,lineage_id=excluded.lineage_id""",
            (
                row["reservoir_id"],
                row["month"],
                row["date"],
                row["evaporation_depth_mm"],
                row["evaporation_volume_m3"],
                row["evaporation_method"],
                row["heat_storage_flux_w_m2"],
                row["heat_storage_status"],
                row["net_radiation_w_m2"],
                row["aerodynamic_component_mm"],
                row["energy_component_mm"],
                row["water_surface_temperature_c"],
                row["wst_source"],
                row["wst_valid_fraction"],
                row["water_area_m2"],
                row["atmospheric_source"],
                row["source_class"],
                row["uncertainty_mm"],
                row["uncertainty_volume_m3"],
                json.dumps(row["quality_flags"]),
                row["time_start"],
                row["time_end"],
                PROCESSING_VERSION,
                run_id,
                lineage_id,
            ),
        )
        conn.execute(
            """INSERT INTO derived_product_state(
                   product_id,scope_key,period_start,processing_version,
                   dependency_hash,status,output_ref,source_run_id)
               VALUES('reservoir_evaporation',?,?,?,?,?,?,?)
               ON CONFLICT(product_id,scope_key,period_start,processing_version)
               DO UPDATE SET dependency_hash=excluded.dependency_hash,
                   status=excluded.status,output_ref=excluded.output_ref,
                   source_run_id=excluded.source_run_id,
                   updated_at=strftime('%Y-%m-%dT%H:%M:%SZ','now')""",
            (
                row["reservoir_id"],
                month,
                PROCESSING_VERSION,
                dependency,
                status,
                f"derived_product_revision:{cursor.lastrowid}",
                daily_run_id,
            ),
        )
        updated_periods.setdefault(row["reservoir_id"], set()).add(month)
    if publish_csv:
        _publish_csv(root, rows)
    return {
        "updated": len(rows),
        "skipped_unchanged": skipped,
        "missing_inputs": missing_inputs,
        "updated_periods": updated_periods,
    }
