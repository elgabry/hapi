"""SQLite repository for the independent coastal-lake domain."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any, Iterable

from core.lakes.models import LakeDefinition, LakeZone


def table_exists(conn: sqlite3.Connection, table: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone() is not None


def _hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sync_configuration(
    conn: sqlite3.Connection,
    lakes: Iterable[LakeDefinition],
    zones: dict[str, tuple[LakeZone, ...]],
) -> dict[str, int]:
    """Idempotently project approved configuration metadata into SQLite."""
    lake_count = geometry_count = zone_count = 0
    for lake in lakes:
        governance = {
            "query_aoi_status": lake.geometry.query_aoi_status,
            "provisional_boundary_status": lake.geometry.boundary_status,
            "provisional_boundary_role": lake.geometry.provisional_role,
            "authoritative_boundary_status": lake.geometry.authoritative_status,
        }
        conn.execute(
            """INSERT INTO lake(
                   lake_id,name_en,name_ar,asset_type,enabled,configuration_version,
                   boundary_status,processing_status,mvp_processing_status,
                   geometry_governance_json,scientific_decisions_json)
               VALUES(?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(lake_id) DO UPDATE SET
                   name_en=excluded.name_en,name_ar=excluded.name_ar,
                   asset_type=excluded.asset_type,enabled=excluded.enabled,
                   configuration_version=excluded.configuration_version,
                   boundary_status=excluded.boundary_status,
                   processing_status=excluded.processing_status,
                   mvp_processing_status=excluded.mvp_processing_status,
                   geometry_governance_json=excluded.geometry_governance_json,
                   scientific_decisions_json=excluded.scientific_decisions_json,
                   updated_at=strftime('%Y-%m-%dT%H:%M:%SZ','now')""",
            (
                lake.lake_id,
                lake.name_en,
                lake.name_ar,
                lake.asset_type,
                int(lake.enabled),
                lake.configuration_version,
                "APPROVED"
                if lake.geometry.authoritative_status == "APPROVED"
                else "SCIENTIFIC_DECISION_REQUIRED",
                "READY" if lake.processing_ready else "SCIENTIFIC_DECISION_REQUIRED",
                "MVP_READY" if lake.processing_ready else "MVP_BOUNDARY_PENDING",
                json.dumps(governance, sort_keys=True),
                json.dumps(lake.scientific_decisions_required),
            ),
        )
        lake_count += 1
        if lake.geometry.provisional_available:
            checksum = hashlib.sha256(lake.geometry.provisional_path.read_bytes()).hexdigest()
            metadata = json.loads(lake.geometry.provisional_metadata_path.read_text(encoding="utf-8"))
            current = conn.execute(
                """SELECT geometry_id,checksum FROM lake_geometry
                   WHERE lake_id=? AND geometry_role=? AND is_current=1""",
                (lake.lake_id, lake.geometry.provisional_role),
            ).fetchone()
            if not current or current["checksum"] != checksum:
                if current:
                    conn.execute(
                        "UPDATE lake_geometry SET is_current=0,status='SUPERSEDED' WHERE geometry_id=?",
                        (current["geometry_id"],),
                    )
                conn.execute(
                    """INSERT INTO lake_geometry(
                           lake_id,geometry_role,source_name,source_class,source_version,
                           path,crs,valid_from,status,checksum,method_id,processing_version,
                           baseline_start,baseline_end,area_km2,metadata_path,uncertainty_path,
                           approved_for_json,not_approved_for_json,is_current,supersedes_id)
                       VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,1,?)""",
                    (
                        lake.lake_id,
                        lake.geometry.provisional_role,
                        lake.geometry.provisional_method_id,
                        "DERIVED",
                        lake.geometry.provisional_version,
                        str(lake.geometry.provisional_path),
                        lake.geometry.crs,
                        metadata.get("valid_from"),
                        "AUTHORIZED_PROVISIONAL",
                        checksum,
                        lake.geometry.provisional_method_id,
                        lake.geometry.provisional_processing_version,
                        lake.geometry.baseline_start,
                        lake.geometry.baseline_end,
                        metadata.get("area_km2"),
                        str(lake.geometry.provisional_metadata_path),
                        str(lake.geometry.provisional_uncertainty_path),
                        json.dumps(lake.geometry.approved_for),
                        json.dumps(lake.geometry.not_approved_for),
                        current["geometry_id"] if current else None,
                    ),
                )
                geometry_count += 1
        for zone in zones.get(lake.lake_id, ()):
            checksum = hashlib.sha256(zone.geometry_path.read_bytes()).hexdigest()
            conn.execute(
                """INSERT INTO lake_zone(
                       zone_id,lake_id,name_en,name_ar,zone_type,geometry_source,
                       geometry_version,geometry_path,purpose,valid_from,lineage_hash,status)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,'APPROVED')
                   ON CONFLICT(zone_id) DO UPDATE SET
                       name_en=excluded.name_en,name_ar=excluded.name_ar,
                       zone_type=excluded.zone_type,geometry_source=excluded.geometry_source,
                       geometry_version=excluded.geometry_version,
                       geometry_path=excluded.geometry_path,purpose=excluded.purpose,
                       valid_from=excluded.valid_from,lineage_hash=excluded.lineage_hash,
                       status='APPROVED'""",
                (
                    zone.zone_id,
                    zone.lake_id,
                    zone.name_en,
                    zone.name_ar,
                    zone.zone_type,
                    zone.geometry_source,
                    zone.geometry_version,
                    str(zone.geometry_path),
                    zone.purpose,
                    zone.valid_from,
                    checksum,
                ),
            )
            zone_count += 1
    return {"lakes": lake_count, "geometries_inserted": geometry_count, "zones": zone_count}


class LakeRepository:
    def __init__(self, database: str | Path):
        self.database = Path(database)

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.database)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def latest_observations(
        self,
        lake_id: str,
        *,
        variables: Iterable[str] | None = None,
        zone_id: str = "WHOLE_LAKE",
    ) -> list[dict[str, Any]]:
        if not self.database.exists():
            return []
        with self.connect() as conn:
            if not table_exists(conn, "lake_observation"):
                return []
            params: list[Any] = [lake_id, zone_id]
            variable_sql = ""
            if variables:
                values = tuple(variables)
                variable_sql = f" AND o.variable IN ({','.join('?' for _ in values)})"
                params.extend(values)
            rows = conn.execute(
                f"""SELECT o.* FROM lake_observation o
                    JOIN (
                      SELECT variable,MAX(observation_time) observation_time
                      FROM lake_observation
                      WHERE lake_id=? AND zone_id=? AND is_current=1
                      GROUP BY variable
                    ) latest ON latest.variable=o.variable
                              AND latest.observation_time=o.observation_time
                    WHERE o.lake_id=? AND o.zone_id=? AND o.is_current=1{variable_sql}
                    ORDER BY o.variable""",
                [lake_id, zone_id, lake_id, zone_id, *params[2:]],
            ).fetchall()
            return [dict(row) for row in rows]

    def timeseries(
        self,
        lake_id: str,
        variable: str,
        *,
        zone_id: str = "WHOLE_LAKE",
    ) -> list[dict[str, Any]]:
        if not self.database.exists():
            return []
        with self.connect() as conn:
            if not table_exists(conn, "lake_observation"):
                return []
            if variable == "open_water_area_km2":
                rows = conn.execute(
                    """SELECT * FROM lake_observation
                       WHERE lake_id=? AND zone_id=?
                         AND variable IN ('open_water_area_km2','landsat_open_water_area_km2')
                         AND is_current=1
                       ORDER BY observation_time,variable""",
                    (lake_id, zone_id),
                ).fetchall()
                by_month: dict[str, list[dict[str, Any]]] = {}
                for row in rows:
                    item = dict(row)
                    by_month.setdefault(str(item["observation_time"])[:7], []).append(item)

                selected = []
                for month in sorted(by_month):
                    candidates = by_month[month]
                    # Sentinel-2 is the higher-resolution primary observation;
                    # Landsat supplies the governed historical and cloudy-month
                    # fallback. A null/failed primary never displaces a valid
                    # Landsat value, and sensors are never silently averaged.
                    choice = min(
                        candidates,
                        key=lambda item: (
                            item.get("value") is None,
                            0 if item["variable"] == "open_water_area_km2" else 1,
                        ),
                    )
                    selected.append({
                        **choice,
                        "native_variable": choice["variable"],
                        "variable": variable,
                        "selection_method": "BEST_AVAILABLE_VALID_OBSERVATION_BY_MONTH",
                    })
                return selected
            rows = conn.execute(
                """SELECT * FROM lake_observation
                   WHERE lake_id=? AND zone_id=? AND variable=? AND is_current=1
                   ORDER BY observation_time""",
                (lake_id, zone_id, variable),
            ).fetchall()
            return [dict(row) for row in rows]

    def zones(self, lake_id: str) -> list[dict[str, Any]]:
        if not self.database.exists():
            return []
        with self.connect() as conn:
            if not table_exists(conn, "lake_zone"):
                return []
            return [
                dict(row)
                for row in conn.execute(
                    "SELECT * FROM lake_zone WHERE lake_id=? AND status='APPROVED' ORDER BY zone_id",
                    (lake_id,),
                )
            ]

    def field_samples(self, lake_id: str) -> list[dict[str, Any]]:
        if not self.database.exists():
            return []
        with self.connect() as conn:
            if not table_exists(conn, "lake_field_sample"):
                return []
            return [
                dict(row)
                for row in conn.execute(
                    """SELECT s.*,st.name_en station_name_en,st.name_ar station_name_ar
                       FROM lake_field_sample s JOIN lake_field_station st
                         ON st.station_id=s.station_id
                       WHERE st.lake_id=? ORDER BY s.sample_time""",
                    (lake_id,),
                )
            ]

    def raster_assets(self, lake_id: str) -> list[dict[str, Any]]:
        if not self.database.exists():
            return []
        with self.connect() as conn:
            if not table_exists(conn, "lake_raster_asset"):
                return []
            return [
                dict(row)
                for row in conn.execute(
                    """SELECT * FROM lake_raster_asset
                       WHERE lake_id=? AND is_current=1 ORDER BY period_start,layer_id""",
                    (lake_id,),
                )
            ]

    def upsert_observation(
        self,
        conn: sqlite3.Connection,
        record: dict[str, Any],
    ) -> tuple[str, int]:
        """Append a revision and supersede the logical current value when needed."""
        required = {
            "lake_id",
            "zone_id",
            "variable",
            "value",
            "unit",
            "observation_time",
            "source_dataset",
            "source_class",
            "product_version",
            "processing_method",
            "processing_version",
            "quality_state",
            "period_status",
        }
        missing = required - set(record)
        if missing:
            raise ValueError(f"lake observation missing: {', '.join(sorted(missing))}")
        identity = _hash({key: record.get(key) for key in sorted(required | {
            "source_scene_ids_json", "valid_fraction", "uncertainty",
            "geometry_role", "geometry_version", "geometry_checksum",
            "calibration_status", "operational_status", "dependency_hash",
        })})
        current = conn.execute(
            """SELECT observation_id,input_hash FROM lake_observation
               WHERE lake_id=? AND zone_id=? AND variable=? AND observation_time=?
                 AND source_dataset=? AND processing_version=? AND is_current=1""",
            (
                record["lake_id"],
                record["zone_id"],
                record["variable"],
                record["observation_time"],
                record["source_dataset"],
                record["processing_version"],
            ),
        ).fetchone()
        if current and current["input_hash"] == identity:
            return "SKIPPED_UNCHANGED", current["observation_id"]
        if current:
            conn.execute(
                "UPDATE lake_observation SET is_current=0,revision_state='SUPERSEDED' WHERE observation_id=?",
                (current["observation_id"],),
            )
        cursor = conn.execute(
            """INSERT INTO lake_observation(
                   lake_id,zone_id,variable,value,unit,observation_time,
                   source_dataset,source_class,calibration_status,operational_status,
                   source_scene_ids_json,
                   geometry_role,geometry_version,geometry_checksum,product_version,
                   processing_method,processing_version,valid_fraction,uncertainty,
                   quality_state,period_status,processing_time,ingestion_run_id,
                   input_hash,revision_state,is_current,supersedes_id)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,
                      COALESCE(?,strftime('%Y-%m-%dT%H:%M:%SZ','now')),?,?,
                      'ACTIVE',1,?)""",
            (
                record["lake_id"],
                record["zone_id"],
                record["variable"],
                record["value"],
                record["unit"],
                record["observation_time"],
                record["source_dataset"],
                record["source_class"],
                record.get("calibration_status", "NOT_APPLICABLE"),
                record.get("operational_status", "PROVISIONAL"),
                record.get("source_scene_ids_json"),
                record.get("geometry_role", "PROVISIONAL_MONITORING_BOUNDARY"),
                record.get("geometry_version", "unknown"),
                record.get("geometry_checksum", "unknown"),
                record["product_version"],
                record["processing_method"],
                record["processing_version"],
                record.get("valid_fraction"),
                record.get("uncertainty"),
                record["quality_state"],
                record["period_status"],
                record.get("processing_time"),
                record.get("ingestion_run_id"),
                identity,
                current["observation_id"] if current else None,
            ),
        )
        return ("REVISED" if current else "INSERTED"), int(cursor.lastrowid)

    def upsert_raster_asset(
        self,
        conn: sqlite3.Connection,
        record: dict[str, Any],
    ) -> tuple[str, int]:
        """Append/supersede one COG reference without storing raster blobs."""
        required = {
            "lake_id", "layer_id", "period_start", "source_dataset", "source_class",
            "source_scene_ids_json", "product_version", "processing_method",
            "processing_version", "dependency_hash", "asset_uri", "checksum", "status",
        }
        missing = required - set(record)
        if missing:
            raise ValueError(f"lake raster asset missing: {', '.join(sorted(missing))}")
        zone_id = record.get("zone_id") or "WHOLE_LAKE"
        current = conn.execute(
            """SELECT raster_asset_id,dependency_hash,checksum FROM lake_raster_asset
               WHERE lake_id=? AND zone_id=? AND layer_id=? AND period_start=?
                 AND processing_version=? AND is_current=1""",
            (
                record["lake_id"], zone_id, record["layer_id"], record["period_start"],
                record["processing_version"],
            ),
        ).fetchone()
        if (
            current
            and current["dependency_hash"] == record["dependency_hash"]
            and current["checksum"] == record["checksum"]
        ):
            return "SKIPPED_UNCHANGED", int(current["raster_asset_id"])
        if current:
            conn.execute(
                "UPDATE lake_raster_asset SET is_current=0,status='SUPERSEDED' "
                "WHERE raster_asset_id=?",
                (current["raster_asset_id"],),
            )
        cursor = conn.execute(
            """INSERT INTO lake_raster_asset(
                   lake_id,zone_id,layer_id,period_start,source_dataset,source_class,
                   source_scene_ids_json,geometry_role,geometry_version,geometry_checksum,
                   product_version,processing_method,processing_version,dependency_hash,
                   asset_uri,checksum,status,valid_fraction,is_current,supersedes_id)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,1,?)""",
            (
                record["lake_id"], zone_id, record["layer_id"], record["period_start"],
                record["source_dataset"], record["source_class"],
                record["source_scene_ids_json"],
                record.get("geometry_role", "PROVISIONAL_MONITORING_BOUNDARY"),
                record.get("geometry_version", "unknown"),
                record.get("geometry_checksum", "unknown"),
                record["product_version"], record["processing_method"],
                record["processing_version"], record["dependency_hash"],
                record["asset_uri"], record["checksum"], record["status"],
                record.get("valid_fraction"), current["raster_asset_id"] if current else None,
            ),
        )
        return ("REVISED" if current else "INSERTED"), int(cursor.lastrowid)
