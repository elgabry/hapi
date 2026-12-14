"""Non-destructive SQLite schema migration support for the INWO observatory.

The observatory database is a local deployment artifact.  This module keeps
the schema version in the database and applies only explicit, transactional
migrations; it never calls the full data rebuild script or deletes a database.
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCHEMA_FILE = ROOT / "core" / "db" / "schema.sql"
CURRENT_SCHEMA_VERSION = 19
MIGRATION_NAME = "baseline_schema_metadata"
HOTSPOT_LOCATION_MIGRATION = "water_quality_hotspot_location"
HOTSPOT_CLUSTER_MIGRATION = "water_quality_hotspot_clusters"
DAILY_UPDATE_MIGRATION = "incremental_daily_update_foundation"
KINEMATICS_METADATA_MIGRATION = "kinematics_observation_metadata_backfill"
NORTHERN_LAKES_MIGRATION = "independent_northern_lakes_domain"
MANZALA_PROVISIONAL_GOVERNANCE_MIGRATION = "manzala_provisional_spatial_governance"
DAILY_CUTOVER_PLAN_MIGRATION = "daily_cutover_execution_plan"
BASIN_KINEMATICS_V2_MIGRATION = "basin_kinematics_v2_answer_engine"
MULTISENSOR_LEVEL_FUSION_MIGRATION = "multisensor_reservoir_level_fusion"
SAR_WATER_AREA_MIGRATION = "sentinel1_sar_water_area"
DEM_HYPSOMETRIC_METHOD_MIGRATION = "dem_hypsometric_area_method"
PARTIAL_CLIMATE_MONTH_MIGRATION = "climate_month_to_date_partial"
WST_DEKADAL_MIGRATION = "wst_dekadal_composite_products"
LWQ_DEKADAL_MIGRATION = "clms_lake_water_quality_dekads"
MODELED_DISCHARGE_MIGRATION = "model_source_class_discharge"
SAR_PER_PASS_MIGRATION = "sentinel1_sar_per_pass_observations"
S2_PER_SCENE_MIGRATION = "sentinel2_per_scene_water_quality"
CLIMATE_DAILY_MIGRATION = "era5_land_daily_climate"


class MigrationError(RuntimeError):
    """Raised when a database cannot be safely migrated in place."""


@dataclass(frozen=True)
class DatabaseStatus:
    """A read-only snapshot of migration state."""

    database: Path
    exists: bool
    current_version: int
    target_version: int
    table_count: int
    pending_versions: tuple[int, ...]


def tracked_tables() -> set[str]:
    """Return all user tables defined by the version-controlled schema."""
    ddl = SCHEMA_FILE.read_text(encoding="utf-8")
    return set(re.findall(r"CREATE TABLE(?: IF NOT EXISTS)? ([A-Za-z_][A-Za-z0-9_]*)", ddl))


def _table_names(conn: sqlite3.Connection) -> set[str]:
    return {row[0] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    )}


def _migration_table_exists(conn: sqlite3.Connection) -> bool:
    return "schema_migrations" in _table_names(conn)


def _column_names(conn: sqlite3.Connection, table: str) -> set[str]:
    """Return column names for a known SQLite table."""
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def _current_version(conn: sqlite3.Connection) -> int:
    if not _migration_table_exists(conn):
        return 0
    row = conn.execute("SELECT COALESCE(MAX(version), 0) FROM schema_migrations").fetchone()
    return int(row[0])


def inspect_database(database: str | Path) -> DatabaseStatus:
    """Inspect migration state without making any change."""
    path = Path(database)
    if not path.exists():
        return DatabaseStatus(path, False, 0, CURRENT_SCHEMA_VERSION, 0, (1,))
    with sqlite3.connect(path) as conn:
        version = _current_version(conn)
        n_tables = len(_table_names(conn))
    return DatabaseStatus(
        path, True, version, CURRENT_SCHEMA_VERSION, n_tables,
        tuple(range(version + 1, CURRENT_SCHEMA_VERSION + 1)),
    )


def _ensure_migration_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """CREATE TABLE IF NOT EXISTS schema_migrations(
               version INTEGER PRIMARY KEY,
               name TEXT NOT NULL,
               applied_at TEXT NOT NULL
           )"""
    )


# Minimal witness set for registering a legacy version-0 database. The full
# tracked_tables() set must NOT be required here: most tracked tables are
# created by migrations 2..CURRENT via CREATE TABLE IF NOT EXISTS, so a
# genuine pre-migration backup legitimately lacks them and the migration
# chain itself supplies them right after baseline registration.
BASELINE_WITNESS_TABLES = frozenset({
    "reservoir_assets",
    "insitu_stations",
    "altimetry_readings",
    "jrc_area",
    "hypsometry_curve",
    "water_quality",
    "provenance",
})


def _apply_baseline(conn: sqlite3.Connection) -> None:
    """Register a current legacy DB or initialise an empty DB from tracked DDL."""
    existing = _table_names(conn)
    if not existing:
        conn.executescript(SCHEMA_FILE.read_text(encoding="utf-8"))
    else:
        missing = sorted(BASELINE_WITNESS_TABLES - existing)
        if missing:
            raise MigrationError(
                "database is not a complete INWO observatory schema; missing core tables "
                + ", ".join(missing)
                + ". Restore a supported backup or use the explicit recovery rebuild."
            )

    _ensure_migration_table(conn)
    conn.execute(
        "INSERT OR IGNORE INTO schema_migrations(version,name,applied_at) VALUES(?,?,?)",
        (1, MIGRATION_NAME, datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")),
    )
    conn.execute("PRAGMA user_version = 1")


def _apply_hotspot_location(conn: sqlite3.Connection) -> None:
    """Add nullable coordinates for the observed local-bloom hotspot focus."""
    columns = _column_names(conn, "water_quality")
    for name in ("hotspot_lon", "hotspot_lat"):
        if name not in columns:
            conn.execute(f"ALTER TABLE water_quality ADD COLUMN {name} REAL")
    conn.execute(
        "INSERT OR IGNORE INTO schema_migrations(version,name,applied_at) VALUES(?,?,?)",
        (2, HOTSPOT_LOCATION_MIGRATION,
         datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")),
    )
    conn.execute("PRAGMA user_version = 2")


def _apply_hotspot_clusters(conn: sqlite3.Connection) -> None:
    """Add per-month, independently located local-anomaly clusters."""
    conn.execute(
        """CREATE TABLE IF NOT EXISTS water_quality_hotspot(
               reservoir_id TEXT NOT NULL,
               date TEXT NOT NULL,
               hotspot_rank INTEGER NOT NULL,
               longitude REAL NOT NULL,
               latitude REAL NOT NULL,
               local_score REAL NOT NULL,
               area_km2 REAL NOT NULL,
               PRIMARY KEY(reservoir_id, date, hotspot_rank),
               FOREIGN KEY(reservoir_id, date)
                   REFERENCES water_quality(reservoir_id, date)
           )"""
    )
    conn.execute(
        "INSERT OR IGNORE INTO schema_migrations(version,name,applied_at) VALUES(?,?,?)",
        (3, HOTSPOT_CLUSTER_MIGRATION,
         datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")),
    )
    conn.execute("PRAGMA user_version = 3")


def _apply_daily_update_foundation(conn: sqlite3.Connection) -> None:
    """Add append-only source/product revisions and resumable daily-run state."""
    # Catalog rows representing basin-wide networks are not reservoir assets.
    # NULL is the honest relational value until individual stations are bound.
    existing_tables = _table_names(conn)
    if "insitu_stations" in existing_tables:
        conn.execute("UPDATE insitu_stations SET reservoir_id=NULL WHERE reservoir_id='MULTI'")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS daily_update_run(
          daily_run_id TEXT PRIMARY KEY, started_at TEXT NOT NULL, completed_at TEXT,
          status TEXT NOT NULL CHECK (status IN
            ('RUNNING','SUCCESS','SUCCESS_WITH_WARNINGS','PARTIAL_FAILURE','FAILED')),
          mode TEXT NOT NULL, code_commit TEXT NOT NULL, configuration_hash TEXT NOT NULL,
          host TEXT NOT NULL, scheduler TEXT NOT NULL,
          datasets_checked INTEGER NOT NULL DEFAULT 0,
          datasets_updated INTEGER NOT NULL DEFAULT 0,
          records_inserted INTEGER NOT NULL DEFAULT 0,
          records_revised INTEGER NOT NULL DEFAULT 0,
          products_recomputed INTEGER NOT NULL DEFAULT 0,
          failures INTEGER NOT NULL DEFAULT 0,
          publication_time TEXT, resumed_from TEXT, error TEXT,
          FOREIGN KEY(resumed_from) REFERENCES daily_update_run(daily_run_id));

        CREATE TABLE IF NOT EXISTS dataset_update_run(
          ingestion_run_id TEXT PRIMARY KEY, daily_run_id TEXT NOT NULL, dataset_id TEXT NOT NULL,
          source_check_time TEXT, latest_upstream_time TEXT, latest_local_before TEXT,
          latest_local_after TEXT, new_record_count INTEGER NOT NULL DEFAULT 0,
          revised_record_count INTEGER NOT NULL DEFAULT 0,
          skipped_unchanged_count INTEGER NOT NULL DEFAULT 0,
          outputs_recomputed INTEGER NOT NULL DEFAULT 0,
          status TEXT NOT NULL CHECK (status IN
            ('PLANNED','RUNNING','COMPLETED','SKIPPED_UNCHANGED','FAILED',
             'RETRY_PENDING','VALIDATION_FAILED','SUPERSEDED')),
          attempt INTEGER NOT NULL DEFAULT 1, error TEXT, started_at TEXT, completed_at TEXT,
          FOREIGN KEY(daily_run_id) REFERENCES daily_update_run(daily_run_id));

        CREATE TABLE IF NOT EXISTS update_task(
          task_id TEXT PRIMARY KEY, daily_run_id TEXT NOT NULL, dataset_id TEXT,
          task_type TEXT NOT NULL, scope_key TEXT NOT NULL, input_hash TEXT,
          status TEXT NOT NULL CHECK (status IN
            ('PLANNED','RUNNING','COMPLETED','SKIPPED_UNCHANGED','FAILED',
             'RETRY_PENDING','VALIDATION_FAILED','SUPERSEDED')),
          attempt INTEGER NOT NULL DEFAULT 1, started_at TEXT, completed_at TEXT,
          output_json TEXT, error TEXT,
          UNIQUE(daily_run_id, task_type, scope_key),
          FOREIGN KEY(daily_run_id) REFERENCES daily_update_run(daily_run_id));

        CREATE TABLE IF NOT EXISTS source_record(
          source_record_id INTEGER PRIMARY KEY, dataset_id TEXT NOT NULL,
          record_key TEXT NOT NULL, source_version TEXT NOT NULL, source_time TEXT,
          input_hash TEXT NOT NULL, metadata_json TEXT,
          status TEXT NOT NULL DEFAULT 'ACTIVE'
            CHECK (status IN ('ACTIVE','SUPERSEDED','WITHDRAWN','NO_VALID_OBSERVATION')),
          daily_run_id TEXT, supersedes_id INTEGER,
          first_seen_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),
          last_seen_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),
          UNIQUE(dataset_id, record_key, source_version),
          FOREIGN KEY(daily_run_id) REFERENCES daily_update_run(daily_run_id),
          FOREIGN KEY(supersedes_id) REFERENCES source_record(source_record_id));

        CREATE TABLE IF NOT EXISTS processed_scene(
          processed_scene_id INTEGER PRIMARY KEY, dataset_id TEXT NOT NULL,
          source_image_id TEXT NOT NULL, aoi_id TEXT NOT NULL, acquisition_time TEXT NOT NULL,
          source_version TEXT NOT NULL, processing_version TEXT NOT NULL,
          input_hash TEXT NOT NULL, output_asset_id TEXT,
          status TEXT NOT NULL CHECK (status IN
            ('PLANNED','RUNNING','COMPLETED','NO_VALID_OBSERVATION','FAILED',
             'VALIDATION_FAILED','SUPERSEDED')),
          processed_at TEXT, daily_run_id TEXT, supersedes_id INTEGER,
          UNIQUE(dataset_id, source_image_id, aoi_id, source_version, processing_version),
          FOREIGN KEY(daily_run_id) REFERENCES daily_update_run(daily_run_id),
          FOREIGN KEY(supersedes_id) REFERENCES processed_scene(processed_scene_id));

        CREATE TABLE IF NOT EXISTS derived_product_state(
          product_id TEXT NOT NULL, scope_key TEXT NOT NULL, period_start TEXT NOT NULL,
          processing_version TEXT NOT NULL, dependency_hash TEXT NOT NULL,
          status TEXT NOT NULL CHECK (status IN
            ('COMPLETED','PRELIMINARY','FINAL','FAILED','VALIDATION_FAILED','SUPERSEDED')),
          output_ref TEXT, source_run_id TEXT,
          updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),
          PRIMARY KEY(product_id, scope_key, period_start, processing_version),
          FOREIGN KEY(source_run_id) REFERENCES daily_update_run(daily_run_id));

        CREATE TABLE IF NOT EXISTS derived_product_revision(
          revision_id INTEGER PRIMARY KEY, product_id TEXT NOT NULL,
          scope_key TEXT NOT NULL, period_start TEXT NOT NULL,
          processing_version TEXT NOT NULL, dependency_hash TEXT NOT NULL,
          output_json TEXT NOT NULL, status TEXT NOT NULL, source_run_id TEXT,
          is_current INTEGER NOT NULL DEFAULT 1 CHECK (is_current IN (0,1)),
          supersedes_id INTEGER,
          created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),
          UNIQUE(product_id,scope_key,period_start,processing_version,dependency_hash),
          FOREIGN KEY(source_run_id) REFERENCES daily_update_run(daily_run_id),
          FOREIGN KEY(supersedes_id) REFERENCES derived_product_revision(revision_id));

        CREATE TABLE IF NOT EXISTS publication_state(
          publication_id TEXT PRIMARY KEY, daily_run_id TEXT NOT NULL,
          published_at TEXT NOT NULL, database_time TEXT NOT NULL, api_time TEXT,
          status TEXT NOT NULL, details_json TEXT,
          FOREIGN KEY(daily_run_id) REFERENCES daily_update_run(daily_run_id));

        CREATE TABLE IF NOT EXISTS altimetry_observation_version(
          observation_id INTEGER PRIMARY KEY, station_id TEXT NOT NULL,
          reservoir_id TEXT NOT NULL, observation_date TEXT NOT NULL, level_m REAL NOT NULL,
          uncertainty_m REAL, provider TEXT NOT NULL, provider_record_id TEXT NOT NULL,
          source_version TEXT NOT NULL, record_hash TEXT NOT NULL,
          revision_state TEXT NOT NULL DEFAULT 'final'
            CHECK (revision_state IN ('preliminary','final','superseded','withdrawn')),
          is_current INTEGER NOT NULL DEFAULT 1 CHECK (is_current IN (0,1)),
          ingestion_run_id TEXT, daily_run_id TEXT, lineage_id INTEGER,
          supersedes_id INTEGER,
          created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),
          UNIQUE(station_id, observation_date, source_version),
          FOREIGN KEY(station_id) REFERENCES insitu_stations(id),
          FOREIGN KEY(ingestion_run_id) REFERENCES ingestion_run(run_id),
          FOREIGN KEY(daily_run_id) REFERENCES daily_update_run(daily_run_id),
          FOREIGN KEY(lineage_id) REFERENCES dataset_lineage(lineage_id),
          FOREIGN KEY(supersedes_id) REFERENCES altimetry_observation_version(observation_id));

        CREATE TABLE IF NOT EXISTS reservoir_kinematics_revision(
          revision_id INTEGER PRIMARY KEY, asset_id TEXT NOT NULL,
          observation_month TEXT NOT NULL, timestamp TEXT NOT NULL,
          fused_elevation_masl REAL NOT NULL, calculated_volume_km3 REAL NOT NULL,
          percent_filled REAL NOT NULL, net_flow_cms REAL, estimated_inflow_cms REAL,
          estimated_outflow_cms REAL, elevation_provenance TEXT NOT NULL,
          processing_version TEXT NOT NULL, input_hash TEXT NOT NULL,
          source_run_id TEXT, latest_observation_date TEXT,
          period_status TEXT NOT NULL CHECK (period_status IN ('PRELIMINARY','FINAL')),
          quality_coverage REAL, is_current INTEGER NOT NULL DEFAULT 1 CHECK (is_current IN (0,1)),
          supersedes_id INTEGER,
          created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),
          UNIQUE(asset_id, observation_month, processing_version, input_hash),
          FOREIGN KEY(source_run_id) REFERENCES daily_update_run(daily_run_id),
          FOREIGN KEY(supersedes_id) REFERENCES reservoir_kinematics_revision(revision_id));

        CREATE TABLE IF NOT EXISTS alarm_event(
          alarm_event_id INTEGER PRIMARY KEY, event_key TEXT NOT NULL, asset_id TEXT NOT NULL,
          category TEXT NOT NULL, code TEXT NOT NULL, severity TEXT NOT NULL,
          state TEXT NOT NULL CHECK (state IN ('NEW','ACTIVE','UPDATED','CLEARED','ACKNOWLEDGED')),
          observed_at TEXT NOT NULL, input_hash TEXT NOT NULL, first_seen_at TEXT NOT NULL,
          last_transition_at TEXT NOT NULL, cleared_at TEXT, daily_run_id TEXT,
          details_json TEXT, UNIQUE(event_key, input_hash, daily_run_id),
          FOREIGN KEY(daily_run_id) REFERENCES daily_update_run(daily_run_id));
        """
    )

    if "reservoir_kinematics" in existing_tables:
        columns = _column_names(conn, "reservoir_kinematics")
        additions = (
            ("processing_version", "TEXT NOT NULL DEFAULT 'kinematics-v1-full-rebuild'"),
            ("input_hash", "TEXT"),
            ("source_run_id", "TEXT"),
            ("latest_observation_date", "TEXT"),
            ("period_status", "TEXT NOT NULL DEFAULT 'FINAL'"),
            ("quality_coverage", "REAL"),
        )
        for name, definition in additions:
            if name not in columns:
                conn.execute(f"ALTER TABLE reservoir_kinematics ADD COLUMN {name} {definition}")

    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if "altimetry_readings" in existing_tables:
        conn.execute(
            """INSERT OR IGNORE INTO altimetry_observation_version(
                   station_id,reservoir_id,observation_date,level_m,uncertainty_m,
                   provider,provider_record_id,source_version,record_hash,revision_state,is_current)
               SELECT station_id,reservoir_id,date,level_m,uncertainty_m,source,
                      station_id || ':' || date,'legacy-v1',
                      'legacy:' || station_id || ':' || date || ':' ||
                      printf('%.9f',level_m) || ':' || COALESCE(printf('%.9f',uncertainty_m),''),
                      'final',1
               FROM altimetry_readings"""
        )
    if "reservoir_kinematics" in existing_tables:
        conn.execute(
            """INSERT OR IGNORE INTO reservoir_kinematics_revision(
                   asset_id,observation_month,timestamp,fused_elevation_masl,
                   calculated_volume_km3,percent_filled,net_flow_cms,
                   estimated_inflow_cms,estimated_outflow_cms,elevation_provenance,
                   processing_version,input_hash,latest_observation_date,period_status,
                   quality_coverage,is_current)
               SELECT asset_id,substr(timestamp,1,7),timestamp,fused_elevation_masl,
                      calculated_volume_km3,percent_filled,net_flow_cms,
                      estimated_inflow_cms,estimated_outflow_cms,elevation_provenance,
                      processing_version,COALESCE(
                        input_hash,
                        'legacy:' || asset_id || ':' || timestamp || ':' ||
                        printf('%.9f',fused_elevation_masl) || ':' ||
                        printf('%.9f',calculated_volume_km3)),
                      latest_observation_date,period_status,quality_coverage,1
               FROM reservoir_kinematics"""
        )
    if "reservoir_evaporation" in existing_tables:
        conn.execute(
            """INSERT OR IGNORE INTO derived_product_revision(
                   product_id,scope_key,period_start,processing_version,dependency_hash,
                   output_json,status,source_run_id,is_current)
               SELECT 'reservoir_evaporation',reservoir_id,month,processing_version,
                      'legacy:' || reservoir_id || ':' || month || ':' ||
                      printf('%.9f',evaporation_depth_mm),
                      json_object(
                        'reservoir_id',reservoir_id,'month',month,'date',date,
                        'evaporation_depth_mm',evaporation_depth_mm,
                        'evaporation_volume_m3',evaporation_volume_m3,
                        'evaporation_method',evaporation_method,
                        'wst_source',wst_source,'quality_flags',quality_flags),
                      'FINAL',NULL,1
               FROM reservoir_evaporation"""
        )
    conn.executescript(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS ux_altimetry_current
          ON altimetry_observation_version(station_id,observation_date) WHERE is_current=1;
        CREATE INDEX IF NOT EXISTS ix_altimetry_version_reservoir
          ON altimetry_observation_version(reservoir_id,observation_date);
        CREATE INDEX IF NOT EXISTS ix_daily_update_status
          ON daily_update_run(status,started_at);
        CREATE INDEX IF NOT EXISTS ix_dataset_update_daily
          ON dataset_update_run(daily_run_id,status);
        CREATE INDEX IF NOT EXISTS ix_task_daily ON update_task(daily_run_id,status);
        CREATE INDEX IF NOT EXISTS ix_source_record_active
          ON source_record(dataset_id,record_key,status);
        CREATE INDEX IF NOT EXISTS ix_processed_scene_period
          ON processed_scene(dataset_id,aoi_id,acquisition_time,status);
        CREATE UNIQUE INDEX IF NOT EXISTS ux_processed_scene_completed
          ON processed_scene(dataset_id,source_image_id,aoi_id,processing_version)
          WHERE status IN ('COMPLETED','NO_VALID_OBSERVATION');
        CREATE INDEX IF NOT EXISTS ix_kinematics_revision_current
          ON reservoir_kinematics_revision(asset_id,observation_month,is_current);
        CREATE UNIQUE INDEX IF NOT EXISTS ux_kinematics_revision_current
          ON reservoir_kinematics_revision(asset_id,observation_month) WHERE is_current=1;
        CREATE INDEX IF NOT EXISTS ix_alarm_event_active
          ON alarm_event(event_key,state,last_transition_at);
        CREATE INDEX IF NOT EXISTS ix_derived_revision_current
          ON derived_product_revision(product_id,scope_key,period_start,is_current);
        CREATE UNIQUE INDEX IF NOT EXISTS ux_derived_revision_current
          ON derived_product_revision(product_id,scope_key,period_start) WHERE is_current=1;
        """
    )
    conn.execute(
        "INSERT OR IGNORE INTO schema_migrations(version,name,applied_at) VALUES(?,?,?)",
        (4, DAILY_UPDATE_MIGRATION, now),
    )
    conn.execute("PRAGMA user_version = 4")


def _apply_kinematics_metadata_backfill(conn: sqlite3.Connection) -> None:
    """Populate observation date/completeness for pre-incremental current rows."""
    existing_tables = _table_names(conn)
    if not {"reservoir_kinematics", "altimetry_readings", "insitu_stations"}.issubset(
        existing_tables
    ):
        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations(version,name,applied_at) VALUES(?,?,?)",
            (
                5,
                KINEMATICS_METADATA_MIGRATION,
                datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            ),
        )
        conn.execute("PRAGMA user_version = 5")
        return
    conn.execute(
        """UPDATE reservoir_kinematics
           SET latest_observation_date=(
                 SELECT MAX(a.date)
                 FROM altimetry_readings a
                 JOIN insitu_stations s ON s.id=a.station_id
                 WHERE a.reservoir_id=reservoir_kinematics.asset_id
                   AND substr(a.date,1,7)=substr(reservoir_kinematics.timestamp,1,7)
                   AND s.status='verified' AND s.fusion_role='assimilation'),
               period_status=CASE
                 WHEN substr(timestamp,1,7) >= strftime('%Y-%m','now')
                 THEN 'PRELIMINARY' ELSE 'FINAL' END,
               quality_coverage=COALESCE(quality_coverage,1.0)"""
    )
    conn.execute(
        """UPDATE reservoir_kinematics_revision
           SET latest_observation_date=(
                 SELECT k.latest_observation_date FROM reservoir_kinematics k
                 WHERE k.asset_id=reservoir_kinematics_revision.asset_id
                   AND substr(k.timestamp,1,7)=reservoir_kinematics_revision.observation_month),
               period_status=(
                 SELECT k.period_status FROM reservoir_kinematics k
                 WHERE k.asset_id=reservoir_kinematics_revision.asset_id
                   AND substr(k.timestamp,1,7)=reservoir_kinematics_revision.observation_month),
               quality_coverage=COALESCE(quality_coverage,1.0)"""
    )
    conn.execute(
        "INSERT OR IGNORE INTO schema_migrations(version,name,applied_at) VALUES(?,?,?)",
        (
            5,
            KINEMATICS_METADATA_MIGRATION,
            datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        ),
    )
    conn.execute("PRAGMA user_version = 5")


def _apply_northern_lakes_domain(conn: sqlite3.Connection) -> None:
    """Add coastal-lake tables without touching reservoir-domain rows."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS lake(
          lake_id TEXT PRIMARY KEY, name_en TEXT NOT NULL, name_ar TEXT NOT NULL,
          asset_type TEXT NOT NULL, enabled INTEGER NOT NULL CHECK (enabled IN (0,1)),
          configuration_version TEXT NOT NULL,
          boundary_status TEXT NOT NULL CHECK (boundary_status IN
            ('APPROVED','SCIENTIFIC_DECISION_REQUIRED','RETIRED')),
          processing_status TEXT NOT NULL CHECK (processing_status IN
            ('READY','SCIENTIFIC_DECISION_REQUIRED','DISABLED')),
          scientific_decisions_json TEXT NOT NULL,
          updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')));

        CREATE TABLE IF NOT EXISTS lake_geometry(
          geometry_id INTEGER PRIMARY KEY, lake_id TEXT NOT NULL,
          geometry_role TEXT NOT NULL, source_name TEXT NOT NULL,
          source_version TEXT NOT NULL, path TEXT NOT NULL, crs TEXT NOT NULL,
          valid_from TEXT, status TEXT NOT NULL CHECK (status IN
            ('APPROVED','SUPERSEDED','RETIRED')), checksum TEXT NOT NULL,
          is_current INTEGER NOT NULL DEFAULT 1 CHECK (is_current IN (0,1)),
          supersedes_id INTEGER,
          created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),
          UNIQUE(lake_id,geometry_role,source_version,checksum),
          FOREIGN KEY(lake_id) REFERENCES lake(lake_id),
          FOREIGN KEY(supersedes_id) REFERENCES lake_geometry(geometry_id));

        CREATE TABLE IF NOT EXISTS lake_zone(
          zone_id TEXT PRIMARY KEY, lake_id TEXT NOT NULL, name_en TEXT NOT NULL,
          name_ar TEXT NOT NULL, zone_type TEXT NOT NULL, geometry_source TEXT NOT NULL,
          geometry_version TEXT NOT NULL, geometry_path TEXT NOT NULL,
          purpose TEXT NOT NULL, valid_from TEXT NOT NULL, lineage_hash TEXT NOT NULL,
          status TEXT NOT NULL CHECK (status IN ('APPROVED','SUPERSEDED','RETIRED')),
          FOREIGN KEY(lake_id) REFERENCES lake(lake_id));

        CREATE TABLE IF NOT EXISTS lake_observation(
          observation_id INTEGER PRIMARY KEY, lake_id TEXT NOT NULL,
          zone_id TEXT NOT NULL DEFAULT 'whole_lake', variable TEXT NOT NULL,
          value REAL, unit TEXT NOT NULL, observation_time TEXT NOT NULL,
          source_dataset TEXT NOT NULL, source_class TEXT NOT NULL CHECK (source_class IN
            ('OBSERVATION','SATELLITE_RETRIEVAL','REANALYSIS','MODEL','DERIVED','EXPERIMENTAL')),
          source_scene_ids_json TEXT, product_version TEXT NOT NULL,
          processing_method TEXT NOT NULL, processing_version TEXT NOT NULL,
          valid_fraction REAL CHECK (valid_fraction IS NULL OR
            (valid_fraction>=0 AND valid_fraction<=1)), uncertainty REAL,
          quality_state TEXT NOT NULL, period_status TEXT NOT NULL CHECK (period_status IN
            ('PRELIMINARY','FINAL','NO_VALID_OBSERVATION')),
          processing_time TEXT NOT NULL, ingestion_run_id TEXT, input_hash TEXT NOT NULL,
          revision_state TEXT NOT NULL CHECK (revision_state IN
            ('ACTIVE','SUPERSEDED','WITHDRAWN')),
          is_current INTEGER NOT NULL DEFAULT 1 CHECK (is_current IN (0,1)),
          supersedes_id INTEGER,
          created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),
          UNIQUE(lake_id,zone_id,variable,observation_time,source_dataset,
                 product_version,processing_version,input_hash),
          FOREIGN KEY(lake_id) REFERENCES lake(lake_id),
          FOREIGN KEY(ingestion_run_id) REFERENCES daily_update_run(daily_run_id),
          FOREIGN KEY(supersedes_id) REFERENCES lake_observation(observation_id));

        CREATE TABLE IF NOT EXISTS lake_zone_metric(
          metric_id INTEGER PRIMARY KEY, lake_id TEXT NOT NULL, zone_id TEXT NOT NULL,
          period_start TEXT NOT NULL, variable TEXT NOT NULL, value REAL,
          unit TEXT NOT NULL, source_class TEXT NOT NULL,
          processing_version TEXT NOT NULL, dependency_hash TEXT NOT NULL,
          quality_state TEXT NOT NULL,
          is_current INTEGER NOT NULL DEFAULT 1 CHECK (is_current IN (0,1)),
          supersedes_id INTEGER,
          UNIQUE(lake_id,zone_id,period_start,variable,processing_version,dependency_hash),
          FOREIGN KEY(lake_id) REFERENCES lake(lake_id),
          FOREIGN KEY(zone_id) REFERENCES lake_zone(zone_id),
          FOREIGN KEY(supersedes_id) REFERENCES lake_zone_metric(metric_id));

        CREATE TABLE IF NOT EXISTS lake_field_station(
          station_id TEXT PRIMARY KEY, lake_id TEXT NOT NULL, name_en TEXT NOT NULL,
          name_ar TEXT, longitude REAL NOT NULL, latitude REAL NOT NULL,
          geometry_source TEXT NOT NULL, status TEXT NOT NULL,
          FOREIGN KEY(lake_id) REFERENCES lake(lake_id));

        CREATE TABLE IF NOT EXISTS lake_field_sample(
          sample_id TEXT PRIMARY KEY, station_id TEXT NOT NULL, sample_time TEXT NOT NULL,
          sampling_depth_m REAL, variable TEXT NOT NULL, value REAL, unit TEXT NOT NULL,
          laboratory_method TEXT NOT NULL, qc_status TEXT NOT NULL,
          source_version TEXT NOT NULL, uncertainty REAL, ingestion_run_id TEXT,
          supersedes_id TEXT,
          FOREIGN KEY(station_id) REFERENCES lake_field_station(station_id),
          FOREIGN KEY(ingestion_run_id) REFERENCES daily_update_run(daily_run_id),
          FOREIGN KEY(supersedes_id) REFERENCES lake_field_sample(sample_id));

        CREATE TABLE IF NOT EXISTS lake_raster_asset(
          raster_asset_id INTEGER PRIMARY KEY, lake_id TEXT NOT NULL, zone_id TEXT,
          layer_id TEXT NOT NULL, period_start TEXT NOT NULL,
          source_dataset TEXT NOT NULL, source_class TEXT NOT NULL,
          source_scene_ids_json TEXT NOT NULL, product_version TEXT NOT NULL,
          processing_method TEXT NOT NULL, processing_version TEXT NOT NULL,
          dependency_hash TEXT NOT NULL, asset_uri TEXT NOT NULL, checksum TEXT NOT NULL,
          status TEXT NOT NULL, valid_fraction REAL,
          is_current INTEGER NOT NULL DEFAULT 1 CHECK (is_current IN (0,1)),
          supersedes_id INTEGER,
          created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),
          UNIQUE(lake_id,zone_id,layer_id,period_start,processing_version,dependency_hash),
          FOREIGN KEY(lake_id) REFERENCES lake(lake_id),
          FOREIGN KEY(supersedes_id) REFERENCES lake_raster_asset(raster_asset_id));

        CREATE TABLE IF NOT EXISTS lake_alert(
          alert_id INTEGER PRIMARY KEY, event_key TEXT NOT NULL, lake_id TEXT NOT NULL,
          zone_id TEXT, code TEXT NOT NULL, condition_text TEXT NOT NULL,
          threshold_text TEXT NOT NULL, period_start TEXT NOT NULL,
          source_dataset TEXT NOT NULL, quality_state TEXT NOT NULL, uncertainty REAL,
          state TEXT NOT NULL CHECK (state IN
            ('NEW','ACTIVE','UPDATED','CLEARED','ACKNOWLEDGED')),
          input_hash TEXT NOT NULL, daily_run_id TEXT, details_json TEXT NOT NULL,
          UNIQUE(event_key,input_hash,daily_run_id),
          FOREIGN KEY(lake_id) REFERENCES lake(lake_id),
          FOREIGN KEY(daily_run_id) REFERENCES daily_update_run(daily_run_id));

        CREATE TABLE IF NOT EXISTS lake_processing_run(
          lake_processing_run_id TEXT PRIMARY KEY, daily_run_id TEXT,
          lake_id TEXT NOT NULL, dataset_id TEXT NOT NULL, period_start TEXT,
          dependency_hash TEXT NOT NULL, status TEXT NOT NULL, started_at TEXT NOT NULL,
          completed_at TEXT, output_json TEXT, error TEXT,
          UNIQUE(lake_id,dataset_id,period_start,dependency_hash),
          FOREIGN KEY(lake_id) REFERENCES lake(lake_id),
          FOREIGN KEY(daily_run_id) REFERENCES daily_update_run(daily_run_id));

        CREATE UNIQUE INDEX IF NOT EXISTS ux_lake_geometry_current
          ON lake_geometry(lake_id,geometry_role) WHERE is_current=1;
        CREATE INDEX IF NOT EXISTS ix_lake_observation_series
          ON lake_observation(lake_id,zone_id,variable,observation_time,is_current);
        CREATE UNIQUE INDEX IF NOT EXISTS ux_lake_observation_current
          ON lake_observation(lake_id,zone_id,variable,observation_time,
                              source_dataset,processing_version) WHERE is_current=1;
        CREATE INDEX IF NOT EXISTS ix_lake_zone_lake ON lake_zone(lake_id,zone_type,status);
        CREATE INDEX IF NOT EXISTS ix_lake_raster_availability
          ON lake_raster_asset(lake_id,layer_id,period_start,is_current);
        CREATE INDEX IF NOT EXISTS ix_lake_alert_active ON lake_alert(lake_id,event_key,state);
        """
    )
    conn.execute(
        "INSERT OR IGNORE INTO schema_migrations(version,name,applied_at) VALUES(?,?,?)",
        (
            6,
            NORTHERN_LAKES_MIGRATION,
            datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        ),
    )
    conn.execute("PRAGMA user_version = 6")


def _apply_manzala_provisional_governance(conn: sqlite3.Connection) -> None:
    """Add provisional-boundary lineage without altering reservoir tables."""
    lake_columns = _column_names(conn, "lake")
    if "mvp_processing_status" not in lake_columns:
        conn.execute(
            "ALTER TABLE lake ADD COLUMN mvp_processing_status TEXT NOT NULL "
            "DEFAULT 'MVP_BOUNDARY_PENDING'"
        )
    if "geometry_governance_json" not in lake_columns:
        conn.execute(
            "ALTER TABLE lake ADD COLUMN geometry_governance_json TEXT NOT NULL DEFAULT '{}'"
        )

    geometry_columns = _column_names(conn, "lake_geometry")
    if "method_id" not in geometry_columns:
        conn.execute("ALTER TABLE lake_geometry RENAME TO lake_geometry_v6")
        # Individual execute() calls, never executescript(): sqlite3's
        # executescript issues an implicit COMMIT of the surrounding migration
        # transaction, so a mid-script failure could not be rolled back and a
        # retry would strand all rows in lake_geometry_v6.
        conn.execute(
            """
            CREATE TABLE lake_geometry(
              geometry_id INTEGER PRIMARY KEY, lake_id TEXT NOT NULL,
              geometry_role TEXT NOT NULL, source_name TEXT NOT NULL,
              source_class TEXT NOT NULL DEFAULT 'DERIVED', source_version TEXT NOT NULL,
              path TEXT NOT NULL, crs TEXT NOT NULL, valid_from TEXT,
              status TEXT NOT NULL CHECK (status IN
                ('AUTHORIZED_PROVISIONAL','PENDING_EXTERNAL_APPROVAL','APPROVED',
                 'SUPERSEDED','RETIRED')),
              checksum TEXT NOT NULL, method_id TEXT, processing_version TEXT,
              baseline_start TEXT, baseline_end TEXT, area_km2 REAL,
              metadata_path TEXT, uncertainty_path TEXT,
              approved_for_json TEXT NOT NULL DEFAULT '[]',
              not_approved_for_json TEXT NOT NULL DEFAULT '[]',
              is_current INTEGER NOT NULL DEFAULT 1 CHECK (is_current IN (0,1)),
              supersedes_id INTEGER,
              created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),
              UNIQUE(lake_id,geometry_role,source_version,checksum),
              FOREIGN KEY(lake_id) REFERENCES lake(lake_id),
              FOREIGN KEY(supersedes_id) REFERENCES lake_geometry(geometry_id))
            """
        )
        conn.execute(
            """
            INSERT INTO lake_geometry(
              geometry_id,lake_id,geometry_role,source_name,source_version,path,crs,
              valid_from,status,checksum,is_current,supersedes_id,created_at)
            SELECT geometry_id,lake_id,geometry_role,source_name,source_version,path,crs,
                   valid_from,status,checksum,is_current,supersedes_id,created_at
            FROM lake_geometry_v6 ORDER BY geometry_id
            """
        )
        conn.execute("UPDATE lake_geometry_v6 SET supersedes_id=NULL")
        conn.execute("DROP TABLE lake_geometry_v6")
        conn.execute(
            """
            CREATE UNIQUE INDEX ux_lake_geometry_current
              ON lake_geometry(lake_id,geometry_role) WHERE is_current=1
            """
        )

    additions = {
        "lake_observation": (
            ("calibration_status", "TEXT NOT NULL DEFAULT 'NOT_APPLICABLE'"),
            ("operational_status", "TEXT NOT NULL DEFAULT 'PROVISIONAL'"),
            ("geometry_role", "TEXT NOT NULL DEFAULT 'PROVISIONAL_MONITORING_BOUNDARY'"),
            ("geometry_version", "TEXT NOT NULL DEFAULT 'unknown'"),
            ("geometry_checksum", "TEXT NOT NULL DEFAULT 'unknown'"),
        ),
        "lake_zone_metric": (
            ("geometry_role", "TEXT NOT NULL DEFAULT 'PROVISIONAL_MONITORING_BOUNDARY'"),
            ("geometry_version", "TEXT NOT NULL DEFAULT 'unknown'"),
            ("geometry_checksum", "TEXT NOT NULL DEFAULT 'unknown'"),
        ),
        "lake_raster_asset": (
            ("geometry_role", "TEXT NOT NULL DEFAULT 'PROVISIONAL_MONITORING_BOUNDARY'"),
            ("geometry_version", "TEXT NOT NULL DEFAULT 'unknown'"),
            ("geometry_checksum", "TEXT NOT NULL DEFAULT 'unknown'"),
        ),
        "lake_field_sample": (
            ("laboratory", "TEXT"),
            ("detection_limit", "REAL"),
            ("source_document", "TEXT"),
        ),
    }
    for table, columns in additions.items():
        existing = _column_names(conn, table)
        for name, declaration in columns:
            if name not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {declaration}")

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS lake_drain_outlet_feature(
          feature_id TEXT PRIMARY KEY, lake_id TEXT NOT NULL, feature_type TEXT NOT NULL,
          official_name_ar TEXT, official_name_en TEXT, geometry_json TEXT NOT NULL,
          source TEXT NOT NULL, source_version TEXT NOT NULL,
          coordinate_method TEXT NOT NULL, valid_from TEXT, quality TEXT NOT NULL,
          approval_status TEXT NOT NULL CHECK (approval_status IN ('PENDING','APPROVED','RETIRED')),
          FOREIGN KEY(lake_id) REFERENCES lake(lake_id))
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS lake_research_indicator(
          indicator_id INTEGER PRIMARY KEY, lake_id TEXT NOT NULL,
          zone_id TEXT NOT NULL DEFAULT 'WHOLE_LAKE', indicator_code TEXT NOT NULL,
          period_start TEXT NOT NULL, value REAL, unit TEXT NOT NULL,
          valid_fraction REAL, source_dataset TEXT NOT NULL, input_hash TEXT NOT NULL,
          status TEXT NOT NULL CHECK (status='NOT_OPERATIONAL_ALERT'), daily_run_id TEXT,
          UNIQUE(lake_id,zone_id,indicator_code,period_start,input_hash),
          FOREIGN KEY(lake_id) REFERENCES lake(lake_id),
          FOREIGN KEY(daily_run_id) REFERENCES daily_update_run(daily_run_id))
        """
    )
    conn.execute(
        "INSERT OR IGNORE INTO schema_migrations(version,name,applied_at) VALUES(?,?,?)",
        (
            7,
            MANZALA_PROVISIONAL_GOVERNANCE_MIGRATION,
            datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        ),
    )
    conn.execute("PRAGMA user_version = 7")


def _apply_daily_cutover_plan(conn: sqlite3.Connection) -> None:
    """Persist cutover backlog and upstream freshness without changing source facts."""
    columns = _column_names(conn, "dataset_update_run")
    additions = {
        "retry_required_count": "INTEGER NOT NULL DEFAULT 0",
        "backlog_pending_count": "INTEGER NOT NULL DEFAULT 0",
        "source_freshness_status": "TEXT",
        "source_plan_json": "TEXT",
    }
    for name, definition in additions.items():
        if name not in columns:
            conn.execute(f"ALTER TABLE dataset_update_run ADD COLUMN {name} {definition}")
    conn.execute(
        "INSERT OR IGNORE INTO schema_migrations(version,name,applied_at) VALUES(?,?,?)",
        (
            8,
            DAILY_CUTOVER_PLAN_MIGRATION,
            datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        ),
    )
    conn.execute("PRAGMA user_version = 8")


def _apply_basin_kinematics_v2(conn: sqlite3.Connection) -> None:
    """Add the append-only, physics-constrained reservoir answer ledger."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS reservoir_physical_constraint_version(
          constraint_id INTEGER PRIMARY KEY,
          reservoir_id TEXT NOT NULL,
          constraint_version TEXT NOT NULL,
          boundary_version TEXT NOT NULL,
          boundary_checksum TEXT NOT NULL,
          minimum_physical_area_km2 REAL NOT NULL,
          maximum_physical_area_km2 REAL NOT NULL,
          minimum_physical_level_m REAL NOT NULL,
          maximum_physical_level_m REAL NOT NULL,
          maximum_physical_storage_km3 REAL NOT NULL,
          dead_storage_level_m REAL,
          maximum_operating_level_m REAL,
          dam_crest_level_m REAL,
          minimum_valid_coverage REAL NOT NULL,
          change_rate_rules_json TEXT NOT NULL,
          sensor_rules_json TEXT NOT NULL,
          status TEXT NOT NULL CHECK(status IN
            ('DRAFT','CONTROLLED_PILOT','APPROVED','SCIENTIFIC_REVIEW_REQUIRED','RETIRED')),
          approved_at TEXT,
          created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),
          UNIQUE(reservoir_id,constraint_version),
          FOREIGN KEY(reservoir_id) REFERENCES reservoir_assets(id));

        CREATE TABLE IF NOT EXISTS reservoir_calibration_version(
          calibration_id INTEGER PRIMARY KEY,
          reservoir_id TEXT NOT NULL,
          calibration_version TEXT NOT NULL,
          hypsometry_version TEXT NOT NULL,
          vertical_datum TEXT NOT NULL,
          minimum_area_km2 REAL NOT NULL,
          maximum_area_km2 REAL NOT NULL,
          minimum_level_m REAL NOT NULL,
          maximum_level_m REAL NOT NULL,
          minimum_storage_km3 REAL NOT NULL,
          maximum_storage_km3 REAL NOT NULL,
          method TEXT NOT NULL,
          artifact_checksum TEXT NOT NULL,
          metrics_json TEXT NOT NULL,
          promotion_policy_json TEXT NOT NULL,
          status TEXT NOT NULL CHECK(status IN
            ('CANDIDATE','CONTROLLED_PILOT','CURRENT','REJECTED',
             'SCIENTIFIC_REVIEW_REQUIRED','RETIRED')),
          is_current INTEGER NOT NULL DEFAULT 0 CHECK(is_current IN (0,1)),
          supersedes_calibration_id INTEGER,
          promoted_at TEXT,
          created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),
          UNIQUE(reservoir_id,calibration_version),
          FOREIGN KEY(reservoir_id) REFERENCES reservoir_assets(id),
          FOREIGN KEY(supersedes_calibration_id)
            REFERENCES reservoir_calibration_version(calibration_id));

        CREATE TABLE IF NOT EXISTS reservoir_evidence(
          evidence_id INTEGER PRIMARY KEY,
          reservoir_id TEXT NOT NULL,
          source_family TEXT NOT NULL CHECK(source_family IN
            ('SURFACE_AREA_REMOTE_SENSING','DIRECT_SATELLITE_ALTIMETRY',
             'REFERENCE_ALTIMETRY','IN_SITU_OBSERVATION')),
          source_name TEXT NOT NULL,
          source_role TEXT NOT NULL,
          source_record_id TEXT NOT NULL,
          provider_version TEXT NOT NULL,
          acquisition_time TEXT NOT NULL,
          processing_time TEXT NOT NULL,
          area_km2 REAL,
          level_m REAL,
          storage_km3 REAL,
          area_uncertainty_km2 REAL,
          level_uncertainty_m REAL,
          storage_uncertainty_km3 REAL,
          vertical_datum TEXT,
          valid_coverage REAL,
          boundary_version TEXT,
          boundary_checksum TEXT,
          hypsometry_version TEXT,
          calibration_version TEXT,
          constraint_version TEXT NOT NULL,
          processing_version TEXT NOT NULL,
          source_hash TEXT NOT NULL,
          qc_state TEXT NOT NULL CHECK(qc_state IN
            ('PASS','SOFT_PLAUSIBILITY_WARNING','HARD_PHYSICAL_FAILURE',
             'REJECTED_SENSOR_COLLAPSE','REJECTED_PHYSICAL_CONSTRAINT')),
          qc_reasons_json TEXT NOT NULL,
          eligible_for_current_state INTEGER NOT NULL CHECK(eligible_for_current_state IN (0,1)),
          eligible_for_verification INTEGER NOT NULL CHECK(eligible_for_verification IN (0,1)),
          accepted_for_calibration INTEGER NOT NULL DEFAULT 0 CHECK(accepted_for_calibration IN (0,1)),
          metadata_json TEXT NOT NULL,
          daily_run_id TEXT,
          is_current_source_revision INTEGER NOT NULL DEFAULT 1
            CHECK(is_current_source_revision IN (0,1)),
          supersedes_evidence_id INTEGER,
          created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),
          UNIQUE(reservoir_id,source_name,source_record_id,provider_version,processing_version),
          FOREIGN KEY(reservoir_id) REFERENCES reservoir_assets(id),
          FOREIGN KEY(daily_run_id) REFERENCES daily_update_run(daily_run_id),
          FOREIGN KEY(supersedes_evidence_id) REFERENCES reservoir_evidence(evidence_id));

        CREATE TABLE IF NOT EXISTS reservoir_quantity_observation(
          observation_id INTEGER PRIMARY KEY,
          reservoir_id TEXT NOT NULL,
          observation_key TEXT NOT NULL,
          observation_time TEXT NOT NULL,
          first_published_at TEXT NOT NULL,
          UNIQUE(reservoir_id,observation_key),
          FOREIGN KEY(reservoir_id) REFERENCES reservoir_assets(id));

        CREATE TABLE IF NOT EXISTS reservoir_quantity_revision(
          revision_id INTEGER PRIMARY KEY,
          observation_id INTEGER NOT NULL,
          revision_number INTEGER NOT NULL,
          supersedes_revision_id INTEGER,
          is_current_revision INTEGER NOT NULL DEFAULT 1 CHECK(is_current_revision IN (0,1)),
          area_km2 REAL,
          level_m REAL,
          storage_km3 REAL,
          uncertainty_json TEXT NOT NULL,
          scientific_status TEXT NOT NULL CHECK(scientific_status IN
            ('PRELIMINARY_SINGLE_SENSOR','PRELIMINARY_SATELLITE_FUSION',
             'ALTIMETRY_CONFIRMED','VALIDATED_REFERENCE','SOURCE_DISAGREEMENT',
             'NO_VALID_CURRENT_ESTIMATE','REJECTED_PHYSICAL_CONSTRAINT',
             'REJECTED_SENSOR_COLLAPSE')),
          revision_action TEXT NOT NULL CHECK(revision_action IN
            ('INITIAL_PUBLICATION','CONFIRMED_NO_CHANGE','STATUS_UPGRADE_ONLY',
             'VALUE_REVISED','SOURCE_DISAGREEMENT','CALIBRATION_MODEL_UPDATE')),
          revision_reason TEXT NOT NULL,
          source_set_hash TEXT NOT NULL,
          source_evidence_ids_json TEXT NOT NULL,
          source_families_json TEXT NOT NULL,
          processing_version TEXT NOT NULL,
          hypsometry_version TEXT,
          calibration_version TEXT,
          constraint_version TEXT NOT NULL,
          physical_qc TEXT NOT NULL,
          source_disagreement_json TEXT,
          observation_time TEXT NOT NULL,
          first_published_at TEXT NOT NULL,
          last_revised_at TEXT NOT NULL,
          old_value_json TEXT,
          new_value_json TEXT NOT NULL,
          delta_json TEXT,
          material_change INTEGER NOT NULL CHECK(material_change IN (0,1)),
          UNIQUE(observation_id,revision_number),
          UNIQUE(observation_id,source_set_hash,processing_version),
          FOREIGN KEY(observation_id) REFERENCES reservoir_quantity_observation(observation_id),
          FOREIGN KEY(supersedes_revision_id) REFERENCES reservoir_quantity_revision(revision_id));

        CREATE TABLE IF NOT EXISTS reservoir_current_state(
          reservoir_id TEXT PRIMARY KEY,
          revision_id INTEGER NOT NULL UNIQUE,
          materialized_at TEXT NOT NULL,
          cache_version TEXT NOT NULL,
          FOREIGN KEY(reservoir_id) REFERENCES reservoir_assets(id),
          FOREIGN KEY(revision_id) REFERENCES reservoir_quantity_revision(revision_id));

        CREATE TABLE IF NOT EXISTS reservoir_last_verified_state(
          reservoir_id TEXT PRIMARY KEY,
          revision_id INTEGER NOT NULL UNIQUE,
          materialized_at TEXT NOT NULL,
          cache_version TEXT NOT NULL,
          FOREIGN KEY(reservoir_id) REFERENCES reservoir_assets(id),
          FOREIGN KEY(revision_id) REFERENCES reservoir_quantity_revision(revision_id));

        CREATE TABLE IF NOT EXISTS reservoir_verification_link(
          verification_link_id INTEGER PRIMARY KEY,
          estimate_revision_id INTEGER NOT NULL,
          evidence_id INTEGER NOT NULL,
          verification_type TEXT NOT NULL CHECK(verification_type IN
            ('DIRECT_ALTIMETRY','REFERENCE_VALIDATION','IN_SITU_VALIDATION')),
          time_difference_hours REAL NOT NULL,
          level_difference_m REAL,
          storage_difference_km3 REAL,
          accepted INTEGER NOT NULL CHECK(accepted IN (0,1)),
          reason TEXT NOT NULL,
          created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),
          UNIQUE(estimate_revision_id,evidence_id,verification_type),
          FOREIGN KEY(estimate_revision_id) REFERENCES reservoir_quantity_revision(revision_id),
          FOREIGN KEY(evidence_id) REFERENCES reservoir_evidence(evidence_id));

        CREATE TABLE IF NOT EXISTS reservoir_calibration_pair(
          calibration_pair_id INTEGER PRIMARY KEY,
          reservoir_id TEXT NOT NULL,
          image_evidence_id INTEGER NOT NULL,
          level_evidence_id INTEGER NOT NULL,
          image_observation_time TEXT NOT NULL,
          image_area_km2 REAL NOT NULL,
          image_sensor TEXT NOT NULL,
          level_observation_time TEXT NOT NULL,
          direct_level_m REAL NOT NULL,
          level_source TEXT NOT NULL,
          time_difference_hours REAL NOT NULL,
          vertical_datum TEXT NOT NULL,
          quality TEXT NOT NULL,
          accepted_for_calibration INTEGER NOT NULL CHECK(accepted_for_calibration IN (0,1)),
          calibration_version TEXT,
          created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),
          UNIQUE(image_evidence_id,level_evidence_id),
          FOREIGN KEY(reservoir_id) REFERENCES reservoir_assets(id),
          FOREIGN KEY(image_evidence_id) REFERENCES reservoir_evidence(evidence_id),
          FOREIGN KEY(level_evidence_id) REFERENCES reservoir_evidence(evidence_id));

        CREATE TABLE IF NOT EXISTS reservoir_source_freshness(
          reservoir_id TEXT NOT NULL,
          source_name TEXT NOT NULL,
          source_family TEXT NOT NULL,
          latest_upstream_observation TEXT,
          latest_local_observation TEXT,
          expected_cadence TEXT NOT NULL,
          expected_latency_days INTEGER NOT NULL,
          freshness_status TEXT NOT NULL CHECK(freshness_status IN
            ('CURRENT','EXPECTED_PROVIDER_LAG','NO_NEW_OBSERVATION','STALE','FAILED',
             'SOURCE_SCHEMA_CHANGED','DATUM_UNKNOWN','BACKLOG_PENDING')),
          latest_successful_run TEXT,
          pending_records INTEGER NOT NULL DEFAULT 0,
          failed_records INTEGER NOT NULL DEFAULT 0,
          details_json TEXT NOT NULL,
          updated_at TEXT NOT NULL,
          PRIMARY KEY(reservoir_id,source_name),
          FOREIGN KEY(reservoir_id) REFERENCES reservoir_assets(id));

        CREATE UNIQUE INDEX IF NOT EXISTS ux_reservoir_calibration_current
          ON reservoir_calibration_version(reservoir_id) WHERE is_current=1;
        CREATE INDEX IF NOT EXISTS ix_reservoir_evidence_time
          ON reservoir_evidence(reservoir_id,acquisition_time DESC);
        CREATE INDEX IF NOT EXISTS ix_reservoir_evidence_source
          ON reservoir_evidence(reservoir_id,source_family,source_name,acquisition_time DESC);
        CREATE INDEX IF NOT EXISTS ix_reservoir_evidence_eligible
          ON reservoir_evidence(reservoir_id,eligible_for_current_state,qc_state,acquisition_time DESC);
        CREATE INDEX IF NOT EXISTS ix_reservoir_evidence_processing
          ON reservoir_evidence(reservoir_id,processing_time DESC);
        CREATE INDEX IF NOT EXISTS ix_reservoir_revision_status_time
          ON reservoir_quantity_revision(scientific_status,observation_time DESC);
        CREATE INDEX IF NOT EXISTS ix_reservoir_revision_current_time
          ON reservoir_quantity_revision(is_current_revision,last_revised_at DESC);
        CREATE UNIQUE INDEX IF NOT EXISTS ux_reservoir_revision_current
          ON reservoir_quantity_revision(observation_id) WHERE is_current_revision=1;
        CREATE INDEX IF NOT EXISTS ix_reservoir_observation_time
          ON reservoir_quantity_observation(reservoir_id,observation_time DESC);
        CREATE INDEX IF NOT EXISTS ix_reservoir_freshness_status
          ON reservoir_source_freshness(reservoir_id,freshness_status);

        CREATE VIEW IF NOT EXISTS reservoir_fast_state AS
          SELECT a.id AS reservoir_id,
                 c.revision_id AS current_revision_id,
                 v.revision_id AS verified_revision_id,
                 c.materialized_at AS current_materialized_at,
                 v.materialized_at AS verified_materialized_at
          FROM reservoir_assets a
          LEFT JOIN reservoir_current_state c ON c.reservoir_id=a.id
          LEFT JOIN reservoir_last_verified_state v ON v.reservoir_id=a.id;

        CREATE VIEW IF NOT EXISTS reservoir_kinematics_v2_compat AS
          SELECT o.reservoir_id AS asset_id,r.observation_time AS timestamp,
                 r.level_m AS fused_elevation_masl,r.storage_km3 AS calculated_volume_km3,
                 r.scientific_status AS period_status,r.processing_version,
                 r.source_set_hash AS input_hash,r.physical_qc AS elevation_provenance
          FROM reservoir_current_state p
          JOIN reservoir_quantity_revision r ON r.revision_id=p.revision_id
          JOIN reservoir_quantity_observation o ON o.observation_id=r.observation_id;
        """
    )
    conn.execute(
        "INSERT OR IGNORE INTO schema_migrations(version,name,applied_at) VALUES(?,?,?)",
        (
            9,
            BASIN_KINEMATICS_V2_MIGRATION,
            datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        ),
    )
    conn.execute("PRAGMA user_version = 9")


def _apply_multisensor_level_fusion(conn: sqlite3.Connection) -> None:
    """Persist source method and uncertainty for calibrated area-derived levels."""
    additions = (
        ("estimate_method", "TEXT NOT NULL DEFAULT 'DIRECT_ALTIMETRY'"),
        ("level_uncertainty_m", "REAL"),
        ("source_observation_id", "TEXT"),
        ("source_area_km2", "REAL"),
    )
    existing_tables = _table_names(conn)
    for table in ("reservoir_kinematics", "reservoir_kinematics_revision"):
        if table not in existing_tables:
            # Legacy pre-kinematics layouts: the tables arrive with a later
            # rebuild, already carrying these columns. ALTERing a missing
            # table would abort the whole migration chain.
            continue
        columns = _column_names(conn, table)
        for name, definition in additions:
            if name not in columns:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")

    if "reservoir_kinematics" in existing_tables:
        conn.execute(
        """UPDATE reservoir_kinematics
           SET level_uncertainty_m=COALESCE(
                 level_uncertainty_m,
                 (SELECT NULLIF(a.uncertainty_m,0)
                  FROM altimetry_observation_version a
                  WHERE a.reservoir_id=reservoir_kinematics.asset_id
                    AND a.observation_date=reservoir_kinematics.latest_observation_date
                    AND a.is_current=1
                  ORDER BY a.observation_id DESC LIMIT 1)),
               source_observation_id=COALESCE(
                 source_observation_id,
                 (SELECT 'altimetry:' || a.observation_id
                  FROM altimetry_observation_version a
                  WHERE a.reservoir_id=reservoir_kinematics.asset_id
                    AND a.observation_date=reservoir_kinematics.latest_observation_date
                    AND a.is_current=1
                  ORDER BY a.observation_id DESC LIMIT 1))"""
        )
    if {"reservoir_kinematics", "reservoir_kinematics_revision"} <= existing_tables:
        # The backfill subqueries join through reservoir_kinematics, so both
        # tables must exist for this projection to run.
        conn.execute(
        """UPDATE reservoir_kinematics_revision
           SET level_uncertainty_m=COALESCE(
                 level_uncertainty_m,
                 (SELECT k.level_uncertainty_m FROM reservoir_kinematics k
                  WHERE k.asset_id=reservoir_kinematics_revision.asset_id
                    AND substr(k.timestamp,1,7)=reservoir_kinematics_revision.observation_month)),
               source_observation_id=COALESCE(
                 source_observation_id,
                 (SELECT k.source_observation_id FROM reservoir_kinematics k
                  WHERE k.asset_id=reservoir_kinematics_revision.asset_id
                    AND substr(k.timestamp,1,7)=reservoir_kinematics_revision.observation_month))"""
        )
    conn.execute(
        "INSERT OR IGNORE INTO schema_migrations(version,name,applied_at) VALUES(?,?,?)",
        (
            10,
            MULTISENSOR_LEVEL_FUSION_MIGRATION,
            datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        ),
    )
    conn.execute("PRAGMA user_version = 10")


def _extend_estimate_method_check(
    conn: sqlite3.Connection, table: str, after: str, new_method: str,
    tag: str = "extend",
) -> None:
    """Append ``new_method`` to a table's estimate_method CHECK, after ``after``.

    SQLite cannot alter a CHECK in place, so the table is rebuilt via the
    rename-copy-drop recipe. Idempotent (no-op if already present) and safe on
    pre-dump legacy layouts that never carried the CHECK.
    """
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone()
    if row is None or f"'{new_method}'" in row[0]:
        return
    if f"'{after}')" not in row[0]:
        return
    indexes = [r[0] for r in conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='index' AND tbl_name=? AND sql IS NOT NULL",
        (table,),
    )]
    old = f"{table}__pre_{tag}"
    conn.execute(f"ALTER TABLE {table} RENAME TO {old}")
    conn.execute(row[0].replace(f"'{after}')", f"'{after}','{new_method}')"))
    order_clause = (
        " ORDER BY revision_id" if table == "reservoir_kinematics_revision" else ""
    )
    conn.execute(f"INSERT INTO {table} SELECT * FROM {old}{order_clause}")
    if table == "reservoir_kinematics_revision":
        # The rename rewrote the self-FK to point at the old copy; clear the
        # references so the implicit DELETE in DROP TABLE cannot trip it.
        conn.execute(f"UPDATE {old} SET supersedes_id=NULL")
    conn.execute(f"DROP TABLE {old}")
    for index_sql in indexes:
        conn.execute(index_sql)


def _apply_sar_water_area(conn: sqlite3.Connection) -> None:
    """Sentinel-1 monthly water area per reservoir (cloud/turbidity-independent).

    A second, independent water-area record next to the optical (MNDWI)
    water_quality.water_km2: monthly S1 GRD composites thresholded with
    edge-buffered Otsu (dB fallbacks recorded per band). Feeds the
    sentinel1_cross_calibrated_area level fallback, whose CALIBRATED_SAR_AREA
    method the kinematics estimate_method CHECKs must admit.
    """
    _extend_estimate_method_check(
        conn, "reservoir_kinematics", "CALIBRATED_OPTICAL_AREA", "CALIBRATED_SAR_AREA", "sar")
    _extend_estimate_method_check(
        conn, "reservoir_kinematics_revision", "CALIBRATED_OPTICAL_AREA", "CALIBRATED_SAR_AREA", "sar")
    conn.execute(
        """CREATE TABLE IF NOT EXISTS water_area_sar(
               reservoir_id TEXT, date TEXT, n_scenes INTEGER, water_km2 REAL,
               vv_threshold_db REAL, vv_threshold_method TEXT, vv_otsu_quality REAL,
               vh_threshold_db REAL, vh_threshold_method TEXT, vh_otsu_quality REAL,
               source TEXT, PRIMARY KEY(reservoir_id,date))"""
    )
    conn.execute(
        "INSERT OR IGNORE INTO schema_migrations(version,name,applied_at) VALUES(?,?,?)",
        (
            11,
            SAR_WATER_AREA_MIGRATION,
            datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        ),
    )
    conn.execute("PRAGMA user_version = 11")


def _apply_dem_hypsometric_method(conn: sqlite3.Connection) -> None:
    """Admit 'DEM_HYPSOMETRIC_AREA' — level/volume from area via a DEM curve.

    For reservoirs without a valid pool-level altimetry source (e.g. Julius
    Nyerere, whose only DAHITI VS is river stage), the GERD DEM methodology
    derives level by inverting the fused optical+SAR water area through an
    SRTM-built hypsometry curve — no altimetry required.
    """
    _extend_estimate_method_check(
        conn, "reservoir_kinematics", "CALIBRATED_SAR_AREA", "DEM_HYPSOMETRIC_AREA", "dem")
    _extend_estimate_method_check(
        conn, "reservoir_kinematics_revision", "CALIBRATED_SAR_AREA", "DEM_HYPSOMETRIC_AREA", "dem")
    conn.execute(
        "INSERT OR IGNORE INTO schema_migrations(version,name,applied_at) VALUES(?,?,?)",
        (
            12,
            DEM_HYPSOMETRIC_METHOD_MIGRATION,
            datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        ),
    )
    conn.execute("PRAGMA user_version = 12")


def _apply_partial_climate_month(conn: sqlite3.Connection) -> None:
    """Make an incomplete (month-to-date) climate month a first-class, honest state.

    Adds temporal-completeness columns to ``climate_monthly`` so a still-in-progress
    calendar month can be ingested from only its REAL elapsed days (the daily
    poll), never zero-filled or extrapolated to a full month. This is distinct
    from ``revision_state`` (which records provider consolidation, e.g. ERA5T) and
    from ``coverage`` (the SPATIAL valid-pixel fraction): temporal completeness is
    a THIRD, orthogonal axis.

      * ``is_partial``      1 = month-to-date (days_observed < days_in_month); a
                            precipitation SUM for such a month is a partial-to-date
                            total, never a complete-month value.
      * ``days_observed``   real daily observations aggregated for the month.
      * ``days_in_month``   calendar length of the month (leap-aware).
      * ``observed_through`` 'YYYY-MM-DD' of the last observed day.

    Historical complete rows keep is_partial=0 and NULL day columns (they are
    implicitly complete); nothing is back-fabricated. Idempotent: a fresh DB built
    from the current schema.sql already carries the columns, so the ALTERs are
    skipped.
    """
    if "climate_monthly" in _table_names(conn):
        columns = _column_names(conn, "climate_monthly")
        additions = (
            ("is_partial", "INTEGER NOT NULL DEFAULT 0 CHECK (is_partial IN (0,1))"),
            ("days_observed", "INTEGER"),
            ("days_in_month", "INTEGER"),
            ("observed_through", "TEXT"),
        )
        for name, definition in additions:
            if name not in columns:
                conn.execute(f"ALTER TABLE climate_monthly ADD COLUMN {name} {definition}")

    # Seed the new IMERG-Late near-real-time product's dataset_registry row on an
    # EXISTING (in-place migrated) DB. A fresh build seeds every row from
    # config/datasets.yaml; the incremental updater never rebuilds, so without
    # this the near-real-time daily poll would fail ensure_registered() and
    # silently no-op. Idempotent; config/datasets.yaml is the single source of
    # truth (no hardcoded column values).
    if "dataset_registry" in _table_names(conn):
        did = "imerg_late_precip_monthly"
        if conn.execute("SELECT 1 FROM dataset_registry WHERE dataset_id=?",
                        (did,)).fetchone() is None:
            import yaml
            reg = yaml.safe_load(
                (ROOT / "config" / "datasets.yaml").read_text()).get("datasets", {})
            d = reg.get(did)
            if d is not None:
                conn.execute(
                    "INSERT OR IGNORE INTO dataset_registry(dataset_id,title,provider,"
                    "variable,unit,source_class,native_support,temporal_res,is_anomaly,"
                    "requires_baseline,storage_kind,derived_from,license,config_ref,notes) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (did, d["title"], d["provider"], d["variable"], d["unit"],
                     d["source_class"], d["native_support"], d["temporal_res"],
                     int(d.get("is_anomaly", 0)),
                     int(d.get("requires_baseline", d.get("is_anomaly", 0))),
                     d.get("storage_kind", "tabular"), None, d.get("license"),
                     f"config/datasets.yaml:{did}", d.get("notes")))

    conn.execute(
        "INSERT OR IGNORE INTO schema_migrations(version,name,applied_at) VALUES(?,?,?)",
        (
            13,
            PARTIAL_CLIMATE_MONTH_MIGRATION,
            datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        ),
    )
    conn.execute("PRAGMA user_version = 13")


def _apply_wst_dekadal(conn: sqlite3.Connection) -> None:
    """v14: dekadal (10-day composite) WST products -- CLMS/CGLOPS LSWT.

    ADDITIVE ONLY. A composite over a 10-day period cannot honestly live in the
    per-instant wst_observation table (acquisition_time + day/night CHECK), so
    period-based retrievals get their own primary table; monthly roll-ups reuse
    wst_monthly under the product's own dataset_id (granularities separated by
    product, never mixed). Seeds the clms_lswt_dekadal dataset_registry row
    from config/datasets.yaml (idempotent; yaml is the single source of truth).
    """
    conn.execute("""
        CREATE TABLE IF NOT EXISTS wst_dekadal(
          reservoir_id      TEXT NOT NULL,
          sensor            TEXT NOT NULL,
          product_id        TEXT NOT NULL,
          product_version   TEXT NOT NULL,
          period_start      TEXT NOT NULL,      -- ISO date, dekad start (01/11/21)
          period_end        TEXT NOT NULL,      -- ISO date FROM THE FILE metadata
          month             TEXT NOT NULL,      -- 'YYYY-MM' (dekads nest in months)
          wst_mean_c        REAL NOT NULL,
          wst_median_c      REAL NOT NULL,
          wst_std_c         REAL NOT NULL,
          observation_uncertainty_c REAL,       -- provider per-pixel mean (NULL if absent, never 0)
          n_valid_pixels    INTEGER NOT NULL,   -- quality-gated lake pixels in the asset bbox
          n_lake_pixels     INTEGER NOT NULL,   -- any-quality lake pixels (coverage denominator)
          valid_fraction    REAL NOT NULL,
          quality_flags     TEXT NOT NULL,
          spatial_aggregation_method TEXT NOT NULL,
          unit              TEXT NOT NULL DEFAULT 'degC',
          source_class      TEXT NOT NULL
              CHECK (source_class IN ('OBSERVATION','SATELLITE_RETRIEVAL','REANALYSIS',
                                      'MODEL','ASSIMILATED_MODEL','DERIVED')),
          provider          TEXT NOT NULL,
          scene_id          TEXT,               -- source file name (provenance)
          lineage_id        INTEGER,
          PRIMARY KEY(reservoir_id, product_id, product_version, period_start),
          FOREIGN KEY(product_id) REFERENCES dataset_registry(dataset_id),
          FOREIGN KEY(lineage_id) REFERENCES dataset_lineage(lineage_id))""")
    conn.execute("CREATE INDEX IF NOT EXISTS ix_wst_dekadal_reservoir "
                 "ON wst_dekadal(reservoir_id, period_start)")
    conn.execute("CREATE INDEX IF NOT EXISTS ix_wst_dekadal_month "
                 "ON wst_dekadal(product_id, month)")

    if "dataset_registry" in _table_names(conn):
        did = "clms_lswt_dekadal"
        if conn.execute("SELECT 1 FROM dataset_registry WHERE dataset_id=?",
                        (did,)).fetchone() is None:
            import yaml
            reg = yaml.safe_load(
                (ROOT / "config" / "datasets.yaml").read_text()).get("datasets", {})
            d = reg.get(did)
            if d is not None:
                conn.execute(
                    "INSERT OR IGNORE INTO dataset_registry(dataset_id,title,provider,"
                    "variable,unit,source_class,native_support,temporal_res,is_anomaly,"
                    "requires_baseline,storage_kind,derived_from,license,config_ref,notes) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (did, d["title"], d["provider"], d["variable"], d["unit"],
                     d["source_class"], d["native_support"], d["temporal_res"],
                     int(d.get("is_anomaly", 0)),
                     int(d.get("requires_baseline", d.get("is_anomaly", 0))),
                     d.get("storage_kind", "tabular"), None, d.get("license"),
                     f"config/datasets.yaml:{did}", d.get("notes")))

    conn.execute(
        "INSERT OR IGNORE INTO schema_migrations(version,name,applied_at) VALUES(?,?,?)",
        (14, WST_DEKADAL_MIGRATION,
         datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")))
    conn.execute("PRAGMA user_version = 14")


def _apply_lwq_dekadal(conn: sqlite3.Connection) -> None:
    """v15: CLMS Lake Water Quality dekads (externally validated chl-a /
    turbidity / TSM / floating-cyanobacteria beside the in-house proxies).

    ADDITIVE ONLY. Long-format (one row per reservoir-dekad-variable) because
    the product carries heterogeneous variables with their own units and
    per-variable provider uncertainties; the in-house optical water_quality
    table is NEVER mixed with this external product. Seeds the
    clms_lwq300_dekadal dataset_registry row from config/datasets.yaml.
    """
    conn.execute("""
        CREATE TABLE IF NOT EXISTS lwq_dekadal(
          reservoir_id      TEXT NOT NULL,
          sensor            TEXT NOT NULL,
          product_id        TEXT NOT NULL,
          product_version   TEXT NOT NULL,
          period_start      TEXT NOT NULL,      -- ISO date, dekad start (01/11/21)
          period_end        TEXT NOT NULL,
          month             TEXT NOT NULL,
          variable          TEXT NOT NULL,      -- chla | turbidity | tsm | floating_cyanobacteria
          unit              TEXT NOT NULL,
          value_mean        REAL NOT NULL,
          value_median      REAL NOT NULL,
          value_std         REAL NOT NULL,
          uncertainty_mean  REAL,               -- provider per-pixel uncertainty (NULL if absent)
          n_valid_pixels    INTEGER NOT NULL,   -- flag-clean pixels with a valid value
          n_lake_pixels     INTEGER NOT NULL,   -- lake-mask pixels in the asset bbox
          valid_fraction    REAL NOT NULL,
          quality_flags     TEXT NOT NULL,
          spatial_aggregation_method TEXT NOT NULL,
          source_class      TEXT NOT NULL
              CHECK (source_class IN ('OBSERVATION','SATELLITE_RETRIEVAL','REANALYSIS',
                                      'MODEL','ASSIMILATED_MODEL','DERIVED')),
          provider          TEXT NOT NULL,
          scene_id          TEXT,
          lineage_id        INTEGER,
          PRIMARY KEY(reservoir_id, product_id, product_version, period_start, variable),
          FOREIGN KEY(product_id) REFERENCES dataset_registry(dataset_id),
          FOREIGN KEY(lineage_id) REFERENCES dataset_lineage(lineage_id))""")
    conn.execute("CREATE INDEX IF NOT EXISTS ix_lwq_dekadal_reservoir "
                 "ON lwq_dekadal(reservoir_id, variable, period_start)")
    conn.execute("CREATE INDEX IF NOT EXISTS ix_lwq_dekadal_month "
                 "ON lwq_dekadal(product_id, month)")

    if "dataset_registry" in _table_names(conn):
        did = "clms_lwq300_dekadal"
        if conn.execute("SELECT 1 FROM dataset_registry WHERE dataset_id=?",
                        (did,)).fetchone() is None:
            import yaml
            reg = yaml.safe_load(
                (ROOT / "config" / "datasets.yaml").read_text()).get("datasets", {})
            d = reg.get(did)
            if d is not None:
                conn.execute(
                    "INSERT OR IGNORE INTO dataset_registry(dataset_id,title,provider,"
                    "variable,unit,source_class,native_support,temporal_res,is_anomaly,"
                    "requires_baseline,storage_kind,derived_from,license,config_ref,notes) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (did, d["title"], d["provider"], d["variable"], d["unit"],
                     d["source_class"], d["native_support"], d["temporal_res"],
                     int(d.get("is_anomaly", 0)),
                     int(d.get("requires_baseline", d.get("is_anomaly", 0))),
                     d.get("storage_kind", "tabular"), None, d.get("license"),
                     f"config/datasets.yaml:{did}", d.get("notes")))

    conn.execute(
        "INSERT OR IGNORE INTO schema_migrations(version,name,applied_at) VALUES(?,?,?)",
        (15, LWQ_DEKADAL_MIGRATION,
         datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")))
    conn.execute("PRAGMA user_version = 15")


def _apply_modeled_discharge(conn: sqlite3.Connection) -> None:
    """v16: the MODEL source class gets its own quarantined table.

    GEOGloWS/GloFAS river discharge is clearly-labelled MODEL output (the
    no-synthetic-data rule bars fabricated OBSERVATIONS, not provenance-
    labelled model products). The CHECK pins source_class='MODEL' so this
    table can hold nothing else, and modeled discharge lives ONLY here --
    never in observation tables, never assimilated into observed quantities.
    ``naturalization`` records whether the upstream catchment is operation-
    free (near-natural inflow) or regulated (qualitative use only). Seeds the
    geoglows_v2_monthly registry row from config/datasets.yaml.
    """
    conn.execute("""
        CREATE TABLE IF NOT EXISTS modeled_discharge_monthly(
          asset_id          TEXT NOT NULL,
          role              TEXT NOT NULL
              CHECK (role IN ('inflow_proxy','outflow_proxy')),
          reach_id          INTEGER NOT NULL,   -- TDX-Hydro LINKNO (GEOGloWS river_id)
          product_id        TEXT NOT NULL,
          product_version   TEXT NOT NULL,
          month             TEXT NOT NULL,
          q_mean_m3s        REAL NOT NULL,
          volume_km3        REAL NOT NULL,      -- q_mean x real seconds in month
          unit              TEXT NOT NULL DEFAULT 'm3/s',
          revision_state    TEXT NOT NULL
              CHECK (revision_state IN ('preliminary','final')),
          source_class      TEXT NOT NULL
              CHECK (source_class = 'MODEL'),   -- QUARANTINE: model rows only
          naturalization    TEXT NOT NULL
              CHECK (naturalization IN ('near_natural','operation_contaminated')),
          provider          TEXT NOT NULL,
          lineage_id        INTEGER,
          PRIMARY KEY(asset_id, role, product_id, product_version, month),
          FOREIGN KEY(product_id) REFERENCES dataset_registry(dataset_id),
          FOREIGN KEY(lineage_id) REFERENCES dataset_lineage(lineage_id))""")
    conn.execute("CREATE INDEX IF NOT EXISTS ix_modeled_discharge_asset "
                 "ON modeled_discharge_monthly(asset_id, role, month)")

    if "dataset_registry" in _table_names(conn):
        did = "geoglows_v2_monthly"
        if conn.execute("SELECT 1 FROM dataset_registry WHERE dataset_id=?",
                        (did,)).fetchone() is None:
            import yaml
            reg = yaml.safe_load(
                (ROOT / "config" / "datasets.yaml").read_text()).get("datasets", {})
            d = reg.get(did)
            if d is not None:
                conn.execute(
                    "INSERT OR IGNORE INTO dataset_registry(dataset_id,title,provider,"
                    "variable,unit,source_class,native_support,temporal_res,is_anomaly,"
                    "requires_baseline,storage_kind,derived_from,license,config_ref,notes) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (did, d["title"], d["provider"], d["variable"], d["unit"],
                     d["source_class"], d["native_support"], d["temporal_res"],
                     int(d.get("is_anomaly", 0)),
                     int(d.get("requires_baseline", d.get("is_anomaly", 0))),
                     d.get("storage_kind", "tabular"), None, d.get("license"),
                     f"config/datasets.yaml:{did}", d.get("notes")))

    conn.execute(
        "INSERT OR IGNORE INTO schema_migrations(version,name,applied_at) VALUES(?,?,?)",
        (16, MODELED_DISCHARGE_MIGRATION,
         datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")))
    conn.execute("PRAGMA user_version = 16")


def _apply_sar_per_pass(conn: sqlite3.Connection) -> None:
    """v17: per-pass Sentinel-1 water-area observations (per-observation Phase 2).

    The additive observation layer under the monthly ``water_area_sar`` roll-up
    (docs/design/PER_OBSERVATION_RESOLUTION_PLAN.md): one row per real S1
    acquisition at its real instant, so within-month dynamics (flood pulses,
    rapid drawdown) stop being averaged away. The MONTHLY table stays the
    composite product and is NOT recomputed from these rows -- the median
    composite has different (better) noise properties than a mean of passes and
    feeds the CALIBRATED_SAR_AREA level calibrations, which must not shift.

    Honesty handles: ``coverage_fraction`` records how much of the reservoir's
    valid prior the scene footprint actually observed (a half-footprint pass
    reports roughly half the water -- flagged SAR_PARTIAL_COVERAGE, never
    presented as a whole-reservoir area); thresholds are the MONTHLY stable
    pair applied per pass (per-scene Otsu is unstable), with their provenance
    in ``threshold_source``. No interpolation; months without passes simply
    have no rows.
    """
    conn.execute("""
        CREATE TABLE IF NOT EXISTS water_area_sar_observation(
          reservoir_id      TEXT NOT NULL,     -- reservoirs.yaml id (GERD, ...)
          scene_id          TEXT NOT NULL,     -- GEE image id (provenance)
          acquisition_time  TEXT NOT NULL,     -- ISO-8601 UTC scene instant
          month             TEXT NOT NULL,     -- 'YYYY-MM' (roll-up/window key)
          platform          TEXT,              -- Sentinel-1A/1B/1C
          orbit_pass        TEXT               -- radar viewing geometry
              CHECK (orbit_pass IN ('ASCENDING','DESCENDING') OR orbit_pass IS NULL),
          relative_orbit    INTEGER,
          water_km2         REAL NOT NULL,     -- within the observed footprint
          coverage_fraction REAL,              -- observed valid-prior fraction of the AOI
          vv_threshold_db   REAL,              -- monthly-stable thresholds applied
          vh_threshold_db   REAL,
          threshold_source  TEXT,              -- monthly_otsu|monthly_fallback|monthly_mixed
          quality_flags     TEXT NOT NULL,     -- SAR_OK / SAR_PARTIAL_COVERAGE / ...
          source            TEXT,
          PRIMARY KEY(reservoir_id, scene_id))""")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS ix_sar_obs_reservoir_time "
        "ON water_area_sar_observation(reservoir_id, acquisition_time)")
    conn.execute(
        "INSERT OR IGNORE INTO schema_migrations(version,name,applied_at) VALUES(?,?,?)",
        (17, SAR_PER_PASS_MIGRATION,
         datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")))
    conn.execute("PRAGMA user_version = 17")


def _apply_s2_per_scene(conn: sqlite3.Connection) -> None:
    """v18: per-scene Sentinel-2 water-quality observations (Phase 3).

    The additive observation layer under the monthly ``water_quality`` roll-up
    (docs/design/PER_OBSERVATION_RESOLUTION_PLAN.md): one row per real S2
    granule at its real instant, so bloom phenology (onset -> peak -> decline)
    stops being averaged into one monthly composite value. The MONTHLY table
    stays the median-composite product (it feeds the area-level fallback
    calibrations and the evaporation volume) and is NOT recomputed from scenes.

    Honesty handles: ``valid_fraction`` = the scene's clear observed water
    area over the month-composite water area -- cloud masking AND tile
    clipping both shrink it, so one number says how much of the water surface
    this scene actually saw; below 50% the per-scene indices are not
    lake-representative and the row is flagged WQ_LOW_COVERAGE (kept, never
    presented as reservoir-wide); scenes that saw <1% carry no information and
    get NO row. Hotspot localisation stays monthly-only. No interpolation;
    cloudy gaps stay gaps.
    """
    conn.execute("""
        CREATE TABLE IF NOT EXISTS water_quality_observation(
          reservoir_id      TEXT NOT NULL,     -- reservoirs.yaml id (GERD, ...)
          scene_id          TEXT NOT NULL,     -- GEE granule id (provenance)
          acquisition_time  TEXT NOT NULL,     -- ISO-8601 UTC scene instant
          month             TEXT NOT NULL,     -- 'YYYY-MM' (window key)
          platform          TEXT,              -- Sentinel-2A/2B/2C
          tile              TEXT,              -- MGRS granule tile
          cloudy_scene_pct  REAL,              -- provider whole-scene cloud %
          water_km2         REAL NOT NULL,     -- clear observed water in scene
          ndci_mean         REAL,              -- over the scene's clear water
          fai_mean          REAL,
          red_mean          REAL,              -- turbidity/SPM proxy (B4)
          bloom_frac        REAL,              -- of the scene's observed water
          bloom_scr_frac    REAL,              -- turbidity-screened bloom
          turbid_frac       REAL,
          valid_fraction    REAL,              -- scene water / month-composite water
          quality_flags     TEXT NOT NULL,     -- WQ_OK / WQ_LOW_COVERAGE
          source            TEXT,
          PRIMARY KEY(reservoir_id, scene_id))""")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS ix_wq_obs_reservoir_time "
        "ON water_quality_observation(reservoir_id, acquisition_time)")
    conn.execute(
        "INSERT OR IGNORE INTO schema_migrations(version,name,applied_at) VALUES(?,?,?)",
        (18, S2_PER_SCENE_MIGRATION,
         datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")))
    conn.execute("PRAGMA user_version = 18")


def _apply_climate_daily(conn: sqlite3.Connection) -> None:
    """v19: daily ERA5-Land climate (per-observation Phase 4 -- forcing layer).

    The per-DAY sibling of ``climate_monthly`` (docs/design/PER_OBSERVATION_
    RESOLUTION_PLAN.md Phase 4): ERA5-Land is the only true daily, gap-free
    source, so within-month weather (heatwaves, cold snaps, storm days, wind
    events) stops being averaged into one calendar-month value. Same standard
    variables and REANALYSIS source_class as the monthly table; a day is
    complete or ABSENT (never a partial -- the month-to-date partial concept
    belongs only to the monthly table), so no is_partial/days_* columns.

    SCOPE: this is the daily FORCING data layer ONLY. Daily evaporation is a
    DERIVED product under Advisor governance (MONTHLY_FORCING is a ratified flag
    on reservoir_evaporation; EVAP-PROD release is HELD, SCI-M3-08) and is NOT
    produced here -- the monthly Penman baseline is unchanged.

    Seeds the ``era5_land_daily`` dataset_registry row (the FK target) from
    config/datasets.yaml if present, else a minimal inline row, so a fresh DB
    built straight from schema.sql can ingest daily rows without the builder.
    """
    conn.execute("""
        CREATE TABLE IF NOT EXISTS climate_daily(
          region_id        TEXT NOT NULL,     -- basin / subbasin / reservoir id
          region_kind      TEXT NOT NULL      -- provenance only (NOT a resolution claim)
              CHECK (region_kind IN ('basin','subbasin','reservoir')),
          dataset_id       TEXT NOT NULL,     -- era5_land_daily
          dataset_version  TEXT NOT NULL,     -- ERA5_LAND_DAILY_AGGR
          date             TEXT NOT NULL,     -- 'YYYY-MM-DD' (the day)
          variable         TEXT NOT NULL,     -- standard variable (air_temperature_2m, ...)
          value            REAL NOT NULL,     -- standard-unit value (unit column authoritative)
          unit             TEXT NOT NULL,
          source_class     TEXT NOT NULL
              CHECK (source_class IN ('OBSERVATION','SATELLITE_RETRIEVAL','REANALYSIS','MODEL','ASSIMILATED_MODEL','DERIVED')),
          coverage         REAL NOT NULL,     -- valid in-region pixel fraction
          uncertainty      REAL,              -- provider formal error (NULL if none, never 0)
          revision_state   TEXT NOT NULL DEFAULT 'final'
              CHECK (revision_state IN ('preliminary','final','superseded','withdrawn')),
          provider         TEXT NOT NULL,     -- ECMWF
          lineage_id       INTEGER,
          PRIMARY KEY(region_id, dataset_id, dataset_version, variable, date),
          FOREIGN KEY(dataset_id) REFERENCES dataset_registry(dataset_id),
          FOREIGN KEY(lineage_id) REFERENCES dataset_lineage(lineage_id))""")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS ix_climate_daily_region_date "
        "ON climate_daily(region_id, date)")
    # Seed the dataset_registry FK target. Guard on the table's existence: a
    # minimal baseline DB (e.g. a v1 with only water_quality + schema_migrations)
    # has no dataset_registry yet, and an unguarded SELECT would abort the whole
    # migration -- every prior registry-seeding migration guards the same way.
    did = "era5_land_daily"
    if ("dataset_registry" in _table_names(conn)
            and conn.execute("SELECT 1 FROM dataset_registry WHERE dataset_id=?",
                             (did,)).fetchone() is None):
        reg = {}
        try:
            import yaml
            reg = (yaml.safe_load((ROOT / "config" / "datasets.yaml").read_text())
                   .get("datasets", {}) or {})
        except Exception:
            reg = {}
        d = reg.get(did)
        if d is not None:
            conn.execute(
                "INSERT OR IGNORE INTO dataset_registry(dataset_id,title,provider,"
                "variable,unit,source_class,native_support,temporal_res,is_anomaly,"
                "requires_baseline,storage_kind,derived_from,license,config_ref,notes) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (did, d["title"], d["provider"], d["variable"], d["unit"],
                 d["source_class"], d.get("native_support"), d.get("temporal_res"),
                 int(d.get("is_anomaly", 0)), int(d.get("requires_baseline", 0)),
                 d.get("storage_kind", "tabular"), d.get("derived_from"),
                 d.get("license"), f"config/datasets.yaml:{did}", d.get("notes")))
        else:
            conn.execute(
                "INSERT OR IGNORE INTO dataset_registry(dataset_id,title,provider,"
                "variable,unit,source_class,native_support,temporal_res,is_anomaly,"
                "requires_baseline,storage_kind,config_ref) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (did, "ERA5-Land daily reanalysis climate", "ECMWF",
                 "multiple", "multiple", "REANALYSIS", "0.1deg", "daily",
                 0, 0, "tabular", f"migration:{CLIMATE_DAILY_MIGRATION}"))
    conn.execute(
        "INSERT OR IGNORE INTO schema_migrations(version,name,applied_at) VALUES(?,?,?)",
        (19, CLIMATE_DAILY_MIGRATION,
         datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")))
    conn.execute("PRAGMA user_version = 19")


def _backup_database(database: Path, backup_dir: Path) -> Path:
    """Create a SQLite-consistent copy before altering an existing database."""
    backup_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup = backup_dir / f"{database.stem}.pre-migrate-{timestamp}{database.suffix}"
    with sqlite3.connect(database) as source, sqlite3.connect(backup) as target:
        source.backup(target)
    return backup


def migrate_database(
    database: str | Path,
    *,
    backup: bool = True,
    backup_dir: str | Path | None = None,
) -> tuple[DatabaseStatus, Path | None]:
    """Bring *database* to ``CURRENT_SCHEMA_VERSION`` without rebuilding data.

    Empty paths are initialised from ``core/db/schema.sql``. Existing legacy
    databases are only registered when their tracked tables are all present;
    incomplete or unknown files are rejected before any mutation.
    """
    path = Path(database)
    before = inspect_database(path)
    if before.current_version > CURRENT_SCHEMA_VERSION:
        raise MigrationError(
            f"database schema version {before.current_version} is newer than this "
            f"application supports ({CURRENT_SCHEMA_VERSION})"
        )
    if not before.pending_versions:
        return before, None

    backup_path = None
    if before.exists and backup:
        backup_root = Path(backup_dir) if backup_dir else path.parent / "backups"
        backup_path = _backup_database(path, backup_root)

    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("BEGIN IMMEDIATE")
        version = _current_version(conn)
        if version < 1:
            _apply_baseline(conn)
            version = 1
        if version < 2:
            _apply_hotspot_location(conn)
            version = 2
        if version < 3:
            _apply_hotspot_clusters(conn)
            version = 3
        if version < 4:
            _apply_daily_update_foundation(conn)
            version = 4
        if version < 5:
            _apply_kinematics_metadata_backfill(conn)
            version = 5
        if version < 6:
            _apply_northern_lakes_domain(conn)
            version = 6
        if version < 7:
            _apply_manzala_provisional_governance(conn)
            version = 7
        if version < 8:
            _apply_daily_cutover_plan(conn)
            version = 8
        if version < 9:
            _apply_basin_kinematics_v2(conn)
            version = 9
        if version < 10:
            _apply_multisensor_level_fusion(conn)
            version = 10
        if version < 11:
            _apply_sar_water_area(conn)
            version = 11
        if version < 12:
            _apply_dem_hypsometric_method(conn)
            version = 12
        if version < 13:
            _apply_partial_climate_month(conn)
            version = 13
        if version < 14:
            _apply_wst_dekadal(conn)
            version = 14
        if version < 15:
            _apply_lwq_dekadal(conn)
            version = 15
        if version < 16:
            _apply_modeled_discharge(conn)
            version = 16
        if version < 17:
            _apply_sar_per_pass(conn)
            version = 17
        if version < 18:
            _apply_s2_per_scene(conn)
            version = 18
        if version < 19:
            _apply_climate_daily(conn)
            version = 19
        if version != CURRENT_SCHEMA_VERSION:
            raise MigrationError(f"no migration implementation from version {version}")
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    return inspect_database(path), backup_path
