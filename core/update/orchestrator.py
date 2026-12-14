"""Unified safe daily update lifecycle for every enabled INWO dataset."""
from __future__ import annotations

import hashlib
import json
import os
import signal
import shutil
import sqlite3
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable

import yaml

from core.analytics.evaporation_incremental import update_evaporation_periods
from core.basin import reservoirs_path as basin_reservoirs_path
from core.analytics.kinematics_incremental import (
    PROCESSING_VERSION as KINEMATICS_PROCESSING_VERSION,
)
from core.analytics.kinematics_incremental import (
    update_reservoir_kinematics,
)
from core.analytics.lakes.boundary import validate_materialized_boundary
from core.db.migrations import inspect_database, migrate_database
from core.lakes.config import load_lakes
from core.update import store
from core.update.adapters import UpdateContext, build_adapter
from core.update.alarms import update_alarm_events
from core.update.health import build_health_report, write_health_report
from core.update.models import SourceCheck, SourceUnavailableError, UpdateResult, ValidationFailure
from core.update.registry import DatasetDefinition, UpdateRegistry
from src.utils.pipeline_lock import PipelineLockError, acquire_lock, release_lock

MIN_FREE_BYTES = 512 * 1024 * 1024


@contextmanager
def _operation_timeout(seconds: float, label: str):
    """Bound provider calls on the Linux production host instead of hanging a daily run."""
    if seconds <= 0 or not hasattr(signal, "setitimer"):
        yield
        return

    def handle_timeout(_signum, _frame):
        raise TimeoutError(f"{label} timed out after {seconds:g} seconds")

    previous_handler = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, handle_timeout)
    previous_timer = signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, *previous_timer)
        signal.signal(signal.SIGALRM, previous_handler)


def _merge_periods(
    target: dict[str, set[str]], incoming: dict[str, Iterable[str]]
) -> None:
    for scope, periods in incoming.items():
        target.setdefault(scope, set()).update(str(period)[:7] for period in periods)


def _hash(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class DailyUpdateOrchestrator:
    """Poll all sources, apply bounded deltas, and publish one traceable run."""

    def __init__(
        self,
        *,
        root: str | Path,
        database: str | Path,
        registry: UpdateRegistry,
        python: str,
        git_commit: str,
        scheduler: str = "manual",
    ):
        self.root = Path(root)
        self.database = Path(database)
        self.registry = registry
        self.python = python
        self.git_commit = git_commit
        self.scheduler = scheduler

    @staticmethod
    def _emit_progress(
        *,
        run_id: str,
        status: str,
        dataset_id: str | None = None,
    ) -> None:
        message = {
            "time": store.utc_now(),
            "daily_run_id": run_id,
            "status": status,
        }
        if dataset_id:
            message["dataset_id"] = dataset_id
        print(json.dumps(message, sort_keys=True), file=sys.stderr, flush=True)

    def _validate_environment(self) -> None:
        if not self.database.exists():
            raise RuntimeError(
                f"production database does not exist: {self.database}; refusing to rebuild"
            )
        free = shutil.disk_usage(self.database.parent).free
        if free < MIN_FREE_BYTES:
            raise RuntimeError(
                f"insufficient free space: {free} bytes; require at least {MIN_FREE_BYTES}"
            )
        with sqlite3.connect(self.database) as conn:
            if conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise RuntimeError("database integrity_check failed before update")

    @contextmanager
    def _read_only_migrated_clone(self):
        temporary_dir = Path(tempfile.mkdtemp(prefix="inwo-daily-readonly-", dir="/tmp"))
        clone = temporary_dir / self.database.name
        with sqlite3.connect(self.database) as source, sqlite3.connect(clone) as destination:
            source.backup(destination)
        migrate_database(clone, backup=False)
        try:
            yield clone
        finally:
            shutil.rmtree(temporary_dir, ignore_errors=True)

    def _context(
        self,
        *,
        database: Path,
        daily_run_id: str,
        reservoir_ids: set[str] | None,
        lake_ids: set[str] | None,
        from_date: str | None,
        to_date: str | None,
        no_publish: bool,
        include_backlog: bool,
        max_ee_tasks: int,
    ) -> UpdateContext:
        return UpdateContext(
            root=self.root,
            database=database,
            daily_run_id=daily_run_id,
            git_commit=self.git_commit,
            python=self.python,
            reservoir_ids=reservoir_ids,
            lake_ids=lake_ids,
            from_date=from_date,
            to_date=to_date,
            no_publish=no_publish,
            include_backlog=include_backlog,
            max_ee_tasks=max_ee_tasks,
            environment={"INWO_PIPELINE_LOCK_TOKEN": daily_run_id},
        )

    def discover(
        self,
        *,
        dataset_ids: Iterable[str] | None = None,
        reservoir_ids: set[str] | None = None,
        lake_ids: set[str] | None = None,
        from_date: str | None = None,
        to_date: str | None = None,
        include_backlog: bool = False,
        max_ee_tasks: int = 2,
        update_scope: str = "all",
    ) -> dict:
        """Read-only source availability and exact delta plan."""
        selected = self.registry.select(dataset_ids, lake_ids=lake_ids, scope=update_scope)
        is_subset = bool(dataset_ids or reservoir_ids)
        report = {
            "mode": "check-sources",
            "checked_at": store.utc_now(),
            "scope": (
                {"type": "lake", "lake_ids": sorted(lake_ids)}
                if lake_ids
                else {
                    "type": (
                        "basin_subset"
                        if update_scope == "basin" and is_subset
                        else "basin"
                        if update_scope == "basin"
                        else "observatory"
                    ),
                    "dataset_ids": sorted(item.dataset_id for item in selected),
                }
            ),
            "datasets": [],
        }
        with self._read_only_migrated_clone() as clone:
            conn = store.connect(clone)
            try:
                context = self._context(
                    database=clone,
                    daily_run_id="read-only",
                    reservoir_ids=reservoir_ids,
                    lake_ids=lake_ids,
                    from_date=from_date,
                    to_date=to_date,
                    no_publish=True,
                    include_backlog=include_backlog,
                    max_ee_tasks=max_ee_tasks,
                )
                for definition in selected:
                    self._emit_progress(
                        run_id="read-only",
                        dataset_id=definition.dataset_id,
                        status="CHECKING_SOURCE",
                    )
                    try:
                        check = self._check_with_retry(
                            definition, build_adapter(definition, context), conn
                        )
                        report["datasets"].append(
                            {
                                "dataset_id": definition.dataset_id,
                                "status": (
                                    "CHANGED"
                                    if check.changed
                                    else "BACKLOG_PENDING"
                                    if check.backlog_pending_count
                                    else "UNCHANGED"
                                ),
                                "latest_upstream": check.latest_upstream,
                                "latest_local": check.latest_local,
                                "new_records": check.new_count,
                                "revised_records": check.revised_count,
                                "new_after_cutover": check.new_after_cutover_count,
                                "revised_after_cutover": check.revised_after_cutover_count,
                                "backlog_before_cutover": check.backlog_pending_count,
                                "retry_required_records": check.retry_required_count,
                                "retry_required": check.retry_required_count,
                                "unchanged_records": check.unchanged_count,
                                "unchanged": check.unchanged_count,
                                "freshness_status": check.freshness_status,
                                "local_state_source": check.local_state_source,
                                "local_identity": check.local_identity,
                                "identity_plan": check.identity_plan,
                                "affected_scopes": sorted(
                                    {item.scope_key for item in check.items}
                                ),
                                "warning": check.warning,
                            }
                        )
                        self._emit_progress(
                            run_id="read-only",
                            dataset_id=definition.dataset_id,
                            status="SOURCE_CHECK_COMPLETE",
                        )
                    except Exception as exc:
                        report["datasets"].append(
                            {
                                "dataset_id": definition.dataset_id,
                                "status": "SOURCE_CHECK_FAILED",
                                "error": str(exc),
                            }
                        )
                        self._emit_progress(
                            run_id="read-only",
                            dataset_id=definition.dataset_id,
                            status="SOURCE_CHECK_FAILED",
                        )
            finally:
                conn.close()
        return report

    @staticmethod
    def _sha256_path(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _lake_verification(
        self,
        conn: sqlite3.Connection,
        lake_ids: set[str],
    ) -> dict[str, Any]:
        configured = {
            lake.lake_id: lake
            for lake in load_lakes(
                self.root / "config" / "northern_lakes.yaml",
                root=self.root,
            )
            if lake.lake_id in lake_ids
        }
        missing = lake_ids - set(configured)
        if missing:
            raise ValueError(f"unknown verification lake(s): {', '.join(sorted(missing))}")
        result: dict[str, Any] = {}
        source_to_processor = {
            "COPERNICUS/S1_GRD": "sentinel1",
            "COPERNICUS/S2_SR_HARMONIZED": "sentinel2",
            "LANDSAT_COLLECTION_2_LEVEL_2": "landsat",
            "era5_land_monthly": "era5",
            "NASA/GPM_L3/IMERG_MONTHLY_V07": "imerg",
            "JRC/GSW1_4/GlobalSurfaceWater": "jrc",
        }
        for lake_id, lake in configured.items():
            boundary = validate_materialized_boundary(lake)
            expected_checksum = lake.geometry.approved_geometry_checksum
            product_checksum_errors = int(conn.execute(
                """SELECT
                       (SELECT COUNT(*) FROM lake_observation
                        WHERE lake_id=? AND is_current=1 AND geometry_checksum<>?)
                     + (SELECT COUNT(*) FROM lake_raster_asset
                        WHERE lake_id=? AND is_current=1 AND geometry_checksum<>?)""",
                (lake_id, expected_checksum, lake_id, expected_checksum),
            ).fetchone()[0])
            observation_provenance_errors = int(conn.execute(
                """SELECT COUNT(*) FROM lake_observation
                   WHERE lake_id=? AND is_current=1 AND (
                       source_scene_ids_json IS NULL OR source_scene_ids_json IN ('','[]')
                       OR product_version IS NULL OR product_version=''
                       OR processing_method IS NULL OR processing_method=''
                       OR processing_version IS NULL OR processing_version=''
                       OR input_hash IS NULL OR input_hash=''
                       OR geometry_checksum IS NULL OR geometry_checksum='')""",
                (lake_id,),
            ).fetchone()[0])
            raster_provenance_errors = int(conn.execute(
                """SELECT COUNT(*) FROM lake_raster_asset
                   WHERE lake_id=? AND is_current=1 AND (
                       source_scene_ids_json IS NULL OR source_scene_ids_json IN ('','[]')
                       OR product_version IS NULL OR product_version=''
                       OR processing_method IS NULL OR processing_method=''
                       OR processing_version IS NULL OR processing_version=''
                       OR dependency_hash IS NULL OR dependency_hash=''
                       OR checksum IS NULL OR checksum=''
                       OR geometry_checksum IS NULL OR geometry_checksum='')""",
                (lake_id,),
            ).fetchone()[0])
            duplicate_observations = int(conn.execute(
                """SELECT COUNT(*) FROM (
                       SELECT zone_id,variable,observation_time,source_dataset,
                              processing_version,COUNT(*) n
                       FROM lake_observation WHERE lake_id=? AND is_current=1
                       GROUP BY zone_id,variable,observation_time,source_dataset,
                                processing_version HAVING n>1)""",
                (lake_id,),
            ).fetchone()[0])
            duplicate_rasters = int(conn.execute(
                """SELECT COUNT(*) FROM (
                       SELECT zone_id,layer_id,period_start,source_dataset,
                              processing_version,COUNT(*) n
                       FROM lake_raster_asset WHERE lake_id=? AND is_current=1
                       GROUP BY zone_id,layer_id,period_start,source_dataset,
                                processing_version HAVING n>1)""",
                (lake_id,),
            ).fetchone()[0])
            orphan_assets: list[dict[str, str]] = []
            for row in conn.execute(
                """SELECT raster_asset_id,asset_uri,checksum FROM lake_raster_asset
                   WHERE lake_id=? AND is_current=1""",
                (lake_id,),
            ):
                path = Path(str(row["asset_uri"]))
                if not path.is_absolute():
                    path = self.root / path
                if not path.is_file():
                    orphan_assets.append({
                        "raster_asset_id": str(row["raster_asset_id"]),
                        "reason": "MISSING_FILE",
                    })
                elif self._sha256_path(path) != row["checksum"]:
                    orphan_assets.append({
                        "raster_asset_id": str(row["raster_asset_id"]),
                        "reason": "CHECKSUM_MISMATCH",
                    })

            latest_runs: dict[tuple[str, str], sqlite3.Row] = {}
            for row in conn.execute(
                """SELECT dataset_id,period_start,status,completed_at
                   FROM lake_processing_run WHERE lake_id=?
                   ORDER BY completed_at""",
                (lake_id,),
            ):
                latest_runs[(str(row["dataset_id"]), str(row["period_start"])[:7])] = row
            unresolved_runs = [
                {
                    "dataset_id": key[0],
                    "period": key[1],
                    "status": str(row["status"]),
                }
                for key, row in latest_runs.items()
                if row["status"] in {"FAILED", "SOURCE_SCHEMA_CHANGED"}
            ]
            unresolved_products = []
            product_rows = conn.execute(
                """SELECT source_dataset,substr(observation_time,1,7) period
                   FROM lake_observation WHERE lake_id=? AND is_current=1
                   UNION
                   SELECT source_dataset,substr(period_start,1,7) period
                   FROM lake_raster_asset WHERE lake_id=? AND is_current=1""",
                (lake_id, lake_id),
            ).fetchall()
            for row in product_rows:
                processor = source_to_processor.get(str(row["source_dataset"]))
                state = latest_runs.get((str(processor), str(row["period"])))
                if processor and (state is None or state["status"] != "COMPLETED"):
                    unresolved_products.append({
                        "source_dataset": str(row["source_dataset"]),
                        "period": str(row["period"]),
                    })
            valid = bool(
                boundary.get("status") == "READY"
                and product_checksum_errors == 0
                and observation_provenance_errors == 0
                and raster_provenance_errors == 0
                and duplicate_observations == 0
                and duplicate_rasters == 0
                and not orphan_assets
                and not unresolved_runs
                and not unresolved_products
            )
            result[lake_id] = {
                "valid": valid,
                "boundary_status": boundary.get("status"),
                "boundary_checksum": boundary.get("metadata", {}).get("geometry_checksum"),
                "approved_boundary_checksum": expected_checksum,
                "boundary_checks": boundary.get("checks", {}),
                "product_checksum_errors": product_checksum_errors,
                "observation_provenance_errors": observation_provenance_errors,
                "raster_provenance_errors": raster_provenance_errors,
                "duplicate_observation_keys": duplicate_observations,
                "duplicate_raster_keys": duplicate_rasters,
                "orphan_raster_assets": orphan_assets,
                "unresolved_processing_runs": unresolved_runs,
                "unresolved_partial_products": unresolved_products,
            }
        return result

    def verify(self, *, lake_ids: set[str] | None = None) -> dict:
        """Read-only schema/data verification, including pending migration simulation."""
        schema = inspect_database(self.database)
        with self._read_only_migrated_clone() as clone:
            with store.connect(clone) as conn:
                verification = store.database_verification(conn)
                verification.update(
                    {
                        "database": str(self.database),
                        "production_schema_version": schema.current_version,
                        "target_schema_version": schema.target_version,
                        "pending_migrations": list(schema.pending_versions),
                        "simulated_on_migrated_clone": bool(schema.pending_versions),
                    }
                )
                if lake_ids:
                    lake_verification = self._lake_verification(conn, lake_ids)
                    verification["scope"] = {
                        "type": "lake",
                        "lake_ids": sorted(lake_ids),
                    }
                    verification["lakes"] = lake_verification
                    verification["valid"] = bool(
                        verification["valid"]
                        and all(item["valid"] for item in lake_verification.values())
                    )
                return verification

    def _check_with_retry(
        self,
        definition: DatasetDefinition,
        adapter,
        conn: sqlite3.Connection,
    ) -> SourceCheck:
        policy = definition.retry_policy
        attempts = int(policy["max_attempts"])
        backoff = float(policy.get("backoff_seconds", 0))
        last_error = None
        timeout_seconds = float(
            definition.config.get("source_check_timeout_seconds")
            or os.getenv("INWO_SOURCE_CHECK_TIMEOUT_SECONDS", "300")
        )
        for attempt in range(1, attempts + 1):
            try:
                with _operation_timeout(
                    timeout_seconds, f"{definition.dataset_id} source check"
                ):
                    return adapter.check(conn)
            except ValidationFailure:
                raise
            except Exception as exc:
                last_error = exc
                if attempt < attempts and backoff:
                    time.sleep(min(backoff * attempt, 60))
        if isinstance(last_error, SourceUnavailableError):
            raise last_error
        raise SourceUnavailableError(str(last_error)) from last_error

    def _run_adapter_with_retry(
        self,
        definition: DatasetDefinition,
        adapter,
        conn: sqlite3.Connection,
        check: SourceCheck,
    ) -> UpdateResult:
        policy = definition.retry_policy
        attempts = int(policy["max_attempts"])
        backoff = float(policy.get("backoff_seconds", 0))
        last_error = None
        for attempt in range(1, attempts + 1):
            try:
                result = adapter.run(conn, check)
                conn.commit()
                return result
            except ValidationFailure:
                conn.rollback()
                raise
            except Exception as exc:
                conn.rollback()
                last_error = exc
                if attempt < attempts and backoff:
                    time.sleep(min(backoff * attempt, 60))
        raise RuntimeError(str(last_error)) from last_error

    def _completed_dataset(self, conn: sqlite3.Connection, run_id: str, dataset_id: str) -> bool:
        row = conn.execute(
            "SELECT status FROM dataset_update_run WHERE ingestion_run_id=?",
            (store.dataset_run_id(run_id, dataset_id),),
        ).fetchone()
        return bool(row and row["status"] in {"COMPLETED", "SKIPPED_UNCHANGED"})

    @staticmethod
    def _fallback_local_latest(conn: sqlite3.Connection, dataset_id: str) -> str | None:
        if dataset_id in {"dahiti_altimetry", "hydroweb_altimetry"}:
            provider = "DAHITI" if dataset_id == "dahiti_altimetry" else "Hydroweb"
            return conn.execute(
                "SELECT MAX(date) FROM altimetry_readings WHERE source=?", (provider,)
            ).fetchone()[0]
        return conn.execute(
            "SELECT MAX(source_time) FROM source_record WHERE dataset_id=? AND status='ACTIVE'",
            (dataset_id,),
        ).fetchone()[0]

    def _kinematics_input_hash(
        self, conn: sqlite3.Connection, reservoir_id: str, months: set[str]
    ) -> str:
        placeholders = ",".join("?" for _ in months)
        observations = [
            tuple(row)
            for row in conn.execute(
                """SELECT observation_date,record_hash
                   FROM altimetry_observation_version
                   WHERE reservoir_id=? AND is_current=1
                   ORDER BY observation_date""",
                (reservoir_id,),
            )
        ]
        water_areas = [
            tuple(row)
            for row in conn.execute(
                """SELECT date,water_km2,n_scenes,source
                   FROM water_quality WHERE reservoir_id=? ORDER BY date""",
                (reservoir_id,),
            )
        ]
        sar_areas = []
        if conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='water_area_sar'"
        ).fetchone():
            sar_areas = [
                tuple(row)
                for row in conn.execute(
                    """SELECT date,water_km2,n_scenes,source
                       FROM water_area_sar WHERE reservoir_id=? ORDER BY date""",
                    (reservoir_id,),
                )
            ]
        monitoring = None
        monitoring_database = self.root / "data" / "gerd_monitoring.db"
        if reservoir_id == "GERD" and monitoring_database.exists():
            with sqlite3.connect(
                f"file:{monitoring_database.resolve()}?mode=ro", uri=True
            ) as source:
                monitoring = [
                    tuple(row)
                    for row in source.execute(
                        f"""SELECT date,corrected_area_km2,water_level_m,
                                   level_uncertainty_m,quality_flag,sensors_used,updated_utc
                            FROM monthly_records
                            WHERE printf('%04d-%02d',year,month) IN ({placeholders})
                            ORDER BY year,month""",
                        tuple(sorted(months)),
                    )
                ]
        return _hash(
            {
                "reservoir_id": reservoir_id,
                "months": sorted(months),
                "observations": observations,
                "water_areas": water_areas,
                "sar_water_areas": sar_areas,
                "gerd_multisensor": monitoring,
                "processing_version": KINEMATICS_PROCESSING_VERSION,
                "reservoirs_yaml": hashlib.sha256(
                    basin_reservoirs_path(self.root).read_bytes()
                ).hexdigest(),
            }
        )

    def _run_kinematics(
        self,
        conn: sqlite3.Connection,
        *,
        daily_run_id: str,
        affected: dict[str, set[str]],
    ) -> dict[str, set[str]]:
        if not affected:
            return {}
        config = yaml.safe_load(
            basin_reservoirs_path(self.root).read_text(encoding="utf-8")
        )["reservoirs"]
        updated: dict[str, set[str]] = {}
        for reservoir_id, months in sorted(affected.items()):
            if reservoir_id not in config or not config[reservoir_id].get("hypsometry", {}).get(
                "curve_version"
            ):
                continue
            input_hash = self._kinematics_input_hash(conn, reservoir_id, months)
            identifier, complete = store.start_task(
                conn,
                daily_run_id=daily_run_id,
                dataset_id="altimetry_water_level",
                task_type="reservoir_kinematics",
                scope_key=f"{reservoir_id}:{','.join(sorted(months))}",
                input_hash=input_hash,
            )
            conn.commit()
            if complete:
                continue
            try:
                conn.execute("BEGIN IMMEDIATE")
                result = update_reservoir_kinematics(
                    conn,
                    reservoir_id,
                    months,
                    config[reservoir_id],
                    source_run_id=daily_run_id,
                    root=self.root,
                )
                store.finish_task(conn, identifier, status="COMPLETED", output=result)
                conn.commit()
                if result["updated_months"]:
                    updated.setdefault(reservoir_id, set()).update(result["updated_months"])
            except Exception as exc:
                conn.rollback()
                store.finish_task(conn, identifier, status="FAILED", error=str(exc))
                conn.commit()
        return updated

    def _update_virtual_comparison_states(
        self,
        conn: sqlite3.Connection,
        *,
        daily_run_id: str,
        updated_kinematics: dict[str, set[str]],
    ) -> int:
        count = 0
        for reservoir_id, months in updated_kinematics.items():
            for month in months:
                row = conn.execute(
                    """SELECT input_hash FROM reservoir_kinematics
                       WHERE asset_id=? AND substr(timestamp,1,7)=?""",
                    (reservoir_id, month),
                ).fetchone()
                dependency = row[0] if row else ""
                for product, version, output_ref in (
                    (
                        "reservoir_comparisons",
                        "reservoir-monthly-comparison-v1",
                        f"/api/v1/reservoir/{reservoir_id}/quantity/comparisons",
                    ),
                    (
                        "seasonal_quantity",
                        "reservoir-seasonal-year-matrix-v1",
                        f"/api/v1/reservoir/{reservoir_id}/quantity/seasonal",
                    ),
                ):
                    conn.execute(
                        """INSERT INTO derived_product_state(
                               product_id,scope_key,period_start,processing_version,
                               dependency_hash,status,output_ref,source_run_id)
                           VALUES(?,?,?,?,?,'COMPLETED',?,?)
                           ON CONFLICT(product_id,scope_key,period_start,processing_version)
                           DO UPDATE SET dependency_hash=excluded.dependency_hash,
                               status='COMPLETED',output_ref=excluded.output_ref,
                               source_run_id=excluded.source_run_id,
                               updated_at=strftime('%Y-%m-%dT%H:%M:%SZ','now')""",
                        (
                            product,
                            reservoir_id,
                            month,
                            version,
                            dependency,
                            output_ref,
                            daily_run_id,
                        ),
                    )
                    count += 1
        return count

    def _run_derived(
        self,
        conn: sqlite3.Connection,
        *,
        daily_run_id: str,
        kinematics_affected: dict[str, set[str]],
        evaporation_affected: dict[str, set[str]],
        no_publish: bool,
    ) -> dict:
        if no_publish:
            return {"kinematics": {}, "evaporation": {}, "alarms": {}}
        updated_kinematics = self._run_kinematics(
            conn, daily_run_id=daily_run_id, affected=kinematics_affected
        )
        comparisons = self._update_virtual_comparison_states(
            conn,
            daily_run_id=daily_run_id,
            updated_kinematics=updated_kinematics,
        )
        conn.commit()

        evaporation = {}
        if evaporation_affected:
            scope = ";".join(
                f"{key}:{','.join(sorted(value))}"
                for key, value in sorted(evaporation_affected.items())
            )
            input_hash = _hash(scope)
            identifier, complete = store.start_task(
                conn,
                daily_run_id=daily_run_id,
                dataset_id="penman_open_water_evap",
                task_type="reservoir_evaporation",
                scope_key=scope,
                input_hash=input_hash,
            )
            conn.commit()
            if not complete:
                try:
                    conn.execute("BEGIN IMMEDIATE")
                    evaporation = update_evaporation_periods(
                        conn,
                        root=self.root,
                        affected_periods=evaporation_affected,
                        daily_run_id=daily_run_id,
                        git_commit=self.git_commit,
                    )
                    store.finish_task(
                        conn, identifier, status="COMPLETED", output=evaporation
                    )
                    conn.commit()
                except Exception as exc:
                    conn.rollback()
                    store.finish_task(conn, identifier, status="FAILED", error=str(exc))
                    conn.commit()

        alarm_reservoirs = set(updated_kinematics) | set(evaporation_affected)
        alarms = {}
        if alarm_reservoirs:
            identifier, complete = store.start_task(
                conn,
                daily_run_id=daily_run_id,
                dataset_id=None,
                task_type="alarms",
                scope_key=",".join(sorted(alarm_reservoirs)),
                input_hash=_hash(
                    {
                        reservoir_id: sorted(
                            updated_kinematics.get(reservoir_id, set())
                            | evaporation_affected.get(reservoir_id, set())
                        )
                        for reservoir_id in alarm_reservoirs
                    }
                ),
            )
            conn.commit()
            if not complete:
                try:
                    conn.execute("BEGIN IMMEDIATE")
                    alarms = update_alarm_events(
                        conn,
                        reservoirs_path=basin_reservoirs_path(self.root),
                        reservoir_ids=alarm_reservoirs,
                        daily_run_id=daily_run_id,
                    )
                    store.finish_task(conn, identifier, status="COMPLETED", output=alarms)
                    conn.commit()
                except Exception as exc:
                    conn.rollback()
                    store.finish_task(conn, identifier, status="FAILED", error=str(exc))
                    conn.commit()
        return {
            "kinematics": {
                key: sorted(value) for key, value in updated_kinematics.items()
            },
            "comparisons_updated": comparisons,
            "evaporation": evaporation,
            "alarms": alarms,
        }

    def _publication_verification(
        self,
        conn: sqlite3.Connection,
        daily_run_id: str,
        verification: dict,
        publication_status: str,
    ) -> tuple[str | None, dict]:
        now = store.utc_now()
        published = publication_status.startswith("PUBLISHED")
        latest_by_reservoir = {
            row["asset_id"]: {
                "month": row["month"],
                "latest_observation_date": row["latest_observation_date"],
                "period_status": row["period_status"],
                "processing_version": row["processing_version"],
            }
            for row in conn.execute(
                """SELECT k.asset_id,substr(k.timestamp,1,7) month,
                          k.latest_observation_date,k.period_status,k.processing_version
                   FROM reservoir_kinematics k
                   JOIN (SELECT asset_id,MAX(timestamp) timestamp
                         FROM reservoir_kinematics GROUP BY asset_id) latest
                     ON latest.asset_id=k.asset_id AND latest.timestamp=k.timestamp"""
            )
        }
        details = {
            "database_verification": verification,
            "latest_reservoir_quantity": latest_by_reservoir,
            "cache_strategy": "SQLite mtime/size invalidation; no API restart required",
            "publication_status": publication_status,
        }
        conn.execute(
            """INSERT INTO publication_state(
                   publication_id,daily_run_id,published_at,database_time,api_time,
                   status,details_json)
               VALUES(?,?,?,?,?,?,?)
               ON CONFLICT(publication_id) DO UPDATE SET
                   published_at=excluded.published_at,
                   database_time=excluded.database_time,
                   api_time=excluded.api_time,
                   status=excluded.status,
                   details_json=excluded.details_json""",
            (
                f"publication:{daily_run_id}",
                daily_run_id,
                now,
                now,
                now if published else None,
                publication_status,
                json.dumps(details, sort_keys=True, default=str),
            ),
        )
        return (now if published else None), details

    def run(
        self,
        *,
        dataset_ids: Iterable[str] | None = None,
        reservoir_ids: set[str] | None = None,
        lake_ids: set[str] | None = None,
        resume_run_id: str | None = None,
        no_publish: bool = False,
        no_api_reload: bool = False,
        max_ee_tasks: int = 2,
        from_date: str | None = None,
        to_date: str | None = None,
        include_backlog: bool = False,
        update_scope: str = "all",
    ) -> dict:
        del no_api_reload  # SQLite API readers invalidate by file metadata.
        self._validate_environment()
        run_id = resume_run_id or store.new_daily_run_id()
        daily_lock = str(self.root / "data" / ".inwo_daily_update.lock")
        global_lock = str(self.root / "data" / ".pipeline.lock")
        try:
            acquire_lock(daily_lock, owner_token=run_id)
            acquire_lock(global_lock, owner_token=run_id)
        except PipelineLockError:
            release_lock(daily_lock)
            raise

        try:
            schema, backup = migrate_database(self.database)
            conn = store.connect(self.database)
            try:
                if resume_run_id:
                    store.prepare_resume(conn, run_id)
                else:
                    store.create_daily_run(
                        conn,
                        run_id=run_id,
                        mode="NO_PUBLISH" if no_publish else "RUN",
                        code_commit=self.git_commit,
                        configuration_hash=self.registry.configuration_hash,
                        scheduler=self.scheduler,
                    )
                conn.commit()

                selected = self.registry.select(
                    dataset_ids, lake_ids=lake_ids, scope=update_scope
                )
                context = self._context(
                    database=self.database,
                    daily_run_id=run_id,
                    reservoir_ids=reservoir_ids,
                    lake_ids=lake_ids,
                    from_date=from_date,
                    to_date=to_date,
                    no_publish=no_publish,
                    include_backlog=include_backlog,
                    max_ee_tasks=max_ee_tasks,
                )
                kinematics_affected: dict[str, set[str]] = {}
                evaporation_affected: dict[str, set[str]] = {}
                dataset_results = []
                warnings: list[str] = []
                self._emit_progress(run_id=run_id, status="RUN_STARTED")
                for definition in selected:
                    if self._completed_dataset(conn, run_id, definition.dataset_id):
                        dataset_results.append(
                            {"dataset_id": definition.dataset_id, "status": "RESUME_SKIPPED_COMPLETED"}
                        )
                        continue
                    adapter = build_adapter(definition, context)
                    self._emit_progress(
                        run_id=run_id,
                        dataset_id=definition.dataset_id,
                        status="CHECKING_SOURCE",
                    )
                    try:
                        check = self._check_with_retry(definition, adapter, conn)
                        if check.warning:
                            warnings.append(f"{definition.dataset_id}: {check.warning}")
                        ingestion_run_id, already_done = store.start_dataset_run(
                            conn,
                            daily_run_id=run_id,
                            dataset_id=definition.dataset_id,
                            latest_local_before=check.latest_local,
                            checked_at=check.checked_at,
                            latest_upstream=check.latest_upstream,
                            retry_required_records=check.retry_required_count,
                            backlog_pending_records=check.backlog_pending_count,
                            source_freshness_status=check.freshness_status,
                            source_plan=check.identity_plan,
                        )
                        conn.commit()
                        if already_done:
                            continue
                        if not check.changed:
                            store.finish_dataset_run(
                                conn,
                                ingestion_run_id=ingestion_run_id,
                                status="SKIPPED_UNCHANGED",
                                latest_local_after=check.latest_local,
                                unchanged_records=check.unchanged_count,
                            )
                            conn.commit()
                            dataset_results.append(
                                {
                                    "dataset_id": definition.dataset_id,
                                    "status": "SKIPPED_UNCHANGED",
                                    "latest": check.latest_local,
                                    "backlog_pending": check.backlog_pending_count,
                                    "retry_required": check.retry_required_count,
                                }
                            )
                            self._emit_progress(
                                run_id=run_id,
                                dataset_id=definition.dataset_id,
                                status="SKIPPED_UNCHANGED",
                            )
                            continue
                        self._emit_progress(
                            run_id=run_id,
                            dataset_id=definition.dataset_id,
                            status="PROCESSING_CHANGES",
                        )
                        result = self._run_adapter_with_retry(
                            definition, adapter, conn, check
                        )
                        status = "COMPLETED" if result.changed else "SKIPPED_UNCHANGED"
                        store.finish_dataset_run(
                            conn,
                            ingestion_run_id=ingestion_run_id,
                            status=status,
                            latest_local_after=result.latest_local_after,
                            new_records=result.inserted,
                            revised_records=result.revised,
                            unchanged_records=result.unchanged,
                            outputs_recomputed=result.outputs_recomputed,
                        )
                        conn.commit()
                        if result.warning:
                            warnings.append(
                                f"{definition.dataset_id}: {result.warning}"
                            )
                        if definition.ingestion_adapter in {
                            "dahiti_altimetry",
                            "local_altimetry",
                        }:
                            _merge_periods(kinematics_affected, result.affected_periods)
                        if definition.dataset_id in {
                            "sentinel1_water_extent",
                            "sentinel1_water_area",
                            "sentinel2_water_quality",
                        }:
                            _merge_periods(kinematics_affected, result.affected_periods)
                        if definition.dataset_id in {
                            "era5_land",
                            "sentinel2_water_quality",
                            "landsat_wst",
                            "sentinel3_wst",
                        }:
                            _merge_periods(evaporation_affected, result.affected_periods)
                        dataset_results.append(
                            {
                                "dataset_id": definition.dataset_id,
                                "status": status,
                                "inserted": result.inserted,
                                "revised": result.revised,
                                "outputs_recomputed": result.outputs_recomputed,
                                "backlog_pending": check.backlog_pending_count,
                                "retry_required": check.retry_required_count,
                            }
                        )
                        self._emit_progress(
                            run_id=run_id,
                            dataset_id=definition.dataset_id,
                            status=status,
                        )
                    except ValidationFailure as exc:
                        conn.rollback()
                        ingestion_run_id = store.dataset_run_id(run_id, definition.dataset_id)
                        if not conn.execute(
                            "SELECT 1 FROM dataset_update_run WHERE ingestion_run_id=?",
                            (ingestion_run_id,),
                        ).fetchone():
                            store.start_dataset_run(
                                conn,
                                daily_run_id=run_id,
                                dataset_id=definition.dataset_id,
                                latest_local_before=self._fallback_local_latest(
                                    conn, definition.dataset_id
                                ),
                                checked_at=store.utc_now(),
                                latest_upstream=None,
                            )
                        store.finish_dataset_run(
                            conn,
                            ingestion_run_id=ingestion_run_id,
                            status="VALIDATION_FAILED",
                            error=str(exc),
                        )
                        conn.commit()
                        dataset_results.append(
                            {
                                "dataset_id": definition.dataset_id,
                                "status": "VALIDATION_FAILED",
                                "error": str(exc),
                            }
                        )
                        self._emit_progress(
                            run_id=run_id,
                            dataset_id=definition.dataset_id,
                            status="VALIDATION_FAILED",
                        )
                    except Exception as exc:
                        conn.rollback()
                        ingestion_run_id = store.dataset_run_id(run_id, definition.dataset_id)
                        if not conn.execute(
                            "SELECT 1 FROM dataset_update_run WHERE ingestion_run_id=?",
                            (ingestion_run_id,),
                        ).fetchone():
                            store.start_dataset_run(
                                conn,
                                daily_run_id=run_id,
                                dataset_id=definition.dataset_id,
                                latest_local_before=self._fallback_local_latest(
                                    conn, definition.dataset_id
                                ),
                                checked_at=store.utc_now(),
                                latest_upstream=None,
                            )
                        store.finish_dataset_run(
                            conn,
                            ingestion_run_id=ingestion_run_id,
                            status="FAILED",
                            error=str(exc),
                        )
                        conn.commit()
                        dataset_results.append(
                            {
                                "dataset_id": definition.dataset_id,
                                "status": "FAILED",
                                "error": str(exc),
                            }
                        )
                        self._emit_progress(
                            run_id=run_id,
                            dataset_id=definition.dataset_id,
                            status="FAILED",
                        )

                derived = self._run_derived(
                    conn,
                    daily_run_id=run_id,
                    kinematics_affected=kinematics_affected,
                    evaporation_affected=evaporation_affected,
                    no_publish=no_publish,
                )
                verification = store.database_verification(conn)
                failures = conn.execute(
                    """SELECT COUNT(*) FROM dataset_update_run
                       WHERE daily_run_id=? AND status IN ('FAILED','VALIDATION_FAILED')""",
                    (run_id,),
                ).fetchone()[0]
                task_failures = conn.execute(
                    """SELECT COUNT(*) FROM update_task
                       WHERE daily_run_id=? AND status IN ('FAILED','VALIDATION_FAILED')""",
                    (run_id,),
                ).fetchone()[0]
                completed = conn.execute(
                    """SELECT COUNT(*) FROM dataset_update_run
                       WHERE daily_run_id=? AND status IN ('COMPLETED','SKIPPED_UNCHANGED')""",
                    (run_id,),
                ).fetchone()[0]
                if not verification["valid"] or (failures and not completed):
                    final_status = "FAILED"
                elif failures or task_failures:
                    final_status = "PARTIAL_FAILURE"
                elif warnings:
                    final_status = "SUCCESS_WITH_WARNINGS"
                else:
                    final_status = "SUCCESS"
                if no_publish:
                    publication_status = "NOT_PUBLISHED"
                elif final_status == "FAILED":
                    publication_status = "NOT_PUBLISHED_FAILED"
                elif final_status == "PARTIAL_FAILURE":
                    publication_status = "PUBLISHED_PARTIAL"
                else:
                    publication_status = "PUBLISHED"
                publication_time, publication = self._publication_verification(
                    conn,
                    run_id,
                    verification,
                    publication_status,
                )
                store.finalize_daily_run(
                    conn,
                    daily_run_id=run_id,
                    status=final_status,
                    publication_time=publication_time,
                )
                conn.commit()
                health = build_health_report(
                    conn,
                    daily_run_id=run_id,
                    registry=self.registry,
                    verification=verification,
                    dataset_ids={item.dataset_id for item in selected},
                    scope=(
                        {"type": "lake", "lake_ids": sorted(lake_ids)}
                        if lake_ids
                        else {
                            "type": (
                                "basin_subset"
                                if update_scope == "basin"
                                and (dataset_ids or reservoir_ids)
                                else "basin"
                                if update_scope == "basin"
                                else "observatory"
                            ),
                            "dataset_ids": sorted(
                                item.dataset_id for item in selected
                            ),
                        }
                    ),
                )
                health_paths = write_health_report(
                    health, self.root / "outputs" / "data_health"
                )
                self._emit_progress(run_id=run_id, status=final_status)
                return {
                    "daily_run_id": run_id,
                    "status": final_status,
                    "schema_version": schema.current_version,
                    "migration_backup": str(backup) if backup else None,
                    "datasets": dataset_results,
                    "derived": derived,
                    "verification": verification,
                    "publication": publication,
                    "health": health,
                    "health_paths": {
                        key: str(path) for key, path in health_paths.items()
                    },
                    "warnings": warnings,
                }
            finally:
                conn.close()
        finally:
            release_lock(global_lock)
            release_lock(daily_lock)
