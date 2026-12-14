"""SQLite state store for resumable daily updates and deterministic identities."""
from __future__ import annotations

import hashlib
import json
import socket
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from core.update.models import SourceItem

TERMINAL_TASK_STATUSES = {
    "COMPLETED",
    "SKIPPED_UNCHANGED",
    "VALIDATION_FAILED",
    "SUPERSEDED",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def connect(database: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(Path(database), timeout=60)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=60000")
    return conn


def new_daily_run_id(now: datetime | None = None) -> str:
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    return f"daily-{stamp}-{uuid.uuid4().hex[:8]}"


def create_daily_run(
    conn: sqlite3.Connection,
    *,
    run_id: str,
    mode: str,
    code_commit: str,
    configuration_hash: str,
    scheduler: str,
    resumed_from: str | None = None,
) -> None:
    conn.execute(
        """INSERT INTO daily_update_run(
               daily_run_id,started_at,status,mode,code_commit,configuration_hash,
               host,scheduler,resumed_from)
           VALUES(?,?,'RUNNING',?,?,?,?,?,?)""",
        (
            run_id,
            utc_now(),
            mode,
            code_commit,
            configuration_hash,
            socket.gethostname(),
            scheduler,
            resumed_from,
        ),
    )


def prepare_resume(conn: sqlite3.Connection, run_id: str) -> sqlite3.Row:
    row = conn.execute(
        "SELECT * FROM daily_update_run WHERE daily_run_id=?", (run_id,)
    ).fetchone()
    if row is None:
        raise ValueError(f"unknown daily run {run_id}")
    if row["status"] == "SUCCESS":
        raise ValueError(f"daily run {run_id} is already complete")
    conn.execute(
        "UPDATE daily_update_run SET status='RUNNING',completed_at=NULL,error=NULL "
        "WHERE daily_run_id=?",
        (run_id,),
    )
    return row


def dataset_run_id(daily_run_id: str, dataset_id: str) -> str:
    return f"{daily_run_id}:{dataset_id}"


def start_dataset_run(
    conn: sqlite3.Connection,
    *,
    daily_run_id: str,
    dataset_id: str,
    latest_local_before: str | None,
    checked_at: str,
    latest_upstream: str | None,
    retry_required_records: int = 0,
    backlog_pending_records: int = 0,
    source_freshness_status: str | None = None,
    source_plan: list[dict[str, Any]] | None = None,
) -> tuple[str, bool]:
    run_id = dataset_run_id(daily_run_id, dataset_id)
    existing = conn.execute(
        "SELECT status,attempt FROM dataset_update_run WHERE ingestion_run_id=?",
        (run_id,),
    ).fetchone()
    if existing and existing["status"] in {"COMPLETED", "SKIPPED_UNCHANGED"}:
        return run_id, True
    if existing:
        conn.execute(
            """UPDATE dataset_update_run
               SET source_check_time=?,latest_upstream_time=?,latest_local_before=?,
                   retry_required_count=?,backlog_pending_count=?,
                   source_freshness_status=?,source_plan_json=?,status='RUNNING',
                   attempt=attempt+1,error=NULL,started_at=?,completed_at=NULL
               WHERE ingestion_run_id=?""",
            (
                checked_at,
                latest_upstream,
                latest_local_before,
                retry_required_records,
                backlog_pending_records,
                source_freshness_status,
                json.dumps(source_plan or [], sort_keys=True, default=str),
                utc_now(),
                run_id,
            ),
        )
    else:
        conn.execute(
            """INSERT INTO dataset_update_run(
                   ingestion_run_id,daily_run_id,dataset_id,source_check_time,
                   latest_upstream_time,latest_local_before,retry_required_count,
                   backlog_pending_count,source_freshness_status,source_plan_json,
                   status,started_at)
               VALUES(?,?,?,?,?,?,?,?,?,?,'RUNNING',?)""",
            (
                run_id,
                daily_run_id,
                dataset_id,
                checked_at,
                latest_upstream,
                latest_local_before,
                retry_required_records,
                backlog_pending_records,
                source_freshness_status,
                json.dumps(source_plan or [], sort_keys=True, default=str),
                utc_now(),
            ),
        )
    return run_id, False


def finish_dataset_run(
    conn: sqlite3.Connection,
    *,
    ingestion_run_id: str,
    status: str,
    latest_local_after: str | None = None,
    new_records: int = 0,
    revised_records: int = 0,
    unchanged_records: int = 0,
    outputs_recomputed: int = 0,
    error: str | None = None,
) -> None:
    conn.execute(
        """UPDATE dataset_update_run
           SET latest_local_after=?,new_record_count=?,revised_record_count=?,
               skipped_unchanged_count=?,outputs_recomputed=?,status=?,error=?,
               completed_at=?
           WHERE ingestion_run_id=?""",
        (
            latest_local_after,
            new_records,
            revised_records,
            unchanged_records,
            outputs_recomputed,
            status,
            error,
            utc_now(),
            ingestion_run_id,
        ),
    )


def task_id(daily_run_id: str, task_type: str, scope_key: str) -> str:
    digest = hashlib.sha256(
        f"{daily_run_id}|{task_type}|{scope_key}".encode("utf-8")
    ).hexdigest()[:16]
    return f"{daily_run_id}:task:{digest}"


def start_task(
    conn: sqlite3.Connection,
    *,
    daily_run_id: str,
    dataset_id: str | None,
    task_type: str,
    scope_key: str,
    input_hash: str | None,
) -> tuple[str, bool]:
    identifier = task_id(daily_run_id, task_type, scope_key)
    existing = conn.execute(
        "SELECT status,input_hash FROM update_task WHERE task_id=?", (identifier,)
    ).fetchone()
    if (
        existing
        and existing["status"] in {"COMPLETED", "SKIPPED_UNCHANGED"}
        and existing["input_hash"] == input_hash
    ):
        return identifier, True
    if existing:
        conn.execute(
            """UPDATE update_task
               SET dataset_id=?,input_hash=?,status='RUNNING',attempt=attempt+1,
                   started_at=?,completed_at=NULL,output_json=NULL,error=NULL
               WHERE task_id=?""",
            (dataset_id, input_hash, utc_now(), identifier),
        )
    else:
        conn.execute(
            """INSERT INTO update_task(
                   task_id,daily_run_id,dataset_id,task_type,scope_key,input_hash,
                   status,started_at)
               VALUES(?,?,?,?,?,?,'RUNNING',?)""",
            (
                identifier,
                daily_run_id,
                dataset_id,
                task_type,
                scope_key,
                input_hash,
                utc_now(),
            ),
        )
    return identifier, False


def finish_task(
    conn: sqlite3.Connection,
    identifier: str,
    *,
    status: str,
    output: Any = None,
    error: str | None = None,
) -> None:
    conn.execute(
        "UPDATE update_task SET status=?,completed_at=?,output_json=?,error=? WHERE task_id=?",
        (
            status,
            utc_now(),
            json.dumps(output, sort_keys=True, default=str) if output is not None else None,
            error,
            identifier,
        ),
    )


def classify_source_item(conn: sqlite3.Connection, dataset_id: str, item: SourceItem) -> str:
    exact = conn.execute(
        """SELECT input_hash,status FROM source_record
           WHERE dataset_id=? AND record_key=? AND source_version=?""",
        (dataset_id, item.record_key, item.source_version),
    ).fetchone()
    if exact and exact["input_hash"] == item.input_hash and exact["status"] == "ACTIVE":
        return "unchanged"
    current = conn.execute(
        """SELECT source_record_id,input_hash FROM source_record
           WHERE dataset_id=? AND record_key=? AND status='ACTIVE'
           ORDER BY source_record_id DESC LIMIT 1""",
        (dataset_id, item.record_key),
    ).fetchone()
    return "revised" if current else "new"


def record_source_items(
    conn: sqlite3.Connection,
    *,
    dataset_id: str,
    daily_run_id: str,
    items: Iterable[SourceItem],
) -> tuple[int, int, int]:
    inserted = revised = unchanged = 0
    for item in items:
        kind = classify_source_item(conn, dataset_id, item)
        if kind == "unchanged":
            unchanged += 1
            conn.execute(
                """UPDATE source_record SET last_seen_at=?
                   WHERE dataset_id=? AND record_key=? AND source_version=?""",
                (utc_now(), dataset_id, item.record_key, item.source_version),
            )
            continue
        previous = conn.execute(
            """SELECT source_record_id FROM source_record
               WHERE dataset_id=? AND record_key=? AND status='ACTIVE'
               ORDER BY source_record_id DESC LIMIT 1""",
            (dataset_id, item.record_key),
        ).fetchone()
        if previous:
            revised += 1
            conn.execute(
                "UPDATE source_record SET status='SUPERSEDED',last_seen_at=? "
                "WHERE source_record_id=?",
                (utc_now(), previous["source_record_id"]),
            )
        else:
            inserted += 1
        conn.execute(
            """INSERT INTO source_record(
                   dataset_id,record_key,source_version,source_time,input_hash,
                   metadata_json,status,daily_run_id,supersedes_id)
               VALUES(?,?,?,?,?,?,'ACTIVE',?,?)
               ON CONFLICT(dataset_id,record_key,source_version) DO UPDATE SET
                   source_time=excluded.source_time,input_hash=excluded.input_hash,
                   metadata_json=excluded.metadata_json,status='ACTIVE',
                   daily_run_id=excluded.daily_run_id,supersedes_id=excluded.supersedes_id,
                   last_seen_at=strftime('%Y-%m-%dT%H:%M:%SZ','now')""",
            (
                dataset_id,
                item.record_key,
                item.source_version,
                item.source_time,
                item.input_hash,
                json.dumps(item.metadata, sort_keys=True, default=str),
                daily_run_id,
                previous["source_record_id"] if previous else None,
            ),
        )
    return inserted, revised, unchanged


def finalize_daily_run(
    conn: sqlite3.Connection,
    *,
    daily_run_id: str,
    status: str,
    publication_time: str | None = None,
    error: str | None = None,
) -> None:
    totals = conn.execute(
        """SELECT COUNT(*) checked,
                  SUM(CASE WHEN new_record_count+revised_record_count>0 THEN 1 ELSE 0 END) updated,
                  COALESCE(SUM(new_record_count),0) inserted,
                  COALESCE(SUM(revised_record_count),0) revised,
                  COALESCE(SUM(outputs_recomputed),0) products,
                  SUM(CASE WHEN status IN ('FAILED','VALIDATION_FAILED') THEN 1 ELSE 0 END) failures
           FROM dataset_update_run WHERE daily_run_id=?""",
        (daily_run_id,),
    ).fetchone()
    task_totals = conn.execute(
        """SELECT SUM(CASE WHEN status='COMPLETED' THEN 1 ELSE 0 END) products,
                  SUM(CASE WHEN status IN ('FAILED','VALIDATION_FAILED') THEN 1 ELSE 0 END) failures
           FROM update_task WHERE daily_run_id=?""",
        (daily_run_id,),
    ).fetchone()
    conn.execute(
        """UPDATE daily_update_run
           SET completed_at=?,status=?,datasets_checked=?,datasets_updated=?,
               records_inserted=?,records_revised=?,products_recomputed=?,
               failures=?,publication_time=?,error=?
           WHERE daily_run_id=?""",
        (
            utc_now(),
            status,
            int(totals["checked"] or 0),
            int(totals["updated"] or 0),
            int(totals["inserted"] or 0),
            int(totals["revised"] or 0),
            int(totals["products"] or 0) + int(task_totals["products"] or 0),
            int(totals["failures"] or 0) + int(task_totals["failures"] or 0),
            publication_time,
            error,
            daily_run_id,
        ),
    )


def database_verification(conn: sqlite3.Connection) -> dict[str, Any]:
    integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
    quick = conn.execute("PRAGMA quick_check").fetchone()[0]
    foreign_keys = [tuple(row) for row in conn.execute("PRAGMA foreign_key_check")]
    duplicate_queries = {
        "altimetry_active": (
            "SELECT COUNT(*) FROM (SELECT station_id,observation_date,COUNT(*) n "
            "FROM altimetry_observation_version WHERE is_current=1 "
            "GROUP BY station_id,observation_date HAVING n>1)"
        ),
        "altimetry_legacy": (
            "SELECT COUNT(*) FROM (SELECT station_id,date,COUNT(*) n "
            "FROM altimetry_readings GROUP BY station_id,date HAVING n>1)"
        ),
        "kinematics_active": (
            "SELECT COUNT(*) FROM (SELECT asset_id,observation_month,COUNT(*) n "
            "FROM reservoir_kinematics_revision WHERE is_current=1 "
            "GROUP BY asset_id,observation_month HAVING n>1)"
        ),
        "processed_scenes": (
            "SELECT COUNT(*) FROM (SELECT dataset_id,source_image_id,aoi_id,"
            "processing_version,COUNT(*) n FROM processed_scene "
            "WHERE status IN ('COMPLETED','NO_VALID_OBSERVATION') "
            "GROUP BY dataset_id,source_image_id,aoi_id,processing_version HAVING n>1)"
        ),
        "lake_observations_active": (
            "SELECT COUNT(*) FROM (SELECT lake_id,zone_id,variable,observation_time,"
            "source_dataset,processing_version,COUNT(*) n FROM lake_observation "
            "WHERE is_current=1 GROUP BY lake_id,zone_id,variable,observation_time,"
            "source_dataset,processing_version HAVING n>1)"
        ),
        "lake_rasters_active": (
            "SELECT COUNT(*) FROM (SELECT lake_id,zone_id,layer_id,period_start,"
            "source_dataset,processing_version,COUNT(*) n FROM lake_raster_asset "
            "WHERE is_current=1 GROUP BY lake_id,zone_id,layer_id,period_start,"
            "source_dataset,processing_version HAVING n>1)"
        ),
    }
    duplicates = {
        name: int(conn.execute(query).fetchone()[0])
        for name, query in duplicate_queries.items()
    }
    return {
        "integrity_check": integrity,
        "quick_check": quick,
        "foreign_key_errors": foreign_keys,
        "duplicates": duplicates,
        "valid": (
            integrity == "ok"
            and quick == "ok"
            and not foreign_keys
            and not any(duplicates.values())
        ),
    }
