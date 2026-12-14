"""Daily data-health report generation in JSON, CSV, and Markdown."""
from __future__ import annotations

import csv
import io
import json
import sqlite3
from pathlib import Path
from typing import Any

from core.update.registry import UpdateRegistry
from core.update.store import utc_now


def _freshness(row: sqlite3.Row) -> str:
    if row["status"] in {"FAILED", "VALIDATION_FAILED"}:
        return "FAILED"
    if row["source_freshness_status"] == "UPSTREAM_DATA_NOT_AVAILABLE":
        return "EXPECTED_PROVIDER_LAG"
    upstream = row["latest_upstream_time"]
    local = row["latest_local_after"] or row["latest_local_before"]
    if upstream and local and str(local) >= str(upstream):
        return "CURRENT"
    if upstream and (not local or str(local) < str(upstream)):
        return "STALE"
    return "NO_NEW_PUBLICATION"


def build_health_report(
    conn: sqlite3.Connection,
    *,
    daily_run_id: str,
    registry: UpdateRegistry,
    verification: dict[str, Any],
    dataset_ids: set[str] | None = None,
    scope: dict[str, Any] | None = None,
) -> dict[str, Any]:
    run = conn.execute(
        "SELECT * FROM daily_update_run WHERE daily_run_id=?", (daily_run_id,)
    ).fetchone()
    rows = conn.execute(
        "SELECT * FROM dataset_update_run WHERE daily_run_id=? ORDER BY dataset_id",
        (daily_run_id,),
    ).fetchall()
    definitions = {
        item.dataset_id: item
        for item in registry.datasets
        if not dataset_ids or item.dataset_id in dataset_ids
    }
    datasets = []

    def add_dataset(row: sqlite3.Row, *, checked_in_current_run: bool) -> None:
        freshness = _freshness(row)
        backlog_count = int(row["backlog_pending_count"] or 0)
        definition = definitions.get(row["dataset_id"])
        error = row["error"]
        if freshness == "FAILED":
            next_action = "retry according to policy; provider failure is not scientific no-data"
        elif freshness == "STALE":
            next_action = "resume the failed/affected dataset update"
        elif freshness == "EXPECTED_PROVIDER_LAG":
            next_action = "poll provider again; missing upstream data are not zero observations"
        elif not checked_in_current_run:
            next_action = "check in the next complete daily run"
        elif backlog_count:
            next_action = "poll current sources; process backlog only through bounded --include-backlog"
        else:
            next_action = "poll again on the next daily run"
        datasets.append(
            {
                "dataset_id": row["dataset_id"],
                "provider": definition.provider if definition else None,
                "expected_cadence": definition.expected_cadence if definition else None,
                "expected_latency_days": (
                    definition.expected_latency_days if definition else None
                ),
                "checked_time": row["source_check_time"],
                "checked_in_current_run": checked_in_current_run,
                "upstream_latest": row["latest_upstream_time"],
                "local_latest_before": row["latest_local_before"],
                "local_latest_after": row["latest_local_after"],
                "new_records": row["new_record_count"],
                "revised_records": row["revised_record_count"],
                "unchanged_records": row["skipped_unchanged_count"],
                "retry_required_records": row["retry_required_count"],
                "backlog_pending_records": backlog_count,
                "backlog_status": "BACKLOG_PENDING" if backlog_count else None,
                "outputs_recomputed": row["outputs_recomputed"],
                "status": row["status"],
                "freshness_status": freshness,
                "errors": error,
                "next_action": next_action,
            }
        )

    seen = set()
    for row in rows:
        if row["dataset_id"] not in definitions:
            continue
        seen.add(row["dataset_id"])
        add_dataset(row, checked_in_current_run=True)
    never_checked = []
    for dataset_id in sorted(set(definitions) - seen):
        previous = conn.execute(
            """SELECT d.*
               FROM dataset_update_run d
               JOIN daily_update_run r ON r.daily_run_id=d.daily_run_id
               WHERE d.dataset_id=?
               ORDER BY r.started_at DESC LIMIT 1""",
            (dataset_id,),
        ).fetchone()
        if previous:
            add_dataset(previous, checked_in_current_run=False)
            continue
        definition = definitions[dataset_id]
        never_checked.append(dataset_id)
        datasets.append(
            {
                "dataset_id": dataset_id,
                "provider": definition.provider,
                "expected_cadence": definition.expected_cadence,
                "expected_latency_days": definition.expected_latency_days,
                "checked_time": None,
                "checked_in_current_run": False,
                "upstream_latest": None,
                "local_latest_before": None,
                "local_latest_after": None,
                "new_records": 0,
                "revised_records": 0,
                "unchanged_records": 0,
                "retry_required_records": 0,
                "backlog_pending_records": 0,
                "backlog_status": None,
                "outputs_recomputed": 0,
                "status": "NOT_CHECKED",
                "freshness_status": "NOT_CHECKED",
                "errors": None,
                "next_action": "check in the next complete daily run",
            }
        )
    datasets.sort(key=lambda item: item["dataset_id"])
    failed = [item for item in datasets if item["freshness_status"] == "FAILED"]
    stale = [item for item in datasets if item["freshness_status"] == "STALE"]
    if run and run["status"] == "FAILED":
        overall = "PIPELINE_FAILED"
    elif not verification.get("valid"):
        overall = "PIPELINE_FAILED"
    elif failed:
        overall = "PARTIAL_FAILURE"
    elif stale:
        overall = "STALE_DATA"
    elif never_checked:
        overall = "STALE_DATA"
    elif any(
        item["freshness_status"] in {"NO_NEW_PUBLICATION", "EXPECTED_PROVIDER_LAG"}
        for item in datasets
    ):
        overall = "HEALTHY_WITH_EXPECTED_SOURCE_LAGS"
    else:
        overall = "HEALTHY"
    return {
        "scope": scope or {"type": "observatory"},
        "generated_at": utc_now(),
        "daily_run_id": daily_run_id,
        "last_daily_run": dict(run) if run else None,
        "daily_run_status": run["status"] if run else None,
        "overall_status": overall,
        "database_update_time": run["completed_at"] if run else None,
        "api_publication_time": run["publication_time"] if run else None,
        "verification": verification,
        "datasets": datasets,
        "stale_datasets": [item["dataset_id"] for item in stale],
        "failed_datasets": [item["dataset_id"] for item in failed],
        "datasets_with_backlog": [
            item["dataset_id"]
            for item in datasets
            if item["backlog_status"] == "BACKLOG_PENDING"
        ],
        "datasets_not_checked": never_checked,
        "datasets_with_no_new_publication": [
            item["dataset_id"]
            for item in datasets
            if item["freshness_status"] == "NO_NEW_PUBLICATION"
        ],
    }


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def _health_stem(report: dict[str, Any]) -> str:
    scope = report.get("scope") or {}
    scope_type = scope.get("type")
    if scope_type == "basin":
        return "latest_basin_update"
    if scope_type == "basin_subset":
        return "latest_basin_subset_update"
    if scope_type == "lake":
        lake_ids = scope.get("lake_ids") or []
        if len(lake_ids) == 1:
            safe_lake_id = str(lake_ids[0]).lower().replace("-", "_")
            if safe_lake_id.replace("_", "").isalnum():
                return f"latest_{safe_lake_id}_update"
    return "latest_daily_update"


def write_health_report(report: dict[str, Any], output_dir: str | Path) -> dict[str, Path]:
    root = Path(output_dir)
    stem = _health_stem(report)
    json_path = root / f"{stem}.json"
    csv_path = root / f"{stem}.csv"
    md_path = root / f"{stem}.md"
    _atomic_write(json_path, json.dumps(report, indent=2, sort_keys=True, default=str) + "\n")

    columns = [
        "dataset_id",
        "provider",
        "checked_time",
        "upstream_latest",
        "local_latest_before",
        "local_latest_after",
        "new_records",
        "revised_records",
        "unchanged_records",
        "retry_required_records",
        "backlog_pending_records",
        "backlog_status",
        "outputs_recomputed",
        "freshness_status",
        "errors",
        "next_action",
    ]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(report["datasets"])
    _atomic_write(csv_path, buffer.getvalue())

    lines = [
        f"# INWO {str((report.get('scope') or {}).get('type') or 'observatory')} data health",
        "",
        f"- Run: `{report['daily_run_id']}`",
        f"- Run status: `{report['daily_run_status']}`",
        f"- Overall data health: `{report['overall_status']}`",
        f"- Generated: `{report['generated_at']}`",
        "",
        "| Dataset | Upstream latest | Local latest | New | Revised | Backlog | Recomputed | Freshness | Error |",
        "|---|---|---|---:|---:|---:|---:|---|---|",
    ]
    for item in report["datasets"]:
        error = (item["errors"] or "").replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {item['dataset_id']} | {item['upstream_latest'] or ''} | "
            f"{item['local_latest_after'] or item['local_latest_before'] or ''} | "
            f"{item['new_records']} | {item['revised_records']} | "
            f"{item['backlog_pending_records']} | {item['outputs_recomputed']} | "
            f"{item['freshness_status']} | {error} |"
        )
    _atomic_write(md_path, "\n".join(lines) + "\n")
    return {"json": json_path, "csv": csv_path, "markdown": md_path}
