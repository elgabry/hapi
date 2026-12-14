"""Operational controller for the scoped Lake Manzala systemd cycle."""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from core.lakes.config import load_lakes
from core.update.notifications import FailureNotification, notify_failure

PRODUCTION_ARGUMENTS = ("scripts/update_inwo_daily.py", "--run", "--lake", "manzala")
VERIFY_ARGUMENTS = ("scripts/update_inwo_daily.py", "--verify", "--lake", "manzala")
SUCCESS_STATUSES = {"SUCCESS", "SUCCESS_WITH_WARNINGS"}
DEFAULT_RETRY_DELAYS_SECONDS = (15 * 60, 60 * 60)

_NON_RETRYABLE_PATTERNS = (
    r"AMBIGUOUS_VALID_ZERO_NODATA_COLLISION",
    r"boundary checksum",
    r"geometry checksum",
    r"raster .*valid",
    r"scientific[-_ ]contract",
    r"schema.*(?:mismatch|invalid|migration)",
    r"provenance",
    r"foreign key",
    r"configuration",
    r"DRIVE_REAUTHENTICATION_REQUIRED",
    r"SOURCE_SCHEMA_CHANGED",
)
_RETRYABLE_PATTERNS = (
    r"temporary failure in name resolution",
    r"name or service not known",
    r"connection (?:reset|refused|aborted|timed out)",
    r"network is unreachable",
    r"timed? ?out",
    r"too many requests",
    r"(?:http|status(?: code)?)\s*(?:429|500|502|503|504)\b",
    r"\b(?:429|500|502|503|504)\b.*(?:google|drive|earth engine|server|service)",
    r"service unavailable",
    r"bad gateway",
    r"gateway timeout",
    r"temporar(?:y|ily) unavailable",
    r"oauth2\.googleapis\.com.*(?:connection|timeout|unavailable)",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically replace a machine-readable status document."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(dict(payload), indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class SchedulerPaths:
    root: Path
    python: Path
    database: Path
    lakes_config: Path
    status: Path
    log_path: Path

    @classmethod
    def production(cls, *, log_path: Path) -> SchedulerPaths:
        root = Path("/home/elgabry/software/GERD2")
        return cls(
            root=root,
            python=root / ".venv" / "bin" / "python",
            database=root / "data" / "inwo_observatory.sqlite",
            lakes_config=root / "config" / "northern_lakes.yaml",
            status=root / "outputs" / "data_health" / "manzala_scheduler_status.json",
            log_path=log_path,
        )


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    output: str
    document: dict[str, Any] | None


@dataclass(frozen=True)
class PreflightResult:
    status: str
    error: str | None = None


def extract_json_document(output: str) -> dict[str, Any] | None:
    """Return the last complete JSON object in command output."""
    stripped = output.strip()
    if not stripped:
        return None
    try:
        value = json.loads(stripped)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    candidates: list[dict[str, Any]] = []
    for match in re.finditer(r"\{", output):
        try:
            value, _ = decoder.raw_decode(output[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            candidates.append(value)
    return candidates[-1] if candidates else None


def run_command(
    command: Sequence[str],
    *,
    cwd: Path,
    environment: Mapping[str, str],
) -> CommandResult:
    """Stream a child command to journald/log capture while retaining its JSON result."""
    process = subprocess.Popen(
        list(command),
        cwd=cwd,
        env=dict(environment),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    collected: list[str] = []
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="", flush=True)
        collected.append(line)
    returncode = process.wait()
    output = "".join(collected)
    return CommandResult(returncode, output, extract_json_document(output))


def validate_preflight(paths: SchedulerPaths, environment: Mapping[str, str]) -> PreflightResult:
    """Validate local prerequisites and the production activation gate."""
    if not paths.root.is_dir():
        return PreflightResult("MANUAL_INTERVENTION_REQUIRED", f"repository missing: {paths.root}")
    if not paths.python.is_file():
        return PreflightResult("MANUAL_INTERVENTION_REQUIRED", f"virtualenv Python missing: {paths.python}")
    if not paths.database.is_file():
        return PreflightResult("MANUAL_INTERVENTION_REQUIRED", f"database missing: {paths.database}")
    try:
        lakes = load_lakes(paths.lakes_config, root=paths.root)
        lake = next(item for item in lakes if item.lake_id == "manzala")
    except (OSError, StopIteration, ValueError) as exc:
        return PreflightResult("MANUAL_INTERVENTION_REQUIRED", f"lake configuration invalid: {exc}")
    activation = lake.update.get("production_activation") or {}
    status = activation.get("status", lake.update.get("production_activation_status"))
    if status != "DAILY_INCREMENTAL_ENABLED":
        return PreflightResult("SKIPPED_PRODUCTION_DISABLED")
    if not lake.daily_processing_enabled:
        return PreflightResult(
            "MANUAL_INTERVENTION_REQUIRED",
            "Manzala activation is enabled but the daily scientific readiness gate is false",
        )
    if environment.get("GEE_PROJECT_ID") != "gerd-498707":
        return PreflightResult("MANUAL_INTERVENTION_REQUIRED", "GEE_PROJECT_ID is not gerd-498707")
    for name in ("INWO_DRIVE_CLIENT_SECRET", "INWO_DRIVE_TOKEN"):
        value = environment.get(name)
        if not value:
            return PreflightResult("MANUAL_INTERVENTION_REQUIRED", f"{name} is not configured")
        credential_path = Path(value)
        if not credential_path.is_file():
            return PreflightResult("MANUAL_INTERVENTION_REQUIRED", f"configured {name} path does not exist")
        if not os.access(credential_path, os.R_OK):
            return PreflightResult("MANUAL_INTERVENTION_REQUIRED", f"configured {name} path is not readable")
    return PreflightResult("READY")


def classify_failure(text: str) -> str:
    """Classify a scheduler failure without overriding scientific error semantics."""
    for pattern in _NON_RETRYABLE_PATTERNS:
        if re.search(pattern, text, flags=re.IGNORECASE):
            return "MANUAL_INTERVENTION_REQUIRED"
    for pattern in _RETRYABLE_PATTERNS:
        if re.search(pattern, text, flags=re.IGNORECASE):
            return "RETRYABLE"
    return "MANUAL_INTERVENTION_REQUIRED"


def verification_is_valid(document: Mapping[str, Any] | None) -> bool:
    """Apply the complete post-run database verification gate."""
    if not document or document.get("valid") is not True:
        return False
    return bool(
        document.get("integrity_check") == "ok"
        and document.get("quick_check") == "ok"
        and document.get("foreign_key_errors") == []
        and document.get("pending_migrations") == []
        and document.get("production_schema_version") == document.get("target_schema_version")
    )


def retain_scheduler_logs(log_dir: Path, *, keep_minimum: int = 30, retention_days: int = 90) -> list[Path]:
    """Delete only old scheduler logs while always preserving the newest minimum."""
    if not log_dir.is_dir():
        return []
    logs = sorted(
        log_dir.glob("manzala_daily_*.log"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    protected = set(logs[:keep_minimum])
    cutoff = time.time() - retention_days * 24 * 60 * 60
    removed = []
    for path in logs[keep_minimum:]:
        if path not in protected and path.stat().st_mtime < cutoff:
            path.unlink()
            removed.append(path)
    return removed


def _retry_delays(environment: Mapping[str, str]) -> tuple[int, ...]:
    configured = environment.get("INWO_MANZALA_RETRY_DELAYS_SECONDS")
    if not configured:
        return DEFAULT_RETRY_DELAYS_SECONDS
    try:
        values = tuple(int(value.strip()) for value in configured.split(","))
    except ValueError as exc:
        raise ValueError("INWO_MANZALA_RETRY_DELAYS_SECONDS must contain integers") from exc
    if len(values) != 2 or any(value < 0 for value in values):
        raise ValueError("INWO_MANZALA_RETRY_DELAYS_SECONDS must contain two nonnegative delays")
    return values


def _status_base(paths: SchedulerPaths, *, started_at: str, started_clock: float) -> dict[str, Any]:
    return {
        "scheduler": "systemd",
        "scope": "manzala",
        "started_at": started_at,
        "completed_at": None,
        "duration_seconds": round(max(0.0, time.monotonic() - started_clock), 3),
        "attempt": 0,
        "run_status": "RUNNING",
        "daily_run_id": None,
        "verification_valid": None,
        "exit_code": None,
        "log_path": str(paths.log_path),
        "next_action": "wait for the current scoped production cycle",
    }


def _finish_status(
    paths: SchedulerPaths,
    status: dict[str, Any],
    *,
    started_clock: float,
    run_status: str,
    exit_code: int,
    next_action: str,
) -> int:
    status.update(
        completed_at=utc_now(),
        duration_seconds=round(max(0.0, time.monotonic() - started_clock), 3),
        run_status=run_status,
        exit_code=exit_code,
        next_action=next_action,
    )
    atomic_write_json(paths.status, status)
    retain_scheduler_logs(paths.log_path.parent)
    return exit_code


def run_scheduler_cycle(
    paths: SchedulerPaths,
    *,
    environment: Mapping[str, str] | None = None,
    command_runner: Callable[..., CommandResult] = run_command,
    sleeper: Callable[[float], None] = time.sleep,
) -> int:
    """Run one bounded Manzala-only production and verification cycle."""
    env = dict(os.environ if environment is None else environment)
    env["INWO_SCHEDULER"] = "systemd"
    started_clock = time.monotonic()
    status = _status_base(paths, started_at=utc_now(), started_clock=started_clock)
    atomic_write_json(paths.status, status)

    preflight = validate_preflight(paths, env)
    if preflight.status == "SKIPPED_PRODUCTION_DISABLED":
        return _finish_status(
            paths,
            status,
            started_clock=started_clock,
            run_status=preflight.status,
            exit_code=0,
            next_action="production remains disabled; no scientific processing executed",
        )
    if preflight.status != "READY":
        status["error"] = preflight.error
        notify_failure(FailureNotification(
            severity="ERROR",
            daily_run_id=None,
            dataset_id="lake_manzala",
            status=preflight.status,
            error=preflight.error or "preflight failed",
            log_path=str(paths.log_path),
            next_action="correct local configuration before the next scheduled cycle",
        ))
        return _finish_status(
            paths,
            status,
            started_clock=started_clock,
            run_status=preflight.status,
            exit_code=2,
            next_action="manual configuration correction required",
        )

    command = (str(paths.python), *PRODUCTION_ARGUMENTS)
    delays = _retry_delays(env)
    process_result: CommandResult | None = None
    for attempt in range(1, 4):
        status.update(attempt=attempt, run_status="RUNNING")
        atomic_write_json(paths.status, status)
        process_result = command_runner(command, cwd=paths.root, environment=env)
        document = process_result.document or {}
        status["daily_run_id"] = document.get("daily_run_id")
        process_status = str(document.get("status") or "")
        if process_result.returncode == 0 and process_status in SUCCESS_STATUSES:
            status["production_status"] = process_status
            status["overall_status"] = (document.get("health") or {}).get("overall_status")
            status["publication_status"] = (document.get("publication") or {}).get("publication_status")
            status["records_inserted"] = sum(int(item.get("inserted") or 0) for item in document.get("datasets", []))
            status["records_revised"] = sum(int(item.get("revised") or 0) for item in document.get("datasets", []))
            status["products_recomputed"] = sum(
                int(item.get("outputs_recomputed") or 0) for item in document.get("datasets", [])
            )
            break
        failure_text = f"{process_result.output}\n{json.dumps(document, default=str)}"
        failure_class = classify_failure(failure_text)
        status.update(
            run_status=failure_class,
            last_error=(document.get("error") or process_result.output[-4000:]).strip(),
        )
        atomic_write_json(paths.status, status)
        if failure_class != "RETRYABLE" or attempt == 3:
            final_status = "MANUAL_INTERVENTION_REQUIRED" if failure_class != "RETRYABLE" else "FAILED"
            notify_failure(FailureNotification(
                severity="ERROR",
                daily_run_id=status.get("daily_run_id"),
                dataset_id="lake_manzala",
                status=final_status,
                error=str(status.get("last_error") or "daily processing failed"),
                log_path=str(paths.log_path),
                next_action="inspect the scheduler log; do not execute historical backlog",
            ))
            return _finish_status(
                paths,
                status,
                started_clock=started_clock,
                run_status=final_status,
                exit_code=2,
                next_action="manual review required; historical backlog remains isolated",
            )
        status.update(
            run_status="RETRY_WAIT",
            next_action=f"retry attempt {attempt + 1} after {delays[attempt - 1]} seconds",
        )
        atomic_write_json(paths.status, status)
        sleeper(delays[attempt - 1])
    else:  # pragma: no cover - bounded loop always returns or breaks
        raise AssertionError("unreachable retry state")

    verify_command = (str(paths.python), *VERIFY_ARGUMENTS)
    verification = command_runner(verify_command, cwd=paths.root, environment=env)
    status["verification_valid"] = verification_is_valid(verification.document)
    if verification.returncode != 0 or not status["verification_valid"]:
        status["verification"] = verification.document
        notify_failure(FailureNotification(
            severity="CRITICAL",
            daily_run_id=status.get("daily_run_id"),
            dataset_id="lake_manzala",
            status="POST_RUN_VERIFICATION_FAILED",
            error=verification.output[-4000:] or "post-run verification failed",
            log_path=str(paths.log_path),
            next_action="disable the timer and inspect database verification; do not restore unless corrupted",
        ))
        return _finish_status(
            paths,
            status,
            started_clock=started_clock,
            run_status="POST_RUN_VERIFICATION_FAILED",
            exit_code=2,
            next_action="manual database verification required before another run",
        )
    return _finish_status(
        paths,
        status,
        started_clock=started_clock,
        run_status=str(status.get("production_status") or "SUCCESS"),
        exit_code=0,
        next_action="wait for the next systemd timer cycle",
    )
