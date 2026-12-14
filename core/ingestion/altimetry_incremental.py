"""Version-aware, append-only altimetry ingestion for daily production."""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable

DATASET_ID = "altimetry_water_level"
PROCESSING_VERSION = "inwo-altimetry-incremental-1.0.0"


@dataclass(frozen=True)
class AltimetryRecord:
    station_id: str
    reservoir_id: str
    observation_date: str
    level_m: float
    uncertainty_m: float | None
    provider: str
    provider_record_id: str
    provider_version: str

    @property
    def record_hash(self) -> str:
        payload = {
            "station_id": self.station_id,
            "reservoir_id": self.reservoir_id,
            "observation_date": self.observation_date,
            "level_m": round(self.level_m, 9),
            "uncertainty_m": (
                round(self.uncertainty_m, 9) if self.uncertainty_m is not None else None
            ),
            "provider": self.provider,
            "provider_record_id": self.provider_record_id,
            "provider_version": self.provider_version,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @property
    def source_version(self) -> str:
        # DAHITI does not expose a per-row revision number. The normalized row
        # hash therefore becomes the immutable release suffix.
        return f"{self.provider_version}:{self.record_hash[:16]}"

    @property
    def logical_source_identity(self) -> tuple[str, str, str, str]:
        """Stable provider lineage, independent of ingestion/processing metadata."""
        return (
            self.reservoir_id,
            self.provider,
            self.provider_record_id,
            self.observation_date,
        )

    @property
    def month(self) -> str:
        return self.observation_date[:7]


def normalize_timestamp(value) -> str:
    """Normalize provider timestamps to second-resolution ISO without inventing time."""
    if hasattr(value, "to_pydatetime"):
        value = value.to_pydatetime()
    if isinstance(value, datetime):
        if value.tzinfo is not None:
            value = value.astimezone(timezone.utc).replace(tzinfo=None)
        return value.replace(microsecond=0).isoformat(timespec="seconds")
    text = str(value).strip().replace(" ", "T")
    parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
    return parsed.replace(microsecond=0).isoformat(timespec="seconds")


def validate_record(conn: sqlite3.Connection, record: AltimetryRecord) -> None:
    if not math.isfinite(record.level_m):
        raise ValueError(f"{record.station_id} {record.observation_date}: non-finite level")
    if record.uncertainty_m is not None and (
        not math.isfinite(record.uncertainty_m) or record.uncertainty_m < 0
    ):
        raise ValueError(
            f"{record.station_id} {record.observation_date}: invalid uncertainty"
        )
    station = conn.execute(
        "SELECT reservoir_id,status FROM insitu_stations WHERE id=?", (record.station_id,)
    ).fetchone()
    if station is None:
        raise ValueError(f"unknown configured station {record.station_id}")
    if station[0] != record.reservoir_id:
        raise ValueError(
            f"station {record.station_id} belongs to {station[0]}, not {record.reservoir_id}"
        )
    if station[1] != "verified":
        raise ValueError(f"station {record.station_id} is not verified")
    curve_range = conn.execute(
        "SELECT MIN(level_m),MAX(level_m) FROM hypsometry_curve WHERE reservoir_id=?",
        (record.reservoir_id,),
    ).fetchone()
    if curve_range and curve_range[0] is not None:
        low, high = float(curve_range[0]) - 100.0, float(curve_range[1]) + 100.0
        if not low <= record.level_m <= high:
            raise ValueError(
                f"{record.station_id} {record.observation_date}: level "
                f"{record.level_m} outside conservative [{low},{high}] m validation range"
            )


def classify_records(
    conn: sqlite3.Connection, records: Iterable[AltimetryRecord]
) -> tuple[list[AltimetryRecord], list[AltimetryRecord], int]:
    new: list[AltimetryRecord] = []
    revised: list[AltimetryRecord] = []
    unchanged = 0
    for record in records:
        validate_record(conn, record)
        current = conn.execute(
            """SELECT record_hash,source_version,level_m,uncertainty_m,provider
               FROM altimetry_observation_version
               WHERE station_id=? AND observation_date=? AND is_current=1""",
            (record.station_id, record.observation_date),
        ).fetchone()
        if current is None:
            new.append(record)
        elif current[0] == record.record_hash or (
            current[1] == "legacy-v1"
            and math.isclose(float(current[2]), record.level_m, rel_tol=0.0, abs_tol=1e-9)
            and (
                (current[3] is None and record.uncertainty_m is None)
                or (
                    current[3] is not None
                    and record.uncertainty_m is not None
                    and math.isclose(
                        float(current[3]), record.uncertainty_m, rel_tol=0.0, abs_tol=1e-9
                    )
                )
            )
            and current[4] == record.provider
        ):
            unchanged += 1
        else:
            revised.append(record)
    return new, revised, unchanged


def latest_local(conn: sqlite3.Connection, station_ids: Iterable[str] | None = None) -> str | None:
    station_ids = tuple(station_ids or ())
    query = "SELECT MAX(observation_date) FROM altimetry_observation_version WHERE is_current=1"
    params: tuple = ()
    if station_ids:
        query += f" AND station_id IN ({','.join('?' for _ in station_ids)})"
        params = station_ids
    return conn.execute(query, params).fetchone()[0]


def _create_lineage(
    conn: sqlite3.Connection,
    *,
    daily_run_id: str,
    records: list[AltimetryRecord],
    git_commit: str,
) -> tuple[str, int]:
    hashes = sorted(record.record_hash for record in records)
    checksum = hashlib.sha256("".join(hashes).encode("ascii")).hexdigest()
    provider_set = sorted({record.provider for record in records})
    provider = "/".join(provider_set)
    dataset_version = "/".join(sorted({record.provider_version for record in records}))
    # param_hash scopes idempotency to THIS daily run (daily_run_id is part of
    # the hash). It must NOT be purely content-derived: a provider REVERSION
    # legitimately reproduces an earlier batch's exact content (e.g. one pass
    # reverted to a previously published value), and a content-only hash would
    # then collide with that earlier run's row on the table-wide
    # ux_run_idempotent(dataset_id,dataset_version,param_hash) index, aborting
    # the whole batch. Two ingest events with identical content are still two
    # distinct ledger entries; re-running the SAME daily run stays idempotent
    # because daily_run_id (and so run_id) is identical.
    param_hash = hashlib.sha256(
        f"{dataset_version}|{PROCESSING_VERSION}|{daily_run_id}|{checksum}".encode("utf-8")
    ).hexdigest()
    run_id = f"altimetry:{daily_run_id}:{param_hash[:12]}"
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    # Explicit select-then-write instead of ON CONFLICT: a resumed run violates
    # BOTH the run_id primary key and ux_run_idempotent on the same row, and an
    # upsert clause can only target one of them.
    existing_run = conn.execute(
        "SELECT run_id FROM ingestion_run WHERE run_id=?", (run_id,)
    ).fetchone()
    if existing_run:
        conn.execute(
            "UPDATE ingestion_run SET status='completed',finished_at=?,n_written=? "
            "WHERE run_id=?",
            (now, len(records), run_id),
        )
    else:
        conn.execute(
            """INSERT INTO ingestion_run(
                   run_id,dataset_id,dataset_version,processing_version,param_hash,status,
                   attempt,started_at,finished_at,git_commit,n_expected,n_written)
               VALUES(?,?,?,?,?,'completed',1,?,?,?,?,?)""",
            (
                run_id,
                DATASET_ID,
                dataset_version,
                PROCESSING_VERSION,
                param_hash,
                now,
                now,
                git_commit,
                len(records),
                len(records),
            ),
        )
    months = {record.month for record in records}
    current_month = datetime.now(timezone.utc).strftime("%Y-%m")
    revision_state = "preliminary" if current_month in months else "final"
    cursor = conn.execute(
        """INSERT INTO dataset_lineage(
               dataset_id,dataset_version,provider,variable,unit,time_start,time_end,
               spatial_support,source_class,processing_method,processing_version,
               baseline_period,quality_flags,coverage,uncertainty,revision_state,
               ingestion_run_id,checksum,git_commit,superseded_by)
           VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,NULL)""",
        (
            DATASET_ID,
            dataset_version,
            provider,
            "water_level",
            "m",
            min(record.observation_date for record in records),
            max(record.observation_date for record in records),
            "point",
            "SATELLITE_RETRIEVAL",
            "provider water-level rows; normalized timestamps; no interpolation",
            PROCESSING_VERSION,
            None,
            json.dumps(
                {
                    "gap_filled": False,
                    "interpolated": False,
                    "stations": sorted({record.station_id for record in records}),
                },
                sort_keys=True,
            ),
            1.0,
            None,
            revision_state,
            run_id,
            checksum,
            git_commit,
        ),
    )
    return run_id, int(cursor.lastrowid)


def ingest_records(
    conn: sqlite3.Connection,
    records: Iterable[AltimetryRecord],
    *,
    daily_run_id: str,
    git_commit: str,
) -> dict:
    """Insert/revise rows atomically; preserve the compatibility active table."""
    ordered = sorted(
        records, key=lambda row: (row.station_id, row.observation_date, row.record_hash)
    )
    # Collapse identical provider rows within one batch (same station, date and
    # value-hash = the same observation delivered twice, e.g. a duplicated row
    # in a provider export). Without this, the second copy would supersede the
    # first and re-insert itself, inflating counts and tangling the chain.
    deduped: list[AltimetryRecord] = []
    seen_keys: set[tuple[str, str, str]] = set()
    for row in ordered:
        key = (row.station_id, row.observation_date, row.record_hash)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped.append(row)
    ordered = deduped
    new, revised, unchanged = classify_records(conn, ordered)
    changed = [*new, *revised]
    if not changed:
        return {
            "inserted": 0,
            "revised": 0,
            "unchanged": unchanged,
            "affected_periods": {},
            "latest": latest_local(conn, {row.station_id for row in ordered}),
        }

    ingestion_run_id, lineage_id = _create_lineage(
        conn, daily_run_id=daily_run_id, records=changed, git_commit=git_commit
    )
    affected: dict[str, set[str]] = {}
    current_month = datetime.now(timezone.utc).strftime("%Y-%m")
    revised_keys = {(row.station_id, row.observation_date) for row in revised}
    for record in changed:
        previous = conn.execute(
            """SELECT observation_id FROM altimetry_observation_version
               WHERE station_id=? AND observation_date=? AND is_current=1""",
            (record.station_id, record.observation_date),
        ).fetchone()
        if previous:
            conn.execute(
                """UPDATE altimetry_observation_version
                   SET is_current=0,revision_state='superseded'
                   WHERE observation_id=?""",
                (previous[0],),
            )
        state = "preliminary" if record.month == current_month else "final"
        # DAHITI reprocessing sometimes REVERTS an observation to a value it
        # published before: the normalized row reproduces an identical value
        # hash, so the value-derived source_version collides with an existing
        # (usually superseded) version row. The ledger stays APPEND-ONLY -- a
        # re-publication is a distinct revision event with its own row, run and
        # lineage (re-using the old row would cycle the supersedes chain and
        # falsify provenance) -- so the re-release gets an ordinal suffix
        # '<base>#n' on source_version to satisfy
        # UNIQUE(station_id,observation_date,source_version). record_hash keeps
        # the pure value hash, so classification and comparisons are unaffected.
        prior_releases = conn.execute(
            """SELECT COUNT(*) FROM altimetry_observation_version
               WHERE station_id=? AND observation_date=?
               AND (source_version=? OR source_version LIKE ?)""",
            (
                record.station_id,
                record.observation_date,
                record.source_version,
                f"{record.source_version}#%",
            ),
        ).fetchone()[0]
        source_version = (
            record.source_version
            if prior_releases == 0
            else f"{record.source_version}#{prior_releases + 1}"
        )
        conn.execute(
            """INSERT INTO altimetry_observation_version(
                   station_id,reservoir_id,observation_date,level_m,uncertainty_m,
                   provider,provider_record_id,source_version,record_hash,
                   revision_state,is_current,ingestion_run_id,daily_run_id,lineage_id,
                   supersedes_id)
               VALUES(?,?,?,?,?,?,?,?,?,?,1,?,?,?,?)""",
            (
                record.station_id,
                record.reservoir_id,
                record.observation_date,
                record.level_m,
                record.uncertainty_m,
                record.provider,
                record.provider_record_id,
                source_version,
                record.record_hash,
                state,
                ingestion_run_id,
                daily_run_id,
                lineage_id,
                previous[0] if previous else None,
            ),
        )
        conn.execute(
            """INSERT INTO altimetry_readings(
                   station_id,reservoir_id,date,level_m,uncertainty_m,source)
               VALUES(?,?,?,?,?,?)
               ON CONFLICT(station_id,date) DO UPDATE SET
                   reservoir_id=excluded.reservoir_id,level_m=excluded.level_m,
                   uncertainty_m=excluded.uncertainty_m,source=excluded.source""",
            (
                record.station_id,
                record.reservoir_id,
                record.observation_date,
                record.level_m,
                record.uncertainty_m,
                record.provider,
            ),
        )
        affected.setdefault(record.reservoir_id, set()).add(record.month)

    return {
        "inserted": len(new),
        "revised": len(revised_keys),
        "unchanged": unchanged,
        "affected_periods": affected,
        "latest": latest_local(conn, {row.station_id for row in ordered}),
    }
