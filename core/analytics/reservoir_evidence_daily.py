"""Failure-isolated daily evidence harvesting for Basin Kinematics V2.

Provider-specific download jobs remain responsible for network I/O.  Adapters
here translate their governed local outputs into the common evidence contract;
one adapter failure cannot roll back evidence from another source family.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from typing import Protocol, Sequence

from core.analytics.reservoir_state_v2 import (
    EvidenceCandidate,
    constraints_from_config,
    evaluate_candidate,
    insert_evidence,
    read_curve,
    utc_now,
)


class EvidenceAdapter(Protocol):
    source_name: str
    source_family: str

    def discover(self, conn: sqlite3.Connection, reservoir_id: str) -> Sequence[EvidenceCandidate]: ...


@dataclass(frozen=True)
class HarvestSourceResult:
    reservoir_id: str
    source_name: str
    source_family: str
    discovered: int = 0
    inserted: int = 0
    unchanged: int = 0
    rejected: int = 0
    status: str = "COMPLETED"
    error: str | None = None


@dataclass(frozen=True)
class HarvestReport:
    started_at: str
    completed_at: str
    sources: tuple[HarvestSourceResult, ...] = field(default_factory=tuple)

    @property
    def status(self) -> str:
        failures = sum(item.status == "FAILED" for item in self.sources)
        return "SUCCESS" if failures == 0 else "PARTIAL_FAILURE"


class AltimetryLedgerAdapter:
    """Translate already-ingested DAHITI/Hydroweb observations into V2 evidence."""

    def __init__(self, provider: str, source_name: str, source_family: str = "REFERENCE_ALTIMETRY"):
        self.provider = provider
        self.source_name = source_name
        self.source_family = source_family

    def discover(self, conn: sqlite3.Connection, reservoir_id: str) -> Sequence[EvidenceCandidate]:
        rows = conn.execute(
            """SELECT v.*,s.vertical_ref AS provider_vertical_reference,
                      s.datum_offset_m AS configured_datum_offset_m
               FROM altimetry_observation_version v
               JOIN insitu_stations s ON s.id=v.station_id
               WHERE v.reservoir_id=? AND v.provider=? AND v.is_current=1
               ORDER BY v.observation_date""",
            (reservoir_id, self.provider),
        ).fetchall()
        # Config-bound fields are completed by harvest_evidence.  The adapter
        # does not invent or infer a vertical datum from provider text.
        return [
            EvidenceCandidate(
                reservoir_id=reservoir_id,
                source_family=self.source_family,
                source_name=self.source_name,
                source_role="delayed_validation",
                source_record_id=str(row["provider_record_id"]),
                provider_version=str(row["source_version"]),
                acquisition_time=str(row["observation_date"]),
                processing_time=str(row["created_at"]),
                processing_version="basin-kinematics-v2.0.0-controlled-pilot",
                constraint_version="CONFIG_REQUIRED",
                source_hash=str(row["record_hash"]),
                level_m=float(row["level_m"]),
                level_uncertainty_m=row["uncertainty_m"],
                vertical_datum=row["provider_vertical_reference"],
                metadata={
                    "station_id": row["station_id"],
                    "provider": self.provider,
                    "provider_vertical_reference": row["provider_vertical_reference"],
                    "configured_datum_offset_m": row["configured_datum_offset_m"],
                    "datum_validation_status": "REFERENCE_PENDING_DATUM_VALIDATION",
                },
            )
            for row in rows
        ]


def harvest_evidence(
    conn: sqlite3.Connection,
    *,
    config: dict,
    reservoir_ids: Sequence[str],
    adapters: Sequence[EvidenceAdapter],
) -> HarvestReport:
    """Harvest all sources with savepoint-level failure isolation."""
    started = utc_now()
    results: list[HarvestSourceResult] = []
    for reservoir_id in reservoir_ids:
        item = config["reservoirs"][reservoir_id]
        constraints = constraints_from_config(config, reservoir_id)
        curve = read_curve(conn, reservoir_id, item["hypsometry_version"])
        for index, adapter in enumerate(adapters):
            savepoint = f"reservoir_evidence_{index}"
            conn.execute(f"SAVEPOINT {savepoint}")
            try:
                discovered = list(adapter.discover(conn, reservoir_id))
                inserted = unchanged = rejected = 0
                for raw in discovered:
                    candidate = EvidenceCandidate(
                        **{
                            **raw.__dict__,
                            "constraint_version": item["constraint_version"],
                            # A provider datum may never be promoted to the target
                            # datum merely because configuration has a target label.
                            "vertical_datum": raw.vertical_datum,
                            "hypsometry_version": raw.hypsometry_version or item["hypsometry_version"],
                            "calibration_version": raw.calibration_version or item["calibration_version"],
                        }
                    )
                    qc = evaluate_candidate(
                        candidate,
                        constraints,
                        curve=curve if candidate.area_km2 is not None else None,
                    )
                    _, created = insert_evidence(conn, candidate, qc, eligible_override=False)
                    inserted += int(created)
                    unchanged += int(not created)
                    rejected += int(qc.qc_state not in {"PASS", "SOFT_PLAUSIBILITY_WARNING"})
                conn.execute(f"RELEASE SAVEPOINT {savepoint}")
                results.append(
                    HarvestSourceResult(
                        reservoir_id,
                        adapter.source_name,
                        adapter.source_family,
                        len(discovered),
                        inserted,
                        unchanged,
                        rejected,
                    )
                )
            except Exception as exc:
                conn.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
                conn.execute(f"RELEASE SAVEPOINT {savepoint}")
                results.append(
                    HarvestSourceResult(
                        reservoir_id,
                        adapter.source_name,
                        adapter.source_family,
                        status="FAILED",
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
    return HarvestReport(started, utc_now(), tuple(results))
