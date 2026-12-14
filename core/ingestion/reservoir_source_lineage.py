"""Canonical provider lineage shared by DAHITI, ATL13, and SWOT collectors."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Iterable, Mapping


@dataclass(frozen=True)
class ReservoirSourceIdentity:
    source_family: str
    provider: str
    collection_product_id: str
    provider_record_id: str
    acquisition_time: str
    provider_version: str
    content_checksum: str
    reservoir_id: str

    @property
    def logical_key(self) -> tuple[str, str, str, str]:
        return (
            self.reservoir_id,
            self.provider,
            self.collection_product_id,
            self.provider_record_id,
        )

    @property
    def source_hash(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class LineageMatch:
    identity: ReservoirSourceIdentity
    classification: str
    matched_source_hash: str | None = None
    reason: str | None = None


LINEAGE_INDEPENDENCE_STATES = {
    "INDEPENDENCE_CONFIRMED",
    "PARTIALLY_SHARED_LINEAGE",
    "SHARED_SOURCE_LINEAGE",
    "LINEAGE_UNKNOWN",
}


def _tokens(value: object) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except (json.JSONDecodeError, TypeError):
            decoded = value.replace(";", ",").split(",")
        value = decoded
    if not isinstance(value, (list, tuple, set)):
        value = [value]
    return {str(item).strip().upper() for item in value if str(item).strip()}


def assess_lineage_independence(source_a: Mapping[str, object], source_b: Mapping[str, object]) -> str:
    """Classify mission/pass overlap without assuming missing lineage is independent."""
    missions_a = _tokens(source_a.get("contributing_missions") or source_a.get("mission"))
    missions_b = _tokens(source_b.get("contributing_missions") or source_b.get("mission"))
    if not missions_a or not missions_b:
        return "LINEAGE_UNKNOWN"
    shared_missions = missions_a & missions_b
    if not shared_missions:
        return "INDEPENDENCE_CONFIRMED"
    passes_a = _tokens(source_a.get("contributing_track_or_pass") or source_a.get("track_or_pass"))
    passes_b = _tokens(source_b.get("contributing_track_or_pass") or source_b.get("track_or_pass"))
    if passes_a and passes_b and passes_a & passes_b:
        return "SHARED_SOURCE_LINEAGE"
    if missions_a == missions_b and len(missions_a) == 1 and not passes_a and not passes_b:
        return "SHARED_SOURCE_LINEAGE"
    return "PARTIALLY_SHARED_LINEAGE"


def classify_lineage(
    identities: Iterable[ReservoirSourceIdentity],
    current: Mapping[tuple[str, str, str, str], ReservoirSourceIdentity],
    *,
    failed_hashes: set[str] | None = None,
) -> list[LineageMatch]:
    """Classify source changes without confusing processing changes with revisions."""
    failed_hashes = failed_hashes or set()
    seen: dict[str, ReservoirSourceIdentity] = {}
    matches: list[LineageMatch] = []
    for identity in sorted(
        identities,
        key=lambda item: (item.logical_key, item.provider_version, item.source_hash),
    ):
        prior_same_hash = seen.get(identity.source_hash)
        if prior_same_hash is not None:
            matches.append(
                LineageMatch(
                    identity,
                    "UNCHANGED",
                    matched_source_hash=identity.source_hash,
                    reason="DUPLICATE_SOURCE_LINEAGE_IN_DISCOVERY_BATCH",
                )
            )
            continue
        seen[identity.source_hash] = identity
        previous = current.get(identity.logical_key)
        if identity.source_hash in failed_hashes:
            classification = "RETRY_REQUIRED"
            reason = "SAME_SOURCE_IDENTITY_PREVIOUSLY_FAILED"
        elif previous is None:
            classification = "NEW"
            reason = "NO_LOCAL_PROVIDER_IDENTITY"
        elif previous.source_hash == identity.source_hash:
            classification = "UNCHANGED"
            reason = "EXACT_PROVIDER_IDENTITY_AND_CONTENT_MATCH"
        elif previous.provider_version != identity.provider_version:
            classification = "REVISED"
            reason = "PROVIDER_VERSION_CHANGED"
        elif previous.content_checksum != identity.content_checksum:
            classification = "REVISED"
            reason = "PROVIDER_CONTENT_CHANGED_WITHOUT_VERSION_CHANGE"
        else:
            # Acquisition formatting or another provider identity component
            # changed. This is still provider lineage, not processing metadata.
            classification = "REVISED"
            reason = "PROVIDER_SOURCE_IDENTITY_CHANGED"
        matches.append(
            LineageMatch(
                identity,
                classification,
                matched_source_hash=previous.source_hash if previous else None,
                reason=reason,
            )
        )
    return matches
