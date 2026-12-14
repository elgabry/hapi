"""Scientific governance primitives for reservoir evidence.

This module makes vertical-datum and operating-phase decisions explicit.  It
does not perform geodetic transformations and never treats a zero offset as an
approved transformation without a versioned registry entry.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import yaml


class GovernanceError(ValueError):
    """Raised when a governance registry or requested decision is invalid."""


@dataclass(frozen=True)
class DatumAudit:
    source_datum_id: str
    target_datum_id: str
    compatible: bool
    eligible_for_verification: bool
    status: str
    transformation_id: str | None = None
    offset_m: float | None = None
    uncertainty_m: float | None = None
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class OperatingPhase:
    phase_id: str
    policy_status: str
    minimum_operating_area_applies: bool
    operational_minimum_level_applies: bool
    full_supply_ceiling_applies: bool


def load_datum_registry(path: str | Path) -> dict[str, Any]:
    registry = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(registry, dict):
        raise GovernanceError("vertical-datum registry must be a mapping")
    for key in ("target_datums", "source_datums", "transformations"):
        if key not in registry:
            raise GovernanceError(f"vertical-datum registry is missing {key}")
    if not isinstance(registry["transformations"], list):
        raise GovernanceError("vertical-datum transformations must be a list")
    return registry


def audit_vertical_datum(
    registry: Mapping[str, Any],
    *,
    reservoir_id: str,
    source_datum_key: str,
) -> DatumAudit:
    """Return a fail-closed datum decision for one provider variable."""
    try:
        source = registry["source_datums"][source_datum_key]
        target = registry["target_datums"][reservoir_id]
        source_id = str(source["reported_datum_id"])
        target_id = str(target["datum_id"])
    except (KeyError, TypeError) as exc:
        raise GovernanceError(
            f"missing datum definition for {reservoir_id}/{source_datum_key}"
        ) from exc

    target_approved = target.get("approval_status") == "APPROVED"
    source_approved = bool(source.get("eligible_for_verification"))
    if source_id == target_id and target_approved and source_approved:
        return DatumAudit(
            source_datum_id=source_id,
            target_datum_id=target_id,
            compatible=True,
            eligible_for_verification=True,
            status="DATUM_COMPATIBLE_EXACT",
        )

    matches = [
        item
        for item in registry.get("transformations", [])
        if item.get("reservoir_id") == reservoir_id
        and item.get("source_datum_id") == source_id
        and item.get("target_datum_id") == target_id
        and item.get("approval_status") == "APPROVED"
    ]
    if len(matches) > 1:
        raise GovernanceError("multiple approved datum transformations match the same evidence")
    if matches:
        item = matches[0]
        required = ("transformation_id", "offset_m", "uncertainty_m", "version")
        missing = [key for key in required if item.get(key) is None]
        if missing:
            raise GovernanceError(f"approved datum transformation is incomplete: {missing}")
        uncertainty = float(item["uncertainty_m"])
        if uncertainty < 0:
            raise GovernanceError("datum transformation uncertainty cannot be negative")
        return DatumAudit(
            source_datum_id=source_id,
            target_datum_id=target_id,
            compatible=True,
            eligible_for_verification=target_approved and source_approved,
            status=(
                "DATUM_TRANSFORMATION_APPROVED"
                if target_approved and source_approved
                else "DATUM_TRANSFORMATION_EXISTS_BUT_SOURCE_OR_TARGET_NOT_APPROVED"
            ),
            transformation_id=str(item["transformation_id"]),
            offset_m=float(item["offset_m"]),
            uncertainty_m=uncertainty,
            reasons=(() if target_approved and source_approved else ("SCIENTIFIC_APPROVAL_PENDING",)),
        )

    return DatumAudit(
        source_datum_id=source_id,
        target_datum_id=target_id,
        compatible=False,
        eligible_for_verification=False,
        status="REFERENCE_PENDING_DATUM_VALIDATION",
        reasons=("NO_APPROVED_VERSIONED_DATUM_TRANSFORMATION",),
    )


def select_operating_phase(
    reservoir_config: Mapping[str, Any],
    observation_time: str,
    *,
    explicit_phase: str | None = None,
) -> OperatingPhase:
    """Select a configured phase without inventing unconfigured dates."""
    policy = reservoir_config.get("phase_aware_constraints") or {}
    phases = policy.get("phases") or {}
    if explicit_phase is not None:
        if explicit_phase not in phases:
            raise GovernanceError(f"unknown configured operating phase {explicit_phase}")
        selected = explicit_phase
    else:
        when = datetime.fromisoformat(observation_time.replace("Z", "+00:00"))
        candidates: list[str] = []
        for phase_id, values in phases.items():
            lower = values.get("valid_from")
            upper = values.get("valid_to", values.get("valid_before"))
            lower_ok = lower is None or when >= datetime.fromisoformat(str(lower)).replace(tzinfo=when.tzinfo)
            upper_ok = upper is None or when < datetime.fromisoformat(str(upper)).replace(tzinfo=when.tzinfo)
            if lower_ok and upper_ok:
                candidates.append(str(phase_id))
        if len(candidates) != 1:
            raise GovernanceError(
                f"operating phase is {'ambiguous' if candidates else 'not configured'} for {observation_time}"
            )
        selected = candidates[0]
    values = phases[selected]
    return OperatingPhase(
        phase_id=selected,
        policy_status=str(policy.get("status", "SCIENTIFIC_REVIEW_REQUIRED")),
        minimum_operating_area_applies=bool(values.get("minimum_operating_area_applies")),
        operational_minimum_level_applies=bool(values.get("operational_minimum_level_applies")),
        full_supply_ceiling_applies=bool(values.get("full_supply_ceiling_applies")),
    )
