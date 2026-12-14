"""Basin Kinematics V2 evidence, physics QC, revisions, and fast answers.

The module is deliberately provider-free: scheduled collectors hand it evidence,
and API calls only read materialized SQLite state.  Existing V1 kinematics are
not changed or consulted when selecting a V2 current/verified pointer.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import math
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from core.analytics.reservoir_governance import select_operating_phase

# core/analytics/reservoir_state_v2.py -> repository root is parents[2].
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config" / "basin_kinematics_v2.yaml"
CURRENT_STATUSES = {
    "PRELIMINARY_SINGLE_SENSOR",
    "PRELIMINARY_SATELLITE_FUSION",
    "ALTIMETRY_CONFIRMED",
    "VALIDATED_REFERENCE",
}
VERIFIED_STATUSES = {"ALTIMETRY_CONFIRMED", "VALIDATED_REFERENCE"}
REJECTED_STATUSES = {
    "NO_VALID_CURRENT_ESTIMATE",
    "REJECTED_PHYSICAL_CONSTRAINT",
    "REJECTED_SENSOR_COLLAPSE",
    "SOURCE_DISAGREEMENT",
}


class ReservoirStateError(RuntimeError):
    """Raised when evidence or versioned scientific state is inconsistent."""


@dataclass(frozen=True)
class HypsometryPoint:
    level_m: float
    area_km2: float
    storage_km3: float


@dataclass(frozen=True)
class PhysicalConstraints:
    reservoir_id: str
    constraint_version: str
    boundary_version: str
    boundary_checksum: str
    minimum_area_km2: float
    maximum_area_km2: float
    minimum_level_m: float
    maximum_level_m: float
    maximum_storage_km3: float
    minimum_valid_coverage: float
    vertical_datum: str
    dead_storage_level_m: float | None = None
    maximum_operating_level_m: float | None = None
    dam_crest_level_m: float | None = None
    maximum_level_rise_m_per_day: float | None = None
    maximum_level_fall_m_per_day: float | None = None
    maximum_area_change_percent_per_day: float | None = None
    maximum_storage_change_percent_per_day: float | None = None
    collapse_previous_area_ratio: float | None = None
    boundary_authorization: str = "APPROVED_ANALYTICAL_BOUNDARY"
    approval_status: str = "APPROVED"
    threshold_policy_status: str = "APPROVED"
    operating_phase: str | None = None
    enforce_minimum_operating_area: bool = True
    enforce_minimum_operating_level: bool = True
    maximum_area_is_hard: bool = True
    constraint_classes: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvidenceCandidate:
    reservoir_id: str
    source_family: str
    source_name: str
    source_role: str
    source_record_id: str
    provider_version: str
    acquisition_time: str
    processing_time: str
    processing_version: str
    constraint_version: str
    source_hash: str
    area_km2: float | None = None
    level_m: float | None = None
    storage_km3: float | None = None
    area_uncertainty_km2: float | None = None
    level_uncertainty_m: float | None = None
    storage_uncertainty_km3: float | None = None
    vertical_datum: str | None = None
    valid_coverage: float | None = None
    boundary_version: str | None = None
    boundary_checksum: str | None = None
    hypsometry_version: str | None = None
    calibration_version: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class QCResult:
    qc_state: str
    reasons: tuple[str, ...]
    warnings: tuple[str, ...]
    eligible_for_current_state: bool
    eligible_for_verification: bool
    derived_level_m: float | None = None
    derived_storage_km3: float | None = None


@dataclass(frozen=True)
class CalibrationAssessment:
    accepted: bool
    status: str
    sample_count: int
    monotonic: bool
    rmse: float | None
    bias: float | None
    holdout_rmse: float | None
    reasons: tuple[str, ...]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonical_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    parsed = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(parsed, dict) or "reservoirs" not in parsed:
        raise ReservoirStateError("invalid Basin Kinematics V2 configuration")
    return parsed


def constraints_from_config(
    config: Mapping[str, Any],
    reservoir_id: str,
    *,
    observation_time: str | None = None,
    explicit_phase: str | None = None,
) -> PhysicalConstraints:
    try:
        item = config["reservoirs"][reservoir_id]
        physical = item["physical_constraints"]
    except (KeyError, TypeError) as exc:
        raise ReservoirStateError(f"missing constraints for {reservoir_id}") from exc
    change = item.get("change_rate_rules") or {}
    sensors = item.get("sensor_rules") or {}
    phase_policy = item.get("phase_aware_constraints") or {}
    phase = (
        select_operating_phase(item, observation_time, explicit_phase=explicit_phase)
        if observation_time is not None
        else None
    )
    return PhysicalConstraints(
        reservoir_id=reservoir_id,
        constraint_version=str(item["constraint_version"]),
        boundary_version=str(item["boundary_version"]),
        boundary_checksum=str(item["boundary_checksum"]),
        minimum_area_km2=float(physical["minimum_area_km2"]),
        maximum_area_km2=float(physical["maximum_area_km2"]),
        minimum_level_m=float(physical["minimum_level_m"]),
        maximum_level_m=float(physical["maximum_level_m"]),
        maximum_storage_km3=float(physical["maximum_storage_km3"]),
        minimum_valid_coverage=float(physical["minimum_valid_coverage"]),
        vertical_datum=str(item["vertical_datum"]),
        dead_storage_level_m=_optional_float(physical.get("dead_storage_level_m")),
        maximum_operating_level_m=_optional_float(physical.get("maximum_operating_level_m")),
        dam_crest_level_m=_optional_float(physical.get("dam_crest_level_m")),
        maximum_level_rise_m_per_day=_optional_float(change.get("maximum_level_rise_m_per_day")),
        maximum_level_fall_m_per_day=_optional_float(change.get("maximum_level_fall_m_per_day")),
        maximum_area_change_percent_per_day=_optional_float(change.get("maximum_area_change_percent_per_day")),
        maximum_storage_change_percent_per_day=_optional_float(change.get("maximum_storage_change_percent_per_day")),
        collapse_previous_area_ratio=_optional_float(sensors.get("collapse_previous_area_ratio")),
        boundary_authorization=str(item.get("boundary_authorization", "APPROVED_ANALYTICAL_BOUNDARY")),
        approval_status=str(physical.get("approval_status", "APPROVED")),
        threshold_policy_status=str((item.get("pilot_threshold_policy") or {}).get("status", "APPROVED")),
        operating_phase=phase.phase_id if phase else None,
        enforce_minimum_operating_area=(phase.minimum_operating_area_applies if phase else not bool(phase_policy)),
        enforce_minimum_operating_level=(phase.operational_minimum_level_applies if phase else not bool(phase_policy)),
        maximum_area_is_hard=bool(
            ((item.get("constraint_classes") or {}).get("DESIGN_LIMIT") or {})
            .get("rules", {})
            .get("design_full_supply_area_km2", {})
            .get("enforcement")
            == "HARD_DESIGN_CONSTRAINT"
        ),
        constraint_classes=item.get("constraint_classes") or {},
    )


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


def read_curve(conn: sqlite3.Connection, reservoir_id: str, version: str) -> list[HypsometryPoint]:
    rows = conn.execute(
        """SELECT level_m,area_km2,volume_km3 FROM hypsometry_curve
           WHERE reservoir_id=? AND version=? ORDER BY level_m""",
        (reservoir_id, version),
    ).fetchall()
    curve = [HypsometryPoint(float(row[0]), float(row[1]), float(row[2])) for row in rows if row[2] is not None]
    validate_hypsometry(curve)
    return curve


def validate_hypsometry(curve: Sequence[HypsometryPoint]) -> None:
    if len(curve) < 2:
        raise ReservoirStateError("hypsometry requires at least two finite points")
    previous = None
    for point in curve:
        values = (point.level_m, point.area_km2, point.storage_km3)
        if not all(math.isfinite(value) for value in values):
            raise ReservoirStateError("hypsometry contains a non-finite value")
        if previous and (
            point.level_m <= previous.level_m
            or point.area_km2 < previous.area_km2
            or point.storage_km3 < previous.storage_km3
        ):
            raise ReservoirStateError("hypsometry monotonicity failure")
        previous = point


def derive_level_storage(area_km2: float, curve: Sequence[HypsometryPoint]) -> tuple[float, float]:
    validate_hypsometry(curve)
    if not math.isfinite(area_km2):
        raise ReservoirStateError("non-finite area")
    areas = [point.area_km2 for point in curve]
    if area_km2 < areas[0] or area_km2 > areas[-1]:
        raise ReservoirStateError("OUTSIDE_CALIBRATED_HYPSOMETRY_DOMAIN")
    index = bisect.bisect_left(areas, area_km2)
    if index == 0:
        point = curve[0]
        return point.level_m, point.storage_km3
    if index == len(curve):
        point = curve[-1]
        return point.level_m, point.storage_km3
    right, left = curve[index], curve[index - 1]
    if right.area_km2 == left.area_km2:
        raise ReservoirStateError("hypsometry area is not invertible")
    ratio = (area_km2 - left.area_km2) / (right.area_km2 - left.area_km2)
    level = left.level_m + ratio * (right.level_m - left.level_m)
    storage = left.storage_km3 + ratio * (right.storage_km3 - left.storage_km3)
    return float(level), float(storage)


def evaluate_candidate(
    candidate: EvidenceCandidate,
    constraints: PhysicalConstraints,
    *,
    curve: Sequence[HypsometryPoint] | None = None,
    previous: EvidenceCandidate | None = None,
) -> QCResult:
    """Apply hard physics before a candidate is publication eligible."""
    reasons: list[str] = []
    warnings: list[str] = []
    level = candidate.level_m
    storage = candidate.storage_km3
    numeric = {
        "AREA": candidate.area_km2,
        "LEVEL": level,
        "STORAGE": storage,
        "VALID_COVERAGE": candidate.valid_coverage,
    }
    for name, value in numeric.items():
        if value is not None and not math.isfinite(value):
            reasons.append(f"NON_FINITE_{name}")

    is_imagery = candidate.source_family == "SURFACE_AREA_REMOTE_SENSING"
    if is_imagery:
        if constraints.boundary_authorization != "APPROVED_ANALYTICAL_BOUNDARY":
            reasons.append("SCIENTIFIC_DECISION_REQUIRED_ANALYTICAL_BOUNDARY")
        if candidate.area_km2 is None:
            reasons.append("MISSING_AREA")
        if candidate.boundary_checksum != constraints.boundary_checksum:
            reasons.append("BOUNDARY_CHECKSUM_MISMATCH")
        if candidate.boundary_version != constraints.boundary_version:
            reasons.append("BOUNDARY_VERSION_MISMATCH")
        if candidate.valid_coverage is None:
            reasons.append("MISSING_VALID_COVERAGE")
        elif candidate.valid_coverage < constraints.minimum_valid_coverage:
            reasons.append("INSUFFICIENT_VALID_COVERAGE")
        _validate_binary_contract(candidate.metadata, reasons)
        for metadata_key, reason in (
            ("near_total_valid_pixel_loss", "NEAR_TOTAL_VALID_PIXEL_LOSS"),
            ("scene_edge_clipping", "SCENE_EDGE_CLIPPING"),
            ("cloud_shadow_contamination", "CLOUD_SHADOW_CONTAMINATION"),
            ("sar_edge_artifact", "SAR_EDGE_ARTIFACT"),
            ("disconnected_false_water", "DISCONNECTED_FALSE_WATER"),
        ):
            if candidate.metadata.get(metadata_key) is True:
                reasons.append(reason)

    area = candidate.area_km2
    if area is not None:
        if area < 0:
            reasons.append("NEGATIVE_AREA")
        below_minimum_area = constraints.enforce_minimum_operating_area and area < constraints.minimum_area_km2
        if below_minimum_area or (constraints.maximum_area_is_hard and area > constraints.maximum_area_km2):
            reasons.extend(("AREA_OUTLIER", "PHYSICAL_RANGE_FAILURE"))
        elif area > constraints.maximum_area_km2:
            warnings.append("DESIGN_FULL_SUPPLY_AREA_COMPARISON_EXCEEDED")
        if curve is not None and math.isfinite(area):
            try:
                derived_level, derived_storage = derive_level_storage(area, curve)
            except ReservoirStateError as exc:
                if str(exc) == "OUTSIDE_CALIBRATED_HYPSOMETRY_DOMAIN":
                    reasons.append("OUTSIDE_CALIBRATED_HYPSOMETRY_DOMAIN")
            else:
                level = derived_level if level is None else level
                storage = derived_storage if storage is None else storage

    if level is not None and math.isfinite(level):
        below_minimum = constraints.enforce_minimum_operating_level and level < constraints.minimum_level_m
        if below_minimum or level > constraints.maximum_level_m:
            reasons.extend(("LEVEL_OUT_OF_RANGE", "PHYSICAL_RANGE_FAILURE"))
        if constraints.dam_crest_level_m is not None and level > constraints.dam_crest_level_m:
            reasons.append("DAM_CREST_EXCEEDED")
        if constraints.maximum_operating_level_m is not None and level > constraints.maximum_operating_level_m:
            reasons.append("MAXIMUM_OPERATING_LEVEL_EXCEEDED")
        if (
            constraints.enforce_minimum_operating_level
            and constraints.dead_storage_level_m is not None
            and level < constraints.dead_storage_level_m
        ):
            reasons.append("BELOW_DEAD_STORAGE_LEVEL")

    if storage is not None and math.isfinite(storage):
        if storage < 0:
            reasons.append("NEGATIVE_STORAGE")
        if storage > constraints.maximum_storage_km3:
            reasons.extend(("PHYSICAL_CAPACITY_EXCEEDED", "PHYSICAL_RANGE_FAILURE"))

    if candidate.source_family in {
        "DIRECT_SATELLITE_ALTIMETRY",
        "REFERENCE_ALTIMETRY",
        "IN_SITU_OBSERVATION",
    }:
        if candidate.level_m is None:
            reasons.append("MISSING_LEVEL")
        datum_validation = candidate.metadata.get("datum_validation_status")
        if datum_validation and datum_validation != "APPROVED":
            reasons.append("DATUM_TRANSFORMATION_NOT_APPROVED")
        if not candidate.vertical_datum:
            reasons.append("DATUM_UNKNOWN")
        elif candidate.vertical_datum != constraints.vertical_datum:
            reasons.append("DATUM_INCOMPATIBLE")

    if previous is not None:
        _temporal_qc(candidate, previous, constraints, reasons, warnings)

    reasons = list(dict.fromkeys(reasons))
    warnings = list(dict.fromkeys(warnings))
    if constraints.approval_status != "APPROVED":
        warnings.append("PHYSICAL_CONSTRAINTS_PROVISIONAL")
    if constraints.threshold_policy_status != "APPROVED":
        warnings.append("PROVISIONAL_THRESHOLD_POLICY")

    if "SENSOR_COLLAPSE" in reasons:
        qc_state = "REJECTED_SENSOR_COLLAPSE"
    elif reasons:
        qc_state = "REJECTED_PHYSICAL_CONSTRAINT"
    elif warnings:
        qc_state = "SOFT_PLAUSIBILITY_WARNING"
    else:
        qc_state = "PASS"
    eligible = qc_state in {"PASS", "SOFT_PLAUSIBILITY_WARNING"}
    verification = eligible and candidate.source_family in {
        "DIRECT_SATELLITE_ALTIMETRY",
        "REFERENCE_ALTIMETRY",
        "IN_SITU_OBSERVATION",
    }
    return QCResult(
        qc_state=qc_state,
        reasons=tuple(reasons),
        warnings=tuple(warnings),
        eligible_for_current_state=eligible and is_imagery,
        eligible_for_verification=verification,
        derived_level_m=level,
        derived_storage_km3=storage,
    )


def _validate_binary_contract(metadata: Mapping[str, Any], reasons: list[str]) -> None:
    contract = metadata.get("binary_mask_contract")
    if contract is None:
        return
    if not isinstance(contract, Mapping):
        reasons.append("INVALID_BINARY_MASK_CONTRACT")
        return
    try:
        dtype = str(contract["dtype"])
        classes = {int(value) for value in contract["valid_classes"]}
        nodata = int(contract["nodata"])
    except (KeyError, TypeError, ValueError):
        reasons.append("INVALID_BINARY_MASK_CONTRACT")
        return
    if dtype != "uint8" or classes != {0, 1} or nodata != 255:
        reasons.append("AMBIGUOUS_NODATA_OR_BINARY_CONTRACT")


def _parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _temporal_qc(
    candidate: EvidenceCandidate,
    previous: EvidenceCandidate,
    constraints: PhysicalConstraints,
    reasons: list[str],
    warnings: list[str],
) -> None:
    elapsed_days = (
        abs((_parse_time(candidate.acquisition_time) - _parse_time(previous.acquisition_time)).total_seconds()) / 86400
    )
    if candidate.area_km2 is not None and previous.area_km2 not in (None, 0):
        ratio = candidate.area_km2 / previous.area_km2
        threshold = constraints.collapse_previous_area_ratio
        if threshold is not None and ratio < threshold:
            reasons.extend(("SENSOR_COLLAPSE", "AREA_OUTLIER"))
    if elapsed_days <= 0:
        return
    if candidate.area_km2 is not None and previous.area_km2 not in (None, 0):
        area_change = 100 * abs(candidate.area_km2 - previous.area_km2) / abs(previous.area_km2) / elapsed_days
        if (
            constraints.maximum_area_change_percent_per_day is not None
            and area_change > constraints.maximum_area_change_percent_per_day
        ):
            warnings.append("IMPLAUSIBLE_AREA_CHANGE_RATE")
    if candidate.storage_km3 is not None and previous.storage_km3 not in (None, 0):
        storage_change = (
            100 * abs(candidate.storage_km3 - previous.storage_km3) / abs(previous.storage_km3) / elapsed_days
        )
        if (
            constraints.maximum_storage_change_percent_per_day is not None
            and storage_change > constraints.maximum_storage_change_percent_per_day
        ):
            warnings.append("IMPLAUSIBLE_STORAGE_CHANGE_RATE")
    if candidate.level_m is None or previous.level_m is None:
        return
    delta = candidate.level_m - previous.level_m
    if (
        constraints.maximum_level_rise_m_per_day is not None
        and delta / elapsed_days > constraints.maximum_level_rise_m_per_day
    ):
        warnings.append("IMPLAUSIBLE_LEVEL_RISE_RATE")
    if (
        constraints.maximum_level_fall_m_per_day is not None
        and -delta / elapsed_days > constraints.maximum_level_fall_m_per_day
    ):
        warnings.append("IMPLAUSIBLE_LEVEL_FALL_RATE")


def insert_evidence(
    conn: sqlite3.Connection,
    candidate: EvidenceCandidate,
    qc: QCResult,
    *,
    daily_run_id: str | None = None,
    eligible_override: bool | None = None,
) -> tuple[int, bool]:
    """Insert immutable evidence, or return the identical existing identity."""
    existing = conn.execute(
        """SELECT evidence_id,source_hash FROM reservoir_evidence
           WHERE reservoir_id=? AND source_name=? AND source_record_id=?
             AND provider_version=? AND processing_version=?""",
        (
            candidate.reservoir_id,
            candidate.source_name,
            candidate.source_record_id,
            candidate.provider_version,
            candidate.processing_version,
        ),
    ).fetchone()
    if existing:
        if existing[1] != candidate.source_hash:
            raise ReservoirStateError("same provider identity has changed content; provider_version must advance")
        return int(existing[0]), False
    prior = conn.execute(
        """SELECT evidence_id FROM reservoir_evidence
           WHERE reservoir_id=? AND source_name=? AND source_record_id=?
             AND is_current_source_revision=1 ORDER BY evidence_id DESC LIMIT 1""",
        (candidate.reservoir_id, candidate.source_name, candidate.source_record_id),
    ).fetchone()
    supersedes = int(prior[0]) if prior else None
    if supersedes is not None:
        conn.execute("UPDATE reservoir_evidence SET is_current_source_revision=0 WHERE evidence_id=?", (supersedes,))
    eligible = (
        qc.eligible_for_current_state
        if eligible_override is None
        else eligible_override and qc.eligible_for_current_state
    )
    cur = conn.execute(
        """INSERT INTO reservoir_evidence(
             reservoir_id,source_family,source_name,source_role,source_record_id,
             provider_version,acquisition_time,processing_time,area_km2,level_m,storage_km3,
             area_uncertainty_km2,level_uncertainty_m,storage_uncertainty_km3,vertical_datum,
             valid_coverage,boundary_version,boundary_checksum,hypsometry_version,
             calibration_version,constraint_version,processing_version,source_hash,qc_state,
             qc_reasons_json,eligible_for_current_state,eligible_for_verification,
             accepted_for_calibration,metadata_json,daily_run_id,supersedes_evidence_id)
           VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            candidate.reservoir_id,
            candidate.source_family,
            candidate.source_name,
            candidate.source_role,
            candidate.source_record_id,
            candidate.provider_version,
            candidate.acquisition_time,
            candidate.processing_time,
            candidate.area_km2,
            qc.derived_level_m,
            qc.derived_storage_km3,
            candidate.area_uncertainty_km2,
            candidate.level_uncertainty_m,
            candidate.storage_uncertainty_km3,
            candidate.vertical_datum,
            candidate.valid_coverage,
            candidate.boundary_version,
            candidate.boundary_checksum,
            candidate.hypsometry_version,
            candidate.calibration_version,
            candidate.constraint_version,
            candidate.processing_version,
            candidate.source_hash,
            qc.qc_state,
            json.dumps({"hard_failures": qc.reasons, "warnings": qc.warnings}),
            int(eligible),
            int(qc.eligible_for_verification),
            0,
            json.dumps(dict(candidate.metadata), sort_keys=True),
            daily_run_id,
            supersedes,
        ),
    )
    return int(cur.lastrowid), True


def append_revision(
    conn: sqlite3.Connection,
    *,
    reservoir_id: str,
    observation_key: str,
    observation_time: str,
    area_km2: float | None,
    level_m: float | None,
    storage_km3: float | None,
    scientific_status: str,
    revision_reason: str,
    evidence_ids: Sequence[int],
    processing_version: str,
    constraint_version: str,
    hypsometry_version: str | None,
    calibration_version: str | None,
    uncertainty: Mapping[str, Any] | None = None,
    source_disagreement: Mapping[str, Any] | None = None,
    revision_policy: Mapping[str, Any] | None = None,
    revision_action: str | None = None,
) -> tuple[int, bool]:
    """Append a scientific revision and atomically refresh eligible pointers."""
    if scientific_status not in CURRENT_STATUSES | REJECTED_STATUSES:
        raise ReservoirStateError(f"unsupported scientific status {scientific_status}")
    evidence = (
        list(
            conn.execute(
                f"""SELECT evidence_id,source_hash,source_family,
                           eligible_for_current_state,eligible_for_verification,qc_state
                    FROM reservoir_evidence
                WHERE evidence_id IN ({",".join("?" for _ in evidence_ids)}) ORDER BY evidence_id""",
                tuple(evidence_ids),
            )
        )
        if evidence_ids
        else []
    )
    if len(evidence) != len(set(evidence_ids)):
        raise ReservoirStateError("revision references missing evidence")
    source_set_hash = canonical_hash([row[1] for row in evidence])
    families = sorted({row[2] for row in evidence})
    now = utc_now()
    observation = conn.execute(
        """SELECT observation_id,first_published_at
           FROM reservoir_quantity_observation
           WHERE reservoir_id=? AND observation_key=?""",
        (reservoir_id, observation_key),
    ).fetchone()
    if observation is None:
        cur = conn.execute(
            """INSERT INTO reservoir_quantity_observation(
                 reservoir_id,observation_key,observation_time,first_published_at) VALUES(?,?,?,?)""",
            (reservoir_id, observation_key, observation_time, now),
        )
        observation_id, first_published = int(cur.lastrowid), now
    else:
        observation_id, first_published = int(observation[0]), str(observation[1])
    duplicate = conn.execute(
        """SELECT revision_id FROM reservoir_quantity_revision
           WHERE observation_id=? AND source_set_hash=? AND processing_version=?""",
        (observation_id, source_set_hash, processing_version),
    ).fetchone()
    if duplicate:
        return int(duplicate[0]), False
    previous = conn.execute(
        """SELECT * FROM reservoir_quantity_revision
           WHERE observation_id=? AND is_current_revision=1 ORDER BY revision_number DESC LIMIT 1""",
        (observation_id,),
    ).fetchone()
    columns = [row[1] for row in conn.execute("PRAGMA table_info(reservoir_quantity_revision)")]
    previous_map = dict(zip(columns, previous)) if previous else None
    new_value = {"area_km2": area_km2, "level_m": level_m, "storage_km3": storage_km3}
    old_value = {name: previous_map[name] for name in ("area_km2", "level_m", "storage_km3")} if previous_map else None
    delta = _value_delta(old_value, new_value)
    material = _is_material(delta, old_value, revision_policy or {})
    if revision_action is None:
        revision_action = _revision_action(previous_map, scientific_status, material, source_disagreement)
    number = 1 if previous_map is None else int(previous_map["revision_number"]) + 1
    supersedes = None if previous_map is None else int(previous_map["revision_id"])
    if supersedes is not None:
        conn.execute("UPDATE reservoir_quantity_revision SET is_current_revision=0 WHERE revision_id=?", (supersedes,))
    physical_qc = "PASS" if scientific_status in CURRENT_STATUSES else scientific_status
    cur = conn.execute(
        """INSERT INTO reservoir_quantity_revision(
             observation_id,revision_number,supersedes_revision_id,area_km2,level_m,storage_km3,
             uncertainty_json,scientific_status,revision_action,revision_reason,source_set_hash,
             source_evidence_ids_json,source_families_json,processing_version,hypsometry_version,
             calibration_version,constraint_version,physical_qc,source_disagreement_json,
             observation_time,first_published_at,last_revised_at,old_value_json,new_value_json,
             delta_json,material_change)
           VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            observation_id,
            number,
            supersedes,
            area_km2,
            level_m,
            storage_km3,
            json.dumps(dict(uncertainty or {}), sort_keys=True),
            scientific_status,
            revision_action,
            revision_reason,
            source_set_hash,
            json.dumps(sorted(set(evidence_ids))),
            json.dumps(families),
            processing_version,
            hypsometry_version,
            calibration_version,
            constraint_version,
            physical_qc,
            json.dumps(source_disagreement, sort_keys=True) if source_disagreement else None,
            observation_time,
            first_published,
            now,
            json.dumps(old_value, sort_keys=True) if old_value else None,
            json.dumps(new_value, sort_keys=True),
            json.dumps(delta, sort_keys=True) if delta else None,
            int(material),
        ),
    )
    revision_id = int(cur.lastrowid)
    # DAHITI/Hydroweb are verification/calibration evidence, never the sole
    # authority for the current pointer. Direct missions and imagery may drive
    # a current state after QC; reference-only revisions may only advance the
    # independently verified pointer.
    may_drive_current = bool(
        set(families) & {"SURFACE_AREA_REMOTE_SENSING", "DIRECT_SATELLITE_ALTIMETRY", "IN_SITU_OBSERVATION"}
    )
    current_evidence_eligible = any(
        bool(row[3])
        or (
            row[2] in {"DIRECT_SATELLITE_ALTIMETRY", "IN_SITU_OBSERVATION"}
            and bool(row[4])
            and row[5] in {"PASS", "SOFT_PLAUSIBILITY_WARNING"}
        )
        for row in evidence
    )
    verification_evidence_eligible = any(bool(row[4]) for row in evidence)
    if scientific_status in CURRENT_STATUSES and may_drive_current and current_evidence_eligible:
        _update_pointer(conn, "reservoir_current_state", reservoir_id, revision_id, now)
    if scientific_status in VERIFIED_STATUSES and verification_evidence_eligible:
        _update_pointer(conn, "reservoir_last_verified_state", reservoir_id, revision_id, now)
    return revision_id, True


def _value_delta(old: Mapping[str, float | None] | None, new: Mapping[str, float | None]) -> dict[str, float] | None:
    if not old:
        return None
    delta: dict[str, float] = {}
    for key, new_value in new.items():
        old_value = old.get(key)
        if old_value is not None and new_value is not None:
            delta[key] = float(new_value) - float(old_value)
    return delta


def _is_material(
    delta: Mapping[str, float] | None,
    old: Mapping[str, float | None] | None,
    policy: Mapping[str, Any],
) -> bool:
    if not delta:
        return False
    checks = (
        ("level_m", "level_material_change_m", False),
        ("storage_km3", "storage_material_change_percent", True),
        ("area_km2", "area_material_change_percent", True),
    )
    comparable = False
    for value_key, policy_key, percent in checks:
        threshold = policy.get(policy_key)
        if threshold is None or value_key not in delta:
            continue
        comparable = True
        change = abs(delta[value_key])
        if percent:
            base = abs(float(old.get(value_key) or 0)) if old else 0
            change = math.inf if base == 0 and change else 100 * change / base
        if change >= float(threshold):
            return True
    return False if comparable else any(abs(value) > 0 for value in delta.values())


def _revision_action(
    previous: Mapping[str, Any] | None,
    status: str,
    material: bool,
    source_disagreement: Mapping[str, Any] | None,
) -> str:
    if previous is None:
        return "INITIAL_PUBLICATION"
    if source_disagreement or status == "SOURCE_DISAGREEMENT":
        return "SOURCE_DISAGREEMENT"
    if material:
        return "VALUE_REVISED"
    if status != previous["scientific_status"]:
        return "STATUS_UPGRADE_ONLY"
    return "CONFIRMED_NO_CHANGE"


def _update_pointer(conn: sqlite3.Connection, table: str, reservoir_id: str, revision_id: int, now: str) -> None:
    current = conn.execute(
        f"""SELECT r.observation_time FROM {table} p
            JOIN reservoir_quantity_revision r ON r.revision_id=p.revision_id
            WHERE p.reservoir_id=?""",
        (reservoir_id,),
    ).fetchone()
    candidate_time = conn.execute(
        "SELECT observation_time FROM reservoir_quantity_revision WHERE revision_id=?", (revision_id,)
    ).fetchone()[0]
    if current is not None and _parse_time(str(current[0])) > _parse_time(str(candidate_time)):
        return
    conn.execute(
        f"""INSERT INTO {table}(reservoir_id,revision_id,materialized_at,cache_version)
            VALUES(?,?,?,?) ON CONFLICT(reservoir_id) DO UPDATE SET
            revision_id=excluded.revision_id,materialized_at=excluded.materialized_at,
            cache_version=excluded.cache_version""",
        (reservoir_id, revision_id, now, str(revision_id)),
    )


def determine_scientific_status(
    evidence: Sequence[Mapping[str, Any]],
    *,
    level_tolerance_m: float | None,
) -> tuple[str, dict[str, Any] | None]:
    """Classify independent support without hiding disagreement."""
    valid = [item for item in evidence if item.get("qc_state") in {"PASS", "SOFT_PLAUSIBILITY_WARNING"}]
    imagery = [item for item in valid if item.get("source_family") == "SURFACE_AREA_REMOTE_SENSING"]
    direct = [item for item in valid if item.get("source_family") == "DIRECT_SATELLITE_ALTIMETRY"]
    reference = [item for item in valid if item.get("source_family") in {"REFERENCE_ALTIMETRY", "IN_SITU_OBSERVATION"}]
    levels = [float(item["level_m"]) for item in valid if item.get("level_m") is not None]
    if level_tolerance_m is not None and levels and max(levels) - min(levels) > level_tolerance_m:
        return "SOURCE_DISAGREEMENT", {
            "level_range_m": max(levels) - min(levels),
            "tolerance_m": level_tolerance_m,
            "measurements": [{"source": item.get("source_name"), "level_m": item.get("level_m")} for item in valid],
        }
    if imagery and reference:
        return "VALIDATED_REFERENCE", None
    if imagery and direct:
        return "ALTIMETRY_CONFIRMED", None
    sensors = {item.get("source_name") for item in imagery}
    if len(sensors) >= 2:
        return "PRELIMINARY_SATELLITE_FUSION", None
    if len(sensors) == 1:
        return "PRELIMINARY_SINGLE_SENSOR", None
    return "NO_VALID_CURRENT_ESTIMATE", None


def fast_answer(conn: sqlite3.Connection, reservoir_id: str, *, now: datetime | None = None) -> dict[str, Any]:
    """Return an indexed, network-free current/verified answer."""
    generated = now or datetime.now(timezone.utc)
    exists = conn.execute("SELECT 1 FROM reservoir_assets WHERE id=?", (reservoir_id,)).fetchone()
    if not exists:
        raise KeyError(reservoir_id)
    current = _pointer_answer(conn, "reservoir_current_state", reservoir_id, generated)
    verified = _pointer_answer(conn, "reservoir_last_verified_state", reservoir_id, generated)
    freshness = [
        _row_dict(row)
        for row in conn.execute(
            """SELECT source_name AS source,source_family,latest_upstream_observation,
                  latest_local_observation,expected_cadence,expected_latency_days,
                  freshness_status,latest_successful_run,pending_records,failed_records
           FROM reservoir_source_freshness WHERE reservoir_id=? ORDER BY source_family,source_name""",
            (reservoir_id,),
        )
    ]
    last_revision_row = conn.execute(
        """SELECT r.revision_number,r.revision_action,r.revision_reason,r.last_revised_at,
                  r.material_change FROM reservoir_quantity_revision r
           JOIN reservoir_quantity_observation o ON o.observation_id=r.observation_id
           WHERE o.reservoir_id=? ORDER BY r.last_revised_at DESC,r.revision_id DESC LIMIT 1""",
        (reservoir_id,),
    ).fetchone()
    rejected = conn.execute(
        """SELECT COUNT(*) FROM reservoir_evidence WHERE reservoir_id=?
           AND qc_state IN ('HARD_PHYSICAL_FAILURE','REJECTED_SENSOR_COLLAPSE','REJECTED_PHYSICAL_CONSTRAINT')""",
        (reservoir_id,),
    ).fetchone()[0]
    latest_reference = _latest_pending_evidence(
        conn, reservoir_id, "REFERENCE_ALTIMETRY", "REFERENCE_PENDING_DATUM_VALIDATION"
    )
    latest_direct = _latest_pending_evidence(
        conn, reservoir_id, "DIRECT_SATELLITE_ALTIMETRY", "PENDING_DATUM_VALIDATION"
    )
    current_vs_verified = None
    if current and verified:
        current_vs_verified = {
            "level_difference_m": _subtract(current.get("level_m"), verified.get("level_m")),
            "storage_difference_km3": _subtract(current.get("storage_km3"), verified.get("storage_km3")),
            "time_difference_hours": (
                _parse_time(current["observation_time"]) - _parse_time(verified["observation_time"])
            ).total_seconds()
            / 3600,
        }
    warnings: list[str] = []
    if current and current.get("source_disagreement"):
        warnings.append("SOURCE_DISAGREEMENT")
    if current is None:
        warnings.extend(_blocked_input_warnings(conn, reservoir_id))
    return {
        "reservoir_id": reservoir_id,
        "answer_generated_at": generated.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "current_best_estimate": current,
        "last_verified_value": verified,
        "latest_reference_observation": latest_reference,
        "latest_direct_altimetry": latest_direct,
        "verification_status": "AVAILABLE" if verified else "NO_VERIFIED_STATE_AVAILABLE",
        "current_vs_verified": current_vs_verified,
        "source_freshness": freshness,
        "source_disagreement": current.get("source_disagreement") if current else None,
        "last_revision": _row_dict(last_revision_row) if last_revision_row else None,
        "rejected_candidate_count": int(rejected),
        "warnings": warnings,
        "data_status": "AVAILABLE" if current else "NO_VALID_CURRENT_ESTIMATE",
    }


def _latest_pending_evidence(
    conn: sqlite3.Connection,
    reservoir_id: str,
    source_family: str,
    default_status: str,
) -> dict[str, Any] | None:
    row = conn.execute(
        """SELECT source_name,source_record_id,provider_version,acquisition_time,
                  processing_time,level_m,level_uncertainty_m,vertical_datum,qc_state,
                  qc_reasons_json,metadata_json
           FROM reservoir_evidence
           WHERE reservoir_id=? AND source_family=? AND is_current_source_revision=1
             AND (?!='DIRECT_SATELLITE_ALTIMETRY'
                  OR json_extract(metadata_json,'$.source_quality.source_qc_pass')=1
                  OR (json_extract(metadata_json,'$.source_quality.source_qc_pass') IS NULL
                      AND COALESCE(json_extract(metadata_json,'$.along_track_sample_count'),0)
                          >= COALESCE(json_extract(metadata_json,'$.minimum_point_count'),10)
                      AND level_m>=525 AND acquisition_time>='2020-07-01'))
           ORDER BY acquisition_time DESC,evidence_id DESC LIMIT 1""",
        (reservoir_id, source_family, source_family),
    ).fetchone()
    if row is None:
        return None
    item = _row_dict(row)
    metadata = json.loads(item.pop("metadata_json") or "{}")
    qc = json.loads(item.pop("qc_reasons_json") or "{}")
    item.update(
        {
            "scientific_status": metadata.get("scientific_status")
            or metadata.get("verification_status")
            or default_status,
            "datum_status": metadata.get("datum_validation_status")
            or metadata.get("verification_status")
            or default_status,
            "contributing_missions": metadata.get("contributing_missions"),
            "reference_lineage_completeness": metadata.get("reference_lineage_completeness"),
            "eligible_for_current_state": False,
            "eligible_for_last_verified_state": False,
            "qc": qc,
        }
    )
    return item


def _blocked_input_warnings(conn: sqlite3.Connection, reservoir_id: str) -> list[str]:
    warnings: list[str] = []
    row = conn.execute(
        """SELECT status,sensor_rules_json FROM reservoir_physical_constraint_version
           WHERE reservoir_id=? ORDER BY constraint_id DESC LIMIT 1""",
        (reservoir_id,),
    ).fetchone()
    if row is None:
        return ["analytical boundary pending", "target datum pending", "physical thresholds provisional"]
    status, payload = str(row[0]), json.loads(row[1] or "{}")
    classes = payload.get("constraint_classes") or {}
    if payload.get("analytical_boundary_status") != "APPROVED_ANALYTICAL_BOUNDARY":
        warnings.append("analytical boundary pending")
    if payload.get("target_datum_status") != "APPROVED":
        warnings.append("target datum pending")
    if status != "APPROVED" or any(
        str(item.get("approval_state", "")).startswith(("PENDING", "PROVISIONAL"))
        for item in classes.values()
        if isinstance(item, dict)
    ):
        warnings.append("physical thresholds provisional")
    return warnings


def analytical_boundary_gate(config: Mapping[str, Any], reservoir_id: str) -> dict[str, Any]:
    """Return the explicit area-publication gate without relabelling a query AOI."""
    try:
        item = config["reservoirs"][reservoir_id]
    except (KeyError, TypeError) as exc:
        raise ReservoirStateError(f"missing reservoir configuration for {reservoir_id}") from exc
    analytical = dict(item.get("analytical_boundary") or {})
    authorization = str(item.get("boundary_authorization") or "")
    eligible = authorization == "APPROVED_ANALYTICAL_BOUNDARY" and analytical.get("visual_qc_record") is not None
    return {
        "eligible_for_imagery_publication": eligible,
        "boundary_version": item.get("boundary_version"),
        "geometry_checksum": item.get("boundary_checksum"),
        "boundary_authorization": authorization,
        "geometry_class": analytical.get("geometry_class"),
        "valid_from": analytical.get("valid_from"),
        "geometry_method": analytical.get("geometry_method"),
        "uncertainty_or_buffer_policy": analytical.get("uncertainty_or_buffer_policy"),
        "authorized_use": analytical.get("authorized_use"),
        "visual_qc_record": analytical.get("visual_qc_record"),
        "status": ("APPROVED_ANALYTICAL_BOUNDARY" if eligible else "SCIENTIFIC_DECISION_REQUIRED_ANALYTICAL_BOUNDARY"),
    }


def reconcile_reference_pending_datum(
    conn: sqlite3.Connection,
    *,
    config: Mapping[str, Any],
    reservoir_id: str,
    source_name: str,
    source_record_id: str,
    processing_version: str,
    pilot_run_id: str,
) -> dict[str, Any]:
    """Append a datum-audit supersession and revoke an unsafe verified cache.

    The provider observation and its former V2 revision remain immutable lineage.
    The new evidence version changes only INWO's eligibility interpretation.
    """
    item = config["reservoirs"][reservoir_id]
    constraints = constraints_from_config(config, reservoir_id)
    source = conn.execute(
        """SELECT * FROM reservoir_evidence
           WHERE reservoir_id=? AND source_name=? AND source_record_id=?
           ORDER BY evidence_id DESC LIMIT 1""",
        (reservoir_id, source_name, source_record_id),
    ).fetchone()
    if source is None:
        raise ReservoirStateError("reference evidence to audit was not found")
    source_item = _row_dict(source)
    metadata = json.loads(source_item["metadata_json"])
    mapping = dict(item.get("datum_mapping") or {})
    metadata.update(
        {
            "reference_classification": "LATEST_REFERENCE_OBSERVATION",
            "verification_status": "REFERENCE_PENDING_DATUM_VALIDATION",
            "datum_validation_status": "REFERENCE_PENDING_DATUM_VALIDATION",
            "provider_vertical_reference": metadata.get("provider_vertical_reference")
            or source_item.get("vertical_datum"),
            "target_vertical_datum": mapping.get("target_datum") or item.get("vertical_datum"),
            "datum_transformation_m": mapping.get("transformation_m"),
            "datum_transformation_version": mapping.get("transformation_version"),
            "datum_transformation_uncertainty_m": mapping.get("transformation_uncertainty_m"),
            "datum_mapping_approval_status": mapping.get("approval_status"),
            "eligible_for_last_verified_state": False,
            "pilot_run_id": pilot_run_id,
        }
    )
    candidate = EvidenceCandidate(
        reservoir_id=reservoir_id,
        source_family=source_item["source_family"],
        source_name=source_name,
        source_role=source_item["source_role"],
        source_record_id=source_record_id,
        provider_version=source_item["provider_version"],
        acquisition_time=source_item["acquisition_time"],
        processing_time=utc_now(),
        processing_version=processing_version,
        constraint_version=item["constraint_version"],
        source_hash=source_item["source_hash"],
        area_km2=source_item["area_km2"],
        level_m=source_item["level_m"],
        storage_km3=source_item["storage_km3"],
        area_uncertainty_km2=source_item["area_uncertainty_km2"],
        level_uncertainty_m=source_item["level_uncertainty_m"],
        storage_uncertainty_km3=source_item["storage_uncertainty_km3"],
        vertical_datum=metadata.get("provider_vertical_reference"),
        valid_coverage=source_item["valid_coverage"],
        boundary_version=source_item["boundary_version"],
        boundary_checksum=source_item["boundary_checksum"],
        hypsometry_version=source_item["hypsometry_version"],
        calibration_version=source_item["calibration_version"],
        metadata=metadata,
    )
    qc = evaluate_candidate(candidate, constraints)
    evidence_id, evidence_inserted = insert_evidence(
        conn,
        candidate,
        qc,
        # Shadow pilot IDs live in immutable evidence metadata.  They are not
        # production daily_update_run foreign keys.
        daily_run_id=None,
        eligible_override=False,
    )
    revision_id, revision_inserted = append_revision(
        conn,
        reservoir_id=reservoir_id,
        observation_key=f"reference:{candidate.acquisition_time}",
        observation_time=candidate.acquisition_time,
        area_km2=candidate.area_km2,
        level_m=candidate.level_m,
        storage_km3=candidate.storage_km3,
        scientific_status="NO_VALID_CURRENT_ESTIMATE",
        revision_reason=(
            "Reference datum transformation has no approved version or quantified "
            "uncertainty; observation retained as latest reference only"
        ),
        evidence_ids=[evidence_id],
        processing_version=processing_version,
        constraint_version=item["constraint_version"],
        hypsometry_version=item.get("hypsometry_version"),
        calibration_version=item.get("calibration_version"),
        uncertainty={"provider_level_m": candidate.level_uncertainty_m, "datum_transformation_m": None},
        revision_policy=item.get("revision_policy") or {},
        revision_action="STATUS_UPGRADE_ONLY",
    )
    pointer_before = conn.execute(
        "SELECT revision_id FROM reservoir_last_verified_state WHERE reservoir_id=?",
        (reservoir_id,),
    ).fetchone()
    conn.execute("DELETE FROM reservoir_last_verified_state WHERE reservoir_id=?", (reservoir_id,))
    freshness_details = json.dumps(
        {
            "latest_reference_classification": "LATEST_REFERENCE_OBSERVATION",
            "verification_status": "REFERENCE_PENDING_DATUM_VALIDATION",
            "provider_poll_state": "UNCHANGED_BY_DATUM_AUDIT",
        },
        sort_keys=True,
    )
    freshness = conn.execute(
        """SELECT freshness_status,details_json FROM reservoir_source_freshness
           WHERE reservoir_id=? AND source_name=?""",
        (reservoir_id, source_name),
    ).fetchone()
    freshness_updated = bool(
        freshness is not None and (freshness[0] != "DATUM_UNKNOWN" or freshness[1] != freshness_details)
    )
    if freshness_updated:
        conn.execute(
            """UPDATE reservoir_source_freshness
               SET freshness_status='DATUM_UNKNOWN',details_json=?,updated_at=?
               WHERE reservoir_id=? AND source_name=?""",
            (freshness_details, utc_now(), reservoir_id, source_name),
        )
    return {
        "source_record_id": source_record_id,
        "evidence_id": evidence_id,
        "evidence_inserted": evidence_inserted,
        "revision_id": revision_id,
        "revision_inserted": revision_inserted,
        "qc_state": qc.qc_state,
        "qc_reasons": list(qc.reasons),
        "reference_classification": "LATEST_REFERENCE_OBSERVATION",
        "verification_status": "REFERENCE_PENDING_DATUM_VALIDATION",
        "eligible_for_last_verified_state": False,
        "verified_pointer_removed": pointer_before is not None,
        "freshness_updated": freshness_updated,
    }


def _pointer_answer(
    conn: sqlite3.Connection,
    table: str,
    reservoir_id: str,
    now: datetime,
) -> dict[str, Any] | None:
    row = conn.execute(
        f"""SELECT r.*,o.reservoir_id FROM {table} p
            JOIN reservoir_quantity_revision r ON r.revision_id=p.revision_id
            JOIN reservoir_quantity_observation o ON o.observation_id=r.observation_id
            WHERE p.reservoir_id=?""",
        (reservoir_id,),
    ).fetchone()
    if row is None:
        return None
    item = _row_dict(row)
    item["source_families"] = json.loads(item.pop("source_families_json"))
    evidence_ids = json.loads(item.pop("source_evidence_ids_json"))
    item["source_ids"] = (
        [
            result[0]
            for result in conn.execute(
                "SELECT source_record_id FROM reservoir_evidence "
                f"WHERE evidence_id IN ({','.join('?' for _ in evidence_ids)}) "
                "ORDER BY evidence_id",
                tuple(evidence_ids),
            )
        ]
        if evidence_ids
        else []
    )
    item["uncertainty"] = json.loads(item.pop("uncertainty_json"))
    disagreement_raw = item.pop("source_disagreement_json", None)
    item["source_disagreement"] = json.loads(disagreement_raw) if disagreement_raw else None
    item["age_hours"] = max(0.0, (now - _parse_time(item["observation_time"])).total_seconds() / 3600)
    for key in (
        "observation_id",
        "supersedes_revision_id",
        "is_current_revision",
        "old_value_json",
        "new_value_json",
        "delta_json",
        "source_set_hash",
        "material_change",
    ):
        item.pop(key, None)
    return item


def list_evidence(conn: sqlite3.Connection, reservoir_id: str, *, limit: int = 100) -> list[dict[str, Any]]:
    rows = conn.execute(
        """SELECT * FROM reservoir_evidence WHERE reservoir_id=?
           ORDER BY acquisition_time DESC,evidence_id DESC LIMIT ?""",
        (reservoir_id, max(1, min(limit, 1000))),
    )
    return [_decode_evidence(_row_dict(row)) for row in rows]


def list_revisions(conn: sqlite3.Connection, reservoir_id: str, *, limit: int = 100) -> list[dict[str, Any]]:
    rows = conn.execute(
        """SELECT r.* FROM reservoir_quantity_revision r JOIN reservoir_quantity_observation o
           ON o.observation_id=r.observation_id WHERE o.reservoir_id=?
           ORDER BY r.observation_time DESC,r.revision_number DESC LIMIT ?""",
        (reservoir_id, max(1, min(limit, 1000))),
    )
    return [_row_dict(row) for row in rows]


def link_verification(
    conn: sqlite3.Connection,
    *,
    estimate_revision_id: int,
    evidence_id: int,
    verification_type: str,
    expected_datum: str,
    maximum_time_difference_hours: float,
    maximum_level_difference_m: float,
) -> tuple[int, bool]:
    """Link independent evidence without changing the scientific revision."""
    revision = conn.execute(
        "SELECT revision_id,observation_time,level_m FROM reservoir_quantity_revision WHERE revision_id=?",
        (estimate_revision_id,),
    ).fetchone()
    evidence = conn.execute(
        """SELECT evidence_id,acquisition_time,level_m,vertical_datum,qc_state
           FROM reservoir_evidence WHERE evidence_id=?""",
        (evidence_id,),
    ).fetchone()
    if revision is None or evidence is None:
        raise ReservoirStateError("verification link references missing state")
    hours = abs((_parse_time(evidence[1]) - _parse_time(revision[1])).total_seconds()) / 3600
    level_difference = None if evidence[2] is None or revision[2] is None else float(evidence[2]) - float(revision[2])
    reasons: list[str] = []
    if evidence[4] not in {"PASS", "SOFT_PLAUSIBILITY_WARNING"}:
        reasons.append("EVIDENCE_QC_FAILED")
    if evidence[3] != expected_datum:
        reasons.append("DATUM_INCOMPATIBLE")
    if hours > maximum_time_difference_hours:
        reasons.append("TEMPORAL_TOLERANCE_EXCEEDED")
    if level_difference is None or abs(level_difference) > maximum_level_difference_m:
        reasons.append("LEVEL_TOLERANCE_EXCEEDED")
    accepted = not reasons
    existing = conn.execute(
        """SELECT verification_link_id FROM reservoir_verification_link
           WHERE estimate_revision_id=? AND evidence_id=? AND verification_type=?""",
        (estimate_revision_id, evidence_id, verification_type),
    ).fetchone()
    if existing:
        return int(existing[0]), False
    cursor = conn.execute(
        """INSERT INTO reservoir_verification_link(
             estimate_revision_id,evidence_id,verification_type,time_difference_hours,
             level_difference_m,storage_difference_km3,accepted,reason)
           VALUES(?,?,?,?,?,NULL,?,?)""",
        (
            estimate_revision_id,
            evidence_id,
            verification_type,
            hours,
            level_difference,
            int(accepted),
            "PASS" if accepted else ",".join(reasons),
        ),
    )
    return int(cursor.lastrowid), True


def create_calibration_pair(
    conn: sqlite3.Connection,
    *,
    image_evidence_id: int,
    level_evidence_id: int,
    expected_datum: str,
    maximum_time_difference_hours: float,
    quality: str,
) -> tuple[int, bool]:
    """Create a reproducible imagery/direct-level pair; never promote a model."""
    image = conn.execute("SELECT * FROM reservoir_evidence WHERE evidence_id=?", (image_evidence_id,)).fetchone()
    level = conn.execute("SELECT * FROM reservoir_evidence WHERE evidence_id=?", (level_evidence_id,)).fetchone()
    if image is None or level is None:
        raise ReservoirStateError("calibration pair references missing evidence")
    image_item, level_item = _row_dict(image), _row_dict(level)
    if image_item["reservoir_id"] != level_item["reservoir_id"]:
        raise ReservoirStateError("calibration evidence belongs to different reservoirs")
    hours = (
        abs((_parse_time(image_item["acquisition_time"]) - _parse_time(level_item["acquisition_time"])).total_seconds())
        / 3600
    )
    accepted = bool(
        image_item["source_family"] == "SURFACE_AREA_REMOTE_SENSING"
        and image_item["area_km2"] is not None
        and image_item["qc_state"] in {"PASS", "SOFT_PLAUSIBILITY_WARNING"}
        and level_item["source_family"] in {"DIRECT_SATELLITE_ALTIMETRY", "REFERENCE_ALTIMETRY", "IN_SITU_OBSERVATION"}
        and level_item["level_m"] is not None
        and level_item["vertical_datum"] == expected_datum
        and level_item["qc_state"] in {"PASS", "SOFT_PLAUSIBILITY_WARNING"}
        and hours <= maximum_time_difference_hours
    )
    existing = conn.execute(
        """SELECT calibration_pair_id FROM reservoir_calibration_pair
           WHERE image_evidence_id=? AND level_evidence_id=?""",
        (image_evidence_id, level_evidence_id),
    ).fetchone()
    if existing:
        return int(existing[0]), False
    cursor = conn.execute(
        """INSERT INTO reservoir_calibration_pair(
             reservoir_id,image_evidence_id,level_evidence_id,image_observation_time,
             image_area_km2,image_sensor,level_observation_time,direct_level_m,
             level_source,time_difference_hours,vertical_datum,quality,accepted_for_calibration)
           VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            image_item["reservoir_id"],
            image_evidence_id,
            level_evidence_id,
            image_item["acquisition_time"],
            image_item["area_km2"],
            image_item["source_name"],
            level_item["acquisition_time"],
            level_item["level_m"],
            level_item["source_name"],
            hours,
            level_item["vertical_datum"],
            quality,
            int(accepted),
        ),
    )
    return int(cursor.lastrowid), True


def _decode_evidence(item: dict[str, Any]) -> dict[str, Any]:
    item["qc_reasons"] = json.loads(item.pop("qc_reasons_json"))
    item["metadata"] = json.loads(item.pop("metadata_json"))
    return item


def _row_dict(row: sqlite3.Row | Sequence[Any]) -> dict[str, Any]:
    if isinstance(row, sqlite3.Row):
        return dict(row)
    raise TypeError("SQLite connection must use sqlite3.Row")


def _subtract(left: float | None, right: float | None) -> float | None:
    return None if left is None or right is None else float(left) - float(right)


def assess_calibration_candidate(
    pairs: Sequence[tuple[float, float]],
    *,
    current_rmse: float | None,
    minimum_pair_count: int,
    maximum_absolute_bias: float,
) -> CalibrationAssessment:
    """Evaluate a monotonic area/level candidate without promoting it."""
    if not pairs:
        return CalibrationAssessment(False, "SCIENTIFIC_REVIEW_REQUIRED", 0, False, None, None, None, ("NO_PAIRS",))
    ordered = sorted((float(area), float(level)) for area, level in pairs)
    finite = all(math.isfinite(value) for pair in ordered for value in pair)
    monotonic = finite and all(ordered[index][1] >= ordered[index - 1][1] for index in range(1, len(ordered)))
    reasons: list[str] = []
    if not finite:
        reasons.append("NON_FINITE_CALIBRATION_PAIR")
    if not monotonic:
        reasons.append("MONOTONICITY_FAILURE")
    if len(ordered) < minimum_pair_count:
        reasons.append("INSUFFICIENT_VERIFIED_PAIR_COUNT")
    # Piecewise leave-one-out interpolation is reproducible and does not assume
    # a polynomial outside the observed domain.
    errors: list[float] = []
    if len(ordered) >= 3 and monotonic:
        for index in range(1, len(ordered) - 1):
            left, actual, right = ordered[index - 1], ordered[index], ordered[index + 1]
            predicted = left[1] + (actual[0] - left[0]) * (right[1] - left[1]) / (right[0] - left[0])
            errors.append(predicted - actual[1])
    rmse = math.sqrt(sum(value * value for value in errors) / len(errors)) if errors else None
    bias = sum(errors) / len(errors) if errors else None
    if bias is not None and abs(bias) > maximum_absolute_bias:
        reasons.append("BIAS_THRESHOLD_EXCEEDED")
    if current_rmse is not None and rmse is not None and rmse > current_rmse:
        reasons.append("VALIDATION_ERROR_REGRESSION")
    accepted = not reasons
    return CalibrationAssessment(
        accepted,
        "CANDIDATE_PASSES_PROMOTION_POLICY" if accepted else "SCIENTIFIC_REVIEW_REQUIRED",
        len(ordered),
        monotonic,
        rmse,
        bias,
        rmse,
        tuple(reasons),
    )


def revision_lookback_start(reference_time: datetime, lookback_days: int) -> datetime:
    """Return the bounded daily revalidation start; history is never implicit."""
    if lookback_days < 0:
        raise ValueError("lookback_days must be non-negative")
    return reference_time - timedelta(days=lookback_days)


def serialise_constraints(constraints: PhysicalConstraints) -> dict[str, Any]:
    return asdict(constraints)
