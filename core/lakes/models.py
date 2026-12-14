"""Typed configuration contracts for northern coastal lakes."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DECISION_REQUIRED = "SCIENTIFIC_DECISION_REQUIRED"


@dataclass(frozen=True)
class LakeGeometry:
    crs: str
    query_aoi_status: str
    query_aoi_bbox: tuple[float, float, float, float]
    query_aoi_source: str
    query_aoi_buffer_m: float
    provisional_status: str
    provisional_role: str
    provisional_version: str
    provisional_path: Path
    provisional_metadata_path: Path
    provisional_uncertainty_path: Path
    provisional_method_id: str
    provisional_processing_version: str
    approved_geometry_checksum: str | None
    baseline_start: str
    baseline_end: str
    seed_point: tuple[float, float]
    input_datasets: tuple[str, ...]
    boundary_generation: dict[str, Any]
    generation_parameters: dict[str, Any]
    approved_for: tuple[str, ...]
    not_approved_for: tuple[str, ...]
    authoritative_status: str
    authoritative_path: Path | None
    authoritative_version: str | None
    authoritative_source: str | None

    @property
    def provisional_available(self) -> bool:
        files_exist = (
            self.provisional_status == "AUTHORIZED_FOR_MVP_DEVELOPMENT"
            and self.provisional_path.exists()
            and self.provisional_metadata_path.exists()
            and self.provisional_uncertainty_path.exists()
        )
        if not files_exist:
            return False
        try:
            metadata = json.loads(self.provisional_metadata_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return (
            metadata.get("geometry_role") == "PROVISIONAL_MONITORING_BOUNDARY"
            and metadata.get("geometry_checksum")
            and (
                not self.approved_geometry_checksum
                or metadata.get("geometry_checksum") == self.approved_geometry_checksum
            )
            and metadata.get("visual_qc", {}).get("status") == "PASSED"
        )

    @property
    def approved(self) -> bool:
        """Backward-compatible analytical-readiness alias.

        This does not mean that the provisional geometry is authoritative.
        """
        return self.provisional_available

    @property
    def boundary_status(self) -> str:
        return (
            "SATELLITE_DERIVED_PROVISIONAL_BOUNDARY"
            if self.provisional_available
            else self.provisional_status
        )

    @property
    def boundary_source(self) -> str:
        return self.provisional_method_id

    @property
    def boundary_version(self) -> str:
        return self.provisional_version

    @property
    def boundary_path(self) -> Path:
        return self.provisional_path

    @property
    def discovery_bbox(self) -> tuple[float, float, float, float]:
        return self.query_aoi_bbox

    @property
    def discovery_source(self) -> str:
        return self.query_aoi_source


@dataclass(frozen=True)
class LakeDefinition:
    lake_id: str
    name_en: str
    name_ar: str
    asset_type: str
    enabled: bool
    geometry: LakeGeometry
    monitoring_start: dict[str, str]
    analysis: dict[str, Any]
    datasets: dict[str, Any]
    reference_periods: dict[str, Any]
    quality_thresholds: dict[str, Any]
    alerts: dict[str, Any]
    calibration: dict[str, Any]
    update: dict[str, Any]
    scientific_decisions_required: tuple[str, ...]
    configuration_version: str

    @property
    def processing_ready(self) -> bool:
        return (
            self.enabled
            and self.analysis.get("whole_lake_mvp_status") == "AUTHORIZED"
            and self.geometry.provisional_available
            and self.quality_thresholds.get("status") == "PROVISIONAL_MVP_AUTHORIZED"
        )

    @property
    def daily_processing_enabled(self) -> bool:
        """Whether controlled validation has authorized unattended publication."""
        activation = self.update.get("production_activation") or {}
        status = activation.get(
            "status",
            self.update.get("production_activation_status"),
        )
        return bool(
            self.processing_ready
            and self.update.get("poll_daily")
            and self.update.get("incremental_only")
            and status == "DAILY_INCREMENTAL_ENABLED"
        )


@dataclass(frozen=True)
class LakeZone:
    lake_id: str
    zone_id: str
    name_en: str
    name_ar: str
    zone_type: str
    geometry_source: str
    geometry_version: str
    geometry_path: Path
    purpose: str
    valid_from: str
