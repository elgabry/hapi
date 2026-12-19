"""Application service: lake configuration, provenance, and comparisons."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.analytics.lakes.comparisons import build_monthly_comparisons, build_seasonal_matrix
from core.lakes.config import DEFAULT_LAKES, DEFAULT_ZONES, ROOT, load_lake_zones, load_lakes
from core.lakes.models import LakeDefinition
from core.lakes.repository import LakeRepository


def _shift_month(month: str, delta: int) -> str:
    year, number = map(int, month.split("-"))
    absolute = year * 12 + number - 1 + delta
    return f"{absolute // 12:04d}-{absolute % 12 + 1:02d}"


def _month_sequence(start: str, end: str) -> list[str]:
    if start > end:
        return []
    months = []
    current = start
    while current <= end:
        months.append(current)
        current = _shift_month(current, 1)
    return months


class LakeService:
    def __init__(
        self,
        database: str | Path,
        *,
        lakes_path: str | Path = DEFAULT_LAKES,
        zones_path: str | Path = DEFAULT_ZONES,
        root: str | Path = ROOT,
    ):
        """``root`` resolves the registry's relative boundary/zone paths.

        Defaults to this repository, so HAPI behaviour is unchanged; another
        application using this engine (e.g. KNIGHT) passes its own root with
        its own registry and database.
        """
        self.repository = LakeRepository(database)
        self.lakes = {item.lake_id: item for item in load_lakes(lakes_path, root=root)}
        self.configured_zones = load_lake_zones(zones_path, root=root)

    def lake(self, lake_id: str) -> LakeDefinition:
        try:
            return self.lakes[lake_id.lower()]
        except KeyError as exc:
            raise KeyError(f"unknown lake {lake_id!r}") from exc

    @staticmethod
    def _configuration_payload(lake: LakeDefinition) -> dict[str, Any]:
        return {
            "lake_id": lake.lake_id,
            "name": {"en": lake.name_en, "ar": lake.name_ar},
            "asset_type": lake.asset_type,
            "enabled": lake.enabled,
            "processing_ready": lake.processing_ready,
            "processing_status": "MVP_READY" if lake.processing_ready else "MVP_BOUNDARY_PENDING",
            "daily_processing_status": (
                lake.update.get("production_activation") or {}
            ).get(
                "status",
                lake.update.get(
                    "production_activation_status",
                    "CONTROLLED_PILOT_PENDING",
                ),
            ),
            "boundary_status": lake.geometry.boundary_status,
            "geometry_badge": {
                "en": "Provisional satellite-derived monitoring boundary",
                "ar": "حدود رصد أولية مشتقة من بيانات الأقمار الصناعية",
            },
            "query_aoi": {
                "status": lake.geometry.query_aoi_status,
                "bbox": list(lake.geometry.query_aoi_bbox),
                "analytical_area_use": "PROHIBITED",
                "source": lake.geometry.query_aoi_source,
            },
            "provisional_monitoring_boundary": {
                "status": lake.geometry.boundary_status,
                "available": lake.geometry.provisional_available,
                "geometry_role": lake.geometry.provisional_role,
                "version": lake.geometry.provisional_version,
                "method_id": lake.geometry.provisional_method_id,
                "processing_version": lake.geometry.provisional_processing_version,
                "baseline_start": lake.geometry.baseline_start,
                "baseline_end": lake.geometry.baseline_end,
                "approved_for": list(lake.geometry.approved_for),
                "not_approved_for": list(lake.geometry.not_approved_for),
            },
            "authoritative_boundary": {
                "status": lake.geometry.authoritative_status,
                "version": lake.geometry.authoritative_version,
            },
            "whole_lake_mvp_status": lake.analysis.get("whole_lake_mvp_status"),
            "named_monitoring_zones_status": "PENDING_EXTERNAL_APPROVAL",
            "drain_outlet_module_status": lake.analysis.get("drain_outlet_module"),
            "alert_mode": lake.alerts.get("mode"),
            "configuration_version": lake.configuration_version,
            "scientific_decisions_required": list(lake.scientific_decisions_required),
            "calibration": lake.calibration,
        }

    def list_lakes(self) -> list[dict[str, Any]]:
        return [self._configuration_payload(lake) for lake in self.lakes.values() if lake.enabled]

    def summary(self, lake_id: str) -> dict[str, Any]:
        lake = self.lake(lake_id)
        latest = self.repository.latest_observations(lake.lake_id)
        metrics = {row["variable"]: row for row in latest}
        best_water = [
            row
            for row in self.repository.timeseries(lake.lake_id, "open_water_area_km2")
            if row.get("value") is not None
        ]
        if best_water:
            metrics["open_water_area_km2"] = best_water[-1]
        latest_observation = max((row["observation_time"] for row in latest), default=None)
        latest_processing = max((row["processing_time"] for row in latest), default=None)
        return {
            **self._configuration_payload(lake),
            "data_status": "AVAILABLE" if latest else "NO_OPERATIONAL_OBSERVATIONS",
            "latest_observation_date": latest_observation,
            "last_processing_date": latest_processing,
            "period_status": (
                "PRELIMINARY" if any(row["period_status"] == "PRELIMINARY" for row in latest) else
                "FINAL" if latest else "NOT_AVAILABLE"
            ),
            "metrics": metrics,
            "source_badges": sorted({row["source_class"] for row in latest}),
            "limitations": [
                "Satellite indices are proxies, not laboratory concentrations.",
                "No causation is inferred from mapped spatial patterns.",
                "The query AOI is not an analytical lake boundary.",
                "The provisional boundary is not legal, administrative, or final ecological geometry.",
            ],
        }

    def timeseries(self, lake_id: str, variable: str, zone_id: str) -> dict[str, Any]:
        lake = self.lake(lake_id)
        rows = self.repository.timeseries(lake.lake_id, variable, zone_id=zone_id)
        source_key = (
            "landsat"
            if variable in {"open_water_area_km2", "landsat_open_water_area_km2", "wst_mean_c"}
            else "sentinel1"
            if variable.startswith("s1_")
            else "sentinel2"
            if variable in {"ndci", "fai", "turbidity_proxy", "aquatic_vegetation_candidate_area_km2"}
            else None
        )
        configured_start = lake.monitoring_start.get(source_key or "")
        start_month = str(configured_start)[:7] if configured_start else (
            str(rows[0]["observation_time"])[:7] if rows else None
        )
        end_month = datetime.now(timezone.utc).strftime("%Y-%m")
        months = _month_sequence(start_month, end_month) if start_month else []
        by_month = {str(row["observation_time"])[:7]: row for row in rows}
        series = []
        for month in months:
            if month in by_month:
                series.append({**by_month[month], "is_gap": False})
            else:
                series.append({
                    "lake_id": lake.lake_id,
                    "zone_id": zone_id,
                    "variable": variable,
                    "value": None,
                    "unit": None,
                    "observation_time": f"{month}-01T00:00:00Z",
                    "source_dataset": None,
                    "source_class": None,
                    "quality_state": "NO_OBSERVATION",
                    "period_status": "NO_VALID_OBSERVATION",
                    "is_gap": True,
                })
        observed_months = len(by_month)
        valid_months = sum(row.get("value") is not None for row in rows)
        return {
            "lake_id": lake.lake_id,
            "zone_id": zone_id,
            "variable": variable,
            "status": "AVAILABLE" if valid_months else "NO_DATA",
            "coverage": {
                "start_month": start_month,
                "end_month": end_month if start_month else None,
                "expected_months": len(months),
                "observed_months": observed_months,
                "valid_months": valid_months,
                "gap_months": max(0, len(months) - observed_months),
                "gap_policy": "EXPLICIT_NULL_NO_INTERPOLATION",
            },
            "series": series or rows,
        }

    def comparisons(self, lake_id: str, variable: str, zone_id: str) -> dict[str, Any]:
        lake = self.lake(lake_id)
        rows = self.repository.timeseries(lake.lake_id, variable, zone_id=zone_id)
        result = build_monthly_comparisons(
            rows,
            minimum_reference_years=lake.quality_thresholds.get("minimum_reference_years"),
        )
        return {"lake_id": lake.lake_id, "zone_id": zone_id, "variable": variable, **result}

    def seasonal(self, lake_id: str, variable: str, zone_id: str) -> dict[str, Any]:
        lake = self.lake(lake_id)
        rows = self.repository.timeseries(lake.lake_id, variable, zone_id=zone_id)
        return {
            "lake_id": lake.lake_id,
            "zone_id": zone_id,
            "variable": variable,
            "status": "AVAILABLE" if rows else "NO_DATA",
            **build_seasonal_matrix(rows),
        }
