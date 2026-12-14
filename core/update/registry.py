"""Declarative production update registry loader and validator."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import yaml

REQUIRED_FIELDS = frozenset(
    {
        "enabled",
        "provider",
        "collection_product_id",
        "version",
        "source_class",
        "expected_cadence",
        "expected_latency_days",
        "poll_daily",
        "ingestion_adapter",
        "validation_method",
        "unique_key",
        "revision_policy",
        "destination_tables",
        "downstream_products",
        "latest_source_query",
        "preliminary_final_behavior",
        "retry_policy",
        "critical",
    }
)


@dataclass(frozen=True)
class DatasetDefinition:
    dataset_id: str
    config: dict[str, Any]

    def __getattr__(self, name: str) -> Any:
        try:
            return self.config[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    @property
    def enabled_for_daily_poll(self) -> bool:
        return bool(self.config["enabled"] and self.config["poll_daily"])


@dataclass(frozen=True)
class UpdateRegistry:
    path: Path
    version: int
    processing_version: str
    datasets: tuple[DatasetDefinition, ...]
    derived_products: dict[str, dict[str, Any]]
    configuration_hash: str

    def select(
        self,
        dataset_ids: Iterable[str] | None = None,
        *,
        lake_ids: Iterable[str] | None = None,
        scope: str = "all",
    ) -> tuple[DatasetDefinition, ...]:
        wanted = set(dataset_ids or ())
        wanted_lakes = {str(value).lower() for value in (lake_ids or ())}
        if scope not in {"all", "basin"}:
            raise ValueError(f"unknown update scope: {scope}")
        if scope == "basin" and wanted_lakes:
            raise ValueError("basin update scope cannot be combined with a lake scope")
        known = {item.dataset_id for item in self.datasets}
        missing = wanted - known
        if missing:
            raise ValueError(f"unknown update dataset(s): {', '.join(sorted(missing))}")
        known_lakes = {
            str(lake_id).lower()
            for item in self.datasets
            if item.config.get("aoi_scope") == "lake"
            for lake_id in item.config.get("lakes", ())
        }
        missing_lakes = wanted_lakes - known_lakes
        if missing_lakes:
            raise ValueError(f"unknown update lake(s): {', '.join(sorted(missing_lakes))}")
        if wanted and wanted_lakes:
            outside_scope = {
                item.dataset_id
                for item in self.datasets
                if item.dataset_id in wanted
                and (
                    item.config.get("aoi_scope") != "lake"
                    or not wanted_lakes.intersection(
                        str(value).lower() for value in item.config.get("lakes", ())
                    )
                )
            }
            if outside_scope:
                raise ValueError(
                    "dataset(s) outside requested lake scope: "
                    + ", ".join(sorted(outside_scope))
                )
        return tuple(
            item
            for item in self.datasets
            if item.enabled_for_daily_poll
            and (not wanted or item.dataset_id in wanted)
            and (scope != "basin" or item.config.get("aoi_scope") != "lake")
            and (
                not wanted_lakes
                or (
                    item.config.get("aoi_scope") == "lake"
                    and wanted_lakes.intersection(
                        str(value).lower() for value in item.config.get("lakes", ())
                    )
                )
            )
        )


def load_update_registry(path: str | Path) -> UpdateRegistry:
    registry_path = Path(path)
    document = yaml.safe_load(registry_path.read_text(encoding="utf-8")) or {}
    raw_datasets = document.get("datasets")
    if not isinstance(raw_datasets, dict) or not raw_datasets:
        raise ValueError("update registry must contain a non-empty datasets mapping")

    definitions: list[DatasetDefinition] = []
    for dataset_id, raw in raw_datasets.items():
        if not isinstance(raw, dict):
            raise ValueError(f"datasets.{dataset_id} must be a mapping")
        missing = REQUIRED_FIELDS - set(raw)
        if missing:
            raise ValueError(
                f"datasets.{dataset_id} missing required fields: {', '.join(sorted(missing))}"
            )
        if not raw["unique_key"]:
            raise ValueError(f"datasets.{dataset_id}.unique_key must not be empty")
        retry = raw["retry_policy"]
        if not isinstance(retry, dict) or int(retry.get("max_attempts", 0)) < 1:
            raise ValueError(f"datasets.{dataset_id}.retry_policy must define max_attempts >= 1")
        definitions.append(DatasetDefinition(str(dataset_id), dict(raw)))

    canonical = json.dumps(document, sort_keys=True, separators=(",", ":"), default=str)
    return UpdateRegistry(
        path=registry_path,
        version=int(document.get("version", 1)),
        processing_version=str(document.get("processing_version", "unknown")),
        datasets=tuple(definitions),
        derived_products=dict(document.get("derived_products") or {}),
        configuration_hash=hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
    )
