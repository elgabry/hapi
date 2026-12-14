"""Source-specific polling adapters used by the production daily orchestrator."""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import sqlite3
import subprocess
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import yaml

from core.ingestion.altimetry_incremental import (
    AltimetryRecord,
    classify_records,
    ingest_records,
    latest_local,
    normalize_timestamp,
)
from core.lakes.config import load_lake_zones, load_lakes
from core.lakes.repository import sync_configuration
from core.update import store
from core.basin import reservoirs_path as basin_reservoirs_path
from core.update.models import SourceCheck, SourceItem, SourceUnavailableError, UpdateResult
from core.update.registry import DatasetDefinition


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _month_shift(month: str, delta: int) -> str:
    year, number = map(int, month.split("-"))
    absolute = year * 12 + number - 1 + delta
    return f"{absolute // 12:04d}-{absolute % 12 + 1:02d}"


def _month_from_time(value: str | None) -> str:
    return str(value or "")[:7]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_hash(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _canonical_scene_id(value: Any) -> str:
    """Normalize collection/merge wrappers without weakening scene identity."""
    scene_id = str(value or "").rsplit("/", 1)[-1]
    return re.sub(r"^(?:\d+_)+(?=(?:LC|LE|LT)\d{2}_)", "", scene_id)


@dataclass
class UpdateContext:
    root: Path
    database: Path
    daily_run_id: str
    git_commit: str
    python: str
    reservoir_ids: set[str] | None = None
    lake_ids: set[str] | None = None
    from_date: str | None = None
    to_date: str | None = None
    no_publish: bool = False
    include_backlog: bool = False
    max_ee_tasks: int = 2
    environment: dict[str, str] | None = None


class Adapter:
    def __init__(self, definition: DatasetDefinition, context: UpdateContext):
        self.definition = definition
        self.context = context

    def check(self, conn: sqlite3.Connection) -> SourceCheck:
        raise NotImplementedError

    def run(self, conn: sqlite3.Connection, check: SourceCheck) -> UpdateResult:
        raise NotImplementedError


class ReservoirEvidenceDailyAdapter(Adapter):
    """Controlled V2 materializer; provider polling remains in source adapters.

    The registry entry is disabled during rollout. This adapter deliberately
    refuses publication until the V2 activation status advances, preventing a
    registry edit alone from bypassing reservoir-specific scientific gates.
    """

    def check(self, conn: sqlite3.Connection) -> SourceCheck:
        latest_local = conn.execute(
            "SELECT MAX(acquisition_time) FROM reservoir_evidence"
        ).fetchone()[0]
        unchanged = conn.execute(
            "SELECT COUNT(*) FROM reservoir_evidence WHERE is_current_source_revision=1"
        ).fetchone()[0]
        return SourceCheck(
            dataset_id=self.definition.dataset_id,
            checked_at=_utc_now(),
            latest_upstream=None,
            latest_local=latest_local,
            items=[],
            unchanged_count=int(unchanged),
            freshness_status="NO_NEW_OBSERVATION",
        )

    def run(self, conn: sqlite3.Connection, check: SourceCheck) -> UpdateResult:
        activation = str(self.definition.config.get("activation_status", "CONTROLLED_PILOT_PENDING"))
        if activation != "DAILY_EVIDENCE_POLLING_ENABLED":
            raise SourceUnavailableError(
                "Basin Kinematics V2 daily materialization is controlled-pilot gated"
            )
        raise SourceUnavailableError(
            "reservoir-specific collectors must pass controlled pilots before daily V2 activation"
        )


class AltimetryAdapter(Adapter):
    """DAHITI API or configured provider-export altimetry rows."""

    def __init__(
        self,
        definition: DatasetDefinition,
        context: UpdateContext,
        *,
        provider_factory: Callable[[], Any] | None = None,
    ):
        super().__init__(definition, context)
        self.provider_factory = provider_factory
        self._records: list[AltimetryRecord] = []

    def _from_dataframe(self, station: dict, frame: pd.DataFrame) -> list[AltimetryRecord]:
        rows: list[AltimetryRecord] = []
        level_column = "level_m" if "level_m" in frame else "water_level_m"
        uncertainty_column = (
            "uncertainty_m" if "uncertainty_m" in frame else "uncertainty"
        )
        for raw in frame.to_dict("records"):
            date = normalize_timestamp(raw["date"])
            uncertainty = raw.get(uncertainty_column)
            uncertainty = None if pd.isna(uncertainty) else float(uncertainty)
            provider_record_id = f"{station['station_id']}:{date}"
            rows.append(
                AltimetryRecord(
                    station_id=station["station_id"],
                    reservoir_id=station["reservoir_id"],
                    observation_date=date,
                    level_m=float(raw[level_column]),
                    uncertainty_m=uncertainty,
                    provider=self.definition.provider,
                    provider_record_id=provider_record_id,
                    provider_version=self.definition.version,
                )
            )
        return rows

    def _basin_asset_ids(self) -> set[str]:
        """Asset ids of the ACTIVE basin registry (shared station lists span basins)."""
        document = yaml.safe_load(basin_reservoirs_path(self.context.root).read_text(encoding="utf-8"))
        return set((document.get("reservoirs") or {}).keys())

    def _fetch(self) -> list[AltimetryRecord]:
        records: list[AltimetryRecord] = []
        if self.definition.ingestion_adapter == "dahiti_altimetry":
            try:
                if self.provider_factory:
                    client = self.provider_factory()
                else:
                    from src.validation.dahiti import DAHITIClient

                    client = DAHITIClient()
                basin_assets = self._basin_asset_ids()
                for station in self.definition.stations:
                    if station["reservoir_id"] not in basin_assets:
                        continue      # station belongs to another basin's registry
                    if self.context.reservoir_ids and station["reservoir_id"] not in self.context.reservoir_ids:
                        continue
                    frame = client.get_water_level_timeseries(int(station["target_id"]))
                    records.extend(self._from_dataframe(station, frame))
            except Exception as exc:
                raise SourceUnavailableError(
                    f"{self.definition.provider} source poll failed: {exc}"
                ) from exc
        else:
            basin_assets = self._basin_asset_ids()
            for station in self.definition.stations:
                if station["reservoir_id"] not in basin_assets:
                    continue          # station belongs to another basin's registry
                if self.context.reservoir_ids and station["reservoir_id"] not in self.context.reservoir_ids:
                    continue
                path = self.context.root / station["source_file"]
                if not path.exists():
                    raise SourceUnavailableError(f"configured provider export is missing: {path}")
                records.extend(self._from_dataframe(station, pd.read_csv(path)))
        return sorted(records, key=lambda row: (row.station_id, row.observation_date))

    def check(self, conn: sqlite3.Connection) -> SourceCheck:
        self._records = self._fetch()
        new, revised, unchanged = classify_records(conn, self._records)
        changed_keys = {
            (record.station_id, record.observation_date): kind
            for kind, rows in (("new", new), ("revised", revised))
            for record in rows
        }
        items = [
            SourceItem(
                record_key=record.provider_record_id,
                source_version=record.source_version,
                source_time=record.observation_date,
                input_hash=record.record_hash,
                scope_key=record.reservoir_id,
                metadata={
                    "station_id": record.station_id,
                    "reservoir_id": record.reservoir_id,
                    "level_m": record.level_m,
                    "uncertainty_m": record.uncertainty_m,
                },
                change_kind=changed_keys[(record.station_id, record.observation_date)],
            )
            for record in [*new, *revised]
        ]
        station_ids = {row.station_id for row in self._records}
        return SourceCheck(
            dataset_id=self.definition.dataset_id,
            checked_at=_utc_now(),
            latest_upstream=max((row.observation_date for row in self._records), default=None),
            latest_local=latest_local(conn, station_ids),
            items=items,
            unchanged_count=unchanged,
        )

    def _write_download_cache(self) -> None:
        cache_dir = (
            self.context.root
            / "outputs"
            / "update_cache"
            / self.context.daily_run_id
            / self.definition.dataset_id
        )
        cache_dir.mkdir(parents=True, exist_ok=True)
        payload = [
            {
                "station_id": row.station_id,
                "reservoir_id": row.reservoir_id,
                "observation_date": row.observation_date,
                "level_m": row.level_m,
                "uncertainty_m": row.uncertainty_m,
                "provider": row.provider,
                "provider_record_id": row.provider_record_id,
                "source_version": row.source_version,
                "record_hash": row.record_hash,
            }
            for row in self._records
        ]
        target = cache_dir / "normalized_source.json"
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        temporary.replace(target)

    def run(self, conn: sqlite3.Connection, check: SourceCheck) -> UpdateResult:
        if self.context.no_publish:
            return UpdateResult(
                self.definition.dataset_id,
                unchanged=check.unchanged_count,
                warning="--no-publish: source was checked but no data were written",
            )
        self._write_download_cache()
        result = ingest_records(
            conn,
            self._records,
            daily_run_id=self.context.daily_run_id,
            git_commit=self.context.git_commit,
        )
        store.record_source_items(
            conn,
            dataset_id=self.definition.dataset_id,
            daily_run_id=self.context.daily_run_id,
            items=check.items,
        )
        return UpdateResult(
            dataset_id=self.definition.dataset_id,
            inserted=result["inserted"],
            revised=result["revised"],
            unchanged=result["unchanged"],
            latest_local_after=result["latest"],
            affected_periods=result["affected_periods"],
        )


class LocalInventoryAdapter(Adapter):
    """Checksum/version polling for local raw granules and extracted products."""

    def check(self, conn: sqlite3.Connection) -> SourceCheck:
        items: list[SourceItem] = []
        unchanged = 0
        latest = None
        paths: list[Path] = []
        for pattern in self.definition.config.get("paths", []):
            paths.extend(Path(path) for path in glob.glob(str(self.context.root / pattern)))
        for path in sorted(set(paths)):
            stat_time = datetime.fromtimestamp(
                path.stat().st_mtime, tz=timezone.utc
            ).strftime("%Y-%m-%dT%H:%M:%SZ")
            latest = max(latest or stat_time, stat_time)
            checksum = _sha256_file(path)
            relative = str(path.relative_to(self.context.root))
            item = SourceItem(
                record_key=relative,
                source_version=f"{self.definition.version}:{checksum[:16]}",
                source_time=stat_time,
                input_hash=checksum,
                metadata={"path": relative, "size_bytes": path.stat().st_size},
            )
            kind = store.classify_source_item(conn, self.definition.dataset_id, item)
            if kind == "unchanged":
                unchanged += 1
            else:
                items.append(
                    SourceItem(**{**item.__dict__, "change_kind": kind})
                )
        local_latest = conn.execute(
            "SELECT MAX(source_time) FROM source_record WHERE dataset_id=? AND status='ACTIVE'",
            (self.definition.dataset_id,),
        ).fetchone()[0]
        return SourceCheck(
            self.definition.dataset_id,
            _utc_now(),
            latest,
            local_latest,
            items,
            unchanged,
        )

    def run(self, conn: sqlite3.Connection, check: SourceCheck) -> UpdateResult:
        if self.context.no_publish:
            return UpdateResult(self.definition.dataset_id, unchanged=check.unchanged_count)
        inserted, revised, unchanged = store.record_source_items(
            conn,
            dataset_id=self.definition.dataset_id,
            daily_run_id=self.context.daily_run_id,
            items=check.items,
        )
        return UpdateResult(
            self.definition.dataset_id,
            inserted=inserted,
            revised=revised,
            unchanged=unchanged + check.unchanged_count,
            latest_local_after=check.latest_upstream,
        )


class LakeConfigurationAdapter(LocalInventoryAdapter):
    """Version and project the declarative lake/zone configuration."""

    def run(self, conn: sqlite3.Connection, check: SourceCheck) -> UpdateResult:
        if self.context.no_publish:
            return UpdateResult(
                self.definition.dataset_id,
                unchanged=check.unchanged_count,
                warning="--no-publish: lake configuration was not projected",
            )
        projected = sync_configuration(
            conn,
            load_lakes(self.context.root / "config" / "northern_lakes.yaml", root=self.context.root),
            load_lake_zones(self.context.root / "config" / "lake_zones.yaml", root=self.context.root),
        )
        inserted, revised, unchanged = store.record_source_items(
            conn,
            dataset_id=self.definition.dataset_id,
            daily_run_id=self.context.daily_run_id,
            items=check.items,
        )
        return UpdateResult(
            self.definition.dataset_id,
            inserted=inserted,
            revised=revised,
            unchanged=unchanged + check.unchanged_count,
            outputs_recomputed=sum(projected.values()),
            latest_local_after=check.latest_upstream,
            output_refs=[f"lake:{item.lake_id}" for item in load_lakes(
                self.context.root / "config" / "northern_lakes.yaml", root=self.context.root
            )],
            warning=(
                "whole-lake MVP is authorized; provisional boundary generation/QC is pending"
                if any(item["mvp_processing_status"] != "MVP_READY" for item in [
                    dict(row) for row in conn.execute("SELECT mvp_processing_status FROM lake")
                ])
                else None
            ),
        )


class EarthEngineCommandAdapter(Adapter):
    """Compare source image identities, then run only affected AOI/month commands."""

    def _query_month_bounds(self, current_month: str) -> tuple[str, str]:
        """Return a source-query window capped at the current month.

        Current-month scenes are intentionally included so processors can
        revise month-to-date PRELIMINARY products. Genuinely future months are
        never queried.
        """
        lookback = int(self.definition.config.get("revision_lookback_months", 2))
        start_month = (
            str(self.context.from_date)[:7]
            if self.context.from_date
            else _month_shift(current_month, -lookback)
        )
        end_month = (
            str(self.context.to_date)[:7]
            if self.context.to_date
            else current_month
        )
        return start_month, min(end_month, current_month)

    def _reservoir_bboxes(self) -> dict[str, list[float]]:
        document = yaml.safe_load(
            basin_reservoirs_path(self.context.root).read_text(encoding="utf-8")
        )
        configured = set(self.definition.config.get("reservoirs") or ())
        selected = self.context.reservoir_ids
        return {
            reservoir_id: config["bbox"]
            for reservoir_id, config in document["reservoirs"].items()
            if (not configured or reservoir_id in configured)
            and (not selected or reservoir_id in selected)
        }

    def _query_items(self) -> list[SourceItem]:
        try:
            import ee

            project = os.getenv("GEE_PROJECT_ID")
            ee.Initialize(project=project) if project else ee.Initialize()
        except Exception as exc:
            raise SourceUnavailableError(f"Earth Engine initialization failed: {exc}") from exc

        current_month = datetime.now(timezone.utc).strftime("%Y-%m")
        start_month, end_month = self._query_month_bounds(current_month)
        if start_month > end_month:
            return []
        start = f"{start_month}-01"
        end = f"{_month_shift(end_month, 1)}-01"
        scope_type = self.definition.config.get("aoi_scope")
        if scope_type == "reservoir":
            scopes = self._reservoir_bboxes()
        elif scope_type == "lake":
            scopes = self._lake_bboxes()
        else:
            scopes = {"global": None}
        found: dict[tuple[str, str], SourceItem] = {}
        try:
            for collection_id in self.definition.config.get("collections", []):
                for scope_key, bbox in scopes.items():
                    collection = ee.ImageCollection(collection_id).filterDate(start, end)
                    if bbox is not None:
                        collection = collection.filterBounds(
                            ee.Geometry.Rectangle(bbox, proj="EPSG:4326", geodesic=False)
                        )
                    for filter_item in self.definition.config.get(
                        "earth_engine_filters", ()
                    ):
                        operator = str(filter_item.get("operator") or "")
                        property_name = str(filter_item.get("property") or "")
                        value = filter_item.get("value")
                        if operator == "eq" and property_name:
                            collection = collection.filter(
                                ee.Filter.eq(property_name, value)
                            )
                        elif operator == "list_contains" and property_name:
                            collection = collection.filter(
                                ee.Filter.listContains(property_name, value)
                            )
                        else:
                            raise ValueError(
                                f"unsupported Earth Engine filter {filter_item!r}"
                            )
                    indexes = collection.aggregate_array("system:index").getInfo()
                    times = collection.aggregate_array("system:time_start").getInfo()
                    versions = collection.aggregate_array("system:version").getInfo()
                    if len(times) != len(indexes):
                        raise ValueError(
                            f"{collection_id} returned mismatched image/time identities"
                        )
                    if len(versions) != len(indexes):
                        versions = [None] * len(indexes)
                    for index, milliseconds, version in zip(indexes, times, versions):
                        acquisition = datetime.fromtimestamp(
                            float(milliseconds) / 1000.0, tz=timezone.utc
                        ).strftime("%Y-%m-%dT%H:%M:%SZ")
                        image_id = f"{collection_id}/{index}"
                        metadata = {
                            "collection": collection_id,
                            "image_id": image_id,
                            "index": index,
                            "acquisition_time": acquisition,
                            "provider_version": version,
                            "system_id": image_id,
                            "system_time_start": milliseconds,
                            "system_version": version,
                            "processor_source_identity": {
                                "scene_id": index,
                                "system_id": image_id,
                                "system_time_start": milliseconds,
                                "system_version": version,
                            },
                            "aoi_id": scope_key,
                        }
                        identity = _canonical_hash(metadata)
                        source_version = (
                            f"{version or self.definition.version}:{identity[:16]}"
                        )
                        found[(scope_key, image_id)] = SourceItem(
                            record_key=f"{scope_key}:{image_id}",
                            source_version=source_version,
                            source_time=acquisition,
                            input_hash=identity,
                            scope_key=scope_key,
                            metadata=metadata,
                        )
        except Exception as exc:
            raise SourceUnavailableError(
                f"Earth Engine catalog poll failed for {self.definition.dataset_id}: {exc}"
            ) from exc
        return sorted(found.values(), key=lambda item: (item.scope_key, item.source_time or ""))

    def _local_latest(self, conn: sqlite3.Connection) -> str | None:
        query = self.definition.config.get("local_latest_query")
        if query:
            return conn.execute(query).fetchone()[0]
        return conn.execute(
            "SELECT MAX(source_time) FROM source_record WHERE dataset_id=? AND status='ACTIVE'",
            (self.definition.dataset_id,),
        ).fetchone()[0]

    def check(self, conn: sqlite3.Connection) -> SourceCheck:
        items = self._query_items()
        changed: list[SourceItem] = []
        unchanged = 0
        for item in items:
            kind = store.classify_source_item(conn, self.definition.dataset_id, item)
            processing_pending = False
            metadata = item.metadata or {}
            if (
                kind == "unchanged"
                and self.definition.config.get("aoi_scope") in {"reservoir", "lake"}
                and metadata.get("image_id")
            ):
                processing_version = self.definition.config.get(
                    "processing_version", self.definition.version
                )
                processed = conn.execute(
                    """SELECT 1 FROM processed_scene
                       WHERE dataset_id=? AND source_image_id=? AND aoi_id=?
                         AND processing_version=? AND input_hash=?
                         AND status IN ('COMPLETED','NO_VALID_OBSERVATION')
                       LIMIT 1""",
                    (
                        self.definition.dataset_id,
                        metadata["image_id"],
                        item.scope_key,
                        processing_version,
                        item.input_hash,
                    ),
                ).fetchone()
                processing_pending = processed is None
            if kind == "unchanged" and not processing_pending:
                unchanged += 1
            else:
                change_kind = "pending_processing" if processing_pending else kind
                changed.append(SourceItem(**{**item.__dict__, "change_kind": change_kind}))
        source_times = [item.source_time for item in items if item.source_time is not None]
        return SourceCheck(
            dataset_id=self.definition.dataset_id,
            checked_at=_utc_now(),
            latest_upstream=max(source_times, default=None),
            latest_local=self._local_latest(conn),
            items=changed,
            unchanged_count=unchanged,
            freshness_status=(
                "SOURCE_METADATA_INCOMPLETE" if items and not source_times else None
            ),
        )

    def _command(
        self,
        *,
        month: str,
        reservoir: str,
        source_input_hash: str | None = None,
    ) -> list[str]:
        year, number = month.split("-")
        values = {
            "month": month,
            "next_month": _month_shift(month, 1),
            "year": year,
            "month_number": str(int(number)),
            "reservoir": reservoir,
            "database": str(self.context.database),
            "daily_run_id": self.context.daily_run_id,
            "source_input_hash": source_input_hash or "",
            "root": str(self.context.root),
        }
        return [
            self.context.python,
            *[str(part).format(**values) for part in self.definition.command],
        ]

    def _run_command(self, argv: list[str]) -> str:
        environment = dict(os.environ)
        environment.update(self.context.environment or {})
        timeout_seconds = float(
            self.definition.config.get("processor_timeout_seconds")
            or os.getenv("INWO_PROCESSOR_TIMEOUT_SECONDS", "7200")
        )
        try:
            result = subprocess.run(
                argv,
                cwd=self.context.root,
                env=environment,
                text=True,
                capture_output=True,
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"processor timed out after {timeout_seconds:g} seconds: {' '.join(argv)}"
            ) from exc
        if result.returncode:
            tail = (result.stderr or result.stdout)[-2000:]
            raise RuntimeError(
                f"command failed ({result.returncode}): {' '.join(argv)}\n{tail}"
            )
        return result.stdout

    def _record_processed_scenes(
        self,
        conn: sqlite3.Connection,
        items: list[SourceItem],
        outcomes: dict[tuple[str, str], str],
    ) -> None:
        processing_version = self.definition.config.get(
            "processing_version", self.definition.version
        )
        for item in items:
            metadata = item.metadata
            outcome = outcomes.get(
                (item.scope_key, _month_from_time(item.source_time)), "COMPLETED"
            )
            old = conn.execute(
                """SELECT processed_scene_id,input_hash FROM processed_scene
                   WHERE dataset_id=? AND source_image_id=? AND aoi_id=?
                     AND processing_version=?
                     AND status IN ('COMPLETED','NO_VALID_OBSERVATION')
                   ORDER BY processed_scene_id DESC LIMIT 1""",
                (
                    self.definition.dataset_id,
                    metadata["image_id"],
                    item.scope_key,
                    processing_version,
                ),
            ).fetchone()
            if old and old["input_hash"] == item.input_hash:
                continue
            if old:
                conn.execute(
                    "UPDATE processed_scene SET status='SUPERSEDED' "
                    "WHERE processed_scene_id=?",
                    (old["processed_scene_id"],),
                )
            output_asset_id = None
            if self.definition.config.get("aoi_scope") == "lake":
                asset_ids = [
                    str(row[0])
                    for row in conn.execute(
                        """SELECT raster_asset_id FROM lake_raster_asset
                           WHERE lake_id=? AND substr(period_start,1,7)=?
                             AND processing_version=? AND is_current=1
                           ORDER BY raster_asset_id""",
                        (
                            item.scope_key,
                            _month_from_time(item.source_time),
                            processing_version,
                        ),
                    )
                ]
                if asset_ids:
                    output_asset_id = "lake_raster_asset:" + ",".join(asset_ids)
            conn.execute(
                """INSERT INTO processed_scene(
                       dataset_id,source_image_id,aoi_id,acquisition_time,
                       source_version,processing_version,input_hash,output_asset_id,status,
                       processed_at,daily_run_id,supersedes_id)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(dataset_id,source_image_id,aoi_id,source_version,
                               processing_version)
                   DO UPDATE SET input_hash=excluded.input_hash,
                       output_asset_id=excluded.output_asset_id,status=excluded.status,
                       processed_at=excluded.processed_at,daily_run_id=excluded.daily_run_id,
                       supersedes_id=excluded.supersedes_id""",
                (
                    self.definition.dataset_id,
                    metadata["image_id"],
                    item.scope_key,
                    metadata["acquisition_time"],
                    item.source_version,
                    processing_version,
                    item.input_hash,
                    output_asset_id,
                    outcome,
                    _utc_now(),
                    self.context.daily_run_id,
                    old["processed_scene_id"] if old else None,
                ),
            )

    def run(self, conn: sqlite3.Connection, check: SourceCheck) -> UpdateResult:
        if self.context.no_publish:
            return UpdateResult(
                self.definition.dataset_id,
                unchanged=check.unchanged_count,
                warning="--no-publish: affected source scenes were not processed",
            )
        groups: dict[tuple[str, str], list[SourceItem]] = {}
        for item in check.items:
            groups.setdefault((item.scope_key, _month_from_time(item.source_time)), []).append(item)
        affected: dict[str, set[str]] = {}
        outcomes: dict[tuple[str, str], str] = {}
        recomputed_groups = 0
        for (scope, month), _items in sorted(groups.items()):
            source_input_hash = _canonical_hash(sorted(item.input_hash for item in _items))
            command_output = self._run_command(self._command(
                month=month,
                reservoir=scope,
                source_input_hash=source_input_hash,
            ))
            command_status = None
            validate_processor_status = bool(
                self.definition.config.get("aoi_scope") == "lake"
                or self.definition.config.get("processor_json_status")
            )
            if validate_processor_status and command_output:
                try:
                    command_status = json.loads(command_output).get("status")
                except (AttributeError, ValueError):
                    command_status = None
                if command_status not in {
                    "COMPLETED",
                    "SKIPPED_UNCHANGED",
                    "NO_VALID_OBSERVATION",
                    "UPSTREAM_DATA_NOT_AVAILABLE",
                }:
                    raise RuntimeError(
                        f"processor returned invalid status {command_status!r}"
                    )
            if command_status != "SKIPPED_UNCHANGED":
                recomputed_groups += 1
            affected.setdefault(scope, set()).add(month)
            outcomes[(scope, month)] = "COMPLETED"
            if command_status in {"NO_VALID_OBSERVATION", "UPSTREAM_DATA_NOT_AVAILABLE"}:
                outcomes[(scope, month)] = "NO_VALID_OBSERVATION"
            if self.definition.dataset_id == "sentinel2_water_quality":
                has_observation = conn.execute(
                    """SELECT 1 FROM water_quality
                       WHERE reservoir_id=? AND substr(date,1,7)=? LIMIT 1""",
                    (scope, month),
                ).fetchone()
                if not has_observation:
                    outcomes[(scope, month)] = "NO_VALID_OBSERVATION"
            elif self.definition.dataset_id == "lake_sentinel2_condition":
                lake_observation = conn.execute(
                    """SELECT period_status FROM lake_observation
                       WHERE lake_id=? AND zone_id='WHOLE_LAKE'
                         AND variable='open_water_area_km2'
                         AND substr(observation_time,1,7)=? AND is_current=1
                       ORDER BY observation_id DESC LIMIT 1""",
                    (scope, month),
                ).fetchone()
                if not lake_observation or lake_observation["period_status"] == "NO_VALID_OBSERVATION":
                    outcomes[(scope, month)] = "NO_VALID_OBSERVATION"
        inserted, revised, unchanged = store.record_source_items(
            conn,
            dataset_id=self.definition.dataset_id,
            daily_run_id=self.context.daily_run_id,
            items=check.items,
        )
        if self.definition.config.get("aoi_scope") in {"reservoir", "lake"}:
            self._record_processed_scenes(conn, check.items, outcomes)
        return UpdateResult(
            self.definition.dataset_id,
            inserted=inserted,
            revised=revised,
            unchanged=unchanged + check.unchanged_count,
            outputs_recomputed=recomputed_groups,
            latest_local_after=check.latest_upstream,
            affected_periods=affected,
        )

    def _lake_bboxes(self) -> dict[str, list[float]]:
        """Return query-only AOIs; these are never used as analytical masks."""
        configured = set(self.definition.config.get("lakes") or ())
        selected = {value.lower() for value in (self.context.lake_ids or ())}
        return {
            lake.lake_id: list(lake.geometry.discovery_bbox)
            for lake in load_lakes(
                self.context.root / "config" / "northern_lakes.yaml",
                root=self.context.root,
            )
            if lake.enabled
            and lake.geometry.query_aoi_status == "QUERY_AOI_ONLY"
            and (not configured or lake.lake_id in configured)
            and (not selected or lake.lake_id.lower() in selected)
        }


class LakeEarthEngineAdapter(EarthEngineCommandAdapter):
    """Lake scene adapter gated by approved boundary and scientific methods."""

    def _processor_dataset_id(self) -> str:
        command = list(self.definition.config.get("command") or ())
        if "--dataset" not in command:
            raise ValueError(
                f"{self.definition.dataset_id} lake command has no --dataset argument"
            )
        index = command.index("--dataset") + 1
        if index >= len(command):
            raise ValueError(
                f"{self.definition.dataset_id} lake command has no dataset value"
            )
        return str(command[index])

    def _lake_definitions(self) -> dict[str, Any]:
        return {
            lake.lake_id: lake
            for lake in load_lakes(
                self.context.root / "config" / "northern_lakes.yaml",
                root=self.context.root,
            )
        }

    @staticmethod
    def _scene_ids(value: Any) -> set[str]:
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except ValueError:
                return set()
        return {_canonical_scene_id(item) for item in (value or ()) if item}

    @staticmethod
    def _source_hash(item: SourceItem) -> str:
        """Return the upstream-only hash, excluding INWO processing governance."""
        return str(item.metadata.get("source_hash") or item.input_hash)

    @staticmethod
    def _provider_identity_changed(
        previous: dict[str, Any] | None,
        current: dict[str, Any],
    ) -> bool | None:
        """Compare provider facts only; processing/configuration changes are excluded."""
        if not previous:
            return None
        compared = False
        for key in ("scene_id", "system_id", "system_time_start", "system_version"):
            old_value = previous.get(key)
            new_value = current.get(key)
            if old_value is None or new_value is None:
                continue
            compared = True
            if key in {"scene_id", "system_id"}:
                if _canonical_scene_id(old_value) != _canonical_scene_id(new_value):
                    return True
            elif str(old_value) != str(new_value):
                return True
        return False if compared else None

    @staticmethod
    def _active_source_record(
        conn: sqlite3.Connection,
        dataset_id: str,
        record_key: str,
    ) -> dict[str, Any] | None:
        row = conn.execute(
            """SELECT source_record_id,source_version,input_hash,metadata_json
               FROM source_record
               WHERE dataset_id=? AND record_key=? AND status='ACTIVE'
               ORDER BY source_record_id DESC LIMIT 1""",
            (dataset_id, record_key),
        ).fetchone()
        if row is None:
            return None
        try:
            metadata = json.loads(row["metadata_json"] or "{}")
        except ValueError:
            metadata = {}
        return {
            "source_record_id": row["source_record_id"],
            "source_version": row["source_version"],
            "input_hash": row["input_hash"],
            "metadata": metadata,
        }

    def _identity_plan_row(
        self,
        item: SourceItem,
        *,
        classification: str,
        state: dict[str, Any] | None,
        local_record: dict[str, Any] | None,
        local_match: bool,
        reason: str,
    ) -> dict[str, Any]:
        metadata = item.metadata or {}
        previous_metadata = (local_record or {}).get("metadata") or {}
        return {
            "dataset_id": self.definition.dataset_id,
            "lake_id": item.scope_key,
            "source_scene_id": metadata.get("image_id") or metadata.get("index") or item.record_key,
            "source_record_id": item.record_key,
            "acquisition_time": item.source_time,
            "provider_version": metadata.get("provider_version") or item.source_version,
            "source_hash": self._source_hash(item),
            "local_match": local_match,
            "local_match_basis": reason,
            "local_processing_run_id": state.get("lake_processing_run_id") if state else None,
            "local_dependency_hash": state.get("dependency_hash") if state else None,
            "local_provider_version": (
                previous_metadata.get("provider_version")
                or (local_record or {}).get("source_version")
            ),
            "local_source_hash": (
                previous_metadata.get("source_hash")
                or (local_record or {}).get("input_hash")
            ),
            "classification": classification,
            "execution_classification": (
                "UNCHANGED" if classification == "UNCHANGED" else "PROCESS"
            ),
        }

    @staticmethod
    def _source_date(value: str | None) -> date | None:
        if not value:
            return None
        try:
            return date.fromisoformat(str(value)[:10])
        except ValueError:
            return None

    def _apply_production_cutover(
        self,
        check: SourceCheck,
        *,
        static: bool,
    ) -> SourceCheck:
        """Keep provider classification intact while filtering executable backlog."""
        lakes = self._lake_definitions()
        plan_by_record = {
            (str(row.get("lake_id")), str(row.get("source_record_id"))): row
            for row in check.identity_plan
        }
        actionable: list[SourceItem] = []
        for item in check.items:
            row = plan_by_record[(item.scope_key, item.record_key)]
            activation = lakes[item.scope_key].update.get("production_activation") or {}
            cutover_raw = activation.get("cutover_date")
            cutover = self._source_date(str(cutover_raw)) if cutover_raw else None
            acquisition = self._source_date(item.source_time)
            include_pre_cutover = bool(
                activation.get("process_pre_cutover_backlog")
                or self.context.include_backlog
            )
            if static:
                row["execution_classification"] = "PROCESS"
                row["execution_reason"] = "STATIC_REFERENCE_VERSION_CHANGE"
            elif include_pre_cutover:
                row["execution_classification"] = "PROCESS"
                row["execution_reason"] = (
                    "EXPLICIT_BOUNDED_BACKFILL"
                    if self.context.include_backlog
                    else "CONFIGURED_PRE_CUTOVER_BACKLOG"
                )
            elif cutover is None:
                row["execution_classification"] = "BACKLOG_PENDING"
                row["execution_reason"] = "CUTOVER_DATE_NOT_CONFIGURED_FAIL_CLOSED"
            elif acquisition is None:
                row["execution_classification"] = "BACKLOG_PENDING"
                row["execution_reason"] = "ACQUISITION_DATE_UNAVAILABLE_FAIL_CLOSED"
            elif acquisition < cutover:
                row["execution_classification"] = "BACKLOG_PENDING"
                row["execution_reason"] = "ACQUIRED_BEFORE_PRODUCTION_CUTOVER"
            else:
                row["execution_classification"] = "PROCESS"
                row["execution_reason"] = "ACQUIRED_ON_OR_AFTER_PRODUCTION_CUTOVER"
            row["cutover_date"] = str(cutover_raw) if cutover_raw else None
            if row["execution_classification"] == "PROCESS":
                actionable.append(item)
        check.items = actionable
        return check

    def _run_has_current_products(
        self,
        conn: sqlite3.Connection,
        *,
        lake_id: str,
        month: str,
        dependency_hash: str,
        output: dict[str, Any],
    ) -> bool:
        """Confirm that a completed run still owns all current scientific products."""
        processing_version = str(self.definition.config.get("processing_version"))
        boundary_checksum = str(output.get("boundary_checksum") or "")
        expected_scenes = self._scene_ids(output.get("scene_ids"))
        expected_observations = int(output.get("observation_count", -1))
        expected_rasters = int(output.get("raster_count", output.get("rasters", -1)))
        if expected_observations < 0 or expected_rasters < 0:
            return False

        observation_rows = conn.execute(
            """SELECT source_scene_ids_json FROM lake_observation
               WHERE lake_id=? AND substr(observation_time,1,7)=?
                 AND processing_version=? AND geometry_checksum=? AND is_current=1""",
            (lake_id, month, processing_version, boundary_checksum),
        ).fetchall()
        raster_rows = conn.execute(
            """SELECT source_scene_ids_json FROM lake_raster_asset
               WHERE lake_id=? AND substr(period_start,1,7)=?
                 AND processing_version=? AND geometry_checksum=?
                 AND dependency_hash=? AND is_current=1""",
            (
                lake_id,
                month,
                processing_version,
                boundary_checksum,
                dependency_hash,
            ),
        ).fetchall()
        if len(observation_rows) != expected_observations or len(raster_rows) != expected_rasters:
            return False
        if expected_observations + expected_rasters == 0:
            return False
        return all(
            self._scene_ids(row[0]) == expected_scenes
            for row in (*observation_rows, *raster_rows)
        )

    def _scientific_run_state(
        self, conn: sqlite3.Connection
    ) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
        """Read the controlled processor's authoritative completed/failed source sets."""
        processor_dataset = self._processor_dataset_id()
        lakes = self._lake_definitions()
        completed: dict[tuple[str, str], dict[str, Any]] = {}
        retryable: dict[tuple[str, str], dict[str, Any]] = {}
        rows = conn.execute(
            """SELECT lake_processing_run_id,lake_id,period_start,dependency_hash,
                      status,completed_at,output_json
               FROM lake_processing_run WHERE dataset_id=?
               ORDER BY completed_at""",
            (processor_dataset,),
        ).fetchall()
        for row in rows:
            lake_id = str(row["lake_id"])
            lake = lakes.get(lake_id)
            if lake is None:
                continue
            try:
                output = json.loads(row["output_json"] or "{}")
            except ValueError:
                continue
            if output.get("boundary_checksum") != lake.geometry.approved_geometry_checksum:
                continue
            state = {
                "lake_id": lake_id,
                "lake_processing_run_id": str(row["lake_processing_run_id"]),
                "month": str(row["period_start"])[:7],
                "dependency_hash": str(row["dependency_hash"]),
                "status": str(row["status"]),
                "completed_at": row["completed_at"],
                "scene_ids": self._scene_ids(output.get("scene_ids")),
                "source_identities": {
                    _canonical_scene_id(
                        value.get("scene_id") or value.get("system_id")
                    ): dict(value)
                    for value in (output.get("source_identities") or ())
                    if value.get("scene_id") or value.get("system_id")
                },
                "output": output,
            }
            key = (lake_id, state["month"])
            if state["status"] == "COMPLETED" and self._run_has_current_products(
                conn,
                lake_id=lake_id,
                month=state["month"],
                dependency_hash=state["dependency_hash"],
                output=output,
            ):
                completed[key] = state
                retryable.pop(key, None)
            elif state["status"] in {"FAILED", "SOURCE_SCHEMA_CHANGED"} and key not in completed:
                retryable[key] = state
        return completed, retryable

    def _controlled_dependency_hash(
        self,
        *,
        lake_id: str,
        month: str,
        items: list[SourceItem],
    ) -> str | None:
        identities = [
            item.metadata.get("processor_source_identity")
            for item in items
            if item.metadata.get("processor_source_identity") is not None
        ]
        if len(identities) != len(items):
            return None
        try:
            from core.analytics.lakes.processor import _dependency_hash

            lake = self._lake_definitions()[lake_id]
            metadata = json.loads(
                lake.geometry.provisional_metadata_path.read_text(encoding="utf-8")
            )
            return _dependency_hash(
                lake,
                metadata,
                dataset=self._processor_dataset_id(),
                month=month,
                source_identities=sorted(
                    identities,
                    key=lambda value: (
                        str(value.get("system_id") or ""),
                        str(value.get("scene_id") or ""),
                    ),
                ),
                upstream_input_hash=None,
            )
        except (KeyError, OSError, ValueError):
            return None

    def _query_items(self) -> list[SourceItem]:
        if self.definition.expected_cadence != "STATIC_VERSIONED":
            items = super()._query_items()
            lakes = self._lake_definitions()
            governed = []
            for item in items:
                lake = lakes[item.scope_key]
                metadata = {
                    **item.metadata,
                    "source_hash": item.input_hash,
                    "governed_processing_input_hash": _canonical_hash({
                        "source_identity": item.input_hash,
                        "lake_id": item.scope_key,
                        "boundary_checksum": lake.geometry.approved_geometry_checksum,
                        "lake_configuration_version": lake.configuration_version,
                        "processing_version": self.definition.config.get("processing_version"),
                    }),
                    "boundary_checksum": lake.geometry.approved_geometry_checksum,
                    "lake_configuration_version": lake.configuration_version,
                    "processing_version": self.definition.config.get("processing_version"),
                }
                governed.append(SourceItem(
                    **{
                        **item.__dict__,
                        # Source inventory identity must remain provider-only. Processing,
                        # boundary, and configuration dependencies are tracked separately.
                        "input_hash": item.input_hash,
                        "metadata": metadata,
                    }
                ))
            return governed
        try:
            import ee

            project = os.getenv("GEE_PROJECT_ID")
            ee.Initialize(project=project) if project else ee.Initialize()
            items = []
            for asset_id in self.definition.config.get("collections", []):
                metadata = ee.data.getAsset(asset_id)
                update_time = (
                    metadata.get("updateTime")
                    or metadata.get("startTime")
                )
                identity = _canonical_hash(metadata)
                for lake_id in self._lake_bboxes():
                    lake = self._lake_definitions()[lake_id]
                    processor_identity = {
                        "scene_id": asset_id,
                        "system_id": metadata.get("name", asset_id),
                        "system_time_start": metadata.get("startTime"),
                        "system_version": metadata.get("updateTime") or metadata.get("name"),
                    }
                    items.append(SourceItem(
                        record_key=f"{lake_id}:{asset_id}",
                        source_version=f"{self.definition.version}:{identity[:16]}",
                        source_time=update_time,
                        input_hash=identity,
                        scope_key=lake_id,
                        metadata={
                            "collection": asset_id,
                            "image_id": asset_id,
                            "index": asset_id.rsplit("/", 1)[-1],
                            "acquisition_time": update_time,
                            "provider_version": metadata.get("name"),
                            "source_hash": identity,
                            "governed_processing_input_hash": _canonical_hash({
                                "asset_identity": identity,
                                "lake_id": lake_id,
                                "boundary_checksum": lake.geometry.approved_geometry_checksum,
                                "lake_configuration_version": lake.configuration_version,
                                "processing_version": self.definition.config.get(
                                    "processing_version"
                                ),
                            }),
                            "processor_source_identity": processor_identity,
                            "boundary_checksum": lake.geometry.approved_geometry_checksum,
                            "lake_configuration_version": lake.configuration_version,
                            "processing_version": self.definition.config.get(
                                "processing_version"
                            ),
                            "aoi_id": lake_id,
                        },
                    ))
            return items
        except Exception as exc:
            raise SourceUnavailableError(
                f"Earth Engine static lake asset poll failed: {exc}"
            ) from exc

    def check(self, conn: sqlite3.Connection) -> SourceCheck:
        items = self._query_items()
        completed, retryable = self._scientific_run_state(conn)
        processor_dataset = self._processor_dataset_id()
        static = self.definition.expected_cadence == "STATIC_VERSIONED"
        grouped: dict[tuple[str, str], list[SourceItem]] = {}
        for item in items:
            month = "STATIC" if static else _month_from_time(item.source_time)
            grouped.setdefault((item.scope_key, month), []).append(item)

        completed_by_group: dict[tuple[str, str], dict[str, Any]] = {}
        retryable_by_group: dict[tuple[str, str], dict[str, Any]] = {}
        for group_key in grouped:
            lake_id, month = group_key
            if static:
                candidates = [state for key, state in completed.items() if key[0] == lake_id]
                failed = [state for key, state in retryable.items() if key[0] == lake_id]
                if candidates:
                    completed_by_group[group_key] = candidates[-1]
                elif failed:
                    retryable_by_group[group_key] = failed[-1]
            else:
                if (lake_id, month) in completed:
                    completed_by_group[group_key] = completed[(lake_id, month)]
                elif (lake_id, month) in retryable:
                    retryable_by_group[group_key] = retryable[(lake_id, month)]

        changed: list[SourceItem] = []
        identity_plan: list[dict[str, Any]] = []
        unchanged = 0
        local_times: list[str] = []
        used_scientific_fallback = False
        source_set_warnings: list[str] = []
        for group_key, group_items in grouped.items():
            state = completed_by_group.get(group_key)
            run_scenes = state["scene_ids"] if state else set()
            catalog_scenes = {
                _canonical_scene_id(item.metadata.get("index") or item.metadata.get("image_id"))
                for item in group_items
            }
            dependency_matches = None
            if state and catalog_scenes == run_scenes:
                controlled_hash = self._controlled_dependency_hash(
                    lake_id=group_key[0],
                    month=state["month"],
                    items=group_items,
                )
                dependency_matches = (
                    controlled_hash == state["dependency_hash"]
                    if controlled_hash is not None and processor_dataset != "landsat"
                    else None
                )
            source_set_lost_scenes = bool(state and run_scenes - catalog_scenes)
            if source_set_lost_scenes:
                source_set_warnings.append(
                    f"{group_key[0]}:{group_key[1]} completed source IDs absent upstream: "
                    + ",".join(sorted(run_scenes - catalog_scenes))
                )
            for item in group_items:
                kind = store.classify_source_item(conn, self.definition.dataset_id, item)
                processing_pending = False
                metadata = item.metadata or {}
                local_record = self._active_source_record(
                    conn,
                    self.definition.dataset_id,
                    item.record_key,
                )
                if kind == "unchanged" and metadata.get("image_id"):
                    processing_version = self.definition.config.get(
                        "processing_version", self.definition.version
                    )
                    processed = conn.execute(
                        """SELECT 1 FROM processed_scene
                           WHERE dataset_id=? AND source_image_id=? AND aoi_id=?
                             AND processing_version=? AND input_hash=?
                             AND status IN ('COMPLETED','NO_VALID_OBSERVATION')
                           LIMIT 1""",
                        (
                            self.definition.dataset_id,
                            metadata["image_id"],
                            item.scope_key,
                            processing_version,
                            item.input_hash,
                        ),
                    ).fetchone()
                    processing_pending = processed is None

                scene_id = _canonical_scene_id(
                    metadata.get("index") or metadata.get("image_id")
                )
                current_provider_identity = metadata.get("processor_source_identity") or {
                    "scene_id": metadata.get("index") or scene_id,
                    "system_id": metadata.get("system_id") or metadata.get("image_id"),
                    "system_time_start": metadata.get("system_time_start"),
                    "system_version": metadata.get("system_version")
                    or metadata.get("provider_version"),
                }
                prior_provider_identity = (
                    state.get("source_identities", {}).get(scene_id) if state else None
                )
                provider_changed = self._provider_identity_changed(
                    prior_provider_identity,
                    current_provider_identity,
                )
                if provider_changed is None and local_record:
                    previous_metadata = local_record["metadata"]
                    previous_version = previous_metadata.get("provider_version")
                    current_version = metadata.get("provider_version")
                    previous_source_hash = previous_metadata.get("source_hash")
                    if previous_version is not None and current_version is not None:
                        provider_changed = str(previous_version) != str(current_version)
                    elif previous_source_hash is not None:
                        provider_changed = str(previous_source_hash) != self._source_hash(item)
                    elif local_record["source_version"] != item.source_version:
                        provider_changed = True

                if state is not None and scene_id in run_scenes:
                    if provider_changed is True:
                        classification = "REVISED"
                        change_kind = "revised"
                        reason = "UPSTREAM_PROVIDER_IDENTITY_CHANGED"
                        changed.append(SourceItem(
                            **{**item.__dict__, "change_kind": change_kind}
                        ))
                    else:
                        classification = "UNCHANGED"
                        unchanged += 1
                        used_scientific_fallback = True
                        if item.source_time:
                            local_times.append(item.source_time)
                        if prior_provider_identity:
                            reason = "COMPLETED_PROVIDER_IDENTITY_MATCH"
                        elif dependency_matches is False:
                            reason = (
                                "COMPLETED_SCENE_ID_MATCH_PROCESSING_DEPENDENCY_DIFF_IGNORED"
                            )
                        else:
                            reason = "COMPLETED_SCENE_ID_MATCH_LEGACY_PROVIDER_SNAPSHOT_UNAVAILABLE"
                    identity_plan.append(self._identity_plan_row(
                        item,
                        classification=classification,
                        state=state,
                        local_record=local_record,
                        local_match=True,
                        reason=reason,
                    ))
                elif kind == "unchanged" and not processing_pending:
                    unchanged += 1
                    if item.source_time:
                        local_times.append(item.source_time)
                    identity_plan.append(self._identity_plan_row(
                        item,
                        classification="UNCHANGED",
                        state=state,
                        local_record=local_record,
                        local_match=True,
                        reason="SOURCE_RECORD_AND_PROCESSED_SCENE_MATCH",
                    ))
                else:
                    failed_state = retryable_by_group.get(group_key)
                    retry_match = bool(failed_state and scene_id in failed_state["scene_ids"])
                    if retry_match or processing_pending:
                        change_kind = "retry_required"
                        classification = "RETRY_REQUIRED"
                        reason = (
                            "PREVIOUS_SCIENTIFIC_RUN_FAILED"
                            if retry_match
                            else "SOURCE_INVENTORIED_BUT_SCIENTIFIC_PROCESSING_INCOMPLETE"
                        )
                    elif kind == "revised" and provider_changed is not True:
                        change_kind = "retry_required"
                        classification = "RETRY_REQUIRED"
                        reason = "PROCESSING_OR_GOVERNANCE_IDENTITY_CHANGED_UPSTREAM_UNCHANGED"
                    elif kind == "revised":
                        change_kind = "revised"
                        classification = "REVISED"
                        reason = "UPSTREAM_PROVIDER_IDENTITY_CHANGED"
                    else:
                        change_kind = "new"
                        classification = "NEW"
                        reason = "NO_COMPLETED_LOCAL_SCIENTIFIC_IDENTITY"
                    changed.append(SourceItem(
                        **{**item.__dict__, "change_kind": change_kind}
                    ))
                    identity_plan.append(self._identity_plan_row(
                        item,
                        classification=classification,
                        state=failed_state or state,
                        local_record=local_record,
                        local_match=bool(failed_state or local_record),
                        reason=reason,
                    ))

        source_times = [item.source_time for item in items if item.source_time is not None]
        freshness_status = (
            "SOURCE_METADATA_INCOMPLETE" if items and not source_times else None
        )
        local_state_source = (
            "lake_processing_run+current_lake_products"
            if used_scientific_fallback
            else "source_record+processed_scene"
            if local_times
            else None
        )
        if not items and processor_dataset == "imerg":
            lake_ids = tuple(self._lake_bboxes())
            row = None
            if lake_ids:
                row = conn.execute(
                    """SELECT status FROM lake_processing_run
                       WHERE lake_id IN ({}) AND dataset_id='imerg'
                         AND status IN ('UPSTREAM_DATA_NOT_AVAILABLE','NO_VALID_OBSERVATION')
                       ORDER BY completed_at DESC LIMIT 1""".format(
                        ",".join("?" for _ in lake_ids)
                    ),
                    lake_ids,
                ).fetchone()
            if row:
                freshness_status = str(row["status"])
                local_state_source = "lake_processing_run"
        relevant_lakes = set(self._lake_bboxes())
        relevant_completed = [
            state for state in completed.values() if state["lake_id"] in relevant_lakes
        ]
        latest_local = max(local_times, default=None)
        if latest_local is None and not static and relevant_completed:
            latest_month = max(state["month"] for state in relevant_completed)
            latest_local = f"{latest_month}-01T00:00:00Z"
            local_state_source = "lake_processing_run+current_lake_products"
        local_identity = None
        if relevant_completed:
            latest_state = max(
                relevant_completed, key=lambda state: str(state["completed_at"] or "")
            )
            local_identity = latest_state["dependency_hash"]
        warning = None
        if source_set_warnings:
            warning = "; ".join(source_set_warnings)
        check = SourceCheck(
            dataset_id=self.definition.dataset_id,
            checked_at=_utc_now(),
            latest_upstream=max(source_times, default=None),
            latest_local=latest_local,
            items=changed,
            unchanged_count=unchanged,
            warning=warning,
            freshness_status=freshness_status,
            local_state_source=local_state_source,
            local_identity=local_identity,
            identity_plan=identity_plan,
        )
        check = self._apply_production_cutover(check, static=static)
        return self._apply_publication_gate(check)

    def _publication_blocks(self) -> dict[str, str]:
        configured = set(self.definition.config.get("lakes") or ())
        selected = {value.lower() for value in (self.context.lake_ids or ())}
        return {
            lake.lake_id: (
                "PROVISIONAL_BOUNDARY_GENERATION_PENDING"
                if not lake.processing_ready
                else "CONTROLLED_PILOT_PENDING"
            )
            for lake in load_lakes(
                self.context.root / "config" / "northern_lakes.yaml",
                root=self.context.root,
            )
            if (not configured or lake.lake_id in configured)
            and (not selected or lake.lake_id.lower() in selected)
            and not lake.daily_processing_enabled
        }

    def _blocked(self) -> list[str]:
        return sorted(self._publication_blocks())

    def _apply_publication_gate(self, check: SourceCheck) -> SourceCheck:
        blocks = self._publication_blocks()
        if blocks:
            gate_warning = (
                "source catalog was checked via QUERY_AOI_ONLY, but daily scientific "
                "publication remains gated: "
                + ", ".join(f"{lake_id}={reason}" for lake_id, reason in sorted(blocks.items()))
            )
            check.warning = f"{check.warning}; {gate_warning}" if check.warning else gate_warning
        return check

    def run(self, conn: sqlite3.Connection, check: SourceCheck) -> UpdateResult:
        blocks = self._publication_blocks()
        if blocks:
            if self.context.no_publish:
                return UpdateResult(
                    self.definition.dataset_id,
                    unchanged=check.unchanged_count,
                    warning="--no-publish: lake source inventory was not written",
                )
            inserted, revised, unchanged = store.record_source_items(
                conn,
                dataset_id=self.definition.dataset_id,
                daily_run_id=self.context.daily_run_id,
                items=check.items,
            )
            return UpdateResult(
                self.definition.dataset_id,
                inserted=inserted,
                revised=revised,
                unchanged=unchanged + check.unchanged_count,
                latest_local_after=check.latest_upstream,
                warning=(
                    "no scene was marked processed and no scientific output was written: "
                    + ", ".join(
                        f"{lake_id}={reason}" for lake_id, reason in sorted(blocks.items())
                    )
                ),
            )
        return super().run(conn, check)


class EarthEngineInventoryAdapter(EarthEngineCommandAdapter):
    """Version-check a static Earth Engine asset without reprocessing it."""

    def _query_items(self) -> list[SourceItem]:
        try:
            import ee

            project = os.getenv("GEE_PROJECT_ID")
            ee.Initialize(project=project) if project else ee.Initialize()
            items = []
            for asset_id in self.definition.config.get("collections", []):
                metadata = ee.data.getAsset(asset_id)
                identity = _canonical_hash(metadata)
                update_time = metadata.get("updateTime") or metadata.get("startTime")
                items.append(
                    SourceItem(
                        record_key=asset_id,
                        source_version=f"{self.definition.version}:{identity[:16]}",
                        source_time=update_time,
                        input_hash=identity,
                        metadata=metadata,
                    )
                )
            return items
        except Exception as exc:
            raise SourceUnavailableError(
                f"Earth Engine asset inventory failed: {exc}"
            ) from exc

    def run(self, conn: sqlite3.Connection, check: SourceCheck) -> UpdateResult:
        if self.context.no_publish:
            return UpdateResult(self.definition.dataset_id, unchanged=check.unchanged_count)
        inserted, revised, unchanged = store.record_source_items(
            conn,
            dataset_id=self.definition.dataset_id,
            daily_run_id=self.context.daily_run_id,
            items=check.items,
        )
        return UpdateResult(
            self.definition.dataset_id,
            inserted=inserted,
            revised=revised,
            unchanged=unchanged + check.unchanged_count,
            latest_local_after=check.latest_upstream,
            warning=(
                "static source version changed; dependent historical recomputation "
                "requires controlled validation"
                if check.items
                else None
            ),
        )


class Sentinel3Adapter(EarthEngineCommandAdapter):
    """CDSE scene-identity polling with the existing bounded SLSTR processor."""

    def _query_items(self) -> list[SourceItem]:
        try:
            from core.ingestion.wst_sentinel3 import (
                Sentinel3WSTProvider,
                acquisition_time_from_name,
            )

            provider = Sentinel3WSTProvider()
            bboxes = self._reservoir_bboxes()
            now_month = datetime.now(timezone.utc).strftime("%Y-%m")
            start_month = (
                str(self.context.from_date)[:7]
                if self.context.from_date
                else _month_shift(now_month, -1)
            )
            end_month = str(self.context.to_date)[:7] if self.context.to_date else now_month
            items: list[SourceItem] = []
            for reservoir_id, bbox in bboxes.items():
                center_lon = (bbox[0] + bbox[2]) / 2.0
                center_lat = (bbox[1] + bbox[3]) / 2.0
                for month_index in range(
                    0,
                    (
                        int(end_month[:4]) * 12
                        + int(end_month[5:7])
                        - int(start_month[:4]) * 12
                        - int(start_month[5:7])
                        + 1
                    ),
                ):
                    month = _month_shift(start_month, month_index)
                    products = provider._cdse().search(
                        center_lon,
                        center_lat,
                        f"{month}-01T00:00:00.000Z",
                        f"{_month_shift(month, 1)}-01T00:00:00.000Z",
                    )
                    for product in provider._select_products(products):
                        metadata = {
                            "image_id": product["Name"],
                            "product_id": product["Id"],
                            "content_length": product.get("ContentLength"),
                            "aoi_id": reservoir_id,
                            "acquisition_time": acquisition_time_from_name(product["Name"]),
                        }
                        identity = _canonical_hash(metadata)
                        items.append(
                            SourceItem(
                                record_key=f"{reservoir_id}:{product['Id']}",
                                source_version=f"{self.definition.version}:{identity[:16]}",
                                source_time=metadata["acquisition_time"],
                                input_hash=identity,
                                scope_key=reservoir_id,
                                metadata=metadata,
                            )
                        )
            return items
        except Exception as exc:
            raise SourceUnavailableError(f"Copernicus SLSTR catalog poll failed: {exc}") from exc


class GraceSnapshotAdapter(EarthEngineCommandAdapter):
    """PO.DAAC metadata identity followed by checksum-verifying product ingest."""

    def _local_latest(self, conn: sqlite3.Connection) -> str | None:
        return conn.execute(
            "SELECT MAX(last_month) FROM grace_source_snapshot"
        ).fetchone()[0]

    def _query_items(self) -> list[SourceItem]:
        try:
            from core.ingestion import grace_podaac as provider

            provider.login()
            items: list[SourceItem] = []
            for product in provider.PRODUCTS.values():
                info = provider.discover_granule(product)
                granule = info.pop("granule")
                metadata = {
                    **info,
                    "internal_product_id": product.internal_id,
                    "collection_id": product.collection_id,
                    "provider_metadata": str(granule),
                }
                identity = _canonical_hash(metadata)
                items.append(
                    SourceItem(
                        record_key=product.internal_id,
                        source_version=f"{product.stamp_version}:{identity[:16]}",
                        source_time=info.get("source_time"),
                        input_hash=identity,
                        metadata=metadata,
                    )
                )
            return items
        except Exception as exc:
            raise SourceUnavailableError(f"PO.DAAC GRACE discovery failed: {exc}") from exc

    def check(self, conn: sqlite3.Connection) -> SourceCheck:
        check = super().check(conn)
        check.local_state_source = "grace_source_snapshot"
        if check.latest_upstream is None:
            check.freshness_status = "SOURCE_METADATA_INCOMPLETE"
            check.warning = (
                "PO.DAAC granule identity is stable, but provider revision/publication "
                "time metadata is unavailable"
            )
        return check

    def run(self, conn: sqlite3.Connection, check: SourceCheck) -> UpdateResult:
        if self.context.no_publish:
            return UpdateResult(self.definition.dataset_id, unchanged=check.unchanged_count)
        self._run_command([self.context.python, *self.definition.command])
        inserted, revised, unchanged = store.record_source_items(
            conn,
            dataset_id=self.definition.dataset_id,
            daily_run_id=self.context.daily_run_id,
            items=check.items,
        )
        latest = conn.execute(
            "SELECT MAX(last_month) FROM grace_source_snapshot"
        ).fetchone()[0]
        periods = {"nile_basin": {latest}} if latest else {}
        return UpdateResult(
            self.definition.dataset_id,
            inserted=inserted,
            revised=revised,
            unchanged=unchanged + check.unchanged_count,
            outputs_recomputed=1,
            latest_local_after=latest,
            affected_periods=periods,
        )


ADAPTERS = {
    "dahiti_altimetry": AltimetryAdapter,
    "local_altimetry": AltimetryAdapter,
    "local_inventory": LocalInventoryAdapter,
    "lake_configuration": LakeConfigurationAdapter,
    "earth_engine_command": EarthEngineCommandAdapter,
    "lake_earth_engine": LakeEarthEngineAdapter,
    "earth_engine_inventory": EarthEngineInventoryAdapter,
    "tail_command": Sentinel3Adapter,
    "grace_snapshot": GraceSnapshotAdapter,
    "reservoir_evidence_daily": ReservoirEvidenceDailyAdapter,
}


def build_adapter(definition: DatasetDefinition, context: UpdateContext) -> Adapter:
    try:
        adapter_class = ADAPTERS[definition.ingestion_adapter]
    except KeyError as exc:
        raise ValueError(
            f"no adapter implementation for {definition.ingestion_adapter!r} "
            f"({definition.dataset_id})"
        ) from exc
    return adapter_class(definition, context)
