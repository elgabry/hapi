"""Datum-aware shadow collectors for GERD reservoir-level evidence.

Collectors return immutable provider records and never publish V2 state.  The
caller must run physical QC, datum audit, and pointer eligibility checks.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from core.analytics.reservoir_governance import DatumAudit, audit_vertical_datum
from core.ingestion.altimetry_incremental import AltimetryRecord, normalize_timestamp
from core.ingestion.reservoir_source_lineage import ReservoirSourceIdentity

ATL13_COLLECTION = "C3565574351-NSIDC_CPRD"
SWOT_LAKESP_D_COLLECTION = "C3233944983-POCLOUD"
ATLAS_EPOCH = datetime(2018, 1, 1, tzinfo=timezone.utc)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class CollectedLevelEvidence:
    identity: ReservoirSourceIdentity
    level_m: float
    uncertainty_m: float | None
    vertical_datum: str
    datum_audit: DatumAudit
    quality_flags: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def eligible_for_verification(self) -> bool:
        return self.datum_audit.eligible_for_verification and bool(self.quality_flags.get("source_qc_pass", False))


class Dahiti27208Collector:
    """Normalize DAHITI target 27208 without collapsing provider revisions."""

    target_id = 27208
    station_id = "gerd_alti_dahiti_27208"
    reservoir_id = "GERD"
    collection_product_id = "DAHITI_API_V2_WATER_LEVEL"

    def records_from_frame(
        self,
        frame: pd.DataFrame,
        *,
        provider_version: str = "api-v2",
    ) -> list[AltimetryRecord]:
        level_column = "level_m" if "level_m" in frame else "water_level_m"
        uncertainty_column = "uncertainty_m" if "uncertainty_m" in frame else "uncertainty"
        if "date" not in frame or level_column not in frame:
            raise ValueError("DAHITI target 27208 response is missing date or level")
        records: list[AltimetryRecord] = []
        for raw in frame.to_dict("records"):
            when = normalize_timestamp(raw["date"])
            uncertainty = raw.get(uncertainty_column)
            row_lineage = {
                key: raw.get(key)
                for key in (
                    "contributing_missions",
                    "contributing_track_or_pass",
                    "reference_processing_version",
                    "reference_lineage_completeness",
                )
                if _present(raw.get(key))
            }
            row_lineage_hash = hashlib.sha256(
                json.dumps(row_lineage, sort_keys=True, default=str).encode("utf-8")
            ).hexdigest()[:12]
            row_provider_version = str(
                raw.get("reference_processing_version") or f"{provider_version}:lineage-{row_lineage_hash}"
            )
            records.append(
                AltimetryRecord(
                    station_id=self.station_id,
                    reservoir_id=self.reservoir_id,
                    observation_date=when,
                    level_m=float(raw[level_column]),
                    uncertainty_m=(None if uncertainty is None or pd.isna(uncertainty) else float(uncertainty)),
                    provider="DAHITI",
                    # Preserve the established production-ledger key. The
                    # canonical provider identity below carries target 27208,
                    # preventing an identity-format migration from appearing
                    # as thousands of scientific source revisions.
                    provider_record_id=f"{self.station_id}:{when}",
                    provider_version=row_provider_version,
                )
            )
        return sorted(records, key=lambda item: item.observation_date)

    def identities(self, records: Iterable[AltimetryRecord]) -> list[ReservoirSourceIdentity]:
        return [
            ReservoirSourceIdentity(
                source_family="REFERENCE_ALTIMETRY",
                provider="DAHITI",
                collection_product_id=self.collection_product_id,
                provider_record_id=f"27208:{record.observation_date}",
                acquisition_time=record.observation_date,
                provider_version=record.provider_version,
                content_checksum=record.record_hash,
                reservoir_id=self.reservoir_id,
            )
            for record in records
        ]


class ATL13V7Collector:
    """Read ATL13 v007 granules with provider datum and granule lineage intact."""

    beams = ("gt1l", "gt1r", "gt2l", "gt2r", "gt3l", "gt3r")
    plausible_levels_m = (500.0, 700.0)

    def __init__(
        self,
        datum_registry: Mapping[str, Any],
        *,
        reservoir_id: str = "GERD",
        min_points: int = 10,
        flat_clip_m: float = 1.0,
        reservoir_start_time: str = "2020-07-01T00:00:00Z",
        minimum_reservoir_cluster_level_m: float = 525.0,
    ):
        self.datum_registry = datum_registry
        self.reservoir_id = reservoir_id
        self.min_points = min_points
        self.flat_clip_m = flat_clip_m
        self.reservoir_start_date = normalize_timestamp(reservoir_start_time)[:10]
        self.minimum_reservoir_cluster_level_m = minimum_reservoir_cluster_level_m

    @staticmethod
    def _decode(value: Any) -> str:
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        return str(value)

    def collect_file(self, path: str | Path) -> list[CollectedLevelEvidence]:
        import h5py

        path = Path(path)
        checksum = sha256_file(path)
        name_match = re.search(r"(ATL13_\d{14}_\d+_007_\d+)", path.name)
        granule_id = name_match.group(1) if name_match else path.stem
        revision_match = re.search(r"_007_(\d+)", granule_id)
        provider_version = (
            f"ATL13-v007-revision-{revision_match.group(1)}" if revision_match else "ATL13-v007-revision-unknown"
        )
        rows: list[dict[str, Any]] = []
        with h5py.File(path, "r") as source:
            doi = self._decode(source.attrs.get("identifier_product_doi", ""))
            if "ATL13.007" not in doi:
                raise ValueError(f"{path}: not an ATL13 release 007 granule")
            for beam in self.beams:
                if beam not in source or "ht_ortho" not in source[beam]:
                    continue
                group = source[beam]
                heights = np.asarray(group["ht_ortho"][:], dtype="float64")
                ellipsoidal = (
                    np.asarray(group["ht_water_surf"][:], dtype="float64")
                    if "ht_water_surf" in group
                    else np.full(heights.shape, np.nan, dtype="float64")
                )
                latitudes = (
                    np.asarray(group["segment_lat"][:], dtype="float64")
                    if "segment_lat" in group
                    else np.full(heights.shape, np.nan, dtype="float64")
                )
                longitudes = (
                    np.asarray(group["segment_lon"][:], dtype="float64")
                    if "segment_lon" in group
                    else np.full(heights.shape, np.nan, dtype="float64")
                )
                delta_time = np.asarray(group["delta_time"][:], dtype="float64")
                if any(values.shape != heights.shape for values in (delta_time, ellipsoidal, latitudes, longitudes)):
                    raise ValueError(f"{path}:{beam}: height/time shape mismatch")
                for index, (height, ellipsoid_height, seconds) in enumerate(
                    zip(heights, ellipsoidal, delta_time, strict=True)
                ):
                    if not math.isfinite(height) or not math.isfinite(seconds):
                        continue
                    flags = {
                        key: int(group[key][index])
                        for key in ("qf_iwp", "qf_cloud", "qf_ice", "qf_stdev_lseg")
                        if key in group and len(group[key]) > index
                    }
                    rows.append(
                        {
                            "beam": beam,
                            "height": float(height),
                            "ellipsoidal_height": (
                                float(ellipsoid_height) if math.isfinite(ellipsoid_height) else None
                            ),
                            "latitude": float(latitudes[index]) if math.isfinite(latitudes[index]) else None,
                            "longitude": float(longitudes[index]) if math.isfinite(longitudes[index]) else None,
                            "time": ATLAS_EPOCH + timedelta(seconds=float(seconds)),
                            "flags": flags,
                        }
                    )
        if not rows:
            return []
        frame = pd.DataFrame(rows)
        frame = frame[frame["height"].between(*self.plausible_levels_m) & frame["time"].notna()].copy()
        frame["day"] = frame["time"].dt.strftime("%Y-%m-%d")
        audit = audit_vertical_datum(
            self.datum_registry,
            reservoir_id=self.reservoir_id,
            source_datum_key="atl13_v007_ht_ortho",
        )
        output: list[CollectedLevelEvidence] = []
        for day, group in frame.groupby("day"):
            dominant = group["height"].round(0).mode()
            if dominant.empty:
                continue
            near = group[(group["height"] - dominant.iloc[0]).abs() <= 1.5]
            median = float(near["height"].median())
            selected = group[(group["height"] - median).abs() <= self.flat_clip_m]
            if selected.empty:
                continue
            uncertainty = float(selected["height"].std(ddof=1)) if len(selected) > 1 else None
            acquisition = f"{day}T00:00:00Z"
            qc_reasons: list[str] = []
            if day < self.reservoir_start_date:
                qc_reasons.append("PRE_IMPOUNDMENT_OR_PRE_OPERATIONAL_PERIOD")
            if median < self.minimum_reservoir_cluster_level_m:
                qc_reasons.append("LIKELY_TAILWATER_OR_NON_RESERVOIR_CLUSTER")
            if len(selected) < self.min_points:
                qc_reasons.append("INSUFFICIENT_ALONG_TRACK_POINTS")
            record_id = f"{granule_id}:{day}"
            identity = ReservoirSourceIdentity(
                source_family="DIRECT_SATELLITE_ALTIMETRY",
                provider="NASA NSIDC",
                collection_product_id=ATL13_COLLECTION,
                provider_record_id=record_id,
                acquisition_time=acquisition,
                provider_version=provider_version,
                content_checksum=checksum,
                reservoir_id=self.reservoir_id,
            )
            output.append(
                CollectedLevelEvidence(
                    identity=identity,
                    level_m=float(selected["height"].median()),
                    uncertainty_m=uncertainty,
                    vertical_datum=audit.source_datum_id,
                    datum_audit=audit,
                    quality_flags={
                        "source_qc_pass": not qc_reasons,
                        "point_count": int(len(selected)),
                        "minimum_point_count": self.min_points,
                        "qc_reasons": qc_reasons,
                        "qc_policy": "ATL13_V007_GERD_EXISTING_EXTRACTION_POLICY_V1",
                    },
                    metadata={
                        "granule_path": str(path),
                        "granule_sha256": checksum,
                        "height_variable": "ht_ortho",
                        "height_semantics": "EGM2008_ORTHOMETRIC_MEAN_TIDE",
                        "orthometric_height_m": float(selected["height"].median()),
                        "ellipsoidal_height_m": (
                            float(selected["ellipsoidal_height"].dropna().median())
                            if selected["ellipsoidal_height"].notna().any()
                            else None
                        ),
                        "beams": sorted(set(selected["beam"])),
                        "track_cycle": _atl13_track_cycle(granule_id),
                        "along_track_sample_count": int(len(selected)),
                        "reservoir_intersection": {
                            "status": "QUERY_AOI_INTERSECTION_PENDING_ANALYTICAL_BOUNDARY",
                            "median_latitude": float(selected["latitude"].dropna().median())
                            if selected["latitude"].notna().any()
                            else None,
                            "median_longitude": float(selected["longitude"].dropna().median())
                            if selected["longitude"].notna().any()
                            else None,
                        },
                        "product_version": "007",
                        "geoid_reference_metadata": "ht_ortho=EGM2008 mean-tide; ht_water_surf=WGS84 ellipsoid",
                        "raw_quality_flags": selected["flags"].tolist(),
                    },
                )
            )
        return output

    def inventory(self, paths: Iterable[str | Path]) -> list[CollectedLevelEvidence]:
        records: list[CollectedLevelEvidence] = []
        for path in sorted({Path(item) for item in paths}):
            records.extend(self.collect_file(path))
        return self._deduplicate_provider_artifacts(records)

    @staticmethod
    def _scientific_fingerprint(record: CollectedLevelEvidence) -> str:
        """Hash extracted science without Earthdata request-wrapper metadata.

        Earthdata can return the same ATL13 provider granule through multiple
        subset requests.  Those HDF5 containers have different file checksums
        even when the selected scientific arrays and provider revision are
        identical.  Treating the request-wrapper checksum as a source revision
        creates false revisions and violates the provider-version contract.
        """
        metadata = {
            key: value
            for key, value in record.metadata.items()
            if key not in {"granule_path", "granule_sha256", "duplicate_provider_artifacts"}
        }
        payload = {
            "provider_record_id": record.identity.provider_record_id,
            "provider_version": record.identity.provider_version,
            "acquisition_time": record.identity.acquisition_time,
            "level_m": record.level_m,
            "uncertainty_m": record.uncertainty_m,
            "vertical_datum": record.vertical_datum,
            "quality_flags": record.quality_flags,
            "metadata": metadata,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
        ).hexdigest()

    @classmethod
    def _deduplicate_provider_artifacts(
        cls,
        records: Iterable[CollectedLevelEvidence],
    ) -> list[CollectedLevelEvidence]:
        """Collapse duplicate subset containers without hiding scientific changes."""
        grouped: dict[tuple[str, str], list[CollectedLevelEvidence]] = {}
        for record in records:
            key = (record.identity.provider_record_id, record.identity.provider_version)
            grouped.setdefault(key, []).append(record)

        output: list[CollectedLevelEvidence] = []
        for key in sorted(grouped):
            candidates = sorted(
                grouped[key],
                key=lambda item: str(item.metadata.get("granule_path") or ""),
            )
            fingerprints = {cls._scientific_fingerprint(item) for item in candidates}
            if len(fingerprints) != 1:
                raise ValueError(
                    "ATL13_PROVIDER_IDENTITY_CONTENT_CONFLICT: "
                    f"{key[0]} at {key[1]} has differing extracted scientific content"
                )
            selected = candidates[0]
            if len(candidates) > 1:
                artifacts = [
                    {
                        "path": str(item.metadata.get("granule_path") or ""),
                        "sha256": str(item.metadata.get("granule_sha256") or ""),
                    }
                    for item in candidates
                ]
                selected = replace(
                    selected,
                    metadata={
                        **dict(selected.metadata),
                        "duplicate_provider_artifacts": artifacts,
                        "source_lineage_deduplication": "IDENTICAL_SCIENCE_SAME_PROVIDER_GRANULE_VERSION",
                    },
                )
            output.append(selected)
        return output


class SWOTLakeSPDCollector:
    """Local Version-D LakeSP feature collector for controlled development.

    PO.DAAC discovery/download remains a scheduled infrastructure concern. This
    parser accepts governed Version-D shapefiles and preserves feature quality
    and datum fields before V2 publication eligibility is considered.
    """

    field_aliases = {
        "feature_id": ("lake_id", "obs_id", "prior_id", "feature_id"),
        "level_m": ("wse", "wse_mean", "height", "water_level"),
        "uncertainty_m": ("wse_u", "wse_uncert", "height_u", "wse_std"),
        "area_km2": ("area_total", "area", "water_area", "lake_area"),
        "time": ("time_str", "time", "obs_time", "pass_time"),
        "quality": ("quality_f", "quality", "wse_qual", "geoloc_qual"),
        "pass": ("pass", "pass_num", "pass_number"),
        "cycle": ("cycle", "cycle_num", "cycle_number"),
    }

    def __init__(
        self,
        datum_registry: Mapping[str, Any],
        *,
        reservoir_id: str = "GERD",
        approved_feature_ids: Iterable[str] = (),
    ):
        self.datum_registry = datum_registry
        self.reservoir_id = reservoir_id
        self.approved_feature_ids = {str(item) for item in approved_feature_ids}

    def discover(
        self,
        *,
        start_time: str,
        end_time: str,
        bounding_box: tuple[float, float, float, float],
        earthaccess_module=None,
    ) -> list[Any]:
        """Discover Version-D granules through Earthaccess/CMR without downloading."""
        if earthaccess_module is None:
            import earthaccess as earthaccess_module

        return list(
            earthaccess_module.search_data(
                concept_id=SWOT_LAKESP_D_COLLECTION,
                temporal=(start_time, end_time),
                bounding_box=bounding_box,
            )
        )

    def download(
        self,
        granules: Iterable[Any],
        destination: str | Path,
        *,
        earthaccess_module=None,
    ) -> list[Path]:
        """Download discovered granules; authentication remains Earthaccess-managed."""
        if earthaccess_module is None:
            import earthaccess as earthaccess_module

        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=True)
        downloaded = earthaccess_module.download(list(granules), local_path=str(destination))
        return [Path(item) for item in downloaded]

    @classmethod
    def _field(cls, columns: Iterable[str], logical: str) -> str | None:
        lookup = {str(column).lower(): str(column) for column in columns}
        return next((lookup[name] for name in cls.field_aliases[logical] if name in lookup), None)

    def collect_shapefile(
        self,
        path: str | Path,
        *,
        query_geometry=None,
    ) -> list[CollectedLevelEvidence]:
        import geopandas as gpd

        path = Path(path)
        frame = gpd.read_file(f"zip://{path}" if path.suffix.lower() == ".zip" else path)
        if query_geometry is not None:
            if frame.crs is None:
                raise ValueError(f"{path}: SWOT feature CRS is missing")
            query = gpd.GeoSeries([query_geometry], crs="EPSG:4326").to_crs(frame.crs).iloc[0]
            frame = frame[frame.geometry.intersects(query)]
        fields = {key: self._field(frame.columns, key) for key in self.field_aliases}
        missing = [key for key in ("feature_id", "level_m", "time") if fields[key] is None]
        if missing:
            raise ValueError(f"{path}: SWOT LakeSP_D fields missing: {missing}")
        checksum = sha256_file(path)
        audit = audit_vertical_datum(
            self.datum_registry,
            reservoir_id=self.reservoir_id,
            source_datum_key="swot_lakesp_d_wse",
        )
        output: list[CollectedLevelEvidence] = []
        for row in frame.itertuples(index=False):
            values = row._asdict()
            level = float(values[fields["level_m"]])
            if not math.isfinite(level):
                continue
            quality = values.get(fields["quality"]) if fields["quality"] else None
            source_qc_pass = quality in (None, 0, "0", "good", "GOOD")
            acquisition = normalize_timestamp(values[fields["time"]])
            feature_id = str(values[fields["feature_id"]])
            identifier_match = feature_id in self.approved_feature_ids
            association_status = (
                "APPROVED_GEOMETRY_AND_IDENTIFIER_MATCH"
                if query_geometry is not None and identifier_match
                else "AMBIGUOUS_RESERVOIR_ASSOCIATION"
            )
            source_qc_pass = source_qc_pass and association_status.startswith("APPROVED")
            uncertainty_raw = values.get(fields["uncertainty_m"]) if fields["uncertainty_m"] else None
            uncertainty = (
                float(uncertainty_raw) if uncertainty_raw is not None and not pd.isna(uncertainty_raw) else None
            )
            identity = ReservoirSourceIdentity(
                source_family="DIRECT_SATELLITE_ALTIMETRY",
                provider="NASA/JPL PO.DAAC",
                collection_product_id=SWOT_LAKESP_D_COLLECTION,
                provider_record_id=f"{path.stem}:{feature_id}:{acquisition}",
                acquisition_time=acquisition,
                provider_version=f"SWOT_LAKESP_D:{checksum[:12]}",
                content_checksum=checksum,
                reservoir_id=self.reservoir_id,
            )
            output.append(
                CollectedLevelEvidence(
                    identity=identity,
                    level_m=level,
                    uncertainty_m=uncertainty,
                    vertical_datum=audit.source_datum_id,
                    datum_audit=audit,
                    quality_flags={"source_qc_pass": source_qc_pass, "provider_quality": quality},
                    metadata={
                        "path": str(path),
                        "file_sha256": checksum,
                        "feature_id": feature_id,
                        "granule_id": path.stem,
                        "pass": values.get(fields["pass"]) if fields["pass"] else None,
                        "cycle": values.get(fields["cycle"]) if fields["cycle"] else None,
                        "surface_area": values.get(fields["area_km2"]) if fields["area_km2"] else None,
                        "geometry_wkt": getattr(row, "geometry", None).wkt
                        if getattr(row, "geometry", None) is not None
                        else None,
                        "reservoir_association_status": association_status,
                        "approved_identifier_match": identifier_match,
                        "geometry_match_required": True,
                        "raw_fields": {key: values.get(field) if field else None for key, field in fields.items()},
                    },
                )
            )
        return output


def _atl13_track_cycle(granule_id: str) -> dict[str, int | None]:
    """Decode the ATL13 RGT/cycle segment without guessing malformed names."""
    match = re.search(r"ATL13_\d{14}_(\d{4})(\d{2})\d{2}_007_", granule_id)
    return {
        "reference_ground_track": int(match.group(1)) if match else None,
        "cycle": int(match.group(2)) if match else None,
    }


def _present(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, float) and math.isnan(value):
        return False
    return True
