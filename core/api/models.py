"""SQLModel ORM tables for the INWO observatory DB (Phase 3 FastAPI backend).

Mirror of core/db/schema.sql. Works against the local SpatiaLite file today and
against PostGIS in production (same DDL, swap the engine URL). Geometry columns
are exposed as WKT strings (`*_wkt`); the binary `geom` is managed by the spatial
backend and not mapped here. Read-mostly: the API queries; the build_*.py pipeline
writes. Temporal columns are ISO-8601 TEXT (SQLite) / TIMESTAMP (PostGIS).
"""
from __future__ import annotations

from typing import Optional

from sqlmodel import Field, SQLModel


class ReservoirAsset(SQLModel, table=True):
    __tablename__ = "reservoir_assets"
    id: str = Field(primary_key=True)
    name: Optional[str] = None
    country: Optional[str] = None
    fsl_m: Optional[float] = None
    dead_m: Optional[float] = None
    hypsometry_json: Optional[str] = None      # {curve_version, gross_capacity_km3, ...}
    thresholds_json: Optional[str] = None
    geom_wkt: Optional[str] = None


class InsituStation(SQLModel, table=True):
    __tablename__ = "insitu_stations"
    id: str = Field(primary_key=True)
    reservoir_id: Optional[str] = Field(default=None, foreign_key="reservoir_assets.id")
    station_class: Optional[str] = None        # physical | satellite | model
    station_type: Optional[str] = None
    lat: Optional[float] = None
    lon: Optional[float] = None
    vertical_ref: Optional[str] = None
    datum_offset_m: Optional[float] = None
    provider: Optional[str] = None
    endpoint: Optional[str] = None
    license: Optional[str] = None
    status: Optional[str] = None
    fusion_role: Optional[str] = None
    source_json: Optional[str] = None
    geom_wkt: Optional[str] = None


class AltimetryReading(SQLModel, table=True):
    __tablename__ = "altimetry_readings"
    station_id: str = Field(primary_key=True)
    date: str = Field(primary_key=True)
    reservoir_id: Optional[str] = Field(default=None, foreign_key="reservoir_assets.id")
    level_m: Optional[float] = None
    uncertainty_m: Optional[float] = None
    source: Optional[str] = None               # DAHITI | Hydroweb


class GroundTruthAltimetry(SQLModel, table=True):
    """In-situ / legacy gauge & river altimetry series (data_nile)."""
    __tablename__ = "ground_truth_altimetry"
    series: str = Field(primary_key=True)
    date: str = Field(primary_key=True)
    kind: Optional[str] = None                 # lake | river
    waterbody: Optional[str] = None
    reservoir_id: Optional[str] = Field(default=None, foreign_key="reservoir_assets.id")
    level_m: Optional[float] = None
    uncertainty_m: Optional[float] = None
    source: Optional[str] = None


class HypsometryCurve(SQLModel, table=True):
    """Level -> area -> volume lookup, one row per (reservoir, version, level)."""
    __tablename__ = "hypsometry_curve"
    reservoir_id: str = Field(primary_key=True, foreign_key="reservoir_assets.id")
    version: str = Field(primary_key=True)
    level_m: float = Field(primary_key=True)
    area_km2: Optional[float] = None
    volume_km3: Optional[float] = None
    n_obs: Optional[int] = None


class WaterQuality(SQLModel, table=True):
    __tablename__ = "water_quality"
    reservoir_id: str = Field(primary_key=True, foreign_key="reservoir_assets.id")
    date: str = Field(primary_key=True)
    n_scenes: Optional[int] = None
    water_km2: Optional[float] = None
    ndci_mean: Optional[float] = None
    ndci_p90: Optional[float] = None
    fai_mean: Optional[float] = None
    red_mean: Optional[float] = None           # turbidity proxy
    bloom_km2: Optional[float] = None
    bloom_frac: Optional[float] = None         # RAW (may include sediment false positives)
    bloom_scr_frac: Optional[float] = None     # turbidity-SCREENED (true algae estimate)
    turbid_frac: Optional[float] = None
    source: Optional[str] = None


class Seismicity(SQLModel, table=True):
    __tablename__ = "seismicity"
    catalog: str = Field(primary_key=True)
    event_id: str = Field(primary_key=True)
    date: Optional[str] = None
    lat: Optional[float] = None
    lon: Optional[float] = None
    depth_km: Optional[float] = None
    magnitude: Optional[float] = None
    mag_type: Optional[str] = None
    qc_ok: Optional[int] = None
    geom_wkt: Optional[str] = None


class Provenance(SQLModel, table=True):
    __tablename__ = "provenance"
    rowid: Optional[int] = Field(default=None, primary_key=True)
    dataset: Optional[str] = None
    source: Optional[str] = None
    n_rows: Optional[int] = None
    span_start: Optional[str] = None
    span_end: Optional[str] = None
    fetched_or_built: Optional[str] = None
    git_commit: Optional[str] = None
    checksum: Optional[str] = None
    notes: Optional[str] = None
