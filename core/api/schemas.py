"""Pydantic API response schemas for the INWO Phase 3 dashboard.

These are the shapes the FastAPI endpoints return -- decoupled from the ORM tables
(core/api/models.py) so storage can change without breaking the frontend. Designed
around the dashboard's temporal queries:
  - water level: altimetry vs in-situ (unified, source-tagged)
  - volume & surface area: derived server-side by mapping level -> hypsometry_curve
  - raw NDCI vs sediment-screened algae fraction (bloom_frac vs bloom_scr_frac)
  - turbidity index

Endpoint sketch (all under /api/v1):
  GET /reservoirs                                    -> list[ReservoirSummary]
  GET /reservoirs/{id}/level?source=&start=&end=     -> TimeSeries[WaterLevelPoint]
  GET /reservoirs/{id}/storage?start=&end=           -> TimeSeries[StoragePoint]
  GET /reservoirs/{id}/quality?start=&end=           -> TimeSeries[WaterQualityPoint]
"""
from __future__ import annotations

from datetime import date as Date
from enum import Enum
from typing import Generic, Optional, TypeVar

from pydantic import BaseModel, Field
from pydantic.generics import GenericModel


class LevelSource(str, Enum):
    altimetry = "altimetry"    # DAHITI / Hydroweb satellite
    insitu = "insitu"          # physical gauge / ground_truth_altimetry
    fused = "fused"


# ---- point types (one timestamped observation) ---------------------------

class WaterLevelPoint(BaseModel):
    date: Date
    level_m: float
    uncertainty_m: Optional[float] = None
    source: LevelSource
    provider: Optional[str] = None            # DAHITI | Hydroweb | gauge name


class StoragePoint(BaseModel):
    """Derived: altimetry level mapped through the reservoir's hypsometry curve."""
    date: Date
    level_m: float
    area_km2: Optional[float] = None
    volume_km3: Optional[float] = None
    curve_version: str


class WaterQualityPoint(BaseModel):
    date: Date
    ndci_mean: Optional[float] = None
    ndci_p90: Optional[float] = None
    fai_mean: Optional[float] = None
    turbidity_red: Optional[float] = Field(None, description="B4 red reflectance; turbidity/SPM proxy")
    bloom_frac_raw: Optional[float] = Field(None, description="raw NDCI+FAI consensus; may be sediment")
    bloom_frac_screened: Optional[float] = Field(None, description="turbidity-screened true-algae estimate")
    turbid_frac: Optional[float] = None
    n_scenes: Optional[int] = None


# ---- generic time-series envelope -----------------------------------------

T = TypeVar("T")


class ProvenanceRef(BaseModel):
    source: str
    span_start: Optional[str] = None
    span_end: Optional[str] = None
    git_commit: Optional[str] = None
    checksum: Optional[str] = None
    notes: Optional[str] = None


class TimeSeries(GenericModel, Generic[T]):
    reservoir_id: str
    variable: str                             # "water_level" | "storage" | "water_quality"
    unit: Optional[str] = None
    n: int
    points: list[T]
    provenance: list[ProvenanceRef] = []


# ---- reservoir summary (dashboard landing) --------------------------------

class ReservoirSummary(BaseModel):
    id: str
    name: Optional[str] = None
    country: Optional[str] = None
    fsl_m: Optional[float] = None
    dead_m: Optional[float] = None
    gross_capacity_km3: Optional[float] = None
    curve_version: Optional[str] = None
    status: str                               # complete | scaffolded
    has_quality: bool = False
    has_insitu: bool = False
    latest: Optional[dict] = Field(None, description="most-recent level/volume/bloom snapshot")
    bbox: Optional[list[float]] = None        # [lon_min, lat_min, lon_max, lat_max]


# ---- query params -----------------------------------------------------------

class TemporalQuery(BaseModel):
    start: Optional[Date] = None
    end: Optional[Date] = None
    source: Optional[LevelSource] = None      # for /level
    screened: bool = Field(True, description="quality: default to sediment-screened bloom")
