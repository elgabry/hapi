"""TAMSAT v3.1 monthly rainfall -- the THIRD, lineage-independent precip record.

Roadmap P2 (2026-11): Africa-only Meteosat thermal-infrared rainfall
(University of Reading, CC-BY incl. commercial), 0.0375-deg (~4 km), monthly
totals 1983-01 -> present at ~2-day latency, plain unauthenticated HTTPS
netCDF (no GEE). A genuinely different lineage from CHIRPS (gauge-blended IR)
and IMERG (passive microwave) -- the precip analogue of the S1-vs-S2
disagreement-is-signal guardrail.

VERIFIED from a live file (2026-11-10, rfe2026_09.v3.1.nc, 5.7 MB):
grid (lat 1974, lon 1894); variable ``rfe`` = monthly Rainfall Estimate [mm]
(fill -9999). The companion ``rfe_filled`` ("Recovered Rainfall Estimate") is
a GAP-FILLED variant and is NOT ingested (no-infill rule); absent cells stay
absent and are reflected in coverage.

Aggregation: the standard 14 Nile climate regions (basin + 4 subbasins + 9
reservoir AOIs), cos(lat) area-weighted mean of valid cells (masks built once
per run via matplotlib.path -- vectorized point-in-polygon). Rows flow through
the standard climate-store CSV path as ``tamsat_precip_monthly``
(SATELLITE_RETRIEVAL, mm/month); monthly files are FINAL on publication (no
preliminary tier -- the ~2-day latency IS the final product).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from core.ingestion.climate import (
    REVISION_FINAL,
    ClimateMonth,
    ClimateRegion,
    month_bounds,
)

DATASET_ID = "tamsat_precip_monthly"
DATASET_VERSION = "TAMSAT_V3.1_RFE"
PROVIDER = "TAMSAT (U. Reading)"
SOURCE_CLASS = "SATELLITE_RETRIEVAL"
UNIT = "mm/month"
VARIABLE = "precipitation"
BASE_URL = "https://gws-access.jasmin.ac.uk/public/tamsat/rfe/data/v3.1/monthly/"
FIRST_MONTH = "1983-01"
FILL = -9999.0


def month_url(month: str) -> str:
    y, m = month.split("-")
    return f"{BASE_URL}{y}/{m}/rfe{y}_{m}.v3.1.nc"


def month_filename(month: str) -> str:
    y, m = month.split("-")
    return f"rfe{y}_{m}.v3.1.nc"


def read_month(nc_path: Path) -> tuple[np.ndarray, np.ndarray, np.ma.MaskedArray]:
    """(lat, lon, rfe[mm] masked) FROM THE FILE -- the pure (unfilled) variable."""
    import netCDF4
    ds = netCDF4.Dataset(nc_path)
    try:
        lat = np.asarray(ds.variables["lat"][:], dtype=float)
        lon = np.asarray(ds.variables["lon"][:], dtype=float)
        rfe = np.ma.masked_values(
            np.ma.masked_invalid(ds.variables["rfe"][0]), FILL)
        return lat, lon, rfe
    finally:
        ds.close()


def region_masks(lat: np.ndarray, lon: np.ndarray,
                 regions: list[ClimateRegion]) -> dict[str, np.ndarray]:
    """Boolean cell-center masks per region (vectorized point-in-polygon)."""
    from matplotlib.path import Path as MplPath
    lon2, lat2 = np.meshgrid(lon, lat)
    pts = np.column_stack([lon2.ravel(), lat2.ravel()])
    out: dict[str, np.ndarray] = {}
    for reg in regions:
        geom = reg.geometry
        polys = ([geom["coordinates"]] if geom["type"] == "Polygon"
                 else geom["coordinates"])
        mask = np.zeros(pts.shape[0], dtype=bool)
        for poly in polys:
            ring = np.asarray(poly[0], dtype=float)
            w, s = ring.min(axis=0)
            e, n = ring.max(axis=0)
            cand = ((pts[:, 0] >= w) & (pts[:, 0] <= e)
                    & (pts[:, 1] >= s) & (pts[:, 1] <= n))
            if cand.any():
                mask[cand] |= MplPath(ring).contains_points(pts[cand])
        out[reg.region_id] = mask.reshape(lat.size, lon.size)
    return out


def region_month(rfe: np.ma.MaskedArray, lat: np.ndarray,
                 mask: np.ndarray) -> tuple[float, float] | None:
    """(area-weighted mean mm, coverage) or None when the region has no valid cell."""
    valid = mask & ~np.ma.getmaskarray(rfe)
    n_region = int(mask.sum())
    n_valid = int(valid.sum())
    if n_region == 0 or n_valid == 0:
        return None
    w = np.cos(np.radians(lat))[:, None] * np.ones((1, rfe.shape[1]))
    ww = np.where(valid, w, 0.0)
    value = float((np.ma.filled(rfe, 0.0) * ww).sum() / ww.sum())
    return value, n_valid / n_region


def climate_row(region: ClimateRegion, month: str, value: float,
                coverage: float) -> ClimateMonth:
    ts, te = month_bounds(month)
    return ClimateMonth(
        region_id=region.region_id, variable=VARIABLE, month=month,
        value=round(value, 4), unit=UNIT, source_class=SOURCE_CLASS,
        dataset_id=DATASET_ID, dataset_version=DATASET_VERSION,
        provider=PROVIDER, revision_state=REVISION_FINAL,
        coverage=round(coverage, 4), uncertainty=None,
        region_kind=region.kind, time_start=ts, time_end=te)
