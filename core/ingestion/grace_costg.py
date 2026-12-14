"""COST-G GravIS RL02 L3 TWS -- the SECOND, independent gravity lineage.

Roadmap P2 (2026-11): the GRACE-gap contingency and cross-check beside the
PRIMARY JPL PO.DAAC RL06.3Mv04 mascon record. COST-G (International
Combination Service for Time-variable Gravity) is a noise-weighted COMBINATION
of CSR/GFZ/JPL/ITSG/AIUB/CNES spherical-harmonic solutions with its own
filtering and leakage treatment -- a genuinely different lineage: CROSS-CHECK,
never a drop-in substitute for the mascon product, and never the primary
(grace_source_snapshot.is_primary stays with the CRI mascons).

VERIFIED from the source file (2026-11-10, GRAVIS-3_COSTG_0200_TWS_GRID_GFZ
_0001.nc, isdc-data.gfz.de, CC-BY):
  - 1-deg global grid (360x180), 259 monthly epochs 2002-04 .. 2026-07 (grows
    with releases; ~1 month behind the JPL record -- the combination latency);
  - ``tws`` + ``std_tws`` in cm equivalent water thickness, fill -9e33;
  - anomalies w.r.t. the **2002-04 .. 2020-03 mean** (FROM THE FILE summary)
    -- a DIFFERENT baseline from JPL's 2004.0-2009.999: any cross-product
    comparison must mean-match over a common window at ANALYSIS time; the
    stored values are never re-baselined.

Regional aggregation mirrors the ratified GRACE policy: ONLY the five
config/grace_regions.yaml regions (never per-reservoir), cos(lat)
area-weighted means of valid 1-deg cells whose centers fall inside the region
polygon (point-in-polygon reused from core.analytics.grace_podaac_regional;
NO interpolation), provider ``std_tws`` averaged the same way (conservative:
spatially correlated errors), coverage = valid/total region cells. The raw
netCDF is a gitignored durable snapshot; the committed CSV
(data/grace/costg_regional_twsa.csv) + manifest re-ingest no-network.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from core.analytics.grace_podaac_regional import _point_in_geom, load_regions  # noqa: F401

PRODUCT_ID = "costg_gravis_rl02_l3_tws"
DATASET_VERSION = PRODUCT_ID
PROVIDER = "COST-G/GFZ GravIS"
SOURCE_CLASS = "SATELLITE_RETRIEVAL"
UNIT = "cm"
BASELINE_PERIOD = "2002-04..2020-03"          # FROM THE FILE (summary attr)
SPATIAL_SUPPORT = "costg_1deg_grid"
EFFECTIVE_SUPPORT_NOTE = ("1-deg display grid; filtered spherical-harmonic "
                          "combination with ~3-deg effective resolution -- "
                          "never a per-reservoir claim")
BASE_URL = "https://isdc-data.gfz.de/grace/GravIS/COST-G/Level-3/TWS/"
FILENAME = "GRAVIS-3_COSTG_0200_TWS_GRID_GFZ_0001.nc"
FILL_THRESHOLD = -1e30


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class CostgRecord:
    months: list[str]                 # YYYY-MM per epoch (deduped, sorted)
    lat: np.ndarray
    lon: np.ndarray
    tws: np.ndarray                   # (t, lat, lon) masked, cm
    std: np.ndarray                   # (t, lat, lon) masked, cm


def read_record(nc_path: Path) -> CostgRecord:
    """Months + masked grids FROM THE FILE (duplicate months deduped, first wins)."""
    import netCDF4
    from netCDF4 import num2date
    ds = netCDF4.Dataset(nc_path)
    try:
        t = ds.variables["time"]
        months_all = [d.strftime("%Y-%m") for d in num2date(t[:], t.units)]
        keep, seen = [], set()
        for i, mk in enumerate(months_all):
            if mk not in seen:
                seen.add(mk)
                keep.append(i)
        tws = np.ma.masked_less(ds.variables["tws"][keep], FILL_THRESHOLD)
        std = np.ma.masked_less(ds.variables["std_tws"][keep], FILL_THRESHOLD)
        return CostgRecord(
            months=[months_all[i] for i in keep],
            lat=np.asarray(ds.variables["lat"][:], dtype=float),
            lon=np.asarray(ds.variables["lon"][:], dtype=float),
            tws=tws, std=std)
    finally:
        ds.close()


def region_mask(lat: np.ndarray, lon: np.ndarray, geom: dict) -> np.ndarray:
    """Boolean (lat, lon) mask: cell centers inside the region polygon."""
    mask = np.zeros((lat.size, lon.size), dtype=bool)
    lo_w = min(c[0] for ring in _rings(geom) for c in ring)
    lo_e = max(c[0] for ring in _rings(geom) for c in ring)
    la_s = min(c[1] for ring in _rings(geom) for c in ring)
    la_n = max(c[1] for ring in _rings(geom) for c in ring)
    for i, y in enumerate(lat):
        if not la_s - 1 <= y <= la_n + 1:
            continue
        for j, x in enumerate(lon):
            if lo_w - 1 <= x <= lo_e + 1 and _point_in_geom(x, y, geom):
                mask[i, j] = True
    return mask


def _rings(geom: dict):
    if geom["type"] == "Polygon":
        yield geom["coordinates"][0]
    elif geom["type"] == "MultiPolygon":
        for poly in geom["coordinates"]:
            yield poly[0]


def regional_series(rec: CostgRecord, masks: dict[str, np.ndarray]) -> list[dict]:
    """grace_regional-shaped rows: cos(lat) area-weighted means, no interpolation."""
    w_lat = np.cos(np.radians(rec.lat))[:, None] * np.ones((1, rec.lon.size))
    rows: list[dict] = []
    for region_id, mask in masks.items():
        w = np.where(mask, w_lat, 0.0)
        n_cells = int(mask.sum())
        for ti, mk in enumerate(rec.months):
            tws = rec.tws[ti]
            valid = mask & ~np.ma.getmaskarray(tws)
            n_valid = int(valid.sum())
            if n_valid == 0:
                continue                      # absent stays absent
            ww = np.where(valid, w_lat, 0.0)
            tot = ww.sum()
            twsa = float((np.ma.filled(tws, 0.0) * ww).sum() / tot)
            std = rec.std[ti]
            sv = valid & ~np.ma.getmaskarray(std)
            unc = (float((np.ma.filled(std, 0.0) * np.where(sv, w_lat, 0.0)).sum()
                   / np.where(sv, w_lat, 0.0).sum()) if sv.any() else None)
            rows.append({
                "region_id": region_id, "dataset_version": DATASET_VERSION,
                "date": f"{mk}-16", "month": mk,
                "twsa_cm": round(twsa, 4),
                "uncertainty_cm": round(unc, 4) if unc is not None else None,
                "coverage": round(n_valid / n_cells, 4) if n_cells else 0.0,
                "spatial_support": SPATIAL_SUPPORT,
                "source_class": SOURCE_CLASS,
                "baseline_period": BASELINE_PERIOD,
                "effective_support_note": EFFECTIVE_SUPPORT_NOTE})
    return rows


def write_manifest(path: Path, nc_path: Path, rec: CostgRecord) -> None:
    path.write_text(json.dumps({
        "product_identity": {"internal_product_id": PRODUCT_ID,
                             "provider": PROVIDER, "license": "CC-BY",
                             "baseline_period": BASELINE_PERIOD,
                             "unit": UNIT, "source_class": SOURCE_CLASS},
        "source": {"url": BASE_URL + FILENAME, "filename": nc_path.name,
                   "sha256": sha256_file(nc_path),
                   "size_bytes": nc_path.stat().st_size},
        "record": {"first_month": rec.months[0], "last_month": rec.months[-1],
                   "n_observed": len(rec.months)},
    }, indent=1))
