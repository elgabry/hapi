"""C3S Lake Water Level CDR (v5.0) -- the CCI-lineage historical LWL baseline.

Roadmap P2 (2026-11, the tractable slice of the "CCI Lakes baseline" item):
per-lake satellite-altimetry water-level series from the Copernicus Climate
Change Service (LEGOS/CLS processing -- the same family as the Lakes_cci LWL),
retrieved per lake via the CDS API. Of the registry assets, the CDR covers
VICTORIA, NASSER_NUBIA, TANA and ROSEIRES; records span 1992 -> the release's
end (v5.0/R20250228: 2024-12) -- DECADES of pre-DAHITI-ingest history plus an
independent processing lineage for the overlap.

The bulk CCI Lakes v3 variables (gridded daily chl-a/turbidity/LSWT, ~1 TB,
no OPeNDAP -- verified 2026-11-10) remain a DOCUMENTED FOLLOW-UP; this module
ingests the per-lake LWL CDR only.

Governance: stations enter as ``fusion_role='validation'`` (never assimilated;
same gate as SWOT/Hydroweb); heights are "water surface height above geoid"
in the product's own datum -- a DIFFERENT frame from DAHITI stations, never
mixed; per-observation provider uncertainty is carried verbatim. The small
(~60 kB/lake) source netCDFs are COMMITTED under data/altimetry_c3s/source/
as the durable no-network record. Release cadence is ~annual: refresh is a
deliberate re-run of the builder with --fetch (CDS queue latency makes a
daily cron poll inappropriate).
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from core.ingestion.altimetry_incremental import AltimetryRecord

PROVIDER = "C3S"
DATASET_ID = "c3s_lake_water_level"
CDS_COLLECTION = "satellite-lake-water-level"

# CDS lake name -> (registry asset, CDS region)
LAKE_TO_ASSET = {
    "NASSER": ("NASSER_NUBIA", "northern_africa"),
    "ROSEIRES": ("ROSEIRES", "northern_africa"),
    "TANA": ("TANA", "northern_africa"),
    "VICTORIA": ("VICTORIA", "southern_africa"),
}

_NAME_RE = re.compile(
    r"C3S_LWL_[A-Z-]+_(?P<lake>[A-Z_]+?)_(?P<station>HYLA\d+)_"
    r"(?P<lat>[\d.]+)(?P<ns>[NS])_(?P<lon>[\d.]+)(?P<ew>[EW])_altimetry_"
    r"(?P<version>[\d.]+)_(?P<start>\d{8})_(?P<end>\d{8})_R(?P<release>\d{8})")


def parse_filename(name: str) -> dict | None:
    m = _NAME_RE.search(name)
    if not m:
        return None
    d = m.groupdict()
    return {
        "lake": d["lake"], "station": d["station"],
        "lat": float(d["lat"]) * (1 if d["ns"] == "N" else -1),
        "lon": float(d["lon"]) * (1 if d["ew"] == "E" else -1),
        "product_version": d["version"], "release": d["release"],
        "span": (d["start"], d["end"]),
    }


def read_series(nc_path: Path) -> list[tuple[str, float, float | None]]:
    """[(iso_time, level_m, uncertainty_m|None)] FROM THE FILE (no infill)."""
    import netCDF4
    import numpy as np
    ds = netCDF4.Dataset(nc_path)
    try:
        t = ds.variables["time"]
        base = datetime(1950, 1, 1, tzinfo=timezone.utc)   # units verified from file
        assert "1950-01-01" in t.units
        h = ds.variables["water_surface_height_above_reference_datum"][:]
        u = ds.variables["water_surface_height_uncertainty"][:]
        out = []
        for ti, hi, ui in zip(np.asarray(t[:], dtype=float), h, u):
            if hi is np.ma.masked or not np.isfinite(float(hi)):
                continue
            ts = (base + timedelta(days=float(ti))).replace(microsecond=0)
            unc = float(ui) if ui is not np.ma.masked and np.isfinite(float(ui)) and float(ui) > 0 else None
            out.append((ts.strftime("%Y-%m-%dT%H:%M:%S"), float(hi), unc))
        return out
    finally:
        ds.close()


def station_id(asset_id: str, hyla: str) -> str:
    return f"{asset_id.lower()}_alti_c3s_{hyla.lower()}"


def to_records(asset_id: str, meta: dict,
               series: list[tuple[str, float, float | None]]) -> list[AltimetryRecord]:
    sid = station_id(asset_id, meta["station"])
    version = f"{meta['product_version']}_R{meta['release']}"
    return [AltimetryRecord(
        station_id=sid, reservoir_id=asset_id, observation_date=ts,
        level_m=level, uncertainty_m=unc, provider=PROVIDER,
        provider_record_id=f"{meta['station']}@{ts}",
        provider_version=version) for ts, level, unc in series]
