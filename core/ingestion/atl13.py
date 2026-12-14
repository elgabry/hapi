"""ICESat-2 ATL13 (+ QL) inland water surface height -- the low-latency third
level source (roadmap P3, 2026-11).

Per-pass lake-median orthometric heights from the ATL13 v007 along-track
product, in BOTH collections:
  - ``ATL13QL`` (quick-look): ~3-4-day latency (VERIFIED live: granule of
    2026-11-07 present on 2026-11-11) -- the nowcast tier;
  - ``ATL13`` (standard/final): ~6-week latency -- the consolidated tier.
A pass appears in both with the SAME filename timestamp, so the final record
lands on the same observation instant with a different provider_version and
the governed altimetry version chain SUPERSEDES the QL row in place -- the
preliminary->final ladder with no new machinery.

Scope (mask-verified): VICTORIA, NASSER_NUBIA, TANA, MEROWE -- the big lakes
present in the ATL13 inland-water mask with useful crossing rates. GERD is
NOT ingested: its pool is absent from the mask (the pre-dam river polygon,
refid 2003164, reads channel crossings ~off-pool; a separate study if ever
needed). DAHITI already assimilates ATL13 into its own solutions -- the value
here is LATENCY (days vs weeks) and an independent aggregation; stations are
``fusion_role='validation'``, never assimilated.

QC per point (pilot-grade, documented): finite ``ht_ortho``;
``stdev_water_surf`` < 0.5 m (``err_ht_water_surf`` is fill in v007 -- verified
0/19122 non-fill -- so stdev is the gate AND the uncertainty); inside the asset
bbox AND matching the asset's canonical ``atl13refid`` (``ATL13_REFID``). Per
pass-asset aggregate: MEDIAN height (robust), n points, std; uncertainty =
mean per-segment stdev. Passes with < MIN_POINTS points yield no record.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from core.ingestion.altimetry_incremental import AltimetryRecord

PROVIDER = "ICESat-2"
STANDARD_SHORT_NAME = "ATL13"
QL_SHORT_NAME = "ATL13QL"
VERSION = "007"

# Mask-verified big LAKES (see module docstring for exclusions). MEROWE was
# tested and DROPPED (2026-11-12): its ATL13 refid 5952008630 spans the whole
# 170 km impounded Nile reach, so passes mix the ~297 m pool with below-dam
# river (~226 m) and upstream tributary stage (~316 m) -- the JNR cautionary
# tale again. Pool and river points overlap in latitude, so no bbox cut
# separates them cleanly, and cherry-picking the pool-level passes would be
# selecting by the expected answer. Merowe keeps SWOT/DAHITI/SAR instead.
ATL13_ASSETS = ("VICTORIA", "NASSER_NUBIA", "TANA")

# Canonical ATL13 inland-water-body id (``atl13refid``) of each asset's MAIN
# pool, resolved 2026-11-12 by point-count fingerprint across the bring-up
# granules (the main lake dominates its bbox by 20-200x; secondary refids are
# Toshka/Khor-Adindan spillway lakes at Nasser, highland lakes at Victoria/Tana
# -- all at different levels and correctly excluded). Every pass is filtered to
# this refid so a pass that merely clips a neighbouring water body never
# contaminates the lake median.
ATL13_REFID = {
    "VICTORIA": 1110000016,       # ~1135.7 m
    "NASSER_NUBIA": 2210000152,   # ~177.6 m
    "TANA": 1210000154,           # ~1785.5 m
}

# ATL13 v007 leaves ``err_ht_water_surf`` as fill (verified: 0/19122 non-fill);
# ``stdev_water_surf`` is the populated per-segment quality/scatter field, used
# as BOTH the QC gate and the per-pass uncertainty.
STDEV_MAX_M = 0.5
MIN_POINTS = 5
BEAMS = ("gt1l", "gt1r", "gt2l", "gt2r", "gt3l", "gt3r")

_NAME_RE = re.compile(r"(ATL13(?:QL)?)_(\d{14})_")


def parse_granule_name(name: str) -> dict | None:
    m = _NAME_RE.search(name)
    if not m:
        return None
    product, ts = m.groups()
    iso = (f"{ts[:4]}-{ts[4:6]}-{ts[6:8]}T{ts[8:10]}:{ts[10:12]}:{ts[12:14]}")
    return {"product": product, "observation_date": iso,
            "provider_version": f"{product}_v{VERSION}"}


def station_id(asset_id: str) -> str:
    return f"{asset_id.lower()}_alti_icesat2_atl13"


def extract_passes(h5_path: Path,
                   assets: dict[str, tuple[float, float, float, float]]
                   ) -> dict[str, dict]:
    """asset -> {median_m, n, std_m, err_mean_m, refid} for one granule.

    Points are gated on ``stdev_water_surf`` (``err_ht_water_surf`` is fill in
    v007) and the asset bbox, then filtered to the asset's canonical
    ``atl13refid`` (``ATL13_REFID``) so a crossing of a neighbouring water body
    cannot contaminate the lake median. Level = median ht_ortho; uncertainty =
    mean per-segment stdev.
    """
    import h5py
    pts: dict[str, list[np.ndarray]] = {a: [] for a in assets}
    stds: dict[str, list[np.ndarray]] = {a: [] for a in assets}
    with h5py.File(h5_path, "r") as h:
        for beam in BEAMS:
            if beam not in h:
                continue
            g = h[beam]
            try:
                lat = g["segment_lat"][:]
                lon = g["segment_lon"][:]
                ht = g["ht_ortho"][:]
                std = g["stdev_water_surf"][:]
                ref = g["atl13refid"][:]
            except KeyError:
                continue
            ok = (np.isfinite(ht) & (np.abs(ht) < 9000)
                  & np.isfinite(std) & (std >= 0) & (std < STDEV_MAX_M))
            for a, (w, s, e, n) in assets.items():
                refid = ATL13_REFID.get(a)
                sel = (ok & (lon >= w) & (lon <= e) & (lat >= s) & (lat <= n)
                       & (ref == refid))
                if sel.any():
                    pts[a].append(ht[sel])
                    stds[a].append(std[sel])
    out: dict[str, dict] = {}
    for a in assets:
        if not pts[a]:
            continue
        v = np.concatenate(pts[a])
        if v.size < MIN_POINTS:
            continue
        sd = np.concatenate(stds[a])
        out[a] = {"median_m": float(np.median(v)), "n": int(v.size),
                  "std_m": float(v.std()), "err_mean_m": float(sd.mean()),
                  "refid": ATL13_REFID[a]}
    return out


def to_record(asset_id: str, meta: dict, agg: dict) -> AltimetryRecord:
    return AltimetryRecord(
        station_id=station_id(asset_id), reservoir_id=asset_id,
        observation_date=meta["observation_date"],
        level_m=round(agg["median_m"], 4),
        uncertainty_m=round(agg["err_mean_m"], 4),
        provider=PROVIDER,
        provider_record_id=f"{meta['product']}:{meta['observation_date']}@{asset_id}",
        provider_version=meta["provider_version"])
