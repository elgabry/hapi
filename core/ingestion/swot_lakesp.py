"""SWOT L2 HR LakeSP (Version D) lake water-surface elevation via Hydrocron.

Second independent WSE source beside DAHITI/Hydroweb (roadmap P1, 2026-11):
per-pass lake-average water-surface elevation for every registry asset with a
Prior Lake Database (PLD) entry — including GERD, which Jason/Sentinel-6 tracks
miss. NASA open data; the Hydrocron time-series API requires NO authentication.

Source identity:
  - Product: SWOT_L2_HR_LakeSP_D (Version D; PO.DAAC DOI 10.5067/SWOT-LAKESP-D),
    served by Hydrocron (https://podaac.github.io/hydrocron/), feature=PriorLake,
    keyed by the 10-digit PLD v2.02 ``lake_id`` resolved per asset in
    ``config/swot_lakes.yaml`` (resolution provenance recorded there).
  - WSE is lake-average height above the EGM2008 geoid (metres) — a DIFFERENT
    vertical frame from the DAHITI/Hydroweb stations; frames are never mixed,
    the station row carries ``vertical_ref='EGM2008'``.

Scientific integrity (binding):
  - Per the JNR rule, SWOT stations enter as ``fusion_role='validation'`` —
    NEVER 'assimilation' until the series is cross-validated against the
    independent SAR area record (a deliberate, recorded promotion).
  - Only the VALIDATED LakeSP fields are ingested: ``wse`` (+ ``wse_u`` when
    finite/positive). The in-product storage-change fields are UNVALIDATED per
    the Version D release note and are NOT ingested.
  - QC gate (evidence-based, counted per rejection reason, never infilled):
    ``quality_f <= QUALITY_MAX`` (0 good / 1 suspect kept and RECORDED per row;
    2 degraded / 3 bad / -999 fill rejected), ``dark_frac <= DARK_FRAC_MAX``,
    WSE finite and inside [WSE_PLAUSIBLE_MIN, WSE_PLAUSIBLE_MAX] (fills ~-1e12).
    ``partial_f`` is RECORDED but NOT a rejection: big lakes almost never fit
    one 120-km swath (Nasser/Victoria/Tana are partial in >75% of passes), and
    a partial pass is still a valid lake-average WSE on a connected pool — it
    is AREA that partiality corrupts, and area is not ingested (verified live
    2026-11-08: partial-pass WSE medians match known levels at every asset).
  - Records flow through the governed altimetry ingest
    (core.ingestion.altimetry_incremental.ingest_records): hash identity,
    version/supersede chain, hypsometric plausibility validation.
"""
from __future__ import annotations

import csv
import io
import math
from dataclasses import dataclass

import requests

from core.ingestion.altimetry_incremental import AltimetryRecord, normalize_timestamp

HYDROCRON_URL = "https://soto.podaac.earthdatacloud.nasa.gov/hydrocron/v1/timeseries"
PROVIDER = "SWOT"
COLLECTION = "SWOT_L2_HR_LakeSP_D"           # Hydrocron default collection (Version D)
FIELDS = ("lake_id,time_str,wse,wse_u,area_total,quality_f,"
          "dark_frac,partial_f,xovr_cal_q,collection_shortname")

# QC gate constants (documented above; rejects are COUNTED, never infilled).
QUALITY_MAX = 1                              # keep good(0)+suspect(1); reject 2/3/fill
DARK_FRAC_MAX = 0.5
WSE_PLAUSIBLE_MIN = -500.0                   # m EGM2008 (Dead Sea margin)
WSE_PLAUSIBLE_MAX = 9000.0
TIMEOUT_S = 120


@dataclass
class LakePass:
    """One QC-passed LakeSP overpass observation."""
    lake_id: str
    time_str: str            # provider timestamp (UTC ISO)
    wse_m: float
    wse_u_m: float | None
    area_total_km2: float | None
    quality_f: int
    dark_frac: float | None
    partial_f: int
    collection: str


def _fnum(value) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def fetch_lake_csv(lake_id: str, start: str, end: str,
                   session: requests.Session | None = None) -> str:
    """Raw Hydrocron CSV for one PLD lake over [start, end] (no auth).

    ``start``/``end`` are YYYY-MM-DD; Hydrocron wants full ISO instants.
    A 400 with 'no results' is an empty window, not an error.
    """
    s = session or requests
    resp = s.get(HYDROCRON_URL, params={
        "feature": "PriorLake", "feature_id": lake_id,
        "start_time": f"{start}T00:00:00Z", "end_time": f"{end}T23:59:59Z",
        "output": "csv", "fields": FIELDS}, timeout=TIMEOUT_S)
    if resp.status_code == 400 and "results" not in resp.text.lower():
        return ""
    resp.raise_for_status()
    body = resp.json()
    return (body.get("results") or {}).get("csv") or ""


def parse_passes(csv_text: str) -> tuple[list[LakePass], dict[str, int]]:
    """QC-gated LakeSP passes from a Hydrocron CSV + per-reason reject counts."""
    kept: list[LakePass] = []
    rejects = {"fill_or_implausible_wse": 0, "bad_quality_f": 0,
               "dark_water": 0, "bad_time": 0}
    if not csv_text.strip():
        return kept, rejects
    for row in csv.DictReader(io.StringIO(csv_text)):
        wse = _fnum(row.get("wse"))
        if wse is None or not (WSE_PLAUSIBLE_MIN <= wse <= WSE_PLAUSIBLE_MAX):
            rejects["fill_or_implausible_wse"] += 1
            continue
        time_str = (row.get("time_str") or "").strip()
        if not time_str or time_str.startswith("no_data"):
            rejects["bad_time"] += 1
            continue
        quality = int(_fnum(row.get("quality_f")) if _fnum(row.get("quality_f")) is not None else -1)
        if not 0 <= quality <= QUALITY_MAX:
            rejects["bad_quality_f"] += 1
            continue
        partial = int(_fnum(row.get("partial_f")) or 0)   # recorded, never rejected
        dark = _fnum(row.get("dark_frac"))
        if dark is not None and dark > DARK_FRAC_MAX:
            rejects["dark_water"] += 1
            continue
        wse_u = _fnum(row.get("wse_u"))
        if wse_u is not None and wse_u <= 0:
            wse_u = None                      # fill/invalid uncertainty stays NULL
        area = _fnum(row.get("area_total"))
        kept.append(LakePass(
            lake_id=str(row.get("lake_id") or "").strip(),
            time_str=time_str, wse_m=wse, wse_u_m=wse_u,
            area_total_km2=area, quality_f=quality,
            dark_frac=dark, partial_f=partial,
            collection=(row.get("collection_shortname") or COLLECTION).strip()))
    return kept, rejects


def to_records(asset_id: str, station_id: str,
               passes: list[LakePass]) -> list[AltimetryRecord]:
    """Governed AltimetryRecords (one per QC-passed overpass)."""
    out = []
    for p in passes:
        out.append(AltimetryRecord(
            station_id=station_id,
            reservoir_id=asset_id,
            observation_date=normalize_timestamp(p.time_str),
            level_m=p.wse_m,
            uncertainty_m=p.wse_u_m,
            provider=PROVIDER,
            provider_record_id=f"{p.lake_id}@{p.time_str}",
            provider_version=p.collection or COLLECTION))
    return out
