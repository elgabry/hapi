"""FastAPI router: hydroclimate (ERA5-Land reanalysis + CHIRPS/IMERG precipitation).

READ-ONLY serialization of the persisted ``climate_monthly`` rows. This module
recomputes NO science: it selects, orders and envelopes the stored monthly values
and stamps each response with the honest provenance the rows already carry.

Two source classes live in ``climate_monthly`` and are NEVER conflated:

  ERA5-Land REANALYSIS  (dataset_id='era5_land_monthly', source_class='REANALYSIS')
    A model reanalysis, NOT an observation and NOT a gauge. Variables:
    air_temperature_2m, dewpoint_temperature_2m, vapour_pressure_deficit,
    wind_speed_10m, surface_pressure, surface_solar_radiation_down,
    surface_thermal_radiation_down, net_radiation, total_evaporation,
    volumetric_soil_water_layer_1, runoff, precip_reanalysis.
    vapour_pressure_deficit and net_radiation are DERIVED FROM ERA5 outputs
    (still classed REANALYSIS, but labelled 'derived' here).

  Precipitation SATELLITE_RETRIEVAL (variable='precipitation')
    chirps3_precip_monthly  -> UCSB-CHC CHIRPS v3  (PRIMARY since 2026-11-12;
                               wetter -- NEVER mixed with v2 in one series)
    chirps_precip_monthly   -> UCSB-CHG CHIRPS v2  (former primary; still
                               producing through end-2026, via ?product=chirps)
    imerg_precip_monthly    -> NASA GPM IMERG   (comparison; carries randomError
                               in the 'uncertainty' column)
    These are DISTINCT products; ``?product=chirps|chirps3|imerg`` selects one
    and every response self-identifies which product it served.

Integrity (binding, surfaced to the client):
  - ERA5-Land is REANALYSIS, NEVER an observation/gauge.
  - CHIRPS and IMERG are distinct SATELLITE_RETRIEVAL products; CHIRPS is primary.
  - VPD and net_radiation are DERIVED from ERA5 (labelled).
  - Reservoir values are AOI (bounding-box footprint) means; ERA5-Land (~9 km),
    CHIRPS (~5 km) and IMERG (~11 km) do NOT resolve an individual reservoir.
  - Gap / absent months are EXPLICIT (value=null, status='no_data'); never 0,
    never interpolated, never a previous-month bleed.
  - No internal filesystem paths in any response.
"""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Optional

import yaml
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

router = APIRouter(prefix="/api/v1/climate", tags=["climate"])

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = Path(os.getenv("INWO_DB", ROOT / "data" / "inwo_observatory.sqlite"))
GRACE_REGIONS_YAML = ROOT / "config" / "grace_regions.yaml"
RESERVOIRS_YAML = Path(os.getenv("INWO_RESERVOIRS", str(ROOT / "reservoirs.yaml")))

BUILD_HINT = ("observatory DB not built (or climate_monthly empty); run "
              "python scripts/build_observatory_db.py")

ERA5_DATASET = "era5_land_monthly"
CHIRPS_DATASET = "chirps_precip_monthly"
CHIRPS3_DATASET = "chirps3_precip_monthly"
IMERG_DATASET = "imerg_precip_monthly"
IMERG_LATE_DATASET = "imerg_late_precip_monthly"

# ``?product=`` alias -> precipitation dataset_id.
PRECIP_PRODUCTS = {"chirps": CHIRPS_DATASET, "chirps3": CHIRPS3_DATASET,
                   "imerg": IMERG_DATASET, "imerg_late": IMERG_LATE_DATASET}
# PRIMARY FLIPPED to CHIRPS v3 on 2026-11-12 (the deliberate supersession event,
# recorded as a revision_event; see docs/reports/chirps3_migration_validation.md).
# v3 is the scientifically-superior validated lineage (CHPclim2 climatology,
# ~90 station sources, gauge-undercatch correction -> ~+4-22% wetter, documented,
# NOT an error). v2 is NOT retired: it keeps producing through its end-2026
# production end and remains served via ?product=chirps (the two lineages are
# NEVER mixed). The default dashboard precip now reads ~8% wetter at the basin.
PRECIP_PRIMARY = "chirps3"

# ERA5 variables that are DERIVED from the raw ERA5 outputs (still REANALYSIS).
DERIVED_ERA5 = {"vapour_pressure_deficit", "net_radiation"}

# Short human labels for the known variables (display only; not a science claim).
VAR_LABELS = {
    "air_temperature_2m": "2 m air temperature",
    "dewpoint_temperature_2m": "2 m dewpoint temperature",
    "vapour_pressure_deficit": "Vapour pressure deficit",
    "wind_speed_10m": "10 m wind speed",
    "surface_pressure": "Surface pressure",
    "surface_solar_radiation_down": "Downward surface solar radiation",
    "surface_thermal_radiation_down": "Downward surface thermal radiation",
    "net_radiation": "Net radiation",
    "total_evaporation": "Total evaporation",
    "volumetric_soil_water_layer_1": "Soil water (layer 1)",
    "runoff": "Runoff",
    "precip_reanalysis": "Precipitation (ERA5 reanalysis)",
    "precipitation": "Precipitation",
}

RESERVOIR_CAVEAT = (
    "This region is a reservoir AOI defined as a bounding-box footprint. The "
    "climate grids do NOT resolve a single reservoir: ERA5-Land ~9 km, CHIRPS "
    "~5 km, IMERG ~11 km. Values are AOI-footprint means over that bbox, not a "
    "reservoir-resolved measurement.")

ERA5_NOTE = ("ERA5-Land is a model REANALYSIS, not an observation and not a "
             "gauge. VPD and net_radiation are DERIVED from ERA5 outputs.")

PRECIP_NOTE = ("Precipitation is a SATELLITE_RETRIEVAL. CHIRPS (UCSB-CHG) is the "
               "primary product; IMERG (NASA GPM) is provided for comparison and "
               "carries a formal randomError uncertainty. The two are distinct "
               "products and are never merged.")


# --------------------------------------------------------------------------- #
# Pydantic response models
# --------------------------------------------------------------------------- #
class VariableInfo(BaseModel):
    variable: str
    label: str
    unit: str
    source_class: str
    provider: str
    dataset_ids: list[str]
    derived: bool = False
    products: Optional[list[dict]] = None   # only for precipitation
    note: Optional[str] = None


class RegionInfo(BaseModel):
    region_id: str
    name: str
    kind: str
    has_data: bool
    n_variables: int
    latest_month: Optional[str] = None


class SeriesPoint(BaseModel):
    month: str
    value: Optional[float] = None
    status: str                              # 'ok' | 'no_data'
    coverage: Optional[float] = None
    uncertainty: Optional[float] = None
    revision_state: Optional[str] = None
    # Temporal completeness: a month-to-date value (is_partial=True) aggregates
    # ONLY its real elapsed days -- e.g. a precipitation SUM is a partial-to-date
    # total, never a complete month. days_observed/days_in_month quantify it.
    is_partial: bool = False
    days_observed: Optional[int] = None
    days_in_month: Optional[int] = None
    observed_through: Optional[str] = None


class SourceHealth(BaseModel):
    latest_month: Optional[str] = None
    collection_latest_month: Optional[str] = None
    months_stale: Optional[int] = None
    n_observed: int
    n_no_data: int
    n_preliminary: int
    n_final: int
    n_partial: int = 0
    coverage_min: Optional[float] = None
    coverage_mean: Optional[float] = None


class RegionSeries(BaseModel):
    region_id: str
    region_name: str
    region_kind: str
    variable: str
    label: str
    unit: str
    source_class: str
    provider: str
    dataset_id: str
    dataset_version: str
    derived: bool = False
    product: Optional[str] = None            # 'chirps' | 'imerg' (precip only)
    product_is_primary: Optional[bool] = None
    revision_state_distribution: dict
    n_months: int
    latest_month: Optional[str] = None
    source_health: SourceHealth
    series: list[SeriesPoint]
    caveat: str
    note: str


# --------------------------------------------------------------------------- #
# DB + region config helpers (read-only)
# --------------------------------------------------------------------------- #
def _conn():
    if not DB_PATH.exists():
        raise HTTPException(503, BUILD_HINT)
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    return c


def _table_exists(c, name: str) -> bool:
    return c.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
        (name,)).fetchone() is not None


def _has_partial_cols(c) -> bool:
    """True if climate_monthly carries the month-to-date columns (schema >= v13).

    The API is read-only and never migrates; on a pre-v13 DB it degrades to
    is_partial=False rather than 500-ing on a missing column."""
    cols = {r[1] for r in c.execute("PRAGMA table_info(climate_monthly)")}
    return {"is_partial", "days_observed", "days_in_month",
            "observed_through"}.issubset(cols)


def _require_climate(c) -> None:
    """503 when climate_monthly is absent or empty (never fabricate)."""
    if not _table_exists(c, "climate_monthly") or \
            c.execute("SELECT 1 FROM climate_monthly LIMIT 1").fetchone() is None:
        c.close()
        raise HTTPException(503, BUILD_HINT)


_REGION_CACHE: Optional[dict[str, dict]] = None


def _region_config() -> dict[str, dict]:
    """id -> {name, kind} for the 10 climate regions (basin/subbasin/reservoir).

    Names come from the SAME YAMLs the rest of the observatory uses (no new
    geometry, no hardcoded ids)."""
    global _REGION_CACHE
    if _REGION_CACHE is not None:
        return _REGION_CACHE
    out: dict[str, dict] = {}
    g = yaml.safe_load(GRACE_REGIONS_YAML.read_text())
    b = g["basin"]
    out[b["id"]] = {"name": b.get("name", b["id"]), "kind": "basin"}
    for s in g.get("subbasins", []):
        out[s["id"]] = {"name": s.get("name", s["id"]), "kind": "subbasin"}
    res = yaml.safe_load(RESERVOIRS_YAML.read_text())["reservoirs"]
    for k, v in res.items():
        out[k] = {"name": v.get("display_name", k), "kind": "reservoir"}
    _REGION_CACHE = out
    return out


def _region_meta(region_id: str) -> dict:
    cfg = _region_config()
    if region_id not in cfg:
        raise HTTPException(404, f"unknown climate region '{region_id}'")
    return cfg[region_id]


def _month_span(lo: str, hi: str) -> int:
    y0, m0 = (int(x) for x in lo.split("-"))
    y1, m1 = (int(x) for x in hi.split("-"))
    return (y1 - y0) * 12 + (m1 - m0)


def _month_iter(lo: str, hi: str):
    y, m = (int(x) for x in lo.split("-"))
    ey, em = (int(x) for x in hi.split("-"))
    while (y, m) <= (ey, em):
        yield f"{y:04d}-{m:02d}"
        m += 1
        if m > 12:
            m = 1
            y += 1


# --------------------------------------------------------------------------- #
# /variables
# --------------------------------------------------------------------------- #
@router.get("/variables", response_model=list[VariableInfo])
def list_variables():
    """The climate variables available in the DB, each with unit, source_class,
    provider, dataset_id(s), a human label, and whether it is derived. Precipitation
    lists both products with CHIRPS marked primary."""
    c = _conn()
    _require_climate(c)
    rows = c.execute(
        "SELECT variable, unit, source_class, provider, dataset_id, "
        "COUNT(*) n, MAX(month) latest FROM climate_monthly "
        "GROUP BY variable, dataset_id ORDER BY variable, dataset_id").fetchall()
    c.close()

    # collapse per variable (precipitation has two datasets)
    by_var: dict[str, dict] = {}
    for r in rows:
        v = r["variable"]
        d = by_var.setdefault(v, {"unit": r["unit"], "source_class": r["source_class"],
                                  "providers": {}, "datasets": []})
        d["datasets"].append(r["dataset_id"])
        d["providers"][r["dataset_id"]] = r["provider"]

    out: list[VariableInfo] = []
    for v in sorted(by_var):
        d = by_var[v]
        if v == "precipitation":
            products = []
            for alias, ds in PRECIP_PRODUCTS.items():
                if ds in d["datasets"]:
                    products.append({
                        "product": alias, "dataset_id": ds,
                        "provider": d["providers"].get(ds),
                        "is_primary": alias == PRECIP_PRIMARY})
            # provider label: primary product's provider
            prov = d["providers"].get(PRECIP_PRODUCTS[PRECIP_PRIMARY],
                                      next(iter(d["providers"].values())))
            out.append(VariableInfo(
                variable=v, label=VAR_LABELS.get(v, v), unit=d["unit"],
                source_class=d["source_class"], provider=prov,
                dataset_ids=sorted(d["datasets"]), derived=False,
                products=products, note=PRECIP_NOTE))
        else:
            out.append(VariableInfo(
                variable=v, label=VAR_LABELS.get(v, v), unit=d["unit"],
                source_class=d["source_class"],
                provider=next(iter(d["providers"].values())),
                dataset_ids=sorted(d["datasets"]),
                derived=v in DERIVED_ERA5,
                note="Derived from ERA5-Land outputs." if v in DERIVED_ERA5 else None))
    return out


# --------------------------------------------------------------------------- #
# /regions
# --------------------------------------------------------------------------- #
@router.get("/regions", response_model=list[RegionInfo])
def list_regions():
    """The 10 climate regions with data availability (basin / subbasins /
    reservoirs)."""
    cfg = _region_config()
    c = _conn()
    _require_climate(c)
    agg = {r["region_id"]: r for r in c.execute(
        "SELECT region_id, COUNT(DISTINCT variable) nv, MAX(month) latest "
        "FROM climate_monthly GROUP BY region_id").fetchall()}
    c.close()
    out: list[RegionInfo] = []
    for rid, meta in cfg.items():
        a = agg.get(rid)
        nv = int(a["nv"]) if a else 0
        out.append(RegionInfo(
            region_id=rid, name=meta["name"], kind=meta["kind"],
            has_data=nv > 0, n_variables=nv,
            latest_month=a["latest"] if a else None))
    return out


# --------------------------------------------------------------------------- #
# series helper
# --------------------------------------------------------------------------- #
def _resolve_dataset(variable: str, product: Optional[str]):
    """Return (dataset_id, product_alias_or_None, is_primary_or_None).

    For precipitation, ``product`` selects chirps (default/primary) or imerg;
    for all other variables product is ignored and the dataset is ERA5-Land."""
    if variable == "precipitation":
        alias = (product or PRECIP_PRIMARY).strip().lower()
        if alias not in PRECIP_PRODUCTS:
            raise HTTPException(
                422, f"unknown precipitation product '{product}'; "
                     f"valid: {sorted(PRECIP_PRODUCTS)}")
        return PRECIP_PRODUCTS[alias], alias, alias == PRECIP_PRIMARY
    return ERA5_DATASET, None, None


def _collection_latest(c, dataset_id: str) -> Optional[str]:
    """Latest month observed anywhere for this dataset (the 'collection' front),
    used to report staleness of a single region's series honestly."""
    row = c.execute("SELECT MAX(month) m FROM climate_monthly WHERE dataset_id=?",
                    (dataset_id,)).fetchone()
    return row["m"] if row and row["m"] else None


@router.get("/region/{region_id}/series", response_model=RegionSeries)
def region_series(region_id: str,
                  variable: str = Query(...),
                  product: Optional[str] = Query(None)):
    """Monthly series for a variable in a region, with an EXPLICIT no-data envelope.

    For ``variable=precipitation`` use ``product=chirps|imerg`` (default chirps,
    the primary); other variables ignore ``product``. Gap / absent months are
    returned with ``value=null, status='no_data'`` -- never 0, never interpolated.
    """
    meta = _region_meta(region_id)
    dataset_id, product_alias, is_primary = _resolve_dataset(variable, product)

    c = _conn()
    _require_climate(c)
    has_partial = _has_partial_cols(c)
    partial_cols = (", is_partial, days_observed, days_in_month, observed_through"
                    if has_partial else "")

    # ORDER BY month, then complete-before-partial so that IF a month ever
    # carries both a finalized and a month-to-date row (distinct dataset_version
    # under the same dataset_id), the month-keyed collapse below keeps the
    # FINALIZED value rather than a stale partial (defense-in-depth; normal
    # ingestion never produces a dual-version month).
    order = "month, is_partial DESC" if has_partial else "month"
    rows = c.execute(
        "SELECT month, value, unit, coverage, uncertainty, revision_state, "
        f"source_class, provider, dataset_version, date{partial_cols} "
        "FROM climate_monthly "
        f"WHERE region_id=? AND dataset_id=? AND variable=? ORDER BY {order}",
        (region_id, dataset_id, variable)).fetchall()

    if not rows:
        # Distinguish an unknown variable (never ingested) from a region that just
        # lacks this (dataset, variable). If the variable exists nowhere -> 404.
        known = c.execute(
            "SELECT 1 FROM climate_monthly WHERE variable=? LIMIT 1",
            (variable,)).fetchone()
        col_latest = _collection_latest(c, dataset_id)
        c.close()
        if known is None:
            raise HTTPException(404, f"unknown climate variable '{variable}'")
        # variable exists but not for this region/product: honest empty envelope
        return RegionSeries(
            region_id=region_id, region_name=meta["name"], region_kind=meta["kind"],
            variable=variable, label=VAR_LABELS.get(variable, variable),
            unit="", source_class="", provider="", dataset_id=dataset_id,
            dataset_version="", derived=variable in DERIVED_ERA5,
            product=product_alias, product_is_primary=is_primary,
            revision_state_distribution={}, n_months=0, latest_month=None,
            source_health=SourceHealth(
                latest_month=None, collection_latest_month=col_latest,
                months_stale=None, n_observed=0, n_no_data=0,
                n_preliminary=0, n_final=0, coverage_min=None, coverage_mean=None),
            series=[], caveat=_caveat_for(meta), note=_note_for(variable))

    observed = {r["month"]: r for r in rows}
    unit = rows[0]["unit"]
    source_class = rows[0]["source_class"]
    provider = rows[0]["provider"]
    dataset_version = rows[0]["dataset_version"]

    lo, hi = min(observed), max(observed)
    col_latest = _collection_latest(c, dataset_id)
    c.close()

    # Fill every calendar month lo..hi; absent months -> explicit no_data.
    series: list[SeriesPoint] = []
    rev_dist: dict[str, int] = {}
    cov_vals: list[float] = []
    n_prelim = n_final = n_partial = 0
    for m in _month_iter(lo, hi):
        r = observed.get(m)
        if r is None:
            series.append(SeriesPoint(month=m, value=None, status="no_data",
                                      coverage=None, uncertainty=None,
                                      revision_state=None))
            continue
        rev = r["revision_state"]
        rev_dist[rev] = rev_dist.get(rev, 0) + 1
        if rev == "preliminary":
            n_prelim += 1
        elif rev == "final":
            n_final += 1
        cov = float(r["coverage"]) if r["coverage"] is not None else None
        if cov is not None:
            cov_vals.append(cov)
        is_partial = bool(r["is_partial"]) if has_partial and r["is_partial"] is not None else False
        if is_partial:
            n_partial += 1
        series.append(SeriesPoint(
            month=m, value=round(float(r["value"]), 4), status="ok",
            coverage=(round(cov, 4) if cov is not None else None),
            uncertainty=(round(float(r["uncertainty"]), 4)
                         if r["uncertainty"] is not None else None),
            revision_state=rev,
            is_partial=is_partial,
            days_observed=(r["days_observed"] if has_partial else None),
            days_in_month=(r["days_in_month"] if has_partial else None),
            observed_through=(r["observed_through"] if has_partial else None)))

    n_observed = len(observed)
    n_no_data = sum(1 for p in series if p.status == "no_data")
    months_stale = (_month_span(hi, col_latest)
                    if col_latest and col_latest > hi else 0)

    health = SourceHealth(
        latest_month=hi, collection_latest_month=col_latest,
        months_stale=months_stale, n_observed=n_observed, n_no_data=n_no_data,
        n_preliminary=n_prelim, n_final=n_final, n_partial=n_partial,
        coverage_min=(round(min(cov_vals), 4) if cov_vals else None),
        coverage_mean=(round(sum(cov_vals) / len(cov_vals), 4) if cov_vals else None))

    return RegionSeries(
        region_id=region_id, region_name=meta["name"], region_kind=meta["kind"],
        variable=variable, label=VAR_LABELS.get(variable, variable),
        unit=unit, source_class=source_class, provider=provider,
        dataset_id=dataset_id, dataset_version=dataset_version,
        derived=variable in DERIVED_ERA5,
        product=product_alias, product_is_primary=is_primary,
        revision_state_distribution=rev_dist, n_months=n_observed,
        latest_month=hi, source_health=health, series=series,
        caveat=_caveat_for(meta), note=_note_for(variable))


def _caveat_for(meta: dict) -> str:
    if meta["kind"] == "reservoir":
        return RESERVOIR_CAVEAT
    return ("Regional AOI-footprint mean over the region bounding box; the climate "
            "grids are coarse (ERA5-Land ~9 km / CHIRPS ~5 km / IMERG ~11 km).")


def _note_for(variable: str) -> str:
    return PRECIP_NOTE if variable == "precipitation" else ERA5_NOTE


# --------------------------------------------------------------------------- #
# Daily ERA5-Land forcing layer (per-observation Phase 4, schema v19)
# --------------------------------------------------------------------------- #
class DailyPoint(BaseModel):
    date: str
    value: float
    coverage: Optional[float] = None


class RegionDailySeries(BaseModel):
    region_id: str
    region_name: str
    variable: str
    label: str
    unit: str
    source_class: str = "REANALYSIS"
    provider: str = "ECMWF"
    available: bool                           # daily layer exists for this region
    from_date: Optional[str] = None
    to_date: Optional[str] = None
    n: int
    series: list[DailyPoint]
    note: str = (
        "ERA5-Land DAILY reanalysis forcing (per-day sibling of the monthly "
        "series). REANALYSIS, never an observation; flux bands are mean daily "
        "rates. Daily evaporation is NOT derived from this (Advisor-governed). "
        "Absent days are gaps, never interpolated."
    )


@router.get("/region/{region_id}/daily", response_model=RegionDailySeries)
def region_daily(region_id: str,
                 variable: str = Query(...),
                 from_date: Optional[str] = Query(None, alias="from",
                                                  pattern=r"^\d{4}-\d{2}-\d{2}$"),
                 to_date: Optional[str] = Query(None, alias="to",
                                                pattern=r"^\d{4}-\d{2}-\d{2}$")):
    """Daily ERA5-Land series for a reservoir region + variable, windowed.

    The daily FORCING layer (schema v19): one real reanalysis value per day.
    Reservoir regions only (basin/subbasin have no daily layer). Defaults to the
    most recent ~2 years when no window is given, since the full record spans
    1950+ (~28k days). ``available=false`` + empty series when the table is
    absent/empty for this region (e.g. the public slim tier empties the giant),
    so the UI degrades gracefully.
    """
    from_date = from_date if isinstance(from_date, str) else None
    to_date = to_date if isinstance(to_date, str) else None
    meta = _region_meta(region_id)
    c = _conn()
    available = _table_exists(c, "climate_daily") and c.execute(
        "SELECT 1 FROM climate_daily WHERE region_id=? LIMIT 1",
        (region_id,)).fetchone() is not None
    if not available:
        c.close()
        return RegionDailySeries(
            region_id=region_id, region_name=meta["name"], variable=variable,
            label=VAR_LABELS.get(variable, variable), unit="", available=False,
            from_date=from_date, to_date=to_date, n=0, series=[])
    # Default window: most recent ~2 years (the full 1950+ record is too dense
    # for one chart). An explicit window overrides.
    if to_date is None:
        to_date = c.execute(
            "SELECT MAX(date) FROM climate_daily WHERE region_id=? AND variable=?",
            (region_id, variable)).fetchone()[0]
    if to_date is None:                        # variable absent for this region
        c.close()
        return RegionDailySeries(
            region_id=region_id, region_name=meta["name"], variable=variable,
            label=VAR_LABELS.get(variable, variable), unit="", available=True,
            from_date=from_date, to_date=to_date, n=0, series=[])
    if from_date is None:
        y, m, d = (int(x) for x in to_date.split("-"))
        from_date = f"{y - 2:04d}-{m:02d}-{d:02d}"
    rows = c.execute(
        "SELECT date, value, unit, coverage FROM climate_daily "
        "WHERE region_id=? AND variable=? AND date>=? AND date<=? ORDER BY date",
        (region_id, variable, from_date, to_date)).fetchall()
    c.close()
    unit = rows[0]["unit"] if rows else ""
    return RegionDailySeries(
        region_id=region_id, region_name=meta["name"], variable=variable,
        label=VAR_LABELS.get(variable, variable), unit=unit, available=True,
        from_date=from_date, to_date=to_date, n=len(rows),
        series=[DailyPoint(date=r["date"], value=r["value"], coverage=r["coverage"])
                for r in rows])
