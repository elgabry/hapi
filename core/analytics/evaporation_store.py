"""Persistence for Penman open-water evaporation (INWO-M3-EVAP-BASELINE).

DB + committed-CSV persistence for the DERIVED evaporation baseline, mirroring
core/ingestion/climate_store.py:
  - The REAL computed per reservoir-month rows are written to a committed CSV
    under data/evaporation/ (one file for the product).
  - build_observatory_db.py re-ingests that CSV WITHOUT touching GEE/ERA5 (pure
    disk read), reproducing identical reservoir_evaporation rows and re-deriving
    one dataset_lineage + ingestion_run.

Scientific integrity (binding):
  - Evaporation is DERIVED; method PENMAN_OPEN_WATER_NO_HEAT_STORAGE_V1 on every
    row; heat_storage_status 'unavailable'; wst_source 'air_temp_substitution'.
  - NULL volume / uncertainty / WST stay NULL (blank CSV cell -> None, never 0).
  - Absent reservoir-months (no ERA5 forcing) have NO row -- absence is
    first-class; no infill.
  - Deterministic: same CSV + git_commit/processing_version -> identical rows.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Optional, Sequence

EVAP_DIR_NAME = "evaporation"
DATASET_ID = "penman_open_water_evap"
DATASET_VERSION = "PENMAN_OPEN_WATER_NO_HEAT_STORAGE_V1"

# CSV columns mirror the reservoir_evaporation table (order authoritative).
CSV_COLUMNS = (
    "reservoir_id", "month", "date",
    "evaporation_depth_mm", "evaporation_volume_m3", "evaporation_method",
    "heat_storage_flux_w_m2", "heat_storage_status", "net_radiation_w_m2",
    "aerodynamic_component_mm", "energy_component_mm",
    "water_surface_temperature_c", "wst_source", "wst_valid_fraction",
    "water_area_m2", "atmospheric_source", "source_class",
    "uncertainty_mm", "uncertainty_volume_m3", "quality_flags",
    "time_start", "time_end",
)


def csv_name() -> str:
    return f"{DATASET_ID}_monthly.csv"


# --- NULL discipline: '' <-> None, never 0 ---------------------------------
def _csv_val(v) -> str:
    if v is None:
        return ""
    if isinstance(v, (list, tuple)):
        return json.dumps(list(v))
    return str(v)


def _none_if_blank(s):
    if s is None:
        return None
    s = s.strip()
    return None if s == "" else s


def _f(s):
    v = _none_if_blank(s)
    return float(v) if v is not None else None


def write_csv(evap_dir: Path, rows: Sequence[dict]) -> Path:
    """Write per reservoir-month rows to the committed CSV (deterministic order)."""
    evap_dir = Path(evap_dir)
    evap_dir.mkdir(parents=True, exist_ok=True)
    path = evap_dir / csv_name()
    with path.open("w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(CSV_COLUMNS)
        for r in sorted(rows, key=lambda r: (r["reservoir_id"], r["month"])):
            w.writerow([_csv_val(r.get(c)) for c in CSV_COLUMNS])
    return path


def _read_csv(path: Path) -> list[dict]:
    with Path(path).open(newline="") as fh:
        return list(csv.DictReader(fh))


def checksum(path: Path) -> str:
    return (hashlib.sha256(path.read_bytes()).hexdigest()
            if path.exists() else "no-csv")


def _month_bounds(month: str) -> tuple[str, str]:
    import calendar
    y, m = (int(x) for x in month.split("-"))
    end_day = calendar.monthrange(y, m)[1]
    return (f"{month}-01T00:00:00Z", f"{month}-{end_day:02d}T23:59:59Z")


def reingest_csv(conn, evap_dir: Path, *, git_commit: str,
                 processing_version: str, spatial_support: str,
                 processing_method: str, register_lineage) -> dict[str, int]:
    """Re-ingest the committed evaporation CSV into reservoir_evaporation (NO GEE).

    register_lineage(dataset_id, dataset_version, time_start, time_end, checksum,
                     *, spatial_support, processing_method, coverage, n_written,
                     quality_flags) -> (run_id, lineage_id)
    is supplied by the caller (build_observatory_db) so lineage/run identity is
    single-sourced with every other product. Deterministic; absent CSV -> no-op.
    """
    evap_dir = Path(evap_dir)
    path = evap_dir / csv_name()
    counts = {"reservoir_evaporation": 0}
    if not path.exists():
        return counts
    rows = _read_csv(path)
    if not rows:
        return counts

    months = sorted(r["month"] for r in rows)
    ts, _ = _month_bounds(months[0])
    _, te = _month_bounds(months[-1])
    n_vol = sum(1 for r in rows if _none_if_blank(r["evaporation_volume_m3"]) is not None)
    run_id, lineage_id = register_lineage(
        DATASET_ID, DATASET_VERSION, ts, te, checksum(path),
        spatial_support=spatial_support, processing_method=processing_method,
        coverage=1.0, n_written=len(rows),
        quality_flags={"method": DATASET_VERSION,
                       "heat_storage": "unavailable",
                       "wst_source": "air_temp_substitution",
                       "n_rows": len(rows),
                       "n_with_volume": n_vol,
                       "n_area_missing": len(rows) - n_vol})

    for r in rows:
        conn.execute(
            "INSERT OR REPLACE INTO reservoir_evaporation("
            "reservoir_id,month,date,evaporation_depth_mm,evaporation_volume_m3,"
            "evaporation_method,heat_storage_flux_w_m2,heat_storage_status,"
            "net_radiation_w_m2,aerodynamic_component_mm,energy_component_mm,"
            "water_surface_temperature_c,wst_source,wst_valid_fraction,water_area_m2,"
            "atmospheric_source,source_class,uncertainty_mm,uncertainty_volume_m3,"
            "quality_flags,time_start,time_end,processing_version,ingestion_run_id,"
            "lineage_id) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (r["reservoir_id"], r["month"], r["date"],
             _f(r["evaporation_depth_mm"]), _f(r["evaporation_volume_m3"]),
             r["evaporation_method"], _f(r["heat_storage_flux_w_m2"]),
             r["heat_storage_status"], _f(r["net_radiation_w_m2"]),
             _f(r["aerodynamic_component_mm"]), _f(r["energy_component_mm"]),
             _f(r["water_surface_temperature_c"]), r["wst_source"],
             _f(r["wst_valid_fraction"]), _f(r["water_area_m2"]),
             r["atmospheric_source"], r["source_class"],
             _f(r["uncertainty_mm"]), _f(r["uncertainty_volume_m3"]),
             r["quality_flags"], r["time_start"], r["time_end"],
             processing_version, run_id, lineage_id))
        counts["reservoir_evaporation"] += 1
    return counts
