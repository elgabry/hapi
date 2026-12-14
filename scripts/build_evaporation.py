#!/usr/bin/env python
"""Build Penman open-water evaporation ENGINEERING BASELINE (INWO-M3-EVAP-BASELINE).

Computes per reservoir-month open-water evaporation with the
PENMAN_OPEN_WATER_NO_HEAT_STORAGE_V1 baseline (core/analytics/evaporation.py),
then persists it the M2 way: writes the REAL rows to a committed CSV under
data/evaporation/ and re-ingests them into reservoir_evaporation WITHOUT GEE
(the same path build_observatory_db.py uses on a no-network rebuild).

  IMPORTANT -- ENGINEERING BASELINE, NOT the production scientific default.
  Heat storage is forced to zero (flagged) and the aerodynamic term substitutes
  AIR temperature for the missing water-surface temperature (flagged). Advisor
  decision SCI-M3-01. See config/evaporation.yaml.

Inputs (read from the observatory DB; no GEE):
  - climate_monthly (dataset_id era5_land_monthly, REANALYSIS): net_radiation,
    air_temperature_2m, dewpoint_temperature_2m, wind_speed_10m, surface_pressure
    per reservoir-month.
  - water_quality.water_km2 (S2 monthly dynamic water area) per reservoir-month.

Output:
  - data/evaporation/penman_open_water_evap_monthly.csv (committed)
  - reservoir_evaporation rows in data/inwo_observatory.sqlite

Scientific integrity (binding):
  - Evaporation is DERIVED; method + heat_storage_status + wst_source stamped on
    every row. No fabrication: reservoir-months without ERA5 forcing -> NO row;
    missing water area -> depth kept, VOLUME NULL + AREA_LOW_CONFIDENCE; NULL
    uncertainty stays NULL. ERA5 stays REANALYSIS (we only READ it here).

Prereq: an existing DB with climate_monthly + water_quality. The incremental
updater runs this derived refresh after either direct input gains a completed
month. build_observatory_db.py is an offline-rebuild fallback only.

Usage:
  python scripts/build_evaporation.py
  python scripts/build_evaporation.py NASSER_NUBIA GERD
  python scripts/build_evaporation.py --dry-run
"""
from __future__ import annotations

import argparse
import calendar
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.analytics import evaporation as EV
from core.analytics import evaporation_store as ES

DB = ROOT / "data" / "inwo_observatory.sqlite"
EVAP_DIR = ROOT / "data" / ES.EVAP_DIR_NAME
ERA5_DATASET_ID = "era5_land_monthly"
SPATIAL_SUPPORT = "reservoir_polygon"
PROCESSING_VERSION = "inwo-evap-baseline-1.0.0"

# ERA5-Land variables the Penman baseline needs (standard-unit values in DB).
FORCING_VARS = (
    "net_radiation",              # W/m2 (corrected true-net band)
    "air_temperature_2m",         # degC
    "dewpoint_temperature_2m",    # degC
    "wind_speed_10m",             # m/s (10 m; adjusted to 2 m internally)
    "surface_pressure",           # hPa
)


def _git_commit() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True, cwd=ROOT).stdout.strip()


def load_forcing(conn, reservoir_ids):
    """{reservoir_id: {month: {var: value}}} from climate_monthly (REANALYSIS).

    COMPLETE months only: a month-to-date PARTIAL forcing (is_partial=1) is
    EXCLUDED so a still-in-progress month never yields a full-month evaporation
    depth (that would extrapolate the elapsed-day mean forcing over the whole
    month -- a form of infill). The partial month gains an evaporation row only
    once its forcing finalises. Guarded for pre-v13 DBs lacking the column."""
    has_partial = {r[1] for r in conn.execute("PRAGMA table_info(climate_monthly)")} \
        .issuperset({"is_partial"})
    partial_clause = " AND is_partial=0" if has_partial else ""
    q = (
        "SELECT region_id, month, variable, value FROM climate_monthly "
        f"WHERE dataset_id=? AND region_kind='reservoir'{partial_clause} "
        f"AND variable IN ({','.join('?' * len(FORCING_VARS))})")
    params = [ERA5_DATASET_ID, *FORCING_VARS]
    if reservoir_ids:
        q += f" AND region_id IN ({','.join('?' * len(reservoir_ids))})"
        params += list(reservoir_ids)
    out: dict[str, dict[str, dict[str, float]]] = {}
    for rid, month, var, val in conn.execute(q, params):
        out.setdefault(rid, {}).setdefault(month, {})[var] = val
    return out


def load_water_area(conn, reservoir_ids):
    """{reservoir_id: {month: water_km2}} from water_quality (S2 dynamic area)."""
    q = ("SELECT reservoir_id, date, water_km2 FROM water_quality "
         "WHERE water_km2 IS NOT NULL")
    params: list = []
    if reservoir_ids:
        q += f" AND reservoir_id IN ({','.join('?' * len(reservoir_ids))})"
        params += list(reservoir_ids)
    out: dict[str, dict[str, float]] = {}
    for rid, date, area in conn.execute(q, params):
        month = str(date)[:7]
        out.setdefault(rid, {})[month] = area
    return out


def compute_rows(forcing, water_area, cfg):
    """One CSV row per reservoir-month with COMPLETE ERA5 forcing (no infill)."""
    rows: list[dict] = []
    n_area_missing = 0
    for rid in sorted(forcing):
        for month in sorted(forcing[rid]):
            f = forcing[rid][month]
            if any(v not in f for v in FORCING_VARS):
                continue  # incomplete forcing -> no row (absence is first-class)
            y, m = int(month[:4]), int(month[5:7])
            dim = calendar.monthrange(y, m)[1]
            area_km2 = water_area.get(rid, {}).get(month)
            area_m2 = (area_km2 * 1e6) if area_km2 is not None else None
            res = EV.penman_open_water_month(
                net_radiation_w_m2=f["net_radiation"],
                air_temperature_c=f["air_temperature_2m"],
                dewpoint_temperature_c=f["dewpoint_temperature_2m"],
                wind_speed_ms=f["wind_speed_10m"],
                surface_pressure_hpa=f["surface_pressure"],
                days_in_month=dim, water_area_m2=area_m2, cfg=cfg)
            if res.volume_m3 is None:
                n_area_missing += 1
            ts, te = ES._month_bounds(month)
            rows.append({
                "reservoir_id": rid, "month": month, "date": f"{month}-01",
                "evaporation_depth_mm": round(res.depth_mm, 6),
                "evaporation_volume_m3": (round(res.volume_m3, 3)
                                          if res.volume_m3 is not None else None),
                "evaporation_method": EV.METHOD_ID,
                "heat_storage_flux_w_m2": res.heat_storage_flux_w_m2,   # None
                "heat_storage_status": EV.HEAT_STORAGE_STATUS,
                "net_radiation_w_m2": round(res.net_radiation_w_m2, 6),
                "aerodynamic_component_mm": round(res.aerodynamic_component_mm, 6),
                "energy_component_mm": round(res.energy_component_mm, 6),
                "water_surface_temperature_c": None,                   # WST substituted
                "wst_source": EV.WST_SOURCE,
                "wst_valid_fraction": None,
                "water_area_m2": (round(res.water_area_m2, 3)
                                  if res.water_area_m2 is not None else None),
                "atmospheric_source": EV.ATMOSPHERIC_SOURCE,
                "source_class": EV.SOURCE_CLASS,
                "uncertainty_mm": res.uncertainty_mm,                  # None
                "uncertainty_volume_m3": res.uncertainty_volume_m3,   # None
                "quality_flags": res.quality_flags,                   # list -> JSON
                "time_start": ts, "time_end": te,
            })
    return rows, n_area_missing


def register_lineage_factory(conn, commit):
    """Return a register_lineage(...) closure writing ingestion_run + dataset_lineage."""
    import hashlib

    def register_lineage(dataset_id, dataset_version, time_start, time_end,
                         checksum, *, spatial_support, processing_method,
                         coverage, n_written, quality_flags):
        reg = conn.execute(
            "SELECT variable, unit, source_class, provider FROM dataset_registry "
            "WHERE dataset_id=?", (dataset_id,)).fetchone()
        if reg is None:
            raise RuntimeError(
                f"{dataset_id} not in dataset_registry; run build_observatory_db.py "
                "(seeds config/datasets.yaml) first")
        variable, unit, source_class, provider = reg
        proc_ver = PROCESSING_VERSION
        param_hash = hashlib.sha256(
            f"{dataset_id}|{dataset_version}|{spatial_support}|{checksum}".encode()
        ).hexdigest()
        run_id = f"{dataset_id}:{dataset_version}:{param_hash[:12]}"
        conn.execute(
            "INSERT OR REPLACE INTO ingestion_run(run_id,dataset_id,dataset_version,"
            "processing_version,param_hash,status,attempt,started_at,finished_at,"
            "git_commit,n_expected,n_written,cursor,error) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (run_id, dataset_id, dataset_version, proc_ver, param_hash, "completed",
             1, None, None, commit, n_written, n_written, None, None))
        cur = conn.execute(
            "INSERT INTO dataset_lineage(dataset_id,dataset_version,provider,variable,"
            "unit,time_start,time_end,spatial_support,source_class,processing_method,"
            "processing_version,baseline_period,quality_flags,coverage,uncertainty,"
            "revision_state,ingestion_run_id,checksum,git_commit,superseded_by) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (dataset_id, dataset_version, provider, variable, unit,
             str(time_start), str(time_end), spatial_support, source_class,
             processing_method, proc_ver, None,
             json.dumps(quality_flags) if quality_flags else None,
             float(coverage), None, "final", run_id, checksum, commit, None))
        return run_id, cur.lastrowid

    return register_lineage


PROCESSING_METHOD = (
    "Penman (1948) open-water combination, McMahon et al. (2013) form; G=0 "
    "(no heat storage; flagged); e_s at AIR temp (WST substitution; flagged); "
    "Penman-1948 open-water wind function on FAO-56 10m->2m log-profile wind; "
    "ERA5-Land monthly REANALYSIS forcing x S2 dynamic water area; no infill "
    "[re-ingested from committed CSV; config/evaporation.yaml v1]")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reservoirs", nargs="*", default=None,
                    help="subset of reservoir ids (default: all with ERA5 forcing)")
    ap.add_argument("--dry-run", action="store_true",
                    help="compute + report but write nothing")
    args = ap.parse_args()

    if not DB.exists():
        sys.exit(f"observatory DB not found: {DB}\n"
                 f"run `python scripts/build_observatory_db.py` first.")

    cfg = EV.load_config()
    commit = _git_commit()
    conn = sqlite3.connect(DB)

    rids = args.reservoirs or None
    forcing = load_forcing(conn, rids)
    water_area = load_water_area(conn, rids)
    if not forcing:
        conn.close()
        sys.exit("[evap] no ERA5-Land reservoir forcing in climate_monthly "
                 "(run build_era5.py / a full build_observatory_db first). No infill.")

    rows, n_area_missing = compute_rows(forcing, water_area, cfg)
    if not rows:
        conn.close()
        sys.exit("[evap] no reservoir-months with COMPLETE ERA5 forcing -- "
                 "nothing to write (no infill).")

    print(f"[evap] method     : {cfg.method_id} (config v{cfg.version})")
    print(f"[evap] wind func   : {cfg.wind_formulation} "
          f"(a={cfg.wind_a}, b={cfg.wind_b}, ref={cfg.wind_ref_height_m} m; "
          f"{cfg.wind_status})")
    print(f"[evap] lambda      : "
          f"{'T-dependent' if cfg.lambda_temperature_dependent else cfg.lambda_fixed_mj_per_kg}")
    print(f"[evap] rows        : {len(rows)} reservoir-months "
          f"({n_area_missing} with NO water area -> volume NULL + AREA_LOW_CONFIDENCE)")

    if args.dry_run:
        print("[evap] --dry-run: nothing written.")
        conn.close()
        return

    path = ES.write_csv(EVAP_DIR, rows)
    print(f"[evap] committed CSV -> {path.relative_to(ROOT)} ({len(rows)} rows)")

    # re-ingest that CSV into the DB (deterministic; same path a rebuild uses)
    register_lineage = register_lineage_factory(conn, commit)
    counts = ES.reingest_csv(
        conn, EVAP_DIR, git_commit=commit, processing_version=PROCESSING_VERSION,
        spatial_support=SPATIAL_SUPPORT, processing_method=PROCESSING_METHOD,
        register_lineage=register_lineage)
    # flat provenance log (mirrors every other ingest path)
    conn.execute(
        "INSERT INTO provenance VALUES(?,?,?,?,?,?,?,?,?)",
        (f"evaporation:{ES.DATASET_ID}",
         "Penman open-water baseline (DERIVED; ERA5-Land x S2 area)",
         counts["reservoir_evaporation"], rows[0]["month"], rows[-1]["month"],
         "built", commit, ES.checksum(path),
         "PENMAN_OPEN_WATER_NO_HEAT_STORAGE_V1 (NOT production default; "
         "G=0 + WST air-temp substitution flagged); re-ingested from committed CSV"))
    conn.commit()

    # ---- report ------------------------------------------------------------
    print("\n[evap] BUILD SUMMARY")
    print(f"  reservoir_evaporation rows : {counts['reservoir_evaporation']}")
    print("  per-reservoir annual mean (full calendar years) + seasonal peak:")
    for rid in sorted({r["reservoir_id"] for r in rows}):
        rr = [r for r in rows if r["reservoir_id"] == rid]
        by_year: dict[str, float] = {}
        by_mo: dict[str, list[float]] = {}
        for r in rr:
            by_year.setdefault(r["month"][:4], 0.0)
            by_year[r["month"][:4]] += r["evaporation_depth_mm"]
            by_mo.setdefault(r["month"][5:7], []).append(r["evaporation_depth_mm"])
        # count months per year
        months_per_year: dict[str, int] = {}
        for r in rr:
            months_per_year[r["month"][:4]] = months_per_year.get(r["month"][:4], 0) + 1
        full = [y for y, n in months_per_year.items() if n == 12]
        ann = ([by_year[y] for y in full] if full else [])
        ann_mean = (sum(ann) / len(ann)) if ann else float("nan")
        peak_mo = max(by_mo, key=lambda mo: sum(by_mo[mo]) / len(by_mo[mo]))
        peak_val = sum(by_mo[peak_mo]) / len(by_mo[peak_mo])
        trough_mo = min(by_mo, key=lambda mo: sum(by_mo[mo]) / len(by_mo[mo]))
        trough_val = sum(by_mo[trough_mo]) / len(by_mo[trough_mo])
        print(f"    {rid:14s} annual~{ann_mean:7.0f} mm/yr "
              f"({len(full)} full yr) | peak {peak_mo} {peak_val:5.1f} | "
              f"trough {trough_mo} {trough_val:5.1f} mm/mo")
    conn.close()


if __name__ == "__main__":
    main()
