#!/usr/bin/env python
"""Ingest CHIRPS (PRIMARY) + IMERG (comparison) monthly precipitation (INWO-M2-PRECIP-001).

Two concrete producers for the hydroclimate scaffolding (core/ingestion/climate.py),
plugging into the SAME climate_monthly table + committed-CSV round-trip as ERA5
(scripts/build_era5.py) with NO schema change. For each region (whole Nile basin +
4 subbasins + 5 reservoir AOIs) and each product this:

  1. aggregates the GEE collection to a MONTHLY TOTAL rainfall depth (mm/month):
     precip is a FLUX SUMMED over TIME -- CHIRPS daily mm/day are TEMPORALLY SUMMED
     per cell; IMERG month-mean mm/hr is x hours_in_month per cell -- then the
     per-cell monthly totals are AREA-WEIGHTED SPATIAL-MEANED over the region
     (basin-mean rainfall depth). SUM in time, MEAN in space;
  2. carries PRODUCT IDENTITY on every row (dataset_id/version/provider) so CHIRPS
     (primary) and IMERG (comparison) are NEVER conflated;
  3. flags preliminary/final honestly (CHIRPS trailing months = CHIRPS-prelim;
     IMERG monthly V07 = Final);
  4. writes the REAL aggregated values to committed CSVs under data/climate/
     and re-ingests the bounded delta into the existing DB;
  5. writes a CHIRPS-vs-IMERG comparison (basin + subbasins: mean, bias,
     correlation over the common period) to docs/reports/.

Collection endpoints (first/last month) are read FROM EACH COLLECTION, never 'now'.

Scientific integrity (binding):
  - Both products SATELLITE_RETRIEVAL (rainfall retrievals), NEVER gauge/
    observation/groundwater; product identity + source_class stamped on every row.
  - Units explicit + validated (mm/day-sum -> mm/month; mm/hr -> mm/month via
    hours_in_month). Precip is SUMMED (flux), documented.
  - Absent months stay ABSENT (no infill); NULL uncertainty stays NULL.

Prereq: an existing observatory DB with the CHIRPS/IMERG registry rows.
For routine refreshes use scripts/update_inwo_incremental.py; do not rebuild.

Usage:
  python scripts/build_precip.py --start 2015-01 --end 2024-12
  python scripts/build_precip.py --products chirps --regions nile_basin GERD
  python scripts/build_precip.py --dry-run --start 2020-01 --end 2020-03
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.ingestion import climate as C
from core.ingestion import climate_store as CS
from core.ingestion import chirps as CH
from core.ingestion import chirps3 as CH3
from core.ingestion import imerg as IM
from core.ingestion import imerg_late as IML

DB = ROOT / "data" / "inwo_observatory.sqlite"
CLIMATE_CSV_DIR = ROOT / "data" / "climate"
REPORTS_DIR = ROOT / "docs" / "reports"
BASIN_GEOJSON = ROOT / "data" / "gis" / "nile_basin.geojson"
SUBBASINS_GEOJSON = ROOT / "data" / "gis" / "nile_subbasins.geojson"
RESERVOIRS_YAML = ROOT / "reservoirs.yaml"
PROCESSING_VERSION = "inwo-precip-1.0.0"
DEFAULT_START = "2001-01"        # widen with --start; both products cover this


# One entry per product. spatial_support / prelim-reason are product-specific.
PRODUCTS = {
    "chirps": {
        "provider_cls": CH.ChirpsProvider,
        "module": CH,
        "spatial_support": "chirps_0p05deg",
        "gap_reason": "chirps_month_absent_in_collection",
        "method": ("CHIRPS daily precip -> monthly TOTAL (temporal sum, mm/month) "
                   "then area-weighted spatial mean; SATELLITE_RETRIEVAL; no infill"),
        "label": "PRIMARY",
    },
    "chirps3": {
        "provider_cls": CH3.Chirps3Provider,
        "module": CH3,
        "spatial_support": "chirps_0p05deg",
        "gap_reason": "chirps3_month_absent_in_collection",
        "method": ("CHIRPS v3 (DAILY_RNL) daily precip -> monthly TOTAL (temporal "
                   "sum, mm/month) then area-weighted spatial mean; "
                   "SATELLITE_RETRIEVAL; no infill; SEPARATE lineage from v2 "
                   "(v3 wetter -- never mixed)"),
        "label": "PRIMARY-DESIGNATE (v2->v3 migration)",
    },
    "imerg": {
        "provider_cls": IM.ImergProvider,
        "module": IM,
        "spatial_support": "imerg_0p1deg",
        "gap_reason": "imerg_month_absent_in_collection",
        "method": ("IMERG monthly precip mm/hr -> monthly TOTAL (x hours_in_month, "
                   "mm/month) then area-weighted spatial mean; SATELLITE_RETRIEVAL; "
                   "no infill"),
        "label": "COMPARISON",
        # V07 Final production ended at this month (provider stall, not a lag):
        # a skipped poll at the frozen end prints the stall + runs the release
        # watch instead of implying data is about to arrive.
        "frozen_at": IM.V07_FINAL_RECORD_END,
        "release_probe": IM.v08_release_probe,
        "stall_note": ("V07 Final production ENDED (GPM schedule update "
                       "2026-08-06); V08 backfills 1998->present when released "
                       "-- a NEW lineage, brought up like the CHIRPS v2->v3 "
                       "migration, never an in-place switch"),
    },
    "imerg_late": {
        "provider_cls": IML.ImergLateProvider,
        "module": IML,
        "spatial_support": "imerg_0p1deg",
        "gap_reason": "imerg_late_month_absent_in_collection",
        "method": ("IMERG-Late half-hourly precip mm/hr x 0.5 h -> monthly(-to-date) "
                   "TOTAL (temporal sum, mm/month) then area-weighted spatial mean; "
                   "SATELLITE_RETRIEVAL (Late, not gauge-adjusted); always "
                   "preliminary; month-to-date partial honest; no infill"),
        "label": "NEAR-REAL-TIME",
    },
}


def _git_commit() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True, cwd=ROOT).stdout.strip()


def _pearson(xs, ys):
    n = len(xs)
    if n < 2:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    if sxx <= 0 or syy <= 0:
        return None
    return sxy / (sxx ** 0.5 * syy ** 0.5)


def ingest_product(key, regions, start, end, commit, dry_run):
    """Aggregate one product over all regions; write its CSV + re-ingest into DB."""
    spec = PRODUCTS[key]
    mod = spec["module"]
    provider = spec["provider_cls"]()
    first_month, last_month, n_images = provider.endpoint_bounds()
    print(f"\n[{key}] collection: {mod.COLLECTION_ID}  ({spec['label']})")
    print(f"[{key}] VERIFIED endpoint FROM COLLECTION: first={first_month} "
          f"last={last_month} n_images={n_images}")

    p_end = end or last_month
    p_start = start
    if p_start > last_month:
        frozen = spec.get("frozen_at")
        if frozen and last_month == frozen:
            # Documented provider END-OF-PRODUCTION, not a publication lag: say
            # so, and run the successor-release watch instead of silently
            # implying the record is about to extend.
            print(f"[{key}] record FROZEN at {frozen}: {spec['stall_note']}")
            probe = spec.get("release_probe")
            released = probe() if probe else None
            if released:
                print(f"[{key}] *** SUCCESSOR RELEASE DETECTED IN GEE: {released} "
                      f"-- plan the new-lineage re-ingest (see "
                      f"docs/reports/open_data_scan_2026-11.md) ***")
            else:
                print(f"[{key}] successor release watch: not in GEE yet")
        else:
            print(f"[{key}] --start {p_start} after collection last {last_month}; skipped.")
        return None
    if p_end > last_month:
        print(f"[{key}] clamping --end {p_end} to collection last {last_month} "
              f"(honest coverage; no fabricated months)")
        p_end = last_month
    expected = C.enumerate_expected_months(p_start, p_end)
    print(f"[{key}] window {p_start}..{p_end} ({len(expected)} expected months); "
          f"{len(regions)} region(s)")

    series_rows: list[dict] = []
    gap_rows: list[dict] = []
    per_region: dict[str, dict] = {}
    for reg in regions:
        months = provider.reduce_region_months(
            reg, start=p_start, end=p_end, last_month=last_month)
        present = sorted({m.month for m in months})
        per_region[reg.region_id] = {m.month: m.value for m in months}
        n_prelim = len({m.month for m in months
                        if m.revision_state == C.REVISION_PRELIMINARY})
        print(f"  {reg.region_id:14s} [{reg.kind:9s}]: {len(present):3d} months"
              f"{f' ({n_prelim} preliminary)' if n_prelim else ''}"
              f"{' MONTHS-MISSING' if len(present) < len(expected) else ''}")
        for m in months:
            series_rows.append(CS.series_row(m))
        missing = C.find_missing_months(present, p_start, p_end)
        for gs, ge in C.contiguous_gaps(missing):
            gap_rows.append(CS.gap_row(
                mod.DATASET_ID, reg.region_id, "precipitation", gs, ge,
                spec["gap_reason"]))

    if not series_rows:
        print(f"[{key}] no values -- skipped (no infill).")
        return None

    result = {"dataset_id": mod.DATASET_ID, "n_rows": len(series_rows),
              "n_gaps": len(gap_rows), "per_region": per_region,
              "first": first_month, "last": last_month, "n_images": n_images,
              "window": (p_start, p_end)}
    if dry_run:
        print(f"[{key}] --dry-run: {len(series_rows)} values, {len(gap_rows)} gap runs.")
        return result

    paths = CS.write_climate_csvs(
        CLIMATE_CSV_DIR, mod.DATASET_ID,
        series_rows=series_rows, gap_rows=gap_rows,
        replace_start=p_start, replace_end=p_end,
        replace_region_ids=[r.region_id for r in regions])
    print(f"[{key}] committed CSV -> {paths['series'].relative_to(ROOT)} "
          f"({len(series_rows)} rows); gaps -> {paths['gaps'].relative_to(ROOT)} "
          f"({len(gap_rows)} rows)")

    conn = sqlite3.connect(DB)
    CS.ensure_registered(conn, mod.DATASET_ID)
    counts = CS.reingest_climate_csv(
        conn, CLIMATE_CSV_DIR, mod.DATASET_ID, git_commit=commit,
        processing_version=PROCESSING_VERSION,
        spatial_support=spec["spatial_support"],
        processing_method=spec["method"] + " [re-ingested from committed CSV]",
        replace_start=p_start, replace_end=p_end,
        replace_region_ids=[r.region_id for r in regions])
    conn.commit()

    def n(sql):
        return conn.execute(sql).fetchone()[0]
    tot = n(f"SELECT COUNT(*) FROM climate_monthly WHERE dataset_id='{mod.DATASET_ID}'")
    sat = n(f"SELECT COUNT(*) FROM climate_monthly WHERE dataset_id='{mod.DATASET_ID}' "
            "AND source_class='SATELLITE_RETRIEVAL'")
    prelim = n(f"SELECT COUNT(*) FROM climate_monthly WHERE dataset_id='{mod.DATASET_ID}' "
               "AND revision_state='preliminary'")
    print(f"[{key}] DB rows: {counts['climate_monthly']} (SATELLITE_RETRIEVAL={sat}"
          f"/{tot}; preliminary={prelim}; data_gap={counts['data_gap']})")
    assert sat == tot, f"{key}: NOT all rows SATELLITE_RETRIEVAL!"
    conn.close()
    result["db_rows"] = counts["climate_monthly"]
    result["db_gaps"] = counts["data_gap"]
    return result


def write_comparison(chirps_res, imerg_res, regions):
    """CHIRPS-vs-IMERG: mean, bias (CHIRPS-IMERG), correlation over common months."""
    if not (chirps_res and imerg_res):
        print("[compare] one product missing -- comparison skipped.")
        return
    ch = chirps_res["per_region"]
    im = imerg_res["per_region"]
    # basin + subbasins only (reservoirs are AOI footprints, small n for corr)
    want_kinds = {C.REGION_BASIN, C.REGION_SUBBASIN}
    rows = []
    for reg in regions:
        if reg.kind not in want_kinds:
            continue
        cm = ch.get(reg.region_id, {})
        im_m = im.get(reg.region_id, {})
        common = sorted(set(cm) & set(im_m))
        if len(common) < 2:
            continue
        cvals = [cm[m] for m in common]
        ivals = [im_m[m] for m in common]
        mean_c = sum(cvals) / len(cvals)
        mean_i = sum(ivals) / len(ivals)
        bias = sum(c - i for c, i in zip(cvals, ivals)) / len(cvals)  # CHIRPS - IMERG
        r = _pearson(cvals, ivals)
        rows.append({
            "region_id": reg.region_id, "region_kind": reg.kind,
            "n_common_months": len(common),
            "common_start": common[0], "common_end": common[-1],
            "chirps_mean_mm_month": round(mean_c, 3),
            "imerg_mean_mm_month": round(mean_i, 3),
            "bias_chirps_minus_imerg_mm_month": round(bias, 3),
            "correlation": (round(r, 4) if r is not None else None)})
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    obj = {
        "title": "CHIRPS (primary) vs IMERG (comparison) monthly precipitation",
        "primary": chirps_res["dataset_id"],
        "comparison": imerg_res["dataset_id"],
        "units": "mm/month (monthly total rainfall depth)",
        "bias_convention": "CHIRPS - IMERG",
        "regions": rows}
    (REPORTS_DIR / "precip_chirps_vs_imerg.json").write_text(
        json.dumps(obj, indent=2) + "\n")
    import csv as _csv
    cols = ["region_id", "region_kind", "n_common_months", "common_start",
            "common_end", "chirps_mean_mm_month", "imerg_mean_mm_month",
            "bias_chirps_minus_imerg_mm_month", "correlation"]
    with (REPORTS_DIR / "precip_chirps_vs_imerg.csv").open("w", newline="") as fh:
        w = _csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"\n[compare] CHIRPS-vs-IMERG (mm/month; bias = CHIRPS - IMERG):")
    for r in rows:
        print(f"  {r['region_id']:14s} n={r['n_common_months']:3d} "
              f"[{r['common_start']}..{r['common_end']}]  "
              f"CHIRPS={r['chirps_mean_mm_month']:7.2f}  "
              f"IMERG={r['imerg_mean_mm_month']:7.2f}  "
              f"bias={r['bias_chirps_minus_imerg_mm_month']:+7.2f}  "
              f"r={r['correlation']}")
    print(f"[compare] -> {(REPORTS_DIR / 'precip_chirps_vs_imerg.csv').relative_to(ROOT)}"
          f" + .json")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default=DEFAULT_START, help="first month YYYY-MM")
    ap.add_argument("--end", default=None, help="last month YYYY-MM (default: collection latest)")
    ap.add_argument("--products", nargs="*", default=["chirps", "imerg"],
                    choices=["chirps", "chirps3", "imerg", "imerg_late"],
                    help="which product(s) to ingest (imerg_late = near-real-time "
                         "tail; chirps3 = the v2->v3 migration lineage)")
    ap.add_argument("--regions", nargs="*", default=None,
                    help="subset of region ids (default: all basin+subbasins+reservoirs)")
    ap.add_argument("--dry-run", action="store_true", help="aggregate + report but write nothing")
    args = ap.parse_args()

    C._validate_month(args.start)
    if args.end:
        C._validate_month(args.end)
    if not args.dry_run and not DB.exists():
        sys.exit(f"observatory DB not found: {DB}\n"
                 f"run `python scripts/build_observatory_db.py` first.")

    regions = C.load_climate_regions(BASIN_GEOJSON, SUBBASINS_GEOJSON, RESERVOIRS_YAML)
    if args.regions:
        want = set(args.regions)
        regions = [r for r in regions if r.region_id in want]
        missing = want - {r.region_id for r in regions}
        if missing:
            sys.exit(f"unknown region id(s): {sorted(missing)}")
    if not regions:
        sys.exit("no regions selected.")

    commit = _git_commit()
    results = {}
    for key in args.products:
        results[key] = ingest_product(key, regions, args.start, args.end, commit, args.dry_run)

    if not args.dry_run and "chirps" in results and "imerg" in results:
        write_comparison(results.get("chirps"), results.get("imerg"), regions)

    print("\n[precip] DONE.")


if __name__ == "__main__":
    main()
