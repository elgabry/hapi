#!/usr/bin/env python
"""Ingest OBSERVED reservoir water-surface temperature (INWO-M3-THERMAL-001).

The FIRST concrete producer for the WST scaffolding (core/ingestion/wst.py),
using the Landsat Collection-2 Level-2 Surface Temperature product in GEE
(core/ingestion/wst_landsat.py). For each reservoir (reservoirs.yaml bbox), over
the WATER SURFACE ONLY, this:

  1. masks each Landsat scene to VALID WATER (JRC/GSW occurrence >= threshold
     intersected with the reservoir AOI) AND to CLEAR (QA_PIXEL cloud-screened)
     pixels, converts ST DN -> degC (product scale/offset), and aggregates the
     valid-water-clear pixels to mean/median/std + n_valid_pixels +
     valid_water_fraction + cloud_fraction, retaining acquisition time + day/night
     -> wst_observation (SATELLITE_RETRIEVAL, OBSERVED);
  2. flags scenes below the valid_water_fraction gate WST_LOW_COVERAGE (kept,
     flagged; NEVER presented as reservoir-wide WST);
  3. rolls the CLEAN scenes up to a per-reservoir monthly summary -> wst_monthly;
  4. writes dataset_lineage + ingestion_run rows and data_gap rows for months
     genuinely absent (no valid overpass; no infill);
  5. writes the REAL per-overpass observations + monthly summaries to committed
     CSVs under data/wst/ and re-ingests the bounded delta into the existing DB.

The collection endpoint (first/last month) is read FROM THE COLLECTION, never
assumed to be 'now'.

Scientific integrity (binding):
  - WST is SATELLITE_RETRIEVAL (OBSERVED); a modelled/interpolated WST would be a
    DIFFERENT source class + packet (never produced here).
  - A cloud-contaminated / low-water-fraction scene is NEVER presented as
    reservoir-wide WST (flagged WST_LOW_COVERAGE; excluded from wst_monthly).
  - No fabricated WST: only a real overpass with a valid-water-clear retrieval
    produces a row; months with no valid overpass stay ABSENT (data_gap).
  - Units explicit (degC); day vs night overpass retained.

Prereq: an existing observatory DB with the landsat_c2_l2_st registry row.
For routine refreshes use scripts/update_inwo_incremental.py; do not rebuild.

Usage:
  python scripts/build_wst.py --start 2020-01 --end 2024-12
  python scripts/build_wst.py GERD TANA --start 2022-01 --end 2022-12
  python scripts/build_wst.py --dry-run --start 2023-06 --end 2023-08
"""
from __future__ import annotations

import argparse
import csv
import sqlite3
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.ingestion import wst as W
from core.ingestion import wst_store as WS
from core.ingestion import wst_landsat as WL

DB = ROOT / "data" / "inwo_observatory.sqlite"
WST_CSV_DIR = ROOT / "data" / "wst"
RESERVOIRS_YAML = ROOT / "reservoirs.yaml"
PROCESSING_VERSION = "inwo-wst-landsat-1.0.0"
SPATIAL_SUPPORT = "landsat_30m"
DEFAULT_START = "2015-01"        # recent decade by default; widen with --start


def _git_commit() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True, cwd=ROOT).stdout.strip()


def _load_reservoir_bboxes(only=None) -> dict[str, list[float]]:
    cfg = yaml.safe_load(RESERVOIRS_YAML.read_text())["reservoirs"]
    out = {rid: r["bbox"] for rid, r in cfg.items()}
    if only:
        want = set(only)
        missing = want - set(out)
        if missing:
            sys.exit(f"unknown reservoir id(s): {sorted(missing)}")
        out = {k: v for k, v in out.items() if k in want}
    return out


def _read_csv_rows(path: Path) -> list[dict]:
    """Return existing committed rows, or an empty list before first ingest."""
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _keyed_merge(existing: list[dict], incoming: list[dict], key) -> list[dict]:
    """Merge a live batch into committed observations deterministically.

    WST source processing is intentionally scene-at-a-time and can be long.  A
    reservoir/window batch must therefore augment the committed real-observation
    record, never replace observations from a prior completed batch.
    """
    merged = {key(row): row for row in existing}
    merged.update({key(row): row for row in incoming})
    return list(merged.values())


def _merge_committed_wst_rows(*, dataset_id: str, selected_reservoirs,
                              start: str, end: str, obs_rows: list[dict],
                              monthly_rows: list[dict], gap_rows: list[dict]
                              ) -> tuple[list[dict], list[dict], list[dict]]:
    """Preserve prior batches while replacing only selected window gap metadata."""
    existing_obs = _read_csv_rows(WST_CSV_DIR / WS.obs_csv_name(dataset_id))
    existing_monthly = _read_csv_rows(WST_CSV_DIR / WS.monthly_csv_name(dataset_id))
    existing_gaps = _read_csv_rows(WST_CSV_DIR / WS.gaps_csv_name(dataset_id))

    observations = _keyed_merge(
        existing_obs, obs_rows,
        lambda row: (row["reservoir_id"], row["sensor"], row["product_id"],
                     row["product_version"], row["acquisition_time"], row["scene_id"]))
    monthly = _keyed_merge(
        existing_monthly, monthly_rows,
        lambda row: (row["reservoir_id"], row["product_id"],
                     row["product_version"], row["month"]))

    # A new batch is authoritative only for its requested reservoir/month
    # window.  Keep all historical gaps elsewhere; replace overlapping gaps so
    # a newly observed clean month never retains stale absence metadata.
    selected = set(selected_reservoirs)
    retained_gaps = [
        row for row in existing_gaps
        if (row["reservoir_id"] not in selected
            or row["period_end"] < start
            or row["period_start"] > end)
    ]
    gaps = _keyed_merge(
        retained_gaps, gap_rows,
        lambda row: (row["dataset_id"], row["reservoir_id"],
                     row["period_start"], row["period_end"]))
    return observations, monthly, gaps


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reservoirs", nargs="*", default=None,
                    help="subset of reservoir ids (default: all in reservoirs.yaml)")
    ap.add_argument("--start", default=DEFAULT_START, help="first month YYYY-MM")
    ap.add_argument("--end", default=None, help="last month YYYY-MM (default: collection latest)")
    ap.add_argument("--dry-run", action="store_true",
                    help="aggregate + report but write nothing")
    args = ap.parse_args()

    W._validate_month(args.start)
    if args.end:
        W._validate_month(args.end)

    if not args.dry_run and not DB.exists():
        sys.exit(f"observatory DB not found: {DB}\n"
                 f"run `python scripts/build_observatory_db.py` first.")

    bboxes = _load_reservoir_bboxes(args.reservoirs or None)
    if not bboxes:
        sys.exit("no reservoirs selected.")

    provider = WL.LandsatWSTProvider()
    first_month, last_month, n_images = provider.endpoint_bounds()
    print(f"[wst] product: {WL.DATASET_ID} ({WL.DATASET_VERSION})")
    print(f"[wst] missions: {[m[0] for m in WL.MISSIONS]}")
    n_txt = str(n_images) if n_images >= 0 else "unknown (count skipped; span read from sort)"
    print(f"[wst] VERIFIED endpoint FROM COLLECTIONS: first={first_month} "
          f"last={last_month} n_images={n_txt}")

    end = args.end or last_month
    start = args.start
    if last_month and start > last_month:
        sys.exit(f"[wst] --start {start} is after the collection's last month "
                 f"{last_month} -- nothing to ingest (no infill).")
    if last_month and end > last_month:
        print(f"[wst] clamping --end {end} to collection last month {last_month} "
              f"(honest coverage; no fabricated months)")
        end = last_month
    expected = W.enumerate_expected_months(start, end)
    print(f"[wst] window {start}..{end} ({len(expected)} expected months); "
          f"{len(bboxes)} reservoir(s); gate valid_water_fraction>="
          f"{provider.min_water_fraction}")

    commit = _git_commit()

    # ---- observe each reservoir straight from the source (no infill) --------
    obs_rows: list[dict] = []
    monthly_rows: list[dict] = []
    gap_rows: list[dict] = []
    all_obs: list[W.WSTObservation] = []
    for rid, bbox in bboxes.items():
        obs = provider.observe_reservoir(rid, bbox, start, end)
        all_obs.extend(obs)
        n_low = sum(1 for o in obs if W.FLAG_LOW_COVERAGE in o.quality_flags.split(","))
        present_months = sorted({o.month for o in obs})
        clean = [o for o in obs if W.FLAG_OK == o.quality_flags]
        monthly = W.monthly_summary(obs)          # CLEAN scenes only
        clean_months = {m.month for m in monthly}
        vwfs = [o.valid_water_fraction for o in obs]
        vwf_lo = min(vwfs) if vwfs else 0.0
        vwf_hi = max(vwfs) if vwfs else 0.0
        print(f"  {rid:14s}: {len(obs):4d} overpass obs "
              f"({n_low} low-coverage), {len(present_months):3d} months w/ obs, "
              f"{len(monthly):3d} clean monthly; valid_water_fraction "
              f"[{vwf_lo:.2f}..{vwf_hi:.2f}]"
              f"{' NO-OBS' if not obs else ''}")
        for o in obs:
            obs_rows.append(WS.obs_row(o))
        for m in monthly:
            monthly_rows.append(WS.monthly_row(m))
        # honest gaps: expected months with NO CLEAN monthly summary
        missing = [m for m in expected if m not in clean_months]
        for gs, ge in W.contiguous_gaps(missing):
            gap_rows.append(WS.gap_row(
                WL.DATASET_ID, rid, gs, ge,
                "no_clean_reservoir_wide_wst_overpass_in_window"))

    if not obs_rows:
        print("[wst] no valid-water-clear overpass in the window for any reservoir "
              "-- nothing to write (no infill).")
        if args.dry_run:
            return
        # still write empty CSVs? No: absence is first-class; write nothing.
        return

    if args.dry_run:
        print(f"[wst] --dry-run: {len(obs_rows)} obs, {len(monthly_rows)} monthly, "
              f"{len(gap_rows)} gap runs; nothing written.")
        return

    # ---- persist the REAL observations to committed CSVs -------------------
    stored_obs, stored_monthly, stored_gaps = _merge_committed_wst_rows(
        dataset_id=WL.DATASET_ID, selected_reservoirs=bboxes,
        start=start, end=end, obs_rows=obs_rows, monthly_rows=monthly_rows,
        gap_rows=gap_rows)
    paths = WS.write_wst_csvs(
        WST_CSV_DIR, WL.DATASET_ID, obs_rows=stored_obs,
        monthly_rows=stored_monthly, gap_rows=stored_gaps)
    print(f"[wst] committed CSV -> {paths['obs'].relative_to(ROOT)} "
          f"({len(obs_rows)} obs); monthly -> {paths['monthly'].relative_to(ROOT)} "
          f"({len(monthly_rows)}); gaps -> {paths['gaps'].relative_to(ROOT)} "
          f"({len(gap_rows)})")

    # ---- re-ingest that CSV into the DB (same path a rebuild uses) ---------
    conn = sqlite3.connect(DB)
    WS.ensure_registered(conn, WL.DATASET_ID)
    counts = WS.reingest_wst_csv(
        conn, WST_CSV_DIR, WL.DATASET_ID, git_commit=commit,
        processing_version=PROCESSING_VERSION, spatial_support=SPATIAL_SUPPORT)
    conn.commit()

    # ---- report ------------------------------------------------------------
    def n(sql):
        return conn.execute(sql).fetchone()[0]
    print("\n[wst] BUILD SUMMARY")
    print(f"  product            : {WL.DATASET_ID} ({WL.DATASET_VERSION})")
    print(f"  endpoint (verified): {first_month}..{last_month} "
          f"({n_txt} images)")
    print(f"  source_class       : {W.SOURCE_CLASS}")
    print(f"  window             : {start}..{end}")
    print(f"  wst_observation rows : {counts['wst_observation']}")
    print(f"  wst_monthly rows     : {counts['wst_monthly']}")
    print(f"  data_gap rows        : {counts['data_gap']}")
    tot = n(f"SELECT COUNT(*) FROM wst_observation WHERE product_id='{WL.DATASET_ID}'")
    obs_c = n(f"SELECT COUNT(*) FROM wst_observation WHERE product_id='{WL.DATASET_ID}' "
              "AND source_class='SATELLITE_RETRIEVAL'")
    low = n(f"SELECT COUNT(*) FROM wst_observation WHERE product_id='{WL.DATASET_ID}' "
            "AND quality_flags LIKE '%WST_LOW_COVERAGE%'")
    rng = conn.execute(
        f"SELECT MIN(wst_mean_c), MAX(wst_mean_c) FROM wst_observation "
        f"WHERE product_id='{WL.DATASET_ID}' AND quality_flags='WST_OK'").fetchone()
    print(f"    total obs in DB              : {tot}")
    print(f"    source_class=SATELLITE_RETRIEVAL : {obs_c}  (MUST equal total)")
    print(f"    WST_LOW_COVERAGE (flagged)   : {low}")
    print(f"    clean wst_mean_c range (degC): {rng[0]} .. {rng[1]}")
    conn.close()


if __name__ == "__main__":
    main()
