#!/usr/bin/env python
"""Ingest OBSERVED reservoir WST from Sentinel-3 SLSTR L2 LST (INWO-M3-THERMAL-002).

The SECOND concrete producer for the WST scaffolding (core/ingestion/wst.py),
DIRECT-source from the Copernicus Data Space Ecosystem (CDSE) via
core/ingestion/wst_sentinel3.py. For each reservoir (reservoirs.yaml bbox), over
the WATER SURFACE ONLY, this:

  1. discovers SL_2_LST products intersecting the reservoir AOI (CDSE OData
     catalogue; public, no auth), bounded-selects a representative set per month
     (<= --max-per-month, low scene cloudCover, day+night), ATOMICALLY downloads
     each with the CDSE OAuth bearer (token from ~/.netrc; NEVER logged), reads the
     SLSTR L2 LST netCDF, masks to JRC/GSW water AND SLSTR-clear pixels, K->degC,
     and aggregates to mean/median/std + n_valid_pixels + valid_water_fraction +
     cloud_fraction + LST_uncertainty, retaining acquisition time + day/night +
     sensor (3A/3B) -> wst_observation (SATELLITE_RETRIEVAL, OBSERVED);
  2. flags scenes below the valid_water_fraction gate WST_LOW_COVERAGE (kept,
     flagged; NEVER presented as reservoir-wide WST);
  3. rolls the CLEAN scenes up to a per-reservoir monthly summary -> wst_monthly;
  4. writes data_gap rows for months with no clean acquisition (no infill);
  5. writes the REAL per-acquisition observations + monthly summaries to committed
     CSVs under data/wst/ and re-ingests the bounded delta into the existing DB.

Scientific integrity (binding):
  - WST is SATELLITE_RETRIEVAL (OBSERVED); a modelled/interpolated WST is a
    DIFFERENT source class + packet (never produced here).
  - A cloud-contaminated / low-water-fraction scene is NEVER presented as
    reservoir-wide WST (flagged WST_LOW_COVERAGE; excluded from wst_monthly).
  - No fabricated WST: only a real acquisition with a valid-water-clear retrieval
    produces a row; months with no valid acquisition stay ABSENT (data_gap).
  - No pre-2016 backfill (Advisor policy). Units degC; day vs night retained.
  - Credentials/token NEVER printed.

FULL-RECORD, RESUMABLE ingest (INWO-WST-FULL-001): the driver enumerates every
calendar month in [--start,--end] and fetches each month independently, SKIPPING
months already ingested/probed in the committed CSV (resume; --no-resume forces a
re-fetch). Idempotent (no duplicate rows across runs -- keyed merge). Partial
completion is FINE: a crash or a bounded --max-per-month budget leaves the
completed months on disk and the next run continues from the tail. The monthly
roll-up is NIGHT-only (documented day/night method: SL_2_LST runs warm over water
by day, so day scenes are kept per-overpass but NOT pooled into the monthly mean).

Prereq: an existing observatory DB with the s3_slstr_l2_lst registry row.
For routine refreshes use scripts/update_inwo_incremental.py; do not rebuild.

Usage:
  # priority: Lake Nasser FULL record 2016->present (the evaporation re-run target)
  python scripts/build_wst_sentinel3.py NASSER_NUBIA --start 2016-01 --end 2024-12
  # bounded budget + checkpoint (write after each month; safe to interrupt/resume)
  python scripts/build_wst_sentinel3.py NASSER_NUBIA --max-per-month 2 --checkpoint
  # generality: the other reservoirs (resume skips whatever is already done)
  python scripts/build_wst_sentinel3.py GERD ROSEIRES MEROWE TANA --start 2016-01
  python scripts/build_wst_sentinel3.py --dry-run NASSER_NUBIA --start 2024-07 --end 2024-07
"""
from __future__ import annotations

import argparse
import sqlite3
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.ingestion import wst as W
from core.ingestion import wst_store as WS
from core.ingestion import wst_sentinel3 as S3

DB = ROOT / "data" / "inwo_observatory.sqlite"
WST_CSV_DIR = ROOT / "data" / "wst"
RESERVOIRS_YAML = ROOT / "reservoirs.yaml"
PROCESSING_VERSION = "inwo-wst-s3slstr-1.1.0"   # 1.1: resumable + night-segregated roll-up
SPATIAL_SUPPORT = "slstr_1km"
DEFAULT_START = "2016-01"                        # full record (>=2016); resume skips done months

# Monthly roll-up policy for Sentinel-3 SLSTR SL_2_LST: NIGHT-ONLY. SL_2_LST is a
# LAND surface-temperature retrieval that runs WARM over water in daytime (shore
# mixed pixels), so daytime scenes are largely flagged WST_LOW_COVERAGE and are
# NOT pooled into the monthly reservoir-wide WST -- the roll-up uses the cleaner
# NIGHT water retrievals only. Day scenes are STILL kept per-overpass in
# wst_observation (with their own overpass=day), just not mixed into the monthly
# mean. This is a DOCUMENTED day/night method (never a silent mix).
S3_OVERPASS_POLICY = W.OVERPASS_POLICY_NIGHT_ONLY
MONTHLY_METHOD_NOTE = (
    "monthly roll-up = NIGHT clean scenes only (SL_2_LST runs warm over water by "
    "day; night is the cleaner water retrieval); day scenes retained per-overpass "
    "but not pooled")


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


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reservoirs", nargs="*", default=None,
                    help="subset of reservoir ids (default: all in reservoirs.yaml)")
    ap.add_argument("--start", default=DEFAULT_START, help="first month YYYY-MM (>=2016)")
    ap.add_argument("--end", default=None, help="last month YYYY-MM")
    ap.add_argument("--max-per-month", type=int, default=6,
                    help="cap on clear acquisitions ingested per reservoir-month")
    ap.add_argument("--max-cloud", type=float, default=60.0,
                    help="drop catalogue scenes with cloudCover > this percent")
    ap.add_argument("--keep-downloads", action="store_true",
                    help="do not delete the downloaded product zips/dirs")
    ap.add_argument("--no-resume", action="store_true",
                    help="re-fetch ALL months even if already in the committed CSV "
                         "(default: RESUME -- skip months already ingested/probed)")
    ap.add_argument("--checkpoint", action="store_true",
                    help="write the committed CSV + DB after EACH month (not just at "
                         "the end) so a crash mid-record keeps the completed months")
    ap.add_argument("--dry-run", action="store_true",
                    help="ingest + report but write nothing to CSV/DB")
    args = ap.parse_args()

    W._validate_month(args.start)
    S3.assert_no_pre_2016(args.start)     # binding: no pre-2016 backfill
    if args.end:
        W._validate_month(args.end)

    if not args.dry_run and not DB.exists():
        sys.exit(f"observatory DB not found: {DB}\n"
                 f"run `python scripts/build_observatory_db.py` first.")

    bboxes = _load_reservoir_bboxes(args.reservoirs or None)
    if not bboxes:
        sys.exit("no reservoirs selected.")

    provider = S3.Sentinel3WSTProvider(
        max_per_month=args.max_per_month, max_scene_cloud_cover=args.max_cloud,
        keep_downloads=args.keep_downloads)

    print(f"[wst-s3] product: {S3.DATASET_ID} ({S3.PRODUCT_TYPE})")
    print(f"[wst-s3] provider: {S3.PROVIDER}")
    try:
        first_month, last_month, _n = provider.endpoint_bounds()
        print(f"[wst-s3] VERIFIED endpoint FROM CDSE: first={first_month} "
              f"last={last_month}")
    except Exception as e:                 # noqa: BLE001 (endpoint probe is advisory)
        first_month, last_month = S3.MISSION_FIRST_MONTH, None
        print(f"[wst-s3] endpoint probe skipped ({type(e).__name__}); "
              f"mission start {first_month}")

    end = args.end or last_month
    if end is None:
        sys.exit("[wst-s3] no --end and endpoint probe failed; pass --end YYYY-MM.")
    start = args.start
    expected = W.enumerate_expected_months(start, end)
    print(f"[wst-s3] window {start}..{end} ({len(expected)} expected months); "
          f"{len(bboxes)} reservoir(s); cap {args.max_per_month}/month; "
          f"gate valid_water_fraction>={provider.min_water_fraction}")

    commit = _git_commit()

    # ---- RESUME: months already ingested/probed per reservoir are SKIPPED so a
    # re-run only fetches the missing tail (bounded download budget; idempotent). A
    # month counts as "done" if it has ANY committed obs row OR is inside a committed
    # gap run for that reservoir (a month probed but yielding no clean scene). With
    # --no-resume every month is (re-)fetched.
    existing_obs0, existing_monthly0, existing_gaps0 = _read_existing(WST_CSV_DIR)
    done_by_res = ({} if args.no_resume
                   else _done_months(existing_obs0, existing_gaps0, bboxes.keys()))
    # Includes prior observation months and committed no-observation gap months.
    # New empty probes are added by _on_month so checkpoints retain them too.
    probed_by_res = {rid: set(done_by_res.get(rid, set())) for rid in bboxes}

    # accumulate ALL rows (existing + new); merged idempotently before every write.
    all_obs: list[dict] = list(existing_obs0)
    all_gaps: list[dict] = list(existing_gaps0)

    def _persist(final: bool):
        """Recompute monthly (night-segregated) + gaps from all_obs, merge, write CSV,
        re-ingest into the DB. Called per-month (--checkpoint) and at the end."""
        obs_objs = [_obs_from_row(r) for r in all_obs]
        monthly = W.monthly_summary(obs_objs, overpass_policy=S3_OVERPASS_POLICY)
        monthly_rows = [WS.monthly_row(m) for m in monthly]
        # gaps: per reservoir, months in the window with NO clean (night) monthly row
        clean_by_res: dict[str, set] = {}
        for m in monthly:
            clean_by_res.setdefault(m.reservoir_id, set()).add(m.month)
        gap_rows = list(all_gaps)
        for rid in bboxes:
            clean = clean_by_res.get(rid, set())
            probed = probed_by_res.get(rid, set())
            # a gap run is a contiguous stretch of PROBED months with no clean WST
            missing = sorted(m for m in probed if m not in clean)
            for gs, ge in W.contiguous_gaps(missing):
                gap_rows.append(WS.gap_row(
                    S3.DATASET_ID, rid, gs, ge,
                    "no_clean_reservoir_wide_wst_acquisition_in_window"))
        gap_rows = _merge(gap_rows, [], key=lambda r: (
            r["dataset_id"], r["reservoir_id"], r["period_start"], r["period_end"]))
        merged_obs = _merge(all_obs, [], key=lambda r: (
            r["reservoir_id"], r["product_id"], r["product_version"], r["sensor"],
            r["acquisition_time"]))
        if args.dry_run:
            return len(merged_obs), len(monthly_rows), len(gap_rows)
        WS.write_wst_csvs(WST_CSV_DIR, S3.DATASET_ID, obs_rows=merged_obs,
                          monthly_rows=monthly_rows, gap_rows=gap_rows)
        conn = sqlite3.connect(DB)
        try:
            WS.ensure_registered(conn, S3.DATASET_ID)
            WS.reingest_wst_csv(
                conn, WST_CSV_DIR, S3.DATASET_ID, git_commit=commit,
                processing_version=PROCESSING_VERSION, spatial_support=SPATIAL_SUPPORT,
                processing_method=_METHOD)
            conn.commit()
        finally:
            conn.close()
        return len(merged_obs), len(monthly_rows), len(gap_rows)

    for rid, bbox in bboxes.items():
        done = done_by_res.get(rid, set())
        skip = {m for m in expected if m in done}
        todo = [m for m in expected if m not in skip]
        print(f"  {rid:14s}: {len(skip)} months already done (resume), "
              f"{len(todo)} to fetch")
        res_obs: list = []

        def _on_month(month, month_obs, _rid=rid):
            # A no-observation result is still a completed source probe.  Retain
            # it as a gap at the checkpoint so resume does not re-fetch it.
            probed_by_res[_rid].add(month)
            for o in month_obs:
                all_obs.append(WS.obs_row(o))
            res_obs.extend(month_obs)
            if args.checkpoint and not args.dry_run:
                _persist(final=False)
                print(f"    [checkpoint] {_rid} {month}: +{len(month_obs)} obs written")

        provider.observe_reservoir(rid, bbox, start, end, skip_months=skip,
                                   on_month=_on_month)
        n_low = sum(1 for o in res_obs
                    if W.FLAG_LOW_COVERAGE in o.quality_flags.split(","))
        n_day = sum(1 for o in res_obs if o.overpass == W.OVERPASS_DAY)
        n_night = sum(1 for o in res_obs if o.overpass == W.OVERPASS_NIGHT)
        present = sorted({o.month for o in res_obs})
        vwfs = [o.valid_water_fraction for o in res_obs]
        vwf_lo = min(vwfs) if vwfs else 0.0
        vwf_hi = max(vwfs) if vwfs else 0.0
        print(f"  {rid:14s}: {len(res_obs):4d} NEW acq obs ({n_low} low-coverage, "
              f"{n_day} day/{n_night} night), {len(present):3d} new months w/ obs; "
              f"valid_water_fraction [{vwf_lo:.2f}..{vwf_hi:.2f}]"
              f"{' NO-NEW-OBS' if not res_obs else ''}")

    n_new = len(all_obs) - len(existing_obs0)
    if n_new == 0 and not args.no_resume:
        print("[wst-s3] no NEW valid-water-clear acquisition (all requested months "
              "already ingested) -- nothing to add (resumable, idempotent).")
        # still refresh monthly/gaps from the (unchanged) obs so the CSV/DB are
        # coherent under the current roll-up policy, unless dry-run.
    if not all_obs:
        print("[wst-s3] no observation at all -- nothing to write (no infill).")
        return

    n_obs, n_monthly, n_gaps = _persist(final=True)
    if args.dry_run:
        print(f"[wst-s3] --dry-run: {n_obs} obs, {n_monthly} monthly, {n_gaps} gap "
              f"runs; nothing written.")
        return
    print(f"[wst-s3] committed CSV -> data/wst/{WS.obs_csv_name(S3.DATASET_ID)} "
          f"({n_obs} obs); monthly ({n_monthly}); gaps ({n_gaps}); "
          f"roll-up policy={S3_OVERPASS_POLICY}")

    # _persist(final=True) already wrote the CSV + re-ingested the DB; this block is a
    # READ-ONLY summary of the persisted state (no second ingest).
    conn = sqlite3.connect(DB)

    def n(sql):
        return conn.execute(sql).fetchone()[0]
    print("\n[wst-s3] BUILD SUMMARY")
    print(f"  product            : {S3.DATASET_ID} ({S3.PRODUCT_TYPE})")
    print(f"  source_class       : {W.SOURCE_CLASS}")
    print(f"  window             : {start}..{end}")
    print(f"  roll-up policy     : {S3_OVERPASS_POLICY} ({MONTHLY_METHOD_NOTE})")
    print(f"  CSV obs / monthly / gap runs: {n_obs} / {n_monthly} / {n_gaps}")
    tot = n(f"SELECT COUNT(*) FROM wst_observation WHERE product_id='{S3.DATASET_ID}'")
    src = n(f"SELECT COUNT(*) FROM wst_observation WHERE product_id='{S3.DATASET_ID}' "
            "AND source_class='SATELLITE_RETRIEVAL'")
    low = n(f"SELECT COUNT(*) FROM wst_observation WHERE product_id='{S3.DATASET_ID}' "
            "AND quality_flags LIKE '%WST_LOW_COVERAGE%'")
    pre = n(f"SELECT COUNT(*) FROM wst_observation WHERE product_id='{S3.DATASET_ID}' "
            "AND substr(acquisition_time,1,4) < '2016'")
    rng = conn.execute(
        f"SELECT MIN(wst_mean_c), MAX(wst_mean_c) FROM wst_observation "
        f"WHERE product_id='{S3.DATASET_ID}' AND quality_flags='WST_OK'").fetchone()
    print(f"    total obs in DB              : {tot}")
    print(f"    source_class=SATELLITE_RETRIEVAL : {src}  (MUST equal total)")
    print(f"    WST_LOW_COVERAGE (flagged)   : {low}")
    print(f"    pre-2016 rows                : {pre}  (MUST be 0)")
    print(f"    clean wst_mean_c range (degC): {rng[0]} .. {rng[1]}")
    # per-reservoir monthly coverage
    print("  per-reservoir clean monthly coverage:")
    for (rr,) in conn.execute(
            f"SELECT DISTINCT reservoir_id FROM wst_monthly WHERE "
            f"product_id='{S3.DATASET_ID}' ORDER BY reservoir_id").fetchall():
        cnt = n(f"SELECT COUNT(*) FROM wst_monthly WHERE product_id='{S3.DATASET_ID}' "
                f"AND reservoir_id='{rr}'")
        span = conn.execute(
            f"SELECT MIN(month), MAX(month) FROM wst_monthly WHERE "
            f"product_id='{S3.DATASET_ID}' AND reservoir_id='{rr}'").fetchone()
        print(f"    {rr:14s}: {cnt:3d} clean months  [{span[0]}..{span[1]}]")
    conn.close()


_METHOD = (
    "Sentinel-3 SLSTR L2 LST over JRC-GSW water AND SLSTR cloud/confidence-clear "
    "pixels; per-acquisition mean/median/std (degC via K-273.15); low water-fraction "
    "scenes flagged WST_LOW_COVERAGE; monthly roll-up NIGHT-only (day scenes kept "
    "per-overpass but not pooled -- SL_2_LST runs warm over water by day); no infill; "
    "no pre-2016 [re-ingested from committed CSV]")


def _read_existing(wst_dir: Path):
    import csv
    def rd(p):
        return list(csv.DictReader(p.open(newline=""))) if p.exists() else []
    return (rd(wst_dir / WS.obs_csv_name(S3.DATASET_ID)),
            rd(wst_dir / WS.monthly_csv_name(S3.DATASET_ID)),
            rd(wst_dir / WS.gaps_csv_name(S3.DATASET_ID)))


def _months_in_gap_run(period_start: str, period_end: str) -> list[str]:
    """Every 'YYYY-MM' in an inclusive committed gap run (for resume 'done' set)."""
    try:
        return W.enumerate_expected_months(period_start[:7], period_end[:7])
    except Exception:                          # malformed run -> ignore for resume
        return []


def _done_months(existing_obs, existing_gaps, reservoir_ids):
    """Per-reservoir set of months already ingested OR probed (resume skip set).

    A month is 'done' if it has ANY committed observation row (S3.already_ingested_
    months) OR it lies inside a committed gap run for that reservoir (a month probed
    but yielding no clean scene). This makes a re-run skip both fruitful AND fruitless
    already-visited months, so the bounded download budget only re-spends on the
    genuinely-missing tail.
    """
    ids = set(reservoir_ids)
    out = {rid: set(S3.already_ingested_months(existing_obs, rid)) for rid in ids}
    for g in existing_gaps or ():
        rid = g.get("reservoir_id")
        if rid in ids:
            out[rid].update(_months_in_gap_run(
                g.get("period_start", ""), g.get("period_end", "")))
    return out


def _obs_from_row(r: dict):
    """Rebuild a WSTObservation from an obs dict row (for the re-roll-up ONLY).

    Rows come from TWO sources with different value types: freshly built
    ``WS.obs_row(o)`` rows carry native float/int/None, while rows read back from the
    committed CSV carry strings ('' for NULL). This coerces BOTH uniformly. NULL
    discipline: blank/None observation_uncertainty_c -> None (never 0). The DB round-
    trip goes through reingest_wst_csv (from the written CSV); this helper exists ONLY
    to recompute wst_monthly under the night-segregation policy."""
    unc_raw = r.get("observation_uncertainty_c")
    unc = None if (unc_raw is None or str(unc_raw).strip() == "") else float(unc_raw)
    return W.WSTObservation(
        reservoir_id=r["reservoir_id"], sensor=r["sensor"],
        product_id=r["product_id"], product_version=r["product_version"],
        acquisition_time=r["acquisition_time"], overpass=r["overpass"],
        valid_water_fraction=float(r["valid_water_fraction"]),
        cloud_fraction=float(r["cloud_fraction"]), quality_flags=r["quality_flags"],
        spatial_aggregation_method=r.get("spatial_aggregation_method", ""),
        wst_mean_c=float(r["wst_mean_c"]), wst_median_c=float(r["wst_median_c"]),
        wst_std_c=float(r["wst_std_c"]),
        n_valid_pixels=int(float(r["n_valid_pixels"])), provider=r["provider"],
        scene_id=r.get("scene_id", ""),
        observation_uncertainty_c=unc,
        month=(r.get("month") or r["acquisition_time"][:7]))


def _merge(existing, new, *, key):
    by = {key(r): r for r in existing}
    for r in new:
        by[key(r)] = r                     # new run supersedes on the same key
    return list(by.values())


if __name__ == "__main__":
    main()
