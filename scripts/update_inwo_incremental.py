#!/usr/bin/env python
"""Poll INWO providers and apply only newly available data to the live DB.

This is the production refresh entry point.  It deliberately never imports or
invokes ``build_observatory_db.py``: each source builder writes/re-ingests its
own bounded delta into the active basin's database (``core.basin.db_path()``).
Builders that still hardcode Nile inputs run only for the Nile deployment and
are skipped explicitly for any other basin.

The timer runs this once a day.  Monthly products are queried only after a
calendar month closes; Landsat and Sentinel-3 are polled for the current month
because their observations arrive within the month.  Provider publication
latency and genuine source gaps remain explicit -- this script never infills.
"""
from __future__ import annotations

import argparse
import fcntl
import sqlite3
import subprocess
import sys
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.basin import basin_label, db_path
from core.db.migrations import MigrationError, inspect_database, migrate_database

DB = db_path()
NILE_DB = ROOT / "data" / "inwo_observatory.sqlite"
LOCK = ROOT / "data" / ".inwo_incremental_update.lock"


def _month_after(month: str) -> str:
    year, number = (int(part) for part in month.split("-"))
    return f"{year + (number == 12):04d}-{1 if number == 12 else number + 1:02d}"


def _month_before(month: str) -> str:
    year, number = (int(part) for part in month.split("-"))
    return f"{year - (number == 1):04d}-{12 if number == 1 else number - 1:02d}"


def _months_before(month: str, count: int) -> str:
    for _ in range(count):
        month = _month_before(month)
    return month


# How far back the nightly run re-polls for a provisional (partial or still-
# preliminary) month awaiting the provider's consolidated product. ERA5-Land
# MONTHLY_AGGR trails ~1 month and CHIRPS final ~2-3; 12 covers a long provider
# outage AND the one-time recovery of months frozen by the pre-fix floor, then
# the window naturally shrinks back to the real consolidation lag.
CONSOLIDATION_HORIZON_MONTHS = 12


def _latest_month(conn: sqlite3.Connection, dataset_id: str) -> str | None:
    return conn.execute(
        "SELECT MAX(month) FROM climate_monthly WHERE dataset_id=?", (dataset_id,)
    ).fetchone()[0]


def _earliest_unconsolidated_month(
    conn: sqlite3.Connection,
    dataset_id: str,
    *,
    include_preliminary: bool,
    floor_month: str,
) -> str | None:
    """Earliest stored month still awaiting its consolidated form.

    Re-polling from HERE (not MAX(month)) guarantees every provisional month is
    eventually replaced. Two provisional states exist and BOTH must stay inside
    the re-poll window:
      * ``is_partial=1``   -- a month-to-date partial of an in-progress month;
      * ``revision_state='preliminary'`` -- a fully-elapsed month whose stored
        row is still the near-real-time product (ERA5T daily means, CHIRPS
        prelim). The elapsed-days flip alone (is_partial -> 0) does NOT mean
        the provider's consolidated product was ingested; keying the floor on
        is_partial only froze such months as the preliminary product forever
        (confirmed live: CHIRPS months stuck 'preliminary' for ~6 months).
    ``include_preliminary=False`` is for products whose complete months
    legitimately never consolidate in-dataset (IMERG *Late*: the gauge-adjusted
    consolidation is the separate IMERG *Final* dataset), where a preliminary
    floor would re-poll the whole record nightly forever.
    ``floor_month`` bounds the look-back so one never-consolidated stray month
    cannot grow the nightly window without bound; months older than the floor
    are left as-is (an explicit provider gap, never silently re-polled).
    Returns None if the column is absent (pre-v13) or nothing is provisional."""
    if "is_partial" not in {r[1] for r in conn.execute(
            "PRAGMA table_info(climate_monthly)")}:
        return None
    condition = ("(is_partial=1 OR revision_state='preliminary')"
                 if include_preliminary else "is_partial=1")
    row = conn.execute(
        f"SELECT MIN(month) FROM climate_monthly "  # noqa: S608 - fixed condition set
        f"WHERE dataset_id=? AND month>=? AND {condition}",
        (dataset_id, floor_month)).fetchone()
    return row[0] if row and row[0] else None


def _latest_wq_month(conn: sqlite3.Connection) -> str | None:
    value = conn.execute("SELECT MAX(date) FROM water_quality").fetchone()[0]
    return str(value)[:7] if value else None


def _latest_sar_month(conn: sqlite3.Connection) -> str | None:
    value = conn.execute("SELECT MAX(date) FROM water_area_sar").fetchone()[0]
    return str(value)[:7] if value else None


def _coverage(conn: sqlite3.Connection, current_month: str) -> dict[str, str | None]:
    horizon = _months_before(current_month, CONSOLIDATION_HORIZON_MONTHS)
    return {
        "era5": _latest_month(conn, "era5_land_monthly"),
        "chirps": _latest_month(conn, "chirps_precip_monthly"),
        "chirps3": _latest_month(conn, "chirps3_precip_monthly"),
        "imerg": _latest_month(conn, "imerg_precip_monthly"),
        "imerg_late": _latest_month(conn, "imerg_late_precip_monthly"),
        # earliest provisional month per partial-capable dataset (re-poll floor):
        # partial OR still-preliminary for datasets that consolidate in-dataset
        # (ERA5 MONTHLY_AGGR, CHIRPS final); partial-only for IMERG Late, whose
        # complete months stay 'preliminary' by design (Final is its own dataset).
        "era5_partial_start": _earliest_unconsolidated_month(
            conn, "era5_land_monthly",
            include_preliminary=True, floor_month=horizon),
        "chirps_partial_start": _earliest_unconsolidated_month(
            conn, "chirps_precip_monthly",
            include_preliminary=True, floor_month=horizon),
        "chirps3_partial_start": _earliest_unconsolidated_month(
            conn, "chirps3_precip_monthly",
            include_preliminary=True, floor_month=horizon),
        "imerg_late_partial_start": _earliest_unconsolidated_month(
            conn, "imerg_late_precip_monthly",
            include_preliminary=False, floor_month=horizon),
        "water_quality": _latest_wq_month(conn),
        "water_area_sar": _latest_sar_month(conn),
        "altimetry": conn.execute("SELECT MAX(date) FROM altimetry_readings").fetchone()[0],
        "sar_observations": conn.execute(
            "SELECT MAX(acquisition_time) FROM water_area_sar_observation"
        ).fetchone()[0],
        "wq_observations": conn.execute(
            "SELECT MAX(acquisition_time) FROM water_quality_observation"
        ).fetchone()[0],
        "era5_daily": conn.execute("SELECT MAX(date) FROM climate_daily").fetchone()[0]
            if conn.execute("SELECT 1 FROM sqlite_master WHERE name='climate_daily'").fetchone() else None,
        "grace": conn.execute("SELECT MAX(month) FROM grace_mascon_monthly").fetchone()[0],
        "landsat_wst": conn.execute(
            "SELECT MAX(acquisition_time) FROM wst_observation WHERE product_id='landsat_c2_l2_st'"
        ).fetchone()[0],
        "slstr_wst": conn.execute(
            "SELECT MAX(acquisition_time) FROM wst_observation WHERE product_id='s3_slstr_l2_lst'"
        ).fetchone()[0],
    }


@contextmanager
def _exclusive_lock():
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with LOCK.open("a+") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise SystemExit("[incremental] another update is already running") from exc
        yield


def _run(label: str, argv: list[str], *, dry_run: bool) -> bool:
    command = [sys.executable, *argv]
    print(f"[incremental] {label}: {' '.join(command)}", flush=True)
    if dry_run:
        return False
    result = subprocess.run(command, cwd=ROOT)
    if result.returncode:
        # A provider that has not published the requested tail yet is a normal
        # no-op for a polling service.  Continue with independent products.
        print(f"[incremental] {label}: exit {result.returncode}; retained existing coverage",
              flush=True)
        return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--today", help="UTC date YYYY-MM-DD (test/controlled runs)")
    ap.add_argument("--dry-run", action="store_true", help="show the bounded update plan only")
    ap.add_argument("--skip-grace", action="store_true")
    ap.add_argument("--skip-wst", action="store_true")
    ap.add_argument("--skip-altimetry", action="store_true")
    ap.add_argument("--skip-era5-daily", action="store_true")
    args = ap.parse_args()

    if not DB.exists():
        raise SystemExit(f"observatory DB not found: {DB}; refusing to rebuild it")
    today = (date.fromisoformat(args.today) if args.today
             else datetime.now(timezone.utc).date())
    current_month = today.strftime("%Y-%m")
    completed_month = _month_before(current_month)

    with _exclusive_lock():
        schema = inspect_database(DB)
        if schema.pending_versions:
            if args.dry_run:
                print("[incremental] schema migration required: "
                      f"{schema.current_version}->{schema.target_version}; dry-run does not alter it")
                return
            try:
                schema, backup = migrate_database(DB)
            except MigrationError as exc:
                raise SystemExit(f"[incremental] schema migration refused: {exc}") from exc
            print(f"[incremental] schema migrated to v{schema.current_version}"
                  + (f"; backup: {backup}" if backup else ""), flush=True)
        with sqlite3.connect(DB) as conn:
            coverage = _coverage(conn, current_month)
        print(f"[incremental] database coverage: {coverage}", flush=True)

        # Builders that still hardcode Nile inputs (the climate region
        # geojsons, reservoirs.yaml in the WST builders, the Nile GRACE clip,
        # the daily orchestrator's DB) must not run under another basin's
        # INWO_DB -- they would silently update the NILE database -- so they
        # are gated to the Nile deployment and skipped with an explicit line
        # otherwise. S2 water quality and S1 SAR area resolve through
        # core.basin and run for every basin.
        nile_deployment = DB.resolve() == NILE_DB.resolve()

        def _skip_nile_only(label: str) -> None:
            print(f"[incremental] {label}: SKIPPED for basin '{basin_label()}' "
                  "(builder not basin-scoped yet; Nile-only)", flush=True)

        changed = False
        refresh_evaporation = False

        # Monthly climate products.
        #
        # Partial-capable sources (ERA5-Land via ERA5_LAND/DAILY_AGGR, CHIRPS
        # daily, IMERG-Late half-hourly) are polled THROUGH the in-progress
        # month: the builder ingests it as a month-to-date PARTIAL of only its
        # real elapsed days (is_partial=1; nothing extrapolated). We re-poll from
        # the LAST stored month, not the month after it, so a prior month-to-date
        # partial is finalised in place once the month completes (mirrors the
        # WST/S2/SAR current-month re-poll). Each builder clamps --end to its
        # collection's real last month, so a provider that has not reached the
        # current month yet simply yields no partial row (honest; not fabricated).
        #
        # The IMERG Final monthly (imerg) is the gauge-adjusted FINAL run: no
        # in-progress/partial month exists at monthly cadence, so it stays on
        # completed-month-only polling and is never requested for a partial month.
        PARTIAL_CAPABLE = {"era5", "chirps", "chirps3", "imerg_late"}
        for label, dataset, script, extra in (
            ("ERA5-Land", "era5", "scripts/build_era5.py", []),
            ("CHIRPS", "chirps", "scripts/build_precip.py", ["--products", "chirps"]),
            ("CHIRPS3", "chirps3", "scripts/build_precip.py",
             ["--products", "chirps3"]),
            ("IMERG-Late", "imerg_late", "scripts/build_precip.py",
             ["--products", "imerg_late"]),
            ("IMERG", "imerg", "scripts/build_precip.py", ["--products", "imerg"]),
        ):
            if not nile_deployment:
                _skip_nile_only(label)
                continue
            last = coverage[dataset]
            if dataset in PARTIAL_CAPABLE:
                # Re-poll from the EARLIEST provisional month -- month-to-date
                # partial OR fully-elapsed-but-still-preliminary (awaiting the
                # provider's consolidated product) -- not the last stored month:
                # as the consolidation frontier catches up, every provisional
                # month is inside the window and gets finalised in place. Falls
                # back to the last stored month, then the last completed month
                # on a first run.
                start = (coverage.get(f"{dataset}_partial_start")
                         or last or completed_month)
                updated = _run(
                    label,
                    [script, "--start", start, "--end", current_month, *extra],
                    dry_run=args.dry_run)
                changed |= updated
                refresh_evaporation |= (dataset == "era5" and updated)
            else:
                start = _month_after(last) if last else completed_month
                if start <= completed_month:
                    updated = _run(
                        label,
                        [script, "--start", start, "--end", completed_month, *extra],
                        dry_run=args.dry_run)
                    changed |= updated
                else:
                    print(f"[incremental] {label}: covered through {last}; "
                          "no completed month pending")

        # Re-poll from the LAST stored month, not the month after it: a manual
        # builder run may have ingested a month-to-date partial composite (the
        # tables carry no preliminary marker), and skipping past it would
        # freeze the partial row as that month's final record. Re-ingesting a
        # complete month is an idempotent no-op upsert.
        wq_last = coverage["water_quality"]
        wq_start = wq_last if wq_last else completed_month
        if wq_start <= completed_month:
            updated = _run(
                "Sentinel-2 water quality",
                ["scripts/build_water_quality.py", "--start", f"{wq_start}-01",
                 "--end", f"{_month_after(completed_month)}-01"],
                dry_run=args.dry_run)
            changed |= updated
            refresh_evaporation |= updated
        else:
            print("[incremental] Sentinel-2 water quality: no completed month pending")

        sar_last = coverage["water_area_sar"]
        sar_start = sar_last if sar_last else completed_month
        if sar_start <= completed_month:
            changed |= _run(
                "Sentinel-1 SAR water area",
                ["scripts/build_water_area_sar.py", "--start", f"{sar_start}-01",
                 "--end", f"{_month_after(completed_month)}-01"],
                dry_run=args.dry_run)
        else:
            print("[incremental] Sentinel-1 SAR water area: no completed month pending")

        # TAMSAT third precip lineage (plain HTTPS; completed-month tail;
        # trailing unpublished months are provider lag, retried) and SMAP L4
        # soil-moisture context (GEE; re-polls its last stored month to
        # finalise the partial in place). Both run their own incremental
        # windows; both are Nile-gated (Nile region geojsons).
        for _label, _script in (("TAMSAT precip", "scripts/build_tamsat.py"),
                                ("SMAP L4 soil moisture", "scripts/build_smap.py")):
            if not nile_deployment:
                _skip_nile_only(_label)
            else:
                changed |= _run(_label, [_script], dry_run=args.dry_run)

        # ICESat-2 ATL13 QL/final per-pass lake heights (earthaccess; the
        # final granule supersedes its quick-look twin in place). Basin-
        # portable: the mask-verified asset set intersects the ACTIVE
        # registry (empty for Rufiji -> no-op). 60-day tail re-poll.
        changed |= _run(
            "ICESat-2 ATL13 lake heights",
            ["scripts/build_atl13.py"],
            dry_run=args.dry_run)

        # SWOT LakeSP per-pass WSE via the no-auth Hydrocron API. Basin-portable
        # (reads the ACTIVE registry; config/swot_lakes.yaml holds the resolved
        # PLD lake ids). Default window is the per-station incremental tail
        # (~2 SWOT cycles look-back for late deliveries); a station with no rows
        # yet backfills from the 2023 science-orbit start. fusion_role stays
        # 'validation' until the SAR-area cross-validation promotes it.
        changed |= _run(
            "SWOT LakeSP WSE (Hydrocron)",
            ["scripts/build_swot_lakesp.py"],
            dry_run=args.dry_run)

        # Current-month WST is intentionally re-polled: a current month that
        # was cloudy yesterday may gain a clean overpass tomorrow.  Both source
        # builders merge by observation key and update the existing DB in place.
        # CLMS/CGLOPS LSWT dekads: basin-portable (registry bboxes; the fixed
        # lake mask decides coverage) and the global-file cache is shared.
        # Re-polls the trailing dekads (NRT lands ~3 days after dekad end).
        if not args.skip_wst:
            changed |= _run(
                "CLMS LSWT dekads",
                ["scripts/build_wst_clms_lswt.py"],
                dry_run=args.dry_run)

        # CLMS/CGLOPS Lake Water Quality dekads (DE Africa mirror; the mirror
        # lags CDSE by some dekads -- unpublished dekads stay honest gaps and
        # are picked up by the trailing re-poll once mirrored). Basin-portable.
        changed |= _run(
            "CLMS LWQ dekads",
            ["scripts/build_lwq_clms.py"],
            dry_run=args.dry_run)

        # WaPOR v3 open-water E/AETI (GEE, registry bboxes -- basin-portable).
        # Incremental: re-polls from the last stored month (new dekads finalise
        # the trailing partial in place); the water gate keeps GERD/JNR out.
        changed |= _run(
            "WaPOR v3 evaporation",
            ["scripts/build_wapor_evap.py"],
            dry_run=args.dry_run)

        # GEOGloWS v2 MODEL discharge (no-auth REST; the retrospective is
        # regenerated monthly). Rows live ONLY in the MODEL-quarantined
        # modeled_discharge_monthly table; basin-portable (ACTIVE registry
        # filtered against config/geoglows_reaches.yaml). A full refresh is one
        # small call per reach, so no window bookkeeping is needed.
        changed |= _run(
            "GEOGloWS v2 MODEL discharge",
            ["scripts/build_geoglows_discharge.py"],
            dry_run=args.dry_run)

        if not args.skip_wst and not nile_deployment:
            _skip_nile_only("Landsat + Sentinel-3 WST current month")
        elif not args.skip_wst:
            changed |= _run(
                "Landsat WST current month",
                ["scripts/build_wst.py", "--start", current_month, "--end", current_month],
                dry_run=args.dry_run)
            changed |= _run(
                "Sentinel-3 SLSTR WST current month",
                ["scripts/build_wst_sentinel3.py", "--start", current_month,
                 "--end", current_month, "--no-resume", "--checkpoint"],
                dry_run=args.dry_run)

        # DAHITI altimetry is IRREGULAR and provider-published with ~2-week
        # latency, so -- unlike the monthly products -- it is polled EVERY day
        # for any newly released pass (no calendar-month gating). The governed
        # ingest (live DAHITIClient per active-basin station -> version/supersede
        # -> downstream kinematics) already lives in the daily orchestrator;
        # reuse it for this one dataset rather than duplicating the DAHITI client
        # and record governance here. It ingests only new/revised passes
        # (idempotent) and needs DAHITI_API_KEY; a missing key, locked pipeline,
        # or an unpublished tail is a normal no-op for a poller (handled by _run).
        if not args.skip_altimetry and not nile_deployment:
            _skip_nile_only("DAHITI altimetry")
        elif not args.skip_altimetry:
            changed |= _run(
                "DAHITI altimetry",
                ["scripts/update_inwo_daily.py", "--run", "--dataset", "dahiti_altimetry"],
                dry_run=args.dry_run)

        # Daily ERA5-Land forcing tail (v19): re-poll a trailing window from the
        # last stored day. ERA5-Land DAILY_AGGR (ERA5T) has ~5-day latency and
        # completed days do not change, so re-ingesting ~10 trailing days is an
        # idempotent no-op that picks up each newly consolidated day. Gated to
        # the Nile deployment (the builder's AOIs are the Nile reservoirs).
        era5_daily_last = coverage.get("era5_daily")
        if not args.skip_era5_daily and not nile_deployment:
            _skip_nile_only("ERA5-Land daily")
        elif not args.skip_era5_daily and era5_daily_last:
            daily_start = (date.fromisoformat(str(era5_daily_last)[:10])
                           - timedelta(days=10)).strftime("%Y-%m-%d")
            changed |= _run(
                "ERA5-Land daily",
                ["scripts/build_era5_daily.py", "--start", daily_start],
                dry_run=args.dry_run)
        elif not args.skip_era5_daily:
            print("[incremental] ERA5-Land daily: no prior daily record; run "
                  "scripts/build_era5_daily.py to backfill before nightly tails")

        # The GRACE release is a single authoritative provider snapshot.  Its
        # own ingest is idempotent and replaces only GRACE tables/artifacts.
        if not args.skip_grace and not nile_deployment:
            _skip_nile_only("PO.DAAC GRACE release check")
        elif not args.skip_grace:
            changed |= _run("PO.DAAC GRACE release check",
                            ["scripts/build_grace_podaac.py"], dry_run=args.dry_run)

        # COST-G second gravity lineage (Nile regions): cheap HEAD release
        # check; re-downloads the ~520 MB snapshot only when the remote size
        # changes, then replaces only its own grace_regional rows.
        if not args.skip_grace and not nile_deployment:
            _skip_nile_only("COST-G GravIS release check")
        elif not args.skip_grace:
            changed |= _run("COST-G GravIS release check",
                            ["scripts/build_grace_costg.py"], dry_run=args.dry_run)

        # This is a derived-table refresh, not a database rebuild.  It runs
        # only when one of its two direct inputs gained a completed month.
        if refresh_evaporation and not nile_deployment:
            _skip_nile_only("Penman evaporation derived tail")
        elif refresh_evaporation:
            changed |= _run("Penman evaporation derived tail",
                            ["scripts/build_evaporation.py"], dry_run=args.dry_run)

    print("[incremental] completed" + (" with source updates" if changed else "; no new source rows"),
          flush=True)


if __name__ == "__main__":
    main()
