"""Persistence for monthly hydroclimate values (INWO-M2-ERA5-001).

Provider-independent DB + committed-CSV persistence for the generic climate
scaffolding (core/ingestion/climate.py). The first producer is ERA5-Land
(scripts/build_era5.py), but nothing here is ERA5-specific -- a second provider
(CHIRPS/IMERG/thermal) reuses the SAME climate_monthly table + CSV round-trip.

Pattern mirrors core/analytics/grace_regional_store.py:
  - The REAL aggregated region-month-variable values are written to a committed
    CSV under data/climate/ (one file per dataset id).
  - build_observatory_db.py re-ingests that CSV WITHOUT touching GEE, reproducing
    identical climate_monthly rows and re-deriving one dataset_lineage +
    ingestion_run per (dataset_id, dataset_version). data_gap rows for genuinely
    missing months are written from a committed gaps CSV.

Scientific integrity (binding):
  - source_class + unit + revision_state come STRAIGHT FROM THE CSV (never
    re-inferred); ERA5-Land is REANALYSIS.
  - NULL uncertainty stays NULL (blank CSV cell -> None, never 0).
  - Absent region-month-variables have NO row (absence is first-class); no infill.
  - Deterministic: same CSV + git_commit/processing_version -> identical rows.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Sequence

from core.ingestion.climate import ClimateMonth, contiguous_gaps, month_bounds

CLIMATE_DIR_NAME = "climate"

# One CSV per dataset id (data/climate/<dataset_id>_monthly.csv + _gaps.csv).
SERIES_COLUMNS = (
    "region_id", "region_kind", "dataset_id", "dataset_version", "month",
    "variable", "value", "unit", "source_class", "coverage", "uncertainty",
    "revision_state", "provider",
    # Temporal completeness (blank for complete rows; a month-to-date value
    # carries is_partial=1 + the day counts). Appended so OLD committed CSVs
    # lacking these headers still decode (missing -> None -> complete default).
    "is_partial", "days_observed", "days_in_month", "observed_through",
)
GAP_COLUMNS = (
    "dataset_id", "region_id", "variable", "period_start", "period_end", "reason",
)


def series_csv_name(dataset_id: str) -> str:
    return f"{dataset_id}_monthly.csv"


def gaps_csv_name(dataset_id: str) -> str:
    return f"{dataset_id}_gaps.csv"


# ---------------------------------------------------------------------------
# CSV encode/decode (NULL discipline: '' <-> None, never 0).
# ---------------------------------------------------------------------------
def _csv_val(v) -> str:
    return "" if v is None else str(v)


def _none_if_blank(s):
    if s is None:
        return None
    s = s.strip()
    return None if s == "" else s


def series_row(m: ClimateMonth) -> dict:
    """One CSV row for an observed region-month-variable (mirrors climate_monthly)."""
    return {
        "region_id": m.region_id,
        "region_kind": m.region_kind,
        "dataset_id": m.dataset_id,
        "dataset_version": m.dataset_version,
        "month": m.month,
        "variable": m.variable,
        "value": float(m.value),
        "unit": m.unit,
        "source_class": m.source_class,
        "coverage": float(m.coverage),
        "uncertainty": (float(m.uncertainty) if m.uncertainty is not None else None),
        "revision_state": m.revision_state,
        "provider": m.provider,
        "is_partial": int(bool(m.is_partial)),
        "days_observed": (int(m.days_observed) if m.days_observed is not None else None),
        "days_in_month": (int(m.days_in_month) if m.days_in_month is not None else None),
        "observed_through": m.observed_through,
    }


def gap_row(dataset_id: str, region_id: str, variable: str,
            gap_start: str, gap_end: str, reason: str) -> dict:
    return {"dataset_id": dataset_id, "region_id": region_id, "variable": variable,
            "period_start": gap_start, "period_end": gap_end, "reason": reason}


def write_climate_csvs(climate_dir: Path, dataset_id: str, *,
                       series_rows: Sequence[dict],
                       gap_rows: Sequence[dict],
                       replace_start: str | None = None,
                       replace_end: str | None = None,
                       replace_region_ids: Sequence[str] | None = None
                       ) -> dict[str, Path]:
    """Write the region-month-variable series + gaps to committed CSVs.

    Deterministically ordered so the artifact is reproducible byte-for-byte.
    NULLs are '' (decoded back to None on re-ingest); nothing zero-filled.

    Supplying a replacement window makes this an incremental writer: rows in
    that region/month window are refreshed from the source batch while all
    earlier committed observations and documented gaps are retained.  This is
    essential for scheduled catch-up runs -- a one-month poll must never
    replace the historical committed record with only that month.
    """
    climate_dir = Path(climate_dir)
    climate_dir.mkdir(parents=True, exist_ok=True)
    paths = {"series": climate_dir / series_csv_name(dataset_id),
             "gaps": climate_dir / gaps_csv_name(dataset_id)}

    if (replace_start is None) != (replace_end is None):
        raise ValueError("replace_start and replace_end must be supplied together")
    if replace_start is not None and replace_start > replace_end:
        raise ValueError("replace_start must be <= replace_end")

    region_ids = set(replace_region_ids or ())

    def in_replace_window(row: dict, *, month_key: str) -> bool:
        if replace_start is None:
            return False
        if region_ids and row.get("region_id") not in region_ids:
            return False
        month = row.get(month_key, "")
        return replace_start <= month <= replace_end

    old_series = _read_csv(paths["series"]) if paths["series"].exists() else []
    old_gaps = _read_csv(paths["gaps"]) if paths["gaps"].exists() else []
    # Source rows are authoritative in the requested window, including an
    # honestly absent source month.  Remove old values/gaps in that scope first
    # so a newly observed month cannot retain stale absence metadata.
    kept_series = [r for r in old_series
                   if not in_replace_window(r, month_key="month")]
    kept_gaps = [r for r in old_gaps
                 if not (replace_start is not None
                         and (not region_ids or r.get("region_id") in region_ids)
                         and r.get("period_start", "") <= replace_end
                         and r.get("period_end", "") >= replace_start)]

    def merge(rows, incoming, key):
        merged = {key(r): r for r in rows}
        merged.update({key(r): r for r in incoming})
        return list(merged.values())

    merged_series = merge(
        kept_series, series_rows,
        lambda r: (r["region_id"], r["dataset_id"], r["dataset_version"],
                   r["month"], r["variable"]))
    merged_gaps = merge(
        kept_gaps, gap_rows,
        lambda r: (r["dataset_id"], r["region_id"], r["variable"],
                   r["period_start"], r["period_end"]))

    def _dump(path: Path, cols, rows, sort_key):
        with path.open("w", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(cols)
            for r in sorted(rows, key=sort_key):
                w.writerow([_csv_val(r.get(c)) for c in cols])

    _dump(paths["series"], SERIES_COLUMNS, merged_series,
          lambda r: (r["region_id"], r["variable"], r["month"]))
    _dump(paths["gaps"], GAP_COLUMNS, merged_gaps,
          lambda r: (r["region_id"], r["variable"], r["period_start"]))
    return paths


def _read_csv(path: Path) -> list[dict]:
    with Path(path).open(newline="") as fh:
        return list(csv.DictReader(fh))


def ensure_registered(conn, dataset_id: str) -> None:
    """Fail loudly if a required dataset is not in dataset_registry."""
    row = conn.execute(
        "SELECT source_class FROM dataset_registry WHERE dataset_id=?",
        (dataset_id,)).fetchone()
    if row is None:
        raise RuntimeError(
            f"{dataset_id} not in dataset_registry; run build_observatory_db.py "
            "(seeds it from config/datasets.yaml) before ingesting climate data")


def _checksum(path: Path) -> str:
    return (hashlib.sha256(path.read_bytes()).hexdigest()
            if path.exists() else "no-csv")


def _param_hash(dataset_id: str, version: str, extra: str) -> str:
    return hashlib.sha256(f"{dataset_id}|{version}|{extra}".encode()).hexdigest()


def upsert_ingestion_run(conn, *, dataset_id: str, version: str,
                         processing_version: str, param_hash: str,
                         git_commit: str, status: str, n_expected: int,
                         n_written: int) -> str:
    run_id = f"{dataset_id}:{version}:{param_hash[:12]}"
    conn.execute(
        "INSERT OR REPLACE INTO ingestion_run(run_id,dataset_id,dataset_version,"
        "processing_version,param_hash,status,attempt,started_at,finished_at,"
        "git_commit,n_expected,n_written,cursor,error) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (run_id, dataset_id, version, processing_version, param_hash, status,
         1, None, None, git_commit, n_expected, n_written, None, None))
    return run_id


def insert_lineage(conn, *, dataset_id: str, version: str, provider: str,
                   time_start: str, time_end: str, checksum: str, run_id: str,
                   git_commit: str, processing_version: str, coverage: float,
                   n_written: int, processing_method: str,
                   spatial_support: str, revision_state: str,
                   quality_flags: dict | None = None) -> int:
    """Insert one dataset_lineage row (variable/unit/source_class from registry).

    The lineage row records the release-level revision_state (final unless the
    release contains ANY preliminary month, in which case it is preliminary). Per
    -row revision_state is on climate_monthly. uncertainty stays NULL (ERA5-Land
    publishes no per-value formal error here -- never fabricated).
    """
    reg = conn.execute(
        "SELECT variable, unit, source_class FROM dataset_registry WHERE dataset_id=?",
        (dataset_id,)).fetchone()
    if reg is None:
        raise RuntimeError(f"{dataset_id} not registered")
    variable, unit, source_class = reg
    qf = dict(quality_flags or {})
    qf.setdefault("gap_filled", False)
    qf.setdefault("interpolated", False)
    qf.setdefault("n", n_written)
    cur = conn.execute(
        "INSERT INTO dataset_lineage(dataset_id,dataset_version,provider,variable,"
        "unit,time_start,time_end,spatial_support,source_class,processing_method,"
        "processing_version,baseline_period,quality_flags,coverage,uncertainty,"
        "revision_state,ingestion_run_id,checksum,git_commit,superseded_by) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (dataset_id, version, provider, variable, unit, str(time_start),
         str(time_end), spatial_support, source_class, processing_method,
         processing_version, None, json.dumps(qf), float(coverage), None,
         revision_state, run_id, checksum, git_commit, None))
    return cur.lastrowid


def reingest_climate_csv(conn, climate_dir: Path, dataset_id: str, *,
                         git_commit: str, processing_version: str,
                         spatial_support: str = "era5_land_0p1deg",
                         processing_method: str | None = None,
                         replace_start: str | None = None,
                         replace_end: str | None = None,
                         replace_region_ids: Sequence[str] | None = None) -> dict[str, int]:
    """Re-ingest a committed climate CSV into climate_monthly (NO GEE).

    Reproduces climate_monthly rows exactly as the live build wrote them and
    re-derives one dataset_lineage + ingestion_run per (dataset_id,
    dataset_version). source_class/unit/revision_state come STRAIGHT FROM THE CSV;
    NULL uncertainty stays NULL; absent rows have no row. Deterministic.
    data_gap rows are re-ingested from the committed gaps CSV.

    Returns {'climate_monthly': n, 'data_gap': n}. Absent CSV -> no-op (zeros).
    """
    climate_dir = Path(climate_dir)
    sp = climate_dir / series_csv_name(dataset_id)
    gp = climate_dir / gaps_csv_name(dataset_id)
    counts = {"climate_monthly": 0, "data_gap": 0}
    if not sp.exists():
        return counts

    ensure_registered(conn, dataset_id)
    series = _read_csv(sp)
    gaps = _read_csv(gp) if gp.exists() else []
    if not series:
        return counts

    method = processing_method or (
        "ERA5-Land monthly region aggregate (area-weighted mean; explicit unit "
        "conversions; flux->rate by month length); no infill "
        "[re-ingested from committed CSV]")

    if (replace_start is None) != (replace_end is None):
        raise ValueError("replace_start and replace_end must be supplied together")
    if replace_start is not None and replace_start > replace_end:
        raise ValueError("replace_start must be <= replace_end")
    region_ids = set(replace_region_ids or ())

    def in_replace_window(row: dict, *, month_key: str) -> bool:
        if replace_start is None:
            return True
        if region_ids and row.get("region_id") not in region_ids:
            return False
        month = row.get(month_key, "")
        return replace_start <= month <= replace_end

    target_series = [r for r in series if in_replace_window(r, month_key="month")]
    target_gaps = [r for r in gaps if (
        replace_start is None
        or ((not region_ids or r.get("region_id") in region_ids)
            and r.get("period_start", "") <= replace_end
            and r.get("period_end", "") >= replace_start))]
    if replace_start is not None:
        # Gap periods are namespaced as region:variable:YYYY-MM.  Delete only
        # rows that overlap the refreshed window; historical source outages
        # outside that window must remain explicit.
        for period_start, period_end in conn.execute(
                "SELECT period_start, period_end FROM data_gap WHERE dataset_id=?",
                (dataset_id,)).fetchall():
            parts = str(period_start).split(":", 2)
            region = parts[0] if len(parts) == 3 else ""
            gap_start = parts[-1] if len(parts) == 3 else str(period_start)
            if ((not region_ids or region in region_ids)
                    and gap_start <= replace_end and str(period_end) >= replace_start):
                conn.execute(
                    "DELETE FROM data_gap WHERE dataset_id=? AND period_start=?",
                    (dataset_id, period_start))
        conn.execute(
            "DELETE FROM climate_monthly WHERE dataset_id=? AND month>=? AND month<=?",
            (dataset_id, replace_start, replace_end))

    lineage_by_version: dict[str, int] = {}
    for version in sorted({r["dataset_version"] for r in target_series}):
        rows = [r for r in target_series if r["dataset_version"] == version]
        months = sorted(r["month"] for r in rows)
        ts, _ = month_bounds(months[0])
        _, te = month_bounds(months[-1])
        covs = [float(r["coverage"]) for r in rows
                if _none_if_blank(r["coverage"]) is not None]
        coverage = float(sum(covs) / len(covs)) if covs else 0.0
        # release revision_state: preliminary if ANY month is preliminary (honest).
        states = {r["revision_state"] for r in rows}
        rel_state = "preliminary" if "preliminary" in states else "final"
        n_prelim = sum(1 for r in rows if r["revision_state"] == "preliminary")
        provider = rows[0]["provider"]
        ph = _param_hash(dataset_id, version, f"csv|{_checksum(sp)}")
        run_id = upsert_ingestion_run(
            conn, dataset_id=dataset_id, version=version,
            processing_version=processing_version, param_hash=ph,
            git_commit=git_commit, status="completed",
            n_expected=len(rows), n_written=len(rows))
        lin = insert_lineage(
            conn, dataset_id=dataset_id, version=version, provider=provider,
            time_start=ts, time_end=te, checksum=_checksum(sp), run_id=run_id,
            git_commit=git_commit, processing_version=processing_version,
            coverage=coverage, n_written=len(rows), processing_method=method,
            spatial_support=spatial_support, revision_state=rel_state,
            quality_flags={"n_preliminary_months": n_prelim,
                           "n_variables": len({r["variable"] for r in rows}),
                           "n_regions": len({r["region_id"] for r in rows})})
        lineage_by_version[version] = lin
        for r in rows:
            unc = _none_if_blank(r["uncertainty"])
            # Temporal-completeness columns are OPTIONAL in the CSV: an old
            # committed CSV predating them decodes to a complete month (is_partial
            # 0, day counts NULL), never fabricating days.
            ip_raw = _none_if_blank(r.get("is_partial"))
            do_raw = _none_if_blank(r.get("days_observed"))
            dim_raw = _none_if_blank(r.get("days_in_month"))
            ot = _none_if_blank(r.get("observed_through"))
            is_partial = int(ip_raw) if ip_raw is not None else 0
            days_observed = int(do_raw) if do_raw is not None else None
            days_in_month = int(dim_raw) if dim_raw is not None else None
            conn.execute(
                "INSERT OR REPLACE INTO climate_monthly(region_id,region_kind,"
                "dataset_id,dataset_version,date,month,variable,value,unit,"
                "source_class,coverage,uncertainty,revision_state,provider,lineage_id,"
                "is_partial,days_observed,days_in_month,observed_through) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (r["region_id"], r["region_kind"], r["dataset_id"], version,
                 f"{r['month']}-01", r["month"], r["variable"], float(r["value"]),
                 r["unit"], r["source_class"], float(r["coverage"]),
                 (float(unc) if unc is not None else None), r["revision_state"],
                 r["provider"], lin,
                 is_partial, days_observed, days_in_month, ot))
            counts["climate_monthly"] += 1

    # data_gap: region:variable-namespaced (period_start = 'region:variable:month')
    for r in target_gaps:
        version = None
        lin = next(iter(lineage_by_version.values())) if lineage_by_version else None
        reg = r.get("region_id") or ""
        var = r.get("variable") or ""
        conn.execute(
            "INSERT OR REPLACE INTO data_gap(dataset_id,period_start,period_end,"
            "reason,lineage_id) VALUES(?,?,?,?,?)",
            (r["dataset_id"], f"{reg}:{var}:{r['period_start']}", r["period_end"],
             r["reason"], lin))
        counts["data_gap"] += 1

    return counts
