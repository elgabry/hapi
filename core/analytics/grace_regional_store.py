"""DB persistence for GRACE regional aggregation (INWO-GRACE-003).

Writes the per-region monthly area-weighted-mean TWSA series (grace_regional)
and the derived scalar metrics (grace_regional_metric), plus their lineage /
ingestion_run rows, into the observatory DB. REUSES the M0 tables seeded by
scripts/build_observatory_db.py -- no DDL here.

source_class discipline (binding):
  - grace_regional        rows -> SATELLITE_RETRIEVAL (spatial aggregate of the
                          grace_twsa retrieval; same variable/unit). Their
                          lineage row uses dataset_id 'grace_regional_twsa'.
  - grace_regional_metric rows -> DERIVED, derived_from=['grace_twsa']. Their
                          lineage row uses dataset_id 'grace_regional_metrics'.

Absence stays absence: only observed region-months get a row; coverage +
uncertainty are honest (NULL if unknown, never 0).
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from core.ingestion.grace import BASELINE_PERIOD, SPATIAL_SUPPORT, month_bounds
from core.analytics.grace_regional import (
    METRIC_DERIVED_FROM, RegionMonth,
)

MEAN_DATASET_ID = "grace_regional_twsa"
METRIC_DATASET_ID = "grace_regional_metrics"

# --- committed-CSV persistence (INWO-GRACE-006) ---------------------------
# The regional series/metrics/gaps are REAL aggregated GRACE observations, so
# (exactly like the Sentinel-2 water-quality CSVs) they are written to committed
# CSVs under data/grace/. build_observatory_db.py re-ingests them on a rebuild
# WITHOUT touching GEE, reproducing identical grace_regional / grace_regional_metric
# / data_gap rows and re-deriving their dataset_lineage + ingestion_run rows.
GRACE_DIR_NAME = "grace"
SERIES_CSV = "regional_twsa.csv"
METRICS_CSV = "regional_metrics.csv"
GAPS_CSV = "regional_gaps.csv"

# Column contracts (stable; mirror the DB columns 1:1 so the round-trip neither
# fabricates nor drops anything). Absence stays ABSENT (no row); NULLs are the
# empty string in the CSV and decoded back to None (never 0).
SERIES_COLUMNS = (
    "region_id", "dataset_version", "month", "twsa_cm", "uncertainty_cm",
    "coverage", "spatial_support", "source_class", "baseline_period",
    "effective_support_note",
)
METRIC_COLUMNS = (
    "region_id", "dataset_version", "metric", "value", "uncertainty", "unit",
    "as_of_month", "n_obs", "context_json", "source_class", "derived_from",
)
GAP_COLUMNS = (
    "dataset_id", "region_id", "dataset_version", "period_start", "period_end",
    "reason",
)


def ensure_registered(conn, dataset_id: str) -> None:
    """Fail loudly if a required dataset is not in dataset_registry.

    The registry is seeded from config/datasets.yaml by build_observatory_db.py;
    this analytics writer depends on that config-as-source-of-truth build having
    run first (it does NOT create the row).
    """
    row = conn.execute(
        "SELECT source_class FROM dataset_registry WHERE dataset_id=?",
        (dataset_id,)).fetchone()
    if row is None:
        raise RuntimeError(
            f"{dataset_id} not in dataset_registry; run build_observatory_db.py "
            "(seeds it from config/datasets.yaml) before building GRACE regionals")


def _param_hash(dataset_id: str, version: str, baseline: str, extra: str) -> str:
    return hashlib.sha256(
        f"{dataset_id}|{version}|{baseline}|{extra}".encode()).hexdigest()


def upsert_ingestion_run(conn, *, dataset_id: str, version: str,
                         processing_version: str, param_hash: str,
                         git_commit: str, status: str, n_expected: int,
                         n_written: int, run_id: str | None = None) -> str:
    run_id = run_id or f"{dataset_id}:{version}:{param_hash[:12]}"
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
                   uncertainty_cm: float | None, n_written: int,
                   processing_method: str, baseline_period: str | None,
                   spatial_support: str = SPATIAL_SUPPORT,
                   derived_from: Sequence[str] | None = None) -> int:
    """Insert one dataset_lineage row (source_class inherited from registry).

    variable/unit/source_class come from dataset_registry so classification is
    single-sourced. uncertainty is a JSON blob (median provider formal error) or
    NULL when the product publishes none -- never fabricated.
    """
    reg = conn.execute(
        "SELECT variable, unit, source_class FROM dataset_registry WHERE dataset_id=?",
        (dataset_id,)).fetchone()
    if reg is None:
        raise RuntimeError(f"{dataset_id} not registered")
    variable, unit, source_class = reg
    unc = (json.dumps({"sigma": round(float(uncertainty_cm), 4), "unit": "cm_ewh",
                       "type": "formal",
                       "note": "median provider formal error over region-months"})
           if uncertainty_cm is not None else None)
    qf = {"gap_filled": False, "interpolated": False,
          "spatial_support_policy": "basin-scale-only", "n": n_written}
    if derived_from:
        qf["derived_from"] = list(derived_from)
    cur = conn.execute(
        "INSERT INTO dataset_lineage(dataset_id,dataset_version,provider,variable,"
        "unit,time_start,time_end,spatial_support,source_class,processing_method,"
        "processing_version,baseline_period,quality_flags,coverage,uncertainty,"
        "revision_state,ingestion_run_id,checksum,git_commit,superseded_by) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (dataset_id, version, provider, variable, unit, str(time_start),
         str(time_end), spatial_support, source_class, processing_method,
         processing_version, baseline_period, json.dumps(qf), float(coverage),
         unc, "final", run_id, checksum, git_commit, None))
    return cur.lastrowid


def insert_regional_series(conn, *, series: Sequence[RegionMonth], version: str,
                           lineage_id: int, source_class: str,
                           baseline_period: str = BASELINE_PERIOD,
                           effective_support_note: str | None = None) -> int:
    """Insert one grace_regional row per OBSERVED region-month (no infill).

    Only real observed months are passed here; absence yields no row. coverage
    and uncertainty are stored as-is (uncertainty NULL when the provider has
    none -- never 0).
    """
    n = 0
    for m in series:
        date = f"{m.month}-01"
        conn.execute(
            "INSERT OR REPLACE INTO grace_regional(region_id,dataset_version,date,"
            "month,twsa_cm,uncertainty_cm,coverage,spatial_support,source_class,"
            "baseline_period,effective_support_note,lineage_id) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (m.region_id, version, date, m.month, float(m.twsa_cm),
             (float(m.uncertainty_cm) if m.uncertainty_cm is not None else None),
             float(m.coverage), m.spatial_support, source_class, baseline_period,
             effective_support_note, lineage_id))
        n += 1
    return n


def insert_region_metrics(conn, *, region_id: str, version: str,
                          metrics: dict, lineage_id: int,
                          source_class: str = "DERIVED",
                          derived_from: Sequence[str] = METRIC_DERIVED_FROM) -> int:
    """Insert one grace_regional_metric row per COMPUTED metric (absent -> no row).

    ``metrics`` is the dict returned by grace_regional.compute_region_metrics;
    a None entry means the metric could not be computed from the observed months
    and is skipped (never fabricated). uncertainty is stored NULL when undefined.
    """
    n = 0
    df = json.dumps(list(derived_from))
    for metric, info in metrics.items():
        if info is None:
            continue
        ctx = {k: v for k, v in info.items()
               if k not in ("value", "uncertainty", "unit", "as_of_month")}
        conn.execute(
            "INSERT OR REPLACE INTO grace_regional_metric(region_id,dataset_version,"
            "metric,value,uncertainty,unit,as_of_month,n_obs,context_json,"
            "source_class,derived_from,lineage_id) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (region_id, version, metric, float(info["value"]),
             (float(info["uncertainty"]) if info.get("uncertainty") is not None else None),
             info.get("unit", ""), info.get("as_of_month"),
             (int(info["n"]) if info.get("n") is not None else None),
             json.dumps(ctx) if ctx else None, source_class, df, lineage_id))
        n += 1
    return n


def metric_rows(region_id: str, version: str, metrics: dict, *,
                source_class: str = "DERIVED",
                derived_from: Sequence[str] = METRIC_DERIVED_FROM) -> list[dict]:
    """Flatten a compute_region_metrics dict into per-metric CSV rows.

    Emits EXACTLY the columns grace_regional_metric stores (value/uncertainty/
    unit/as_of_month/n_obs/context_json/source_class/derived_from), so writing
    then re-ingesting reproduces the same DB rows. A None metric is skipped
    (absent -> no row; never fabricated). uncertainty/n_obs stay None where
    undefined; context_json is JSON of the remaining context keys or None.
    """
    df = json.dumps(list(derived_from))
    out: list[dict] = []
    for metric, info in metrics.items():
        if info is None:
            continue
        ctx = {k: v for k, v in info.items()
               if k not in ("value", "uncertainty", "unit", "as_of_month")}
        out.append({
            "region_id": region_id,
            "dataset_version": version,
            "metric": metric,
            "value": float(info["value"]),
            "uncertainty": (float(info["uncertainty"])
                            if info.get("uncertainty") is not None else None),
            "unit": info.get("unit", ""),
            "as_of_month": info.get("as_of_month"),
            "n_obs": (int(info["n"]) if info.get("n") is not None else None),
            "context_json": json.dumps(ctx) if ctx else None,
            "source_class": source_class,
            "derived_from": df,
        })
    return out


# ===========================================================================
# Committed-CSV round-trip (INWO-GRACE-006)
# ===========================================================================
# These write the REAL aggregated regional outputs to committed CSVs (mirroring
# data/water_quality/*_s2_monthly.csv) and re-ingest them into the DB WITHOUT
# GEE on a build_observatory_db.py rebuild. The re-ingest is deterministic:
# same CSVs -> identical grace_regional / grace_regional_metric / data_gap rows
# and re-derived dataset_lineage + ingestion_run rows.

def _csv_val(v) -> str:
    """None -> '' (a genuine NULL/absence marker, NEVER 0), else str(v)."""
    return "" if v is None else str(v)


def _none_if_blank(s):
    """'' -> None (preserve NULL), else the raw string (caller casts)."""
    if s is None:
        return None
    s = s.strip()
    return None if s == "" else s


def write_regional_csvs(grace_dir: Path, *, series_rows: Sequence[dict],
                        metric_rows_: Sequence[dict], gap_rows: Sequence[dict]
                        ) -> dict[str, Path]:
    """Write the regional series / metrics / gaps to committed CSVs under ``grace_dir``.

    Rows are appended by the caller across regions; this writes the full set in
    ONE pass (deterministically ordered) so the artifact is reproducible. NULLs
    are the empty string (decoded back to None on re-ingest); nothing is
    zero-filled. Returns the paths written.
    """
    grace_dir = Path(grace_dir)
    grace_dir.mkdir(parents=True, exist_ok=True)
    paths = {"series": grace_dir / SERIES_CSV,
             "metrics": grace_dir / METRICS_CSV,
             "gaps": grace_dir / GAPS_CSV}

    def _dump(path: Path, cols, rows, sort_key):
        with path.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(cols)
            for r in sorted(rows, key=sort_key):
                w.writerow([_csv_val(r.get(c)) for c in cols])

    _dump(paths["series"], SERIES_COLUMNS, series_rows,
          lambda r: (r["region_id"], r["dataset_version"], r["month"]))
    _dump(paths["metrics"], METRIC_COLUMNS, metric_rows_,
          lambda r: (r["region_id"], r["dataset_version"], r["metric"]))
    _dump(paths["gaps"], GAP_COLUMNS, gap_rows,
          lambda r: (r["region_id"], r["period_start"], r["period_end"]))
    return paths


def series_row(m: RegionMonth, *, version: str, source_class: str,
               baseline_period: str, effective_support_note: str | None) -> dict:
    """One CSV row for an observed region-month (mirrors grace_regional columns)."""
    return {
        "region_id": m.region_id,
        "dataset_version": version,
        "month": m.month,
        "twsa_cm": float(m.twsa_cm),
        "uncertainty_cm": (float(m.uncertainty_cm)
                           if m.uncertainty_cm is not None else None),
        "coverage": float(m.coverage),
        "spatial_support": m.spatial_support,
        "source_class": source_class,
        "baseline_period": baseline_period,
        "effective_support_note": effective_support_note,
    }


def gap_row(region_id: str, gap_start: str, gap_end: str, reason: str, *,
            version: str, dataset_id: str = MEAN_DATASET_ID) -> dict:
    """One CSV row for a region-namespaced data gap (period_start = region:month).

    ``version`` links the gap back to its release so re-ingest attaches the gap
    to the matching mean-series lineage.
    """
    return {"dataset_id": dataset_id, "region_id": region_id,
            "dataset_version": version, "period_start": gap_start,
            "period_end": gap_end, "reason": reason}


def _read_csv(path: Path) -> list[dict]:
    with Path(path).open(newline="") as fh:
        return list(csv.DictReader(fh))


def reingest_regional_csvs(conn, grace_dir: Path, *, git_commit: str,
                           processing_version: str) -> dict[str, int]:
    """Re-ingest committed regional CSVs into the DB (NO GEE), re-deriving lineage.

    Reproduces grace_regional / grace_regional_metric / data_gap rows exactly as
    the live GEE build wrote them, and re-derives one dataset_lineage +
    ingestion_run per (dataset_id, dataset_version) group. source_class and the
    baseline are read STRAIGHT FROM THE CSV (never re-inferred); NULLs stay NULL
    (decoded from '' -- never 0); absent region-months have no row. Deterministic:
    same CSVs + same git_commit/processing_version -> identical rows.

    Returns {'grace_regional': n, 'grace_regional_metric': n, 'data_gap': n}.
    Absent CSVs are a no-op (returns zeros) so a checkout without GRACE still builds.
    """
    grace_dir = Path(grace_dir)
    sp = grace_dir / SERIES_CSV
    mp = grace_dir / METRICS_CSV
    gp = grace_dir / GAPS_CSV
    counts = {"grace_regional": 0, "grace_regional_metric": 0, "data_gap": 0}
    if not sp.exists() and not mp.exists():
        return counts

    ensure_registered(conn, MEAN_DATASET_ID)
    ensure_registered(conn, METRIC_DATASET_ID)

    series = _read_csv(sp) if sp.exists() else []
    mets = _read_csv(mp) if mp.exists() else []
    gaps = _read_csv(gp) if gp.exists() else []

    # ---- group by dataset_version so each release gets one lineage row ------
    def _checksum(path: Path) -> str:
        return (hashlib.sha256(path.read_bytes()).hexdigest()
                if path.exists() else "no-csv")

    # ---- SATELLITE_RETRIEVAL: the monthly-mean series ----------------------
    lineage_by_version: dict[str, int] = {}
    for version in sorted({r["dataset_version"] for r in series}):
        rows = [r for r in series if r["dataset_version"] == version]
        months = sorted(r["month"] for r in rows)
        ts, _ = month_bounds(months[0])
        _, te = month_bounds(months[-1])
        # honest coverage/uncertainty over the released months (never fabricated)
        covs = [float(r["coverage"]) for r in rows if _none_if_blank(r["coverage"])]
        uncs = [float(r["uncertainty_cm"]) for r in rows
                if _none_if_blank(r["uncertainty_cm"]) is not None]
        coverage = float(np.mean(covs)) if covs else 0.0
        median_unc = float(np.median(uncs)) if uncs else None
        baseline = _none_if_blank(rows[0]["baseline_period"])
        ph = _param_hash(MEAN_DATASET_ID, version, baseline or "",
                         f"csv|{_checksum(sp)}")
        run_id = upsert_ingestion_run(
            conn, dataset_id=MEAN_DATASET_ID, version=version,
            processing_version=processing_version, param_hash=ph,
            git_commit=git_commit, status="completed",
            n_expected=len(rows), n_written=len(rows))
        lin = insert_lineage(
            conn, dataset_id=MEAN_DATASET_ID, version=version, provider="JPL",
            time_start=ts, time_end=te, checksum=_checksum(sp), run_id=run_id,
            git_commit=git_commit, processing_version=processing_version,
            coverage=coverage, uncertainty_cm=median_unc, n_written=len(rows),
            processing_method=("area-weighted regional mean of grace_twsa "
                               "(mascon support); re-baselined; no infill "
                               "[re-ingested from committed CSV]"),
            baseline_period=baseline, derived_from=["grace_twsa"])
        lineage_by_version[version] = lin
        for r in rows:
            unc = _none_if_blank(r["uncertainty_cm"])
            note = _none_if_blank(r["effective_support_note"])
            conn.execute(
                "INSERT OR REPLACE INTO grace_regional(region_id,dataset_version,"
                "date,month,twsa_cm,uncertainty_cm,coverage,spatial_support,"
                "source_class,baseline_period,effective_support_note,lineage_id) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (r["region_id"], version, f"{r['month']}-01", r["month"],
                 float(r["twsa_cm"]), (float(unc) if unc is not None else None),
                 float(r["coverage"]), r["spatial_support"], r["source_class"],
                 _none_if_blank(r["baseline_period"]),
                 note, lin))
            counts["grace_regional"] += 1

    # ---- data_gap: region-namespaced gaps (period_start = region:month) -----
    for r in gaps:
        reg = r.get("region_id") or ""
        # re-link the gap to the mean-series lineage of its dataset_version when known
        version = r.get("dataset_version")
        lin = lineage_by_version.get(version) if version else None
        if lin is None and lineage_by_version:
            # gaps CSV need not carry a version; attach to the sole/first release
            lin = next(iter(lineage_by_version.values()))
        conn.execute(
            "INSERT OR REPLACE INTO data_gap(dataset_id,period_start,period_end,"
            "reason,lineage_id) VALUES(?,?,?,?,?)",
            (r["dataset_id"], f"{reg}:{r['period_start']}", r["period_end"],
             r["reason"], lin))
        counts["data_gap"] += 1

    # ---- DERIVED: the scalar metrics ---------------------------------------
    for version in sorted({r["dataset_version"] for r in mets}):
        rows = [r for r in mets if r["dataset_version"] == version]
        aom = sorted(_none_if_blank(r["as_of_month"]) or "" for r in rows)
        ts = f"{aom[0]}-01" if aom and aom[0] else "unknown"
        te = f"{aom[-1]}-01" if aom and aom[-1] else "unknown"
        ph = _param_hash(METRIC_DATASET_ID, version, "", f"csv|{_checksum(mp)}")
        run_id = upsert_ingestion_run(
            conn, dataset_id=METRIC_DATASET_ID, version=version,
            processing_version=processing_version, param_hash=ph,
            git_commit=git_commit, status="completed",
            n_expected=len(rows), n_written=len(rows))
        lin = insert_lineage(
            conn, dataset_id=METRIC_DATASET_ID, version=version, provider="INWO",
            time_start=ts, time_end=te, checksum=_checksum(mp), run_id=run_id,
            git_commit=git_commit, processing_version=processing_version,
            coverage=1.0, uncertainty_cm=None, n_written=len(rows),
            processing_method=("DERIVED trend/anomaly/12mo/percentile over "
                               "observed region-months (no gap-fill) "
                               "[re-ingested from committed CSV]"),
            baseline_period=None, derived_from=list(METRIC_DERIVED_FROM))
        for r in rows:
            unc = _none_if_blank(r["uncertainty"])
            n_obs = _none_if_blank(r["n_obs"])
            conn.execute(
                "INSERT OR REPLACE INTO grace_regional_metric(region_id,"
                "dataset_version,metric,value,uncertainty,unit,as_of_month,n_obs,"
                "context_json,source_class,derived_from,lineage_id) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (r["region_id"], version, r["metric"], float(r["value"]),
                 (float(unc) if unc is not None else None), r["unit"],
                 _none_if_blank(r["as_of_month"]),
                 (int(n_obs) if n_obs is not None else None),
                 _none_if_blank(r["context_json"]), r["source_class"],
                 r["derived_from"], lin))
            counts["grace_regional_metric"] += 1

    return counts
