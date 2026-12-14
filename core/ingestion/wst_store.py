"""Persistence for observed water-surface-temperature (INWO-M3-THERMAL-001).

Provider-independent DB + committed-CSV persistence for the WST scaffolding
(core/ingestion/wst.py). The first producer is Landsat C2 L2 ST
(scripts/build_wst.py), but nothing here is Landsat-specific -- a second thermal
provider reuses the SAME wst_observation + wst_monthly tables + CSV round-trip.

Pattern mirrors core/ingestion/climate_store.py:
  - The REAL per-overpass observations are written to a committed CSV under
    data/wst/ (one series file per dataset id) + a monthly-summary CSV + a gaps
    CSV.
  - build_observatory_db.py re-ingests those CSVs WITHOUT touching GEE, reproducing
    identical wst_observation + wst_monthly rows and re-deriving one
    dataset_lineage + ingestion_run per (dataset_id, dataset_version). data_gap
    rows for genuinely missing months come from the committed gaps CSV.

Scientific integrity (binding):
  - source_class SATELLITE_RETRIEVAL + units (degC) come STRAIGHT FROM THE CSV
    (never re-inferred).
  - NULL observation_uncertainty stays NULL (blank cell -> None, never 0).
  - Absent overpass-dates / months have NO row (absence is first-class); no infill.
  - WST_LOW_COVERAGE scenes are KEPT + flagged (never presented as reservoir WST);
    the monthly summary is built ONLY over clean scenes.
  - Deterministic: same CSV + git_commit/processing_version -> identical rows.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Sequence

from core.ingestion.wst import WSTMonthly, WSTObservation

WST_DIR_NAME = "wst"

# One CSV per dataset id (data/wst/<dataset_id>_observations.csv + _monthly.csv +
# _gaps.csv).
OBS_COLUMNS = (
    "reservoir_id", "sensor", "product_id", "product_version", "acquisition_time",
    "month", "overpass", "valid_water_fraction", "cloud_fraction", "quality_flags",
    "spatial_aggregation_method", "wst_mean_c", "wst_median_c", "wst_std_c",
    "observation_uncertainty_c", "n_valid_pixels", "source_class", "provider",
    "scene_id",
)
MONTHLY_COLUMNS = (
    "reservoir_id", "product_id", "product_version", "month", "n_observations",
    "wst_mean_of_means_c", "wst_min_c", "wst_max_c", "coverage", "source_class",
    "provider",
)
GAP_COLUMNS = (
    "dataset_id", "reservoir_id", "period_start", "period_end", "reason",
)


def obs_csv_name(dataset_id: str) -> str:
    return f"{dataset_id}_observations.csv"


def monthly_csv_name(dataset_id: str) -> str:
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


def obs_row(o: WSTObservation) -> dict:
    return {
        "reservoir_id": o.reservoir_id, "sensor": o.sensor,
        "product_id": o.product_id, "product_version": o.product_version,
        "acquisition_time": o.acquisition_time, "month": o.month,
        "overpass": o.overpass, "valid_water_fraction": float(o.valid_water_fraction),
        "cloud_fraction": float(o.cloud_fraction), "quality_flags": o.quality_flags,
        "spatial_aggregation_method": o.spatial_aggregation_method,
        "wst_mean_c": float(o.wst_mean_c), "wst_median_c": float(o.wst_median_c),
        "wst_std_c": float(o.wst_std_c),
        "observation_uncertainty_c": (float(o.observation_uncertainty_c)
                                      if o.observation_uncertainty_c is not None else None),
        "n_valid_pixels": int(o.n_valid_pixels), "source_class": o.source_class,
        "provider": o.provider, "scene_id": o.scene_id,
    }


def monthly_row(m: WSTMonthly) -> dict:
    return {
        "reservoir_id": m.reservoir_id, "product_id": m.product_id,
        "product_version": m.product_version, "month": m.month,
        "n_observations": int(m.n_observations),
        "wst_mean_of_means_c": float(m.wst_mean_of_means_c),
        "wst_min_c": float(m.wst_min_c), "wst_max_c": float(m.wst_max_c),
        "coverage": float(m.coverage), "source_class": m.source_class,
        "provider": m.provider,
    }


def gap_row(dataset_id: str, reservoir_id: str, gap_start: str, gap_end: str,
            reason: str) -> dict:
    return {"dataset_id": dataset_id, "reservoir_id": reservoir_id,
            "period_start": gap_start, "period_end": gap_end, "reason": reason}


def write_wst_csvs(wst_dir: Path, dataset_id: str, *, obs_rows: Sequence[dict],
                   monthly_rows: Sequence[dict], gap_rows: Sequence[dict]
                   ) -> dict[str, Path]:
    """Write per-overpass observations + monthly summaries + gaps to committed CSVs.

    Deterministically ordered so the artifact is reproducible byte-for-byte. NULLs
    are '' (decoded back to None on re-ingest); nothing zero-filled.
    """
    wst_dir = Path(wst_dir)
    wst_dir.mkdir(parents=True, exist_ok=True)
    paths = {"obs": wst_dir / obs_csv_name(dataset_id),
             "monthly": wst_dir / monthly_csv_name(dataset_id),
             "gaps": wst_dir / gaps_csv_name(dataset_id)}

    def _dump(path: Path, cols, rows, sort_key):
        with path.open("w", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(cols)
            for r in sorted(rows, key=sort_key):
                w.writerow([_csv_val(r.get(c)) for c in cols])

    _dump(paths["obs"], OBS_COLUMNS, obs_rows,
          lambda r: (r["reservoir_id"], r["acquisition_time"], r["sensor"]))
    _dump(paths["monthly"], MONTHLY_COLUMNS, monthly_rows,
          lambda r: (r["reservoir_id"], r["month"]))
    _dump(paths["gaps"], GAP_COLUMNS, gap_rows,
          lambda r: (r["reservoir_id"], r["period_start"]))
    return paths


def _read_csv(path: Path) -> list[dict]:
    with Path(path).open(newline="") as fh:
        return list(csv.DictReader(fh))


def ensure_registered(conn, dataset_id: str) -> None:
    row = conn.execute(
        "SELECT source_class FROM dataset_registry WHERE dataset_id=?",
        (dataset_id,)).fetchone()
    if row is None:
        raise RuntimeError(
            f"{dataset_id} not in dataset_registry; run build_observatory_db.py "
            "(seeds it from config/datasets.yaml) before ingesting WST data")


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
                   n_written: int, processing_method: str, spatial_support: str,
                   quality_flags: dict | None = None) -> int:
    """Insert one dataset_lineage row (variable/unit/source_class from registry).

    observation_uncertainty stays NULL at the lineage level (Landsat C2 L2 ST does
    not publish a per-scene formal error here -- never fabricated).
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
         "final", run_id, checksum, git_commit, None))
    return cur.lastrowid


def reingest_wst_csv(conn, wst_dir: Path, dataset_id: str, *, git_commit: str,
                     processing_version: str, spatial_support: str = "landsat_30m",
                     processing_method: str | None = None) -> dict[str, int]:
    """Re-ingest committed WST CSVs into wst_observation + wst_monthly (NO GEE).

    Reproduces the rows exactly as the live build wrote them + re-derives one
    dataset_lineage + ingestion_run per (dataset_id, dataset_version).
    source_class/unit come STRAIGHT FROM THE CSV; NULL uncertainty stays NULL;
    absent overpasses/months have no row; data_gap rows come from the gaps CSV.
    Deterministic.

    Returns {'wst_observation': n, 'wst_monthly': n, 'data_gap': n}. Absent CSV ->
    no-op (zeros).
    """
    wst_dir = Path(wst_dir)
    op = wst_dir / obs_csv_name(dataset_id)
    mp = wst_dir / monthly_csv_name(dataset_id)
    gp = wst_dir / gaps_csv_name(dataset_id)
    counts = {"wst_observation": 0, "wst_monthly": 0, "data_gap": 0}
    if not op.exists():
        return counts

    ensure_registered(conn, dataset_id)
    obs = _read_csv(op)
    monthly = _read_csv(mp) if mp.exists() else []
    gaps = _read_csv(gp) if gp.exists() else []
    if not obs:
        return counts

    method = processing_method or (
        "Landsat C2 L2 ST over JRC-GSW water AND QA_PIXEL-clear pixels; per-overpass "
        "mean/median/std (degC via product scale/offset); low water-fraction scenes "
        "flagged WST_LOW_COVERAGE; no infill [re-ingested from committed CSV]")

    lineage_by_version: dict[str, int] = {}
    for version in sorted({r["product_version"] for r in obs}):
        rows = [r for r in obs if r["product_version"] == version]
        times = sorted(r["acquisition_time"] for r in rows)
        ts, te = times[0], times[-1]
        fracs = [float(r["valid_water_fraction"]) for r in rows]
        coverage = float(sum(fracs) / len(fracs)) if fracs else 0.0
        provider = rows[0]["provider"]
        n_low = sum(1 for r in rows if "WST_LOW_COVERAGE" in (r["quality_flags"] or ""))
        ph = _param_hash(dataset_id, version, f"csv|{_checksum(op)}")
        run_id = upsert_ingestion_run(
            conn, dataset_id=dataset_id, version=version,
            processing_version=processing_version, param_hash=ph,
            git_commit=git_commit, status="completed",
            n_expected=len(rows), n_written=len(rows))
        lin = insert_lineage(
            conn, dataset_id=dataset_id, version=version, provider=provider,
            time_start=ts, time_end=te, checksum=_checksum(op), run_id=run_id,
            git_commit=git_commit, processing_version=processing_version,
            coverage=coverage, n_written=len(rows), processing_method=method,
            spatial_support=spatial_support,
            quality_flags={"n_low_coverage_scenes": n_low,
                           "n_reservoirs": len({r["reservoir_id"] for r in rows}),
                           "n_sensors": len({r["sensor"] for r in rows})})
        lineage_by_version[version] = lin
        for r in rows:
            unc = _none_if_blank(r["observation_uncertainty_c"])
            conn.execute(
                "INSERT OR REPLACE INTO wst_observation(reservoir_id,sensor,"
                "product_id,product_version,acquisition_time,month,overpass,"
                "valid_water_fraction,cloud_fraction,quality_flags,"
                "spatial_aggregation_method,wst_mean_c,wst_median_c,wst_std_c,"
                "observation_uncertainty_c,n_valid_pixels,unit,source_class,provider,"
                "scene_id,lineage_id) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (r["reservoir_id"], r["sensor"], r["product_id"],
                 r["product_version"], r["acquisition_time"], r["month"],
                 r["overpass"], float(r["valid_water_fraction"]),
                 float(r["cloud_fraction"]), r["quality_flags"],
                 r["spatial_aggregation_method"], float(r["wst_mean_c"]),
                 float(r["wst_median_c"]), float(r["wst_std_c"]),
                 (float(unc) if unc is not None else None),
                 int(r["n_valid_pixels"]), "degC", r["source_class"],
                 r["provider"], r["scene_id"], lin))
            counts["wst_observation"] += 1

    for r in monthly:
        version = r["product_version"]
        lin = lineage_by_version.get(version)
        conn.execute(
            "INSERT OR REPLACE INTO wst_monthly(reservoir_id,product_id,"
            "product_version,month,n_observations,wst_mean_of_means_c,wst_min_c,"
            "wst_max_c,coverage,unit,source_class,provider,lineage_id) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (r["reservoir_id"], r["product_id"], version, r["month"],
             int(r["n_observations"]), float(r["wst_mean_of_means_c"]),
             float(r["wst_min_c"]), float(r["wst_max_c"]), float(r["coverage"]),
             "degC", r["source_class"], r["provider"], lin))
        counts["wst_monthly"] += 1

    for r in gaps:
        lin = next(iter(lineage_by_version.values())) if lineage_by_version else None
        reg = r.get("reservoir_id") or ""
        conn.execute(
            "INSERT OR REPLACE INTO data_gap(dataset_id,period_start,period_end,"
            "reason,lineage_id) VALUES(?,?,?,?,?)",
            (r["dataset_id"], f"{reg}:{r['period_start']}", r["period_end"],
             r["reason"], lin))
        counts["data_gap"] += 1

    return counts
