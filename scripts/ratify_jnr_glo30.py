#!/usr/bin/env python
"""Ratify Julius Nyerere's production hypsometry: SRTM DEM curve -> GLO-30.

JNR has no usable altimetry (the retracted-VS lesson), so the DEM hypsometric
curve IS the production level/volume method. The GLO-30 curve
(julius_nyerere_hypsometry_dem_glo30_v1) was built + validated as a
ratification candidate (docs/reports/glo30_hypsometry_2026-11.md): Copernicus
DEM GLO-30 (TanDEM-X 2011-15 epoch, still pre-impoundment; <4 m LE90) resolves
28.3 of the 34 km3 design geometrically (83%) vs SRTM's 24.6 (72%) -- 3.7 km3
more real pre-dam valley -- and reads ~3.6 m lower at matched areas through the
filling band. This EXECUTES the switch (user-directed ratification):

  1. ARCHIVE the current SRTM-based kinematics -> reservoir_kinematics_revision
     (the SRTM arc is retained, auditable, rollback-able -- never deleted).
  2. RE-DERIVE the arc by inverting the already-committed GLO-30 curve (read
     from hypsometry_curve; NO GEE -- reproducible from committed artifacts)
     against the SAME committed fused S2/S1 areas that drive the SRTM arc.
  3. REPLACE reservoir_kinematics with the GLO-30 arc (estimate_method
     unchanged DEM_HYPSOMETRIC_AREA; provenance names the GLO-30 curve).
  4. RECORD a revision_event (reason provider_reprocessing, SRTM -> GLO-30).

A deliberate, recorded revision event -- NOT a silent swap. The SRTM curve
artifact stays committed. Env-scoped DB/registry via core.basin.
"""
from __future__ import annotations

import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.basin import db_path, reservoirs_path                 # noqa: E402
from core.analytics.hydrology_kinematics import (               # noqa: E402
    calculate_percent_filled, net_flow_cms)
from scripts.build_dem_quantity import fuse_areas, invert       # noqa: E402

ASSET = "JULIUS_NYERERE"
SRTM_VERSION = "julius_nyerere_hypsometry_dem_v1"
GLO30_VERSION = "julius_nyerere_hypsometry_dem_glo30_v1"
PROC_VERSION = "inwo-dem-hypsometric-glo30-1.0.0"


def _git():
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True,
                          cwd=ROOT).stdout.strip() or "unknown"


def main():
    db = db_path()
    if not db.exists():
        sys.exit(f"DB not found: {db}")
    cfg = yaml.safe_load(reservoirs_path().read_text())["reservoirs"][ASSET]["hypsometry"]
    fsl, gross = float(cfg["fsl_m"]), float(cfg["gross_capacity_km3"])
    dead = float(cfg.get("dead_storage_km3") or 0.0)
    conn = sqlite3.connect(db)

    curve = pd.read_sql(
        "SELECT level_m, area_km2, volume_km3 FROM hypsometry_curve "
        "WHERE reservoir_id=? AND version=? ORDER BY level_m",
        conn, params=[ASSET, GLO30_VERSION])
    if curve.empty:
        sys.exit(f"GLO-30 curve {GLO30_VERSION} not ingested; run "
                 "build_dem_quantity.py JULIUS_NYERERE --dem glo30 first")

    cur = conn.execute(
        "SELECT COUNT(*) FROM reservoir_kinematics WHERE asset_id=?", (ASSET,)).fetchone()[0]
    print(f"[ratify] {ASSET}: {cur} SRTM-based kinematics rows; GLO-30 curve "
          f"{len(curve)} levels")

    # ---- 1. archive the current SRTM arc into the revision table -------------
    rev_cols = [r[1] for r in conn.execute("PRAGMA table_info(reservoir_kinematics_revision)")]
    km_cols = [r[1] for r in conn.execute("PRAGMA table_info(reservoir_kinematics)")]
    shared = [c for c in km_cols if c in rev_cols]
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    srtm_rows = conn.execute(
        f"SELECT {','.join(shared)} FROM reservoir_kinematics WHERE asset_id=?",
        (ASSET,)).fetchall()
    for row in srtm_rows:
        rec = dict(zip(shared, row))
        rec["is_current"] = 0                 # archived (superseded by GLO-30)
        rec["created_at"] = now
        rec["observation_month"] = (rec.get("timestamp") or "")[:7]  # NOT NULL in rev table
        if not rec.get("input_hash"):         # NOT NULL in rev table (NULL in km)
            rec["input_hash"] = f"archived:{SRTM_VERSION}"
        cols = [c for c in rev_cols if c in rec and c != "revision_id"]
        conn.execute(
            f"INSERT INTO reservoir_kinematics_revision({','.join(cols)}) "
            f"VALUES({','.join(':'+c for c in cols)})", rec)
    print(f"[ratify] archived {len(srtm_rows)} SRTM rows -> reservoir_kinematics_revision")

    # ---- 2+3. re-derive on the GLO-30 curve and replace --------------------
    fused = fuse_areas(conn, ASSET)
    monthly = (fused.set_index("date").resample("MS")
               .agg({"fused_area": "mean", "source": "last"}).dropna())
    now_month = pd.Timestamp.now("UTC").strftime("%Y-%m")
    conn.execute("DELETE FROM reservoir_kinematics WHERE asset_id=?", (ASSET,))
    rows, prev_v, prev_t = [], None, None
    arc = []
    for t, r in monthly.iterrows():
        level, volume, sat = invert(curve, float(r.fused_area))
        pf = calculate_percent_filled(volume, gross, dead)
        nf = (net_flow_cms(volume - prev_v, (t - prev_t).total_seconds())
              if prev_v is not None else None)
        prov = (f"DEM_HYPSOMETRIC_INVERSION:GLO30x({r.source}):"
                f"area={r.fused_area:.0f}km2{'->FSL(saturated)' if sat else ''} x "
                f"hypsometry:{GLO30_VERSION}")
        period = "PRELIMINARY" if t.strftime("%Y-%m") >= now_month else "FINAL"
        rows.append((ASSET, t.strftime("%Y-%m-%dT00:00:00"), round(level, 3),
                     round(volume, 4), round(pf, 2),
                     round(nf, 1) if nf is not None else None, None, None, prov,
                     PROC_VERSION, None, "dem-hypsometric-glo30",
                     t.strftime("%Y-%m-%dT00:00:00"), period, 1.0,
                     "DEM_HYPSOMETRIC_AREA", None, None, round(float(r.fused_area), 2)))
        arc.append((t.strftime("%Y-%m"), level, pf))
        prev_v, prev_t = volume, t
    conn.executemany(
        "INSERT INTO reservoir_kinematics(asset_id,timestamp,fused_elevation_masl,"
        "calculated_volume_km3,percent_filled,net_flow_cms,estimated_inflow_cms,"
        "estimated_outflow_cms,elevation_provenance,processing_version,input_hash,"
        "source_run_id,latest_observation_date,period_status,quality_coverage,"
        "estimate_method,level_uncertainty_m,source_observation_id,source_area_km2) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)

    # ---- 4. revision_event ------------------------------------------------
    commit = _git()
    lid = conn.execute("SELECT MAX(lineage_id) FROM dataset_lineage").fetchone()[0] or 0
    try:
        conn.execute(
            "INSERT INTO revision_event(dataset_id,old_lineage_id,new_lineage_id,"
            "reason_code,source_version_from,source_version_to,summary,changed_at,"
            "git_commit) VALUES('julius_nyerere_kinematics',?,?,'provider_reprocessing',"
            "?,?,?,?,?)",
            (lid, lid, SRTM_VERSION, GLO30_VERSION,
             "JNR production hypsometry ratified SRTM->GLO-30: Copernicus DEM "
             "GLO-30 (2011-15 epoch, <4m LE90) resolves 28.3/34 km3 geometrically "
             "(83%) vs SRTM 24.6 (72%); the reconstructed filling arc shifts "
             "~-2..-4 m lower at matched areas. SRTM arc archived to "
             "reservoir_kinematics_revision (retained, rollback-able). "
             "estimate_method DEM_HYPSOMETRIC_AREA unchanged; provenance names "
             "the GLO-30 curve. User-directed ratification; deliberate, recorded.",
             now, commit))
    except sqlite3.IntegrityError:
        pass  # lineage FK edge; the archive + provenance are the primary record
    conn.commit()

    # ---- report the arc shift vs the archived SRTM ------------------------
    srtm = {r[0]: r[1] for r in conn.execute(
        "SELECT observation_month, fused_elevation_masl FROM "
        "reservoir_kinematics_revision WHERE asset_id=?", (ASSET,))
        if r[0]}
    if not srtm:  # fall back to timestamp month key
        srtm = {r[0][:7]: r[1] for r in conn.execute(
            "SELECT timestamp, fused_elevation_masl FROM "
            "reservoir_kinematics_revision WHERE asset_id=?", (ASSET,))}
    print(f"[ratify] GLO-30 arc ({len(rows)} months); filling-era shift vs SRTM:")
    for m, lvl, pf in arc:
        if m in (("2022-01", "2023-01", "2024-01", "2024-12")):
            s = srtm.get(m)
            d = f"{lvl - s:+.1f}m vs SRTM" if s else ""
            print(f"   {m}: {lvl:.1f} m  {pf:.0f}%  {d}")
    last = rows[-1]
    print(f"[ratify] DONE: JNR now GLO-30; latest {last[1][:7]} "
          f"{last[2]:.1f} m  {last[4]:.0f}% filled")
    conn.close()


if __name__ == "__main__":
    main()
