#!/usr/bin/env python
"""Populate reservoir_kinematics + asset_propagation_lag from REAL observed data.

Run AFTER build_observatory_db.py (which creates the tables). For each reservoir:
  monthly altimetry level -> volume (via its hypsometry curve) -> percent_filled
  and net dV/dt flow (m3/s). Inflow/outflow are left NULL -- they cannot be split
  without a measured gauge flow (see hydrology_kinematics.estimate_mass_balance).
For each MODELED DAG edge (reservoirs.yaml routing.modeled_downstream): monthly
cross-correlation lag + confidence r.

No synthetic data. elevation_provenance='ALTIMETRY' (monthly satellite); the
lag is month-resolution storage co-variation, NOT sub-daily hydraulic delay --
recorded with step_unit='month' and its correlation_coefficient for gating.
"""
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from core.analytics.hydrology_kinematics import (  # noqa: E402
    calculate_percent_filled, compute_dynamic_lag, net_flow_cms)

from core.basin import db_path, reservoirs_path  # noqa: E402

DB = db_path()


def monthly_volume(conn, res, cfg):
    """Monthly-mean altimetry level -> volume via the reservoir's hypsometry curve.

    Only ASSIMILATION-role stations speak for pool level; context-role river
    VSs (e.g. Julius Nyerere's 23969, which measures river stage) are excluded,
    so such reservoirs are left to their own quantity method (e.g. the
    DEM-hypsometric pipeline) instead of being fed a river-stage level.
    """
    lv = pd.read_sql(
        # datum_offset_m harmonises a promoted multi-source assimilation station
        # into the DAHITI frame (empirical datum-audit offset; NULL/0 for DAHITI
        # itself and every single-source reservoir -> a no-op there).
        "SELECT a.date, a.level_m + COALESCE(s.datum_offset_m, 0.0) AS level_m "
        "FROM altimetry_readings a "
        "JOIN insitu_stations s ON s.id=a.station_id "
        "WHERE a.reservoir_id=? AND s.fusion_role='assimilation'",
        conn, params=[res], parse_dates=["date"])
    if lv.empty:
        return None
    m = lv.set_index("date").level_m.resample("MS").mean().dropna()
    ver = cfg["hypsometry"].get("curve_version")
    if not ver:                     # altimetry exists but no fitted curve yet (e.g. VICTORIA)
        return None
    cur = pd.read_sql("SELECT level_m, volume_km3 FROM hypsometry_curve "
                      "WHERE reservoir_id=? AND version=? ORDER BY level_m",
                      conn, params=[res, ver])
    if cur.empty:
        return None
    vol = pd.Series(np.interp(m.values, cur.level_m, cur.volume_km3), index=m.index)
    return pd.DataFrame({"level_m": m, "volume_km3": vol})


def main():
    conn = sqlite3.connect(DB)
    cfg = yaml.safe_load(reservoirs_path().read_text())["reservoirs"]
    # NEVER blanket-delete reservoir_kinematics here: on a migrated live DB
    # that would wipe migration-added metadata (estimate_method, period_status,
    # uncertainties) for every month; the per-row upsert below refreshes only
    # the base columns. On a fresh rebuild the table is empty anyway. The lag
    # table carries no migrated metadata and is recomputed wholesale.
    conn.execute("DELETE FROM asset_propagation_lag")

    vols = {}
    for res, rc in cfg.items():
        df = monthly_volume(conn, res, rc)
        if df is None or df.empty:
            print(f"  {res}: no altimetry/curve -- skipped"); continue
        vols[res] = df.volume_km3
        cap = rc["hypsometry"]["gross_capacity_km3"]
        dead = rc["hypsometry"].get("dead_storage_km3") or 0.0
        rows = []
        prev_v, prev_t = None, None
        for t, r in df.iterrows():
            pf = calculate_percent_filled(r.volume_km3, cap, dead)
            nf = None
            if prev_v is not None:
                dt = (t - prev_t).total_seconds()
                nf = net_flow_cms(r.volume_km3 - prev_v, dt)
            rows.append((res, t.strftime("%Y-%m-%dT00:00:00"), round(float(r.level_m), 3),
                         round(float(r.volume_km3), 4), round(pf, 2),
                         round(nf, 1) if nf is not None else None,
                         None, None, "ALTIMETRY"))    # inflow/outflow NULL: underdetermined
            prev_v, prev_t = r.volume_km3, t
        # Upsert ONLY the base columns: INSERT OR REPLACE would delete each
        # monthly row and re-insert it with column defaults, silently wiping
        # migration-added metadata (period_status, estimate_method,
        # level_uncertainty_m, latest_observation_date, source_*) on a
        # migrated live DB when this documented standalone step is re-run.
        conn.executemany(
            "INSERT INTO reservoir_kinematics("
            "asset_id,timestamp,fused_elevation_masl,calculated_volume_km3,"
            "percent_filled,net_flow_cms,estimated_inflow_cms,"
            "estimated_outflow_cms,elevation_provenance) "
            "VALUES(?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(asset_id,timestamp) DO UPDATE SET "
            "fused_elevation_masl=excluded.fused_elevation_masl,"
            "calculated_volume_km3=excluded.calculated_volume_km3,"
            "percent_filled=excluded.percent_filled,"
            "net_flow_cms=excluded.net_flow_cms,"
            "estimated_inflow_cms=excluded.estimated_inflow_cms,"
            "estimated_outflow_cms=excluded.estimated_outflow_cms,"
            "elevation_provenance=excluded.elevation_provenance",
            rows,
        )
        print(f"  {res}: {len(rows)} monthly kinematics rows, "
              f"pf {df.volume_km3.min()/cap*100:.0f}-{df.volume_km3.max()/cap*100:.0f}%", flush=True)

    # propagation lag on modeled DAG edges
    now = pd.Timestamp.now("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    HOURS_PER_MONTH = 730.5
    for res, rc in cfg.items():
        rt = rc.get("routing") or {}
        dn = rt.get("downstream_asset_id")
        if not rt.get("modeled_downstream") or dn not in vols or res not in vols:
            continue
        lag_steps, r, n = compute_dynamic_lag(vols[res], vols[dn], max_lag_steps=3)
        if n == 0:
            print(f"  lag {res}->{dn}: insufficient overlap"); continue
        conn.execute("INSERT OR REPLACE INTO asset_propagation_lag VALUES(?,?,?,?,?,?,?,?)",
                     (res, dn, now, round(lag_steps * HOURS_PER_MONTH, 1), lag_steps, "month",
                      round(r, 3) if r == r else 0.0, int(n * 30)))
        print(f"  lag {res}->{dn}: {lag_steps} month(s) (~{lag_steps*HOURS_PER_MONTH:.0f} h), "
              f"r={r:.3f}, n={n} -- NOTE month-resolution, not sub-daily hydraulic delay "
              f"(nominal prior {rt.get('nominal_lag_hours')} h)", flush=True)

    conn.commit()
    conn.close()
    print("kinematics tables populated.")


if __name__ == "__main__":
    main()
