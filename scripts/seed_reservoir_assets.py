#!/usr/bin/env python
"""Seed the ACTIVE basin's assets, stations, and altimetry into the live DB.

The incremental-safe way to bring registry additions (or a brand-new basin
database) online WITHOUT the recovery rebuild:

  1. INSERT OR IGNORE reservoir_assets from the active registry
     (INWO_RESERVOIRS; geometry set when mod_spatialite is available).
  2. INSERT OR IGNORE insitu_stations from catalog/insitu_catalog.py for the
     active registry's assets.
  3. Seed the dataset_registry rows the observation tables reference
     (from config/datasets.yaml) when absent.
  4. Governed altimetry ingest (core.ingestion.altimetry_incremental
     .ingest_records) of every committed CSV that config/update_registry.yaml
     maps to an active-basin station -- byte-identical record identities to
     the daily DAHITI adapter, so later polls classify cleanly.

Everything is idempotent: rerunning against a seeded DB is a no-op. Values
are real observations from the committed CSVs; nothing is fabricated.

Usage:
  # Nile deployment (defaults)
  python scripts/seed_reservoir_assets.py
  # Rufiji deployment
  INWO_DB=data/inwo_rufiji.sqlite INWO_RESERVOIRS=config/reservoirs_rufiji.yaml \
      python scripts/seed_reservoir_assets.py
"""
from __future__ import annotations

import importlib.util
import json
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml
from shapely.geometry import Point, box

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.basin import db_path, reservoirs_path  # noqa: E402
from core.ingestion.altimetry_incremental import (  # noqa: E402
    AltimetryRecord,
    ingest_records,
    normalize_timestamp,
)

CATALOG_PATH = ROOT / "catalog" / "insitu_catalog.py"
UPDATE_REGISTRY = ROOT / "config" / "update_registry.yaml"
DATASETS_YAML = ROOT / "config" / "datasets.yaml"
# dataset_registry rows the seeded observation tables reference
SEED_DATASET_IDS = ("altimetry_water_level", "water_quality_s2", "water_area_s1")


def _git_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip() or "unknown"


def _load_catalog() -> list[dict]:
    spec = importlib.util.spec_from_file_location("insitu_catalog", CATALOG_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CATALOG


def _try_spatialite(conn: sqlite3.Connection) -> bool:
    try:
        conn.enable_load_extension(True)
        conn.load_extension("mod_spatialite")
        conn.enable_load_extension(False)
        return True
    except Exception:
        return False


def main() -> None:
    db = db_path()
    registry = reservoirs_path()
    if not db.exists():
        raise SystemExit(
            f"database not found: {db}\n"
            "initialise it first: INWO_DB=... python scripts/migrate_observatory_db.py"
        )
    cfg = yaml.safe_load(registry.read_text())["reservoirs"]
    commit = _git_commit()
    run_id = f"manual-seed-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    print(f"[seed] db={db} registry={registry} assets={sorted(cfg)}")

    conn = sqlite3.connect(db)
    spatial = _try_spatialite(conn)

    conn.execute(
        "INSERT OR IGNORE INTO daily_update_run(daily_run_id,started_at,completed_at,"
        "status,mode,code_commit,configuration_hash,host,scheduler,datasets_checked,"
        "datasets_updated,records_inserted) VALUES(?,datetime('now'),datetime('now'),"
        "'SUCCESS','manual',?,?,?,?,1,1,0)",
        (run_id, commit, f"seed:{registry.name}", "localhost", "manual"))
    # INSERT OR IGNORE swallows constraint violations SILENTLY -- exactly how
    # the 2026-08-30..11-07 incident happened (status='completed' failed the
    # status CHECK, the ledger row never landed, and every seeded observation
    # row then referenced a missing daily_run_id, failing the nightly
    # foreign_key_check). Verify the parent row actually landed before anything
    # references run_id.
    if conn.execute("SELECT 1 FROM daily_update_run WHERE daily_run_id=?",
                    (run_id,)).fetchone() is None:
        raise SystemExit(
            f"[seed] daily_update_run ledger row for {run_id!r} did not land "
            "(a constraint was silently ignored); refusing to seed orphans")

    # ---- dataset_registry rows the observation tables reference ----------
    datasets = yaml.safe_load(DATASETS_YAML.read_text())
    datasets = datasets.get("datasets", datasets)
    for did in SEED_DATASET_IDS:
        entry = datasets.get(did)
        if not entry:
            continue
        conn.execute(
            "INSERT OR IGNORE INTO dataset_registry(dataset_id,title,provider,variable,"
            "unit,source_class,native_support,temporal_res,is_anomaly,storage_kind,"
            "license,notes) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (did, entry.get("title"), entry.get("provider"), entry.get("variable"),
             entry.get("unit"), entry.get("source_class"), entry.get("native_support"),
             entry.get("temporal_res"), entry.get("is_anomaly", 0),
             entry.get("storage_kind"), entry.get("license"), entry.get("notes")))

    # ---- reservoir assets -------------------------------------------------
    for rid, r in cfg.items():
        h = dict(r.get("hypsometry") or {})
        fsl, dead = h.pop("fsl_m", None), h.pop("dead_m", None)
        cur = conn.execute(
            "INSERT OR IGNORE INTO reservoir_assets(id,name,country,fsl_m,dead_m,"
            "hypsometry_json,thresholds_json,geom_wkt) VALUES(?,?,?,?,?,?,?,?)",
            (rid, r.get("display_name"), r.get("country"), fsl, dead,
             json.dumps(h), json.dumps(r.get("quality") or {}), box(*r["bbox"]).wkt))
        if cur.rowcount:
            print(f"[seed] asset {rid}")
    if spatial:
        conn.execute("UPDATE reservoir_assets SET geom=GeomFromText(geom_wkt,4326) "
                     "WHERE geom IS NULL AND geom_wkt IS NOT NULL")

    # ---- stations (active-basin subset of the shared catalog) -------------
    for entry in _load_catalog():
        if entry.get("reservoir") not in cfg:
            continue
        loc, dat = entry.get("location", {}), entry.get("datum", {})
        acc = entry.get("source", {}).get("access", {})
        lat, lon = loc.get("lat"), loc.get("lon")
        cur = conn.execute(
            "INSERT OR IGNORE INTO insitu_stations(id,reservoir_id,station_class,"
            "station_type,lat,lon,vertical_ref,datum_offset_m,provider,endpoint,"
            "license,status,fusion_role,source_json,geom_wkt) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (entry["id"], entry["reservoir"], entry["class"], entry["type"], lat, lon,
             dat.get("vertical_ref"), dat.get("offset_to_reservoir_datum_m"),
             entry["source"].get("provider"), acc.get("endpoint"), acc.get("license"),
             entry["status"], entry.get("binding", {}).get("role"),
             json.dumps(entry["source"]),
             (Point(lon, lat).wkt if lat is not None and lon is not None else None)))
        if cur.rowcount:
            print(f"[seed] station {entry['id']}")
    if spatial:
        conn.execute("UPDATE insitu_stations SET geom=GeomFromText(geom_wkt,4326) "
                     "WHERE geom IS NULL AND geom_wkt IS NOT NULL")

    # ---- governed altimetry ingest from committed CSVs --------------------
    update_registry = yaml.safe_load(UPDATE_REGISTRY.read_text())
    dahiti = (update_registry.get("datasets") or update_registry)["dahiti_altimetry"]
    for station in dahiti.get("stations") or ():
        rid = station["reservoir_id"]
        if rid not in cfg:
            continue
        path = ROOT / station["source_file"]
        if not path.exists():
            print(f"[seed] SKIP {station['station_id']}: {path} missing")
            continue
        frame = pd.read_csv(path)
        records = []
        for raw in frame.to_dict("records"):
            date = normalize_timestamp(raw["date"])
            uncertainty = raw.get("uncertainty_m")
            uncertainty = None if pd.isna(uncertainty) else float(uncertainty)
            records.append(AltimetryRecord(
                station_id=station["station_id"], reservoir_id=rid,
                observation_date=date, level_m=float(raw["level_m"]),
                uncertainty_m=uncertainty, provider=dahiti.get("provider", "DAHITI"),
                provider_record_id=f"{station['station_id']}:{date}",
                provider_version=dahiti.get("version", "api-v2")))
        result = ingest_records(conn, records, daily_run_id=run_id, git_commit=commit)
        print(f"[seed] altimetry {station['station_id']}: "
              f"+{result['inserted']} revised {result['revised']} "
              f"unchanged {result['unchanged']}")

    conn.commit()
    conn.close()
    print("[seed] done")


if __name__ == "__main__":
    main()
