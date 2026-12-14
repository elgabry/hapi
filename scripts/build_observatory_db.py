#!/usr/bin/env python
"""Build the INWO observatory database: one spatial store for everything.

Consolidates, into a single SpatiaLite file (data/inwo_observatory.sqlite):
  - reservoir_assets   : AOIs with real geometry + hypsometry/threshold params
  - insitu_stations    : gauges / virtual stations from catalog/insitu_catalog.py
  - altimetry_readings : every pulled level series (Nasser x2, GERD, Roseires, Merowe)
  - jrc_area           : JRC monthly surface-area series
  - hypsometry_curve   : the derived Nasser level-area-volume curve (versioned)
  - provenance         : source, fetch time, git commit, checksum per dataset

Also exports the spatial layers to shapefile + GeoJSON under data/gis/ so the
assets are usable directly in QGIS/ArcGIS.

Geometry is stored with mod_spatialite when available (real SpatiaLite geometry
+ spatial index); it always also keeps a WKT column so the DB is readable with
plain sqlite3. All data is real/observational -- nothing synthetic is inserted.
"""
import argparse
import hashlib
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml
from shapely.geometry import Point, box, mapping
import geopandas as gpd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.analytics import grace_regional_store as RS   # GRACE regional CSV re-ingest
from core.analytics import grace_podaac_regional as PR   # PO.DAAC regional CSV re-ingest
from core.ingestion import grace_podaac as PDAAC          # PO.DAAC product identities
from core.ingestion import grace_podaac_store as PS       # PO.DAAC raster/manifest re-link
from core.ingestion import climate_store as CS            # hydroclimate CSV re-ingest (ERA5-Land)
from core.ingestion import wst_store as WS                 # observed WST CSV re-ingest (Landsat C2 L2 ST)
from core.analytics import evaporation_store as EVS         # Penman evaporation baseline CSV re-ingest

DB = ROOT / "data" / "inwo_observatory.sqlite"
GIS = ROOT / "data" / "gis"
ALT = ROOT / "data" / "altimetry"
CAL = ROOT / "calibration" / "nasser"
CATALOG = ROOT / "catalog" / "insitu_catalog.py"

# --- reservoirs: loaded from reservoirs.yaml (single source of truth) -------
def load_reservoirs():
    cfg = yaml.safe_load((ROOT / "reservoirs.yaml").read_text())["reservoirs"]
    out = []
    for rid, r in cfg.items():
        h = dict(r.get("hypsometry") or {})       # curve_version, gross_capacity_km3, a/b/datum, ...
        fsl, dead = h.pop("fsl_m", None), h.pop("dead_m", None)
        out.append(dict(id=rid, name=r.get("display_name"), country=r.get("country"),
                        geom=box(*r["bbox"]),      # AOI rectangle from the yaml bbox
                        fsl_m=fsl, dead_m=dead, hypsometry=h,
                        thresholds=r.get("quality") or {}))
    return out


RESERVOIRS = load_reservoirs()

# --- controlled source_class vocabulary + dataset registry (config-driven) ---
CONFIG = ROOT / "config"

# The six values MUST match the CHECK() constraints in the DDL below.
SOURCE_CLASSES = (
    "OBSERVATION", "SATELLITE_RETRIEVAL", "REANALYSIS",
    "MODEL", "ASSIMILATED_MODEL", "DERIVED",
)


def load_source_classes(path=None):
    """Load + validate the controlled source_class vocabulary.

    Returns the ordered list of valid source_class names. Raises ValueError if
    the config contains a class outside the six-value controlled vocabulary.
    """
    path = Path(path) if path else CONFIG / "source_class.yaml"
    cfg = yaml.safe_load(path.read_text())
    names = list((cfg.get("source_class") or {}).keys())
    unknown = [n for n in names if n not in SOURCE_CLASSES]
    if unknown:
        raise ValueError(f"source_class.yaml has unknown class(es): {unknown}; "
                         f"allowed: {list(SOURCE_CLASSES)}")
    return names


def load_datasets(path=None):
    """Load + validate config/datasets.yaml (dataset_registry seed).

    Every dataset's source_class must be in the controlled vocabulary, else
    ValueError (integrity guard -- no ad-hoc classifications reach the DB).
    """
    path = Path(path) if path else CONFIG / "datasets.yaml"
    cfg = yaml.safe_load(path.read_text())
    datasets = cfg.get("datasets") or {}
    for did, d in datasets.items():
        sc = d.get("source_class")
        if sc not in SOURCE_CLASSES:
            raise ValueError(f"datasets.yaml[{did}].source_class={sc!r} not in "
                             f"controlled vocabulary {list(SOURCE_CLASSES)}")
    return datasets

# altimetry series -> owning station id (matches catalog)
ALTI_FILES = {
    "hydroweb_nasser.csv": ("nasser_alti_hydroweb_lnasser", "NASSER_NUBIA", "Hydroweb"),
    "dahiti_nasser_210.csv": ("nasser_alti_dahiti_210", "NASSER_NUBIA", "DAHITI"),
    "dahiti_gerd_27208.csv": ("gerd_alti_dahiti_27208", "GERD", "DAHITI"),
    "dahiti_roseires_216.csv": ("roseires_alti_dahiti_216", "ROSEIRES", "DAHITI"),
    "dahiti_merowe_pool_vs23350.csv": ("merowe_alti_dahiti_vs23350", "MEROWE", "DAHITI"),
}


GT = ROOT / "data" / "ground_truth"

# data_nile series -> (kind, waterbody, reservoir_id)
GT_SERIES = {
    "L_nasser.txt": ("lake", "Lake Nasser", "NASSER_NUBIA"),
    "L_roseires.txt": ("lake", "Roseires Reservoir", "ROSEIRES"),
    "L_tana.txt": ("lake", "Lake Tana", None),
    "R_NILE_BLUE-NILE_KM3863.csv": ("river", "Blue Nile @KM3863", None),
    "R_NILE_BLUE-NILE_KM4047.csv": ("river", "Blue Nile @KM4047", None),
    "R_NILE_NILE_KM1048.csv": ("river", "Nile @KM1048", None),
    "R_NILE_WHITE-NILE_KM3926.csv": ("river", "White Nile @KM3926", None),
}


def parse_hydroweb_lake(path):
    """Hydroweb lake .txt: ';'-delimited decimal_yr;date;time;height;unc;..."""
    out = []
    for ln in Path(path).read_text(errors="ignore").splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#") or ln.startswith("lake="):
            continue
        p = [x.strip() for x in ln.split(";")]
        if len(p) < 5:
            continue
        try:
            dt = pd.to_datetime(p[1] + " " + p[2], format="%Y/%m/%d %H:%M")
            out.append((dt, float(p[3]), float(p[4])))
        except Exception:
            continue
    return out


def parse_hydroweb_river(path):
    """Hydroweb river .csv: '#'-comment header, then 'date time height unc [: ...]'."""
    out = []
    for ln in Path(path).read_text(errors="ignore").splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        head = ln.split(" : ")[0].split()   # extra fields (when present) follow ' : '
        if len(head) < 4:
            continue
        try:
            dt = pd.to_datetime(head[0] + " " + head[1])
            out.append((dt, float(head[2]), float(head[3])))
        except Exception:
            continue
    return out


def load_catalog():
    import importlib.util
    spec = importlib.util.spec_from_file_location("insitu_catalog", CATALOG)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.CATALOG


def sha256(path):
    """Full sha256 hex digest of a file (64 chars), or None if absent.

    Historically this truncated to 16 chars; it now returns the FULL digest so
    dataset_lineage.checksum (and provenance.checksum) carry a real, verifiable
    hash. This changes the (informational) provenance.checksum values on
    rebuild -- accepted and intended.
    """
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if Path(path).exists() else None


def connect_spatial(path):
    conn = sqlite3.connect(str(path))
    spatial = False
    try:
        conn.enable_load_extension(True)
        conn.load_extension("mod_spatialite")
        conn.execute("SELECT InitSpatialMetaData(1);")
        spatial = True
    except Exception as e:
        print("  (mod_spatialite unavailable -> WKT-only geometry):", str(e)[:60])
    return conn, spatial


def add_geom(conn, spatial, table, gtype):
    if spatial:
        conn.execute(f"SELECT AddGeometryColumn('{table}','geom',4326,'{gtype}',2);")
        conn.execute(f"SELECT CreateSpatialIndex('{table}','geom');")


def set_geom(spatial, wkt):
    return (f"GeomFromText('{wkt}',4326)" if spatial else "NULL")


def main(force_rebuild: bool = False):
    DB.parent.mkdir(parents=True, exist_ok=True)
    GIS.mkdir(parents=True, exist_ok=True)
    if DB.exists():
        if not force_rebuild:
            raise SystemExit(
                f"{DB} already exists. Routine upgrades use "
                "scripts/migrate_observatory_db.py; pass --force-rebuild only "
                "for an explicit recovery rebuild."
            )
        DB.unlink()
    conn, spatial = connect_spatial(DB)
    c = conn.cursor()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()

    # ---- schema -----------------------------------------------------------
    c.executescript("""
    CREATE TABLE schema_migrations(
      version INTEGER PRIMARY KEY,
      name TEXT NOT NULL,
      applied_at TEXT NOT NULL);
    CREATE TABLE reservoir_assets(
      id TEXT PRIMARY KEY, name TEXT, country TEXT, fsl_m REAL, dead_m REAL,
      hypsometry_json TEXT, thresholds_json TEXT, geom_wkt TEXT);
    CREATE TABLE insitu_stations(
      id TEXT PRIMARY KEY, reservoir_id TEXT, station_class TEXT, station_type TEXT,
      lat REAL, lon REAL, vertical_ref TEXT, datum_offset_m REAL, provider TEXT,
      endpoint TEXT, license TEXT, status TEXT, fusion_role TEXT, source_json TEXT,
      geom_wkt TEXT,
      FOREIGN KEY(reservoir_id) REFERENCES reservoir_assets(id));
    CREATE TABLE altimetry_readings(
      station_id TEXT, reservoir_id TEXT, date TEXT, level_m REAL, uncertainty_m REAL,
      source TEXT,
      PRIMARY KEY(station_id,date),
      FOREIGN KEY(station_id) REFERENCES insitu_stations(id));
    CREATE TABLE jrc_area(
      reservoir_id TEXT, date TEXT, area_km2 REAL, valid_km2 REAL, coverage REAL,
      PRIMARY KEY(reservoir_id,date));
    CREATE TABLE hypsometry_curve(
      reservoir_id TEXT, version TEXT, level_m REAL, area_km2 REAL, volume_km3 REAL,
      n_obs INTEGER, PRIMARY KEY(reservoir_id,version,level_m));
    CREATE TABLE seismicity(
      catalog TEXT, event_id TEXT, date TEXT, lat REAL, lon REAL, depth_km REAL,
      magnitude REAL, mag_type TEXT, qc_ok INTEGER, geom_wkt TEXT,
      PRIMARY KEY(catalog,event_id));
    CREATE TABLE ground_truth_altimetry(
      series TEXT, kind TEXT, waterbody TEXT, reservoir_id TEXT, date TEXT,
      level_m REAL, uncertainty_m REAL, source TEXT,
      PRIMARY KEY(series,date));
    CREATE TABLE water_quality(
      reservoir_id TEXT, date TEXT, n_scenes INTEGER, water_km2 REAL,
      ndci_mean REAL, ndci_p90 REAL, fai_mean REAL, red_mean REAL,
      bloom_km2 REAL, bloom_frac REAL, bloom_scr_frac REAL, turbid_frac REAL,
      max_local_bloom_density REAL, hotspot_area_km2 REAL,
      hotspot_lon REAL, hotspot_lat REAL,
      source TEXT, PRIMARY KEY(reservoir_id,date));
    CREATE TABLE water_quality_hotspot(
      reservoir_id TEXT NOT NULL, date TEXT NOT NULL, hotspot_rank INTEGER NOT NULL,
      longitude REAL NOT NULL, latitude REAL NOT NULL,
      local_score REAL NOT NULL, area_km2 REAL NOT NULL,
      PRIMARY KEY(reservoir_id,date,hotspot_rank),
      FOREIGN KEY(reservoir_id,date) REFERENCES water_quality(reservoir_id,date));
    CREATE TABLE water_area_sar(
      reservoir_id TEXT, date TEXT, n_scenes INTEGER, water_km2 REAL,
      vv_threshold_db REAL, vv_threshold_method TEXT, vv_otsu_quality REAL,
      vh_threshold_db REAL, vh_threshold_method TEXT, vh_otsu_quality REAL,
      source TEXT, PRIMARY KEY(reservoir_id,date));
    -- ===================================================================
    -- Penman open-water evaporation ENGINEERING BASELINE (INWO-M3-EVAP-BASELINE).
    -- DERIVED product (ERA5-Land forcing x dynamic water area). This is NOT the
    -- production scientific default -- heat_storage_status is 'unavailable' and
    -- every row carries NO_HEAT_STORAGE_FALLBACK + WST_MISSING. Re-ingested
    -- no-network from a committed CSV under data/evaporation/ by this script.
    -- ===================================================================
    CREATE TABLE reservoir_evaporation(
      reservoir_id                 TEXT NOT NULL,
      month                        TEXT NOT NULL,     -- 'YYYY-MM'
      date                         TEXT NOT NULL,     -- 'YYYY-MM-01'
      evaporation_depth_mm         REAL NOT NULL,     -- mm/month (always computed w/ forcing)
      evaporation_volume_m3        REAL,              -- NULL when water area missing (never fabricated)
      evaporation_method           TEXT NOT NULL,     -- PENMAN_OPEN_WATER_NO_HEAT_STORAGE_V1
      heat_storage_flux_w_m2       REAL,              -- NULL (G=0, no flux modelled)
      heat_storage_status          TEXT NOT NULL      -- 'unavailable'
          CHECK (heat_storage_status IN ('unavailable','modelled')),
      net_radiation_w_m2           REAL NOT NULL,
      aerodynamic_component_mm     REAL NOT NULL,
      energy_component_mm          REAL NOT NULL,
      water_surface_temperature_c  REAL,              -- NULL (WST substituted by air temp)
      wst_source                   TEXT NOT NULL,     -- 'air_temp_substitution'
      wst_valid_fraction           REAL,              -- NULL (no WST scenes used)
      water_area_m2                REAL,              -- NULL when area missing
      atmospheric_source           TEXT NOT NULL,     -- 'era5_land_monthly'
      source_class                 TEXT NOT NULL      -- 'DERIVED'
          CHECK (source_class IN ('OBSERVATION','SATELLITE_RETRIEVAL','REANALYSIS','MODEL','ASSIMILATED_MODEL','DERIVED')),
      uncertainty_mm               REAL,              -- NULL (not propagated in baseline, never 0)
      uncertainty_volume_m3        REAL,              -- NULL
      quality_flags                TEXT NOT NULL,     -- JSON list of flags
      time_start                   TEXT NOT NULL,     -- ISO month start
      time_end                     TEXT NOT NULL,     -- ISO month end
      processing_version           TEXT NOT NULL,
      ingestion_run_id             TEXT,
      lineage_id                   INTEGER,
      PRIMARY KEY(reservoir_id, month),
      FOREIGN KEY(lineage_id) REFERENCES dataset_lineage(lineage_id));
    CREATE INDEX ix_evaporation_reservoir ON reservoir_evaporation(reservoir_id, date);
    CREATE INDEX ix_evaporation_method ON reservoir_evaporation(evaporation_method, source_class);
    CREATE TABLE asset_propagation_lag(
      upstream_asset_id TEXT NOT NULL, downstream_asset_id TEXT NOT NULL,
      calculated_at TEXT NOT NULL, lag_hours REAL NOT NULL,
      lag_steps INTEGER, step_unit TEXT,
      correlation_coefficient REAL NOT NULL, window_days_analyzed INTEGER NOT NULL,
      PRIMARY KEY(upstream_asset_id, downstream_asset_id, calculated_at));
    CREATE TABLE reservoir_kinematics(
      asset_id TEXT NOT NULL, timestamp TEXT NOT NULL,
      fused_elevation_masl REAL NOT NULL, calculated_volume_km3 REAL NOT NULL,
      percent_filled REAL NOT NULL, net_flow_cms REAL,
      estimated_inflow_cms REAL, estimated_outflow_cms REAL,
      elevation_provenance TEXT NOT NULL,
      PRIMARY KEY(asset_id, timestamp));
    CREATE INDEX idx_kinematics_asset_time ON reservoir_kinematics(asset_id, timestamp DESC);
    CREATE TABLE provenance(
      dataset TEXT, source TEXT, n_rows INTEGER, span_start TEXT, span_end TEXT,
      fetched_or_built TEXT, git_commit TEXT, checksum TEXT, notes TEXT);

    -- ===================================================================
    -- Milestone-0 provenance/lineage foundation (INWO-FOUND-001)
    -- Additive + non-breaking: the flat `provenance` log above is UNCHANGED
    -- and still written by every ingest path. These tables are the richer,
    -- authoritative lineage layer every future GRACE/hydroclimate product
    -- depends on. SQLite has no ENUM: controlled vocabularies are enforced
    -- with CHECK(... IN (...)). Index names use ix_/ux_ (NOT idx_) so
    -- dump_schema.py keeps them in the tracked schema.
    -- ===================================================================

    -- Logical catalogue of products (stable across versions); seeded from
    -- config/datasets.yaml (mirrors reservoirs.yaml as source-of-truth).
    CREATE TABLE dataset_registry(
      dataset_id        TEXT PRIMARY KEY,
      title             TEXT NOT NULL,
      provider          TEXT NOT NULL,
      variable          TEXT NOT NULL,
      unit              TEXT NOT NULL,
      source_class      TEXT NOT NULL
          CHECK (source_class IN ('OBSERVATION','SATELLITE_RETRIEVAL','REANALYSIS','MODEL','ASSIMILATED_MODEL','DERIVED')),
      native_support    TEXT NOT NULL,
      temporal_res      TEXT NOT NULL,
      is_anomaly        INTEGER NOT NULL DEFAULT 0,
      requires_baseline INTEGER NOT NULL DEFAULT 0,
      storage_kind      TEXT NOT NULL
          CHECK (storage_kind IN ('tabular','raster','both')),
      derived_from      TEXT,
      license           TEXT,
      config_ref        TEXT,
      notes             TEXT);

    -- Idempotent, restartable, version-aware ingestion runs.
    CREATE TABLE ingestion_run(
      run_id             TEXT PRIMARY KEY,
      dataset_id         TEXT NOT NULL,
      dataset_version    TEXT NOT NULL,
      processing_version TEXT NOT NULL,
      param_hash         TEXT NOT NULL,
      status             TEXT NOT NULL
          CHECK (status IN ('pending','running','completed','failed','partial')),
      attempt            INTEGER NOT NULL DEFAULT 1,
      started_at         TEXT,
      finished_at        TEXT,
      git_commit         TEXT NOT NULL,
      n_expected         INTEGER,
      n_written          INTEGER,
      cursor             TEXT,
      error              TEXT,
      FOREIGN KEY(dataset_id) REFERENCES dataset_registry(dataset_id));
    CREATE UNIQUE INDEX ux_run_idempotent ON ingestion_run(dataset_id, dataset_version, param_hash);

    -- Authoritative per-release provenance record (a lineage row = one
    -- (dataset_version x ingestion_run) fact).
    CREATE TABLE dataset_lineage(
      lineage_id         INTEGER PRIMARY KEY,
      dataset_id         TEXT NOT NULL,
      dataset_version    TEXT NOT NULL,
      provider           TEXT NOT NULL,
      variable           TEXT NOT NULL,
      unit               TEXT NOT NULL,
      time_start         TEXT NOT NULL,
      time_end           TEXT NOT NULL,
      spatial_support    TEXT NOT NULL,
      source_class       TEXT NOT NULL
          CHECK (source_class IN ('OBSERVATION','SATELLITE_RETRIEVAL','REANALYSIS','MODEL','ASSIMILATED_MODEL','DERIVED')),
      processing_method  TEXT NOT NULL,
      processing_version TEXT NOT NULL,
      baseline_period    TEXT,
      quality_flags      TEXT,
      coverage           REAL NOT NULL,
      uncertainty        TEXT,
      revision_state     TEXT NOT NULL DEFAULT 'final'
          CHECK (revision_state IN ('preliminary','final','superseded','withdrawn')),
      ingestion_run_id   TEXT NOT NULL,
      checksum           TEXT NOT NULL,
      git_commit         TEXT NOT NULL,
      superseded_by      INTEGER,
      created_at         TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),
      FOREIGN KEY(dataset_id)       REFERENCES dataset_registry(dataset_id),
      FOREIGN KEY(ingestion_run_id) REFERENCES ingestion_run(run_id),
      FOREIGN KEY(superseded_by)    REFERENCES dataset_lineage(lineage_id));
    CREATE INDEX ix_lineage_dataset ON dataset_lineage(dataset_id, dataset_version);
    CREATE INDEX ix_lineage_active  ON dataset_lineage(dataset_id, revision_state);

    -- First-class audit log for supersede-never-overwrite revisions.
    CREATE TABLE revision_event(
      revision_id             INTEGER PRIMARY KEY,
      dataset_id              TEXT NOT NULL,
      old_lineage_id          INTEGER NOT NULL,
      new_lineage_id          INTEGER NOT NULL,
      reason_code             TEXT NOT NULL
          CHECK (reason_code IN ('provider_reprocessing','processing_version_bump','baseline_change','bugfix','gap_backfill')),
      source_version_from     TEXT,
      source_version_to       TEXT,
      processing_version_from TEXT,
      processing_version_to   TEXT,
      summary                 TEXT NOT NULL,
      changed_at              TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),
      git_commit              TEXT NOT NULL,
      FOREIGN KEY(dataset_id)     REFERENCES dataset_registry(dataset_id),
      FOREIGN KEY(old_lineage_id) REFERENCES dataset_lineage(lineage_id),
      FOREIGN KEY(new_lineage_id) REFERENCES dataset_lineage(lineage_id));
    CREATE INDEX ix_revision_dataset ON revision_event(dataset_id);

    -- Explicit no-data / coverage gaps (absence is a first-class value; never 0).
    CREATE TABLE data_gap(
      dataset_id   TEXT NOT NULL,
      period_start TEXT NOT NULL,
      period_end   TEXT NOT NULL,
      reason       TEXT NOT NULL,
      lineage_id   INTEGER,
      PRIMARY KEY(dataset_id, period_start, period_end),
      FOREIGN KEY(dataset_id) REFERENCES dataset_registry(dataset_id),
      FOREIGN KEY(lineage_id) REFERENCES dataset_lineage(lineage_id));

    -- References-only store for persisted rasters (COG + STAC-lite). No BLOBs.
    -- Table only (M0): raster ingestion is a later milestone. spatial_support
    -- (effective) is kept SEPARATE from display_grid_deg so display resolution
    -- can never masquerade as physical resolution.
    CREATE TABLE raster_asset(
      asset_id         TEXT PRIMARY KEY,
      dataset_id       TEXT NOT NULL,
      dataset_version  TEXT NOT NULL,
      variable         TEXT NOT NULL,
      datetime         TEXT NOT NULL,
      href             TEXT NOT NULL,
      media_type       TEXT NOT NULL,
      spatial_support  TEXT NOT NULL,
      display_grid_deg REAL,
      stac_item_href   TEXT NOT NULL,
      lineage_id       INTEGER NOT NULL,
      checksum         TEXT NOT NULL,
      revision_state   TEXT NOT NULL DEFAULT 'final'
          CHECK (revision_state IN ('preliminary','final','superseded','withdrawn')),
      FOREIGN KEY(dataset_id) REFERENCES dataset_registry(dataset_id),
      FOREIGN KEY(lineage_id) REFERENCES dataset_lineage(lineage_id));
    CREATE INDEX ix_raster_dataset ON raster_asset(dataset_id, dataset_version, variable);

    -- ===================================================================
    -- GRACE regional aggregation (INWO-GRACE-003)
    -- Per-region monthly area-weighted-mean TWSA + derived metrics, reduced
    -- from the SAME grace_twsa source over the basin/major-subbasin masks
    -- (config/grace_regions.yaml). Basin + subbasins ONLY, never per-reservoir.
    -- source_class discipline (binding):
    --   grace_regional      = SATELLITE_RETRIEVAL  (spatial aggregate of a
    --                          retrieval; same variable/unit as grace_twsa)
    --   grace_regional_metric = DERIVED            (trend/anomaly/12mo/percentile;
    --                          derived_from=['grace_twsa'])
    -- Absence is first-class: a region-month with no GRACE observation has NO
    -- row here (see data_gap). coverage/uncertainty are honest (NULL if
    -- unknown, never 0). spatial_support stays 'mascon' (a spatial mean does
    -- NOT sharpen resolution). Index names use ix_ so dump_schema keeps them.
    -- ===================================================================
    CREATE TABLE grace_regional(
      region_id        TEXT NOT NULL,
      dataset_version  TEXT NOT NULL,
      date             TEXT NOT NULL,       -- 'YYYY-MM-01' (calendar-month key)
      month            TEXT NOT NULL,       -- 'YYYY-MM'
      twsa_cm          REAL NOT NULL,       -- area-weighted mean, re-baselined
      uncertainty_cm   REAL,                -- provider formal error (NULL if none)
      coverage         REAL NOT NULL,       -- valid in-region weight fraction
      spatial_support  TEXT NOT NULL,       -- 'mascon' (effective, NOT display)
      source_class     TEXT NOT NULL
          CHECK (source_class IN ('OBSERVATION','SATELLITE_RETRIEVAL','REANALYSIS','MODEL','ASSIMILATED_MODEL','DERIVED')),
      baseline_period  TEXT NOT NULL,       -- anomaly reference window
      effective_support_note TEXT,          -- resolution caveat when region ~ mascon
      lineage_id       INTEGER,
      PRIMARY KEY(region_id, dataset_version, month),
      FOREIGN KEY(lineage_id) REFERENCES dataset_lineage(lineage_id));
    CREATE INDEX ix_grace_regional_region ON grace_regional(region_id, date);

    -- Derived scalar metrics per region over the record (one row per metric).
    CREATE TABLE grace_regional_metric(
      region_id        TEXT NOT NULL,
      dataset_version  TEXT NOT NULL,
      metric           TEXT NOT NULL,       -- trend_cm_per_yr / seasonal_anomaly_latest_cm / change_12mo_cm / percentile_latest
      value            REAL NOT NULL,
      uncertainty      REAL,                -- 1-sigma where defined (NULL otherwise, never 0)
      unit             TEXT NOT NULL,
      as_of_month      TEXT,                -- latest month the metric is computed at
      n_obs            INTEGER,             -- observed months feeding the metric
      context_json     TEXT,               -- r2 / climatology_n / from_month, etc.
      source_class     TEXT NOT NULL
          CHECK (source_class IN ('OBSERVATION','SATELLITE_RETRIEVAL','REANALYSIS','MODEL','ASSIMILATED_MODEL','DERIVED')),
      derived_from     TEXT NOT NULL,       -- JSON: ['grace_twsa']
      lineage_id       INTEGER,
      PRIMARY KEY(region_id, dataset_version, metric),
      FOREIGN KEY(lineage_id) REFERENCES dataset_lineage(lineage_id));
    CREATE INDEX ix_grace_regional_metric_region ON grace_regional_metric(region_id, metric);

    -- ===================================================================
    -- PO.DAAC GRACE mascon source (INWO-GRACE-RASTER-001a)
    -- Authoritative DIRECT PO.DAAC record (2002-04..2026-05) for BOTH the
    -- CRI-PRIMARY and standard-comparison JPL RL06.3Mv04 mascon products. The
    -- GEE mirror (grace_twsa) is a legacy fallback and stalls at 2024-09.
    -- Every row self-identifies its product (internal id +
    -- coastline_resolution_improvement flag) so switching products is never
    -- ambiguous. display_grid_degrees (0.5) and effective_support_degrees (~3)
    -- are DISTINCT: CRI is a coastal LEAKAGE correction, NOT downscaling.
    -- ===================================================================

    -- One row per ingested source snapshot (the verified local NetCDF granule).
    CREATE TABLE grace_source_snapshot(
      internal_product_id TEXT NOT NULL,       -- grace_jpl_rl063m04_cri / _standard
      collection_id       TEXT NOT NULL,       -- PO.DAAC ShortName
      coastline_resolution_improvement INTEGER NOT NULL,  -- 1=CRI, 0=standard
      is_primary          INTEGER NOT NULL,     -- 1 => CRI (default product)
      filename            TEXT NOT NULL,        -- source granule filename
      sha256              TEXT NOT NULL,        -- verified checksum of the granule
      size_bytes          INTEGER NOT NULL,
      source_archive      TEXT NOT NULL,        -- 'PO.DAAC'
      product_version     TEXT NOT NULL,        -- NetCDF product_version (v3.0)
      processing_version  TEXT NOT NULL,        -- RL06.3Mv04
      baseline_period     TEXT NOT NULL,        -- 2004-01/2009-12 (from time_mean_removed)
      baseline_attr       TEXT NOT NULL,        -- verbatim NetCDF time_mean_removed
      unit                TEXT NOT NULL,        -- cm_ewh
      source_class        TEXT NOT NULL
          CHECK (source_class IN ('OBSERVATION','SATELLITE_RETRIEVAL','REANALYSIS','MODEL','ASSIMILATED_MODEL','DERIVED')),
      first_month         TEXT NOT NULL,        -- earliest observed month FROM THE FILE
      last_month          TEXT NOT NULL,        -- latest observed month FROM THE FILE (never today's date)
      n_observed          INTEGER NOT NULL,
      n_missing           INTEGER NOT NULL,
      has_uncertainty     INTEGER NOT NULL,
      has_mascon_id       INTEGER NOT NULL,
      superseded_sha256   TEXT,                 -- prior granule checksum if provider reprocessed
      ingested_at         TEXT NOT NULL,
      git_commit          TEXT NOT NULL,
      lineage_id          INTEGER,
      PRIMARY KEY(internal_product_id, sha256),
      FOREIGN KEY(lineage_id) REFERENCES dataset_lineage(lineage_id));
    CREATE INDEX ix_grace_snapshot_product ON grace_source_snapshot(internal_product_id);

    -- Observed / missing month availability per product (absence is first-class).
    CREATE TABLE grace_month_availability(
      internal_product_id TEXT NOT NULL,
      month               TEXT NOT NULL,        -- 'YYYY-MM'
      status              TEXT NOT NULL
          CHECK (status IN ('observed','missing')),
      reason              TEXT,                 -- gap reason when missing (NULL if observed)
      has_raster          INTEGER NOT NULL DEFAULT 0,  -- 1 if a COG exists for this month
      PRIMARY KEY(internal_product_id, month));
    CREATE INDEX ix_grace_avail_product ON grace_month_availability(internal_product_id, status);

    -- Real mascon geometry + authoritative source IDs (NOT arbitrary squares).
    -- One row per mascon overlapping the Nile clip, per product (CRI vs standard
    -- share the same mascon tessellation but are stored independently/traceably).
    CREATE TABLE grace_mascon(
      internal_product_id TEXT NOT NULL,
      mascon_id           INTEGER NOT NULL,     -- authoritative source mascon_ID
      lon_min             REAL NOT NULL,        -- native cell-edge bounds (EPSG:4326)
      lat_min             REAL NOT NULL,
      lon_max             REAL NOT NULL,
      lat_max             REAL NOT NULL,
      n_cells             INTEGER NOT NULL,     -- native 0.5deg cells with this id in-clip
      area_km2            REAL NOT NULL,        -- clipped mascon area (in-basin footprint)
      effective_support_degrees REAL NOT NULL,  -- ~3.0 (DISTINCT from display 0.5)
      display_grid_degrees REAL NOT NULL,       -- 0.5
      geometry_geojson    TEXT NOT NULL,        -- dissolved cell-union polygon (native cells)
      lineage_id          INTEGER,
      PRIMARY KEY(internal_product_id, mascon_id),
      FOREIGN KEY(lineage_id) REFERENCES dataset_lineage(lineage_id));
    CREATE INDEX ix_grace_mascon_product ON grace_mascon(internal_product_id);

    -- Per-mascon monthly TWSA time series (native mascon support; no infill).
    CREATE TABLE grace_mascon_monthly(
      internal_product_id TEXT NOT NULL,
      mascon_id           INTEGER NOT NULL,
      month               TEXT NOT NULL,        -- 'YYYY-MM'
      twsa_cm             REAL NOT NULL,        -- native mascon value (cm EWH anomaly)
      uncertainty_cm      REAL,                 -- provider formal error (NULL if variant lacks it)
      source_class        TEXT NOT NULL
          CHECK (source_class IN ('OBSERVATION','SATELLITE_RETRIEVAL','REANALYSIS','MODEL','ASSIMILATED_MODEL','DERIVED')),
      lineage_id          INTEGER,
      PRIMARY KEY(internal_product_id, mascon_id, month),
      FOREIGN KEY(lineage_id) REFERENCES dataset_lineage(lineage_id));
    CREATE INDEX ix_grace_mascon_monthly ON grace_mascon_monthly(internal_product_id, mascon_id);

    -- ===================================================================
    -- Hydroclimate monthly scaffolding (INWO-M2-ERA5-001)
    -- Generic, provider-independent monthly climate values over the Nile
    -- basin + 4 subbasins + 5 reservoir AOIs. The FIRST producer is ERA5-Land
    -- (source_class REANALYSIS); a second provider (CHIRPS/IMERG precip,
    -- thermal) plugs into this SAME table without a schema change -- it just
    -- writes rows with its own dataset_id / variable / unit / source_class.
    -- source_class discipline (binding): ERA5-Land = REANALYSIS, NEVER an
    -- observation. Units are explicit + standardised per-variable (the unit
    -- column is authoritative). revision_state carries preliminary (ERA5T) vs
    -- final per month. Absence is first-class: a region-month-variable with no
    -- value has NO row (see data_gap). coverage/uncertainty are honest (NULL if
    -- unknown, never 0). Index names use ix_ so dump_schema keeps them.
    -- ===================================================================
    CREATE TABLE climate_monthly(
      region_id        TEXT NOT NULL,        -- basin / subbasin / reservoir id
      region_kind      TEXT NOT NULL         -- provenance only (NOT a resolution claim)
          CHECK (region_kind IN ('basin','subbasin','reservoir')),
      dataset_id       TEXT NOT NULL,        -- e.g. era5_land_monthly
      dataset_version  TEXT NOT NULL,
      date             TEXT NOT NULL,        -- 'YYYY-MM-01' (calendar-month key)
      month            TEXT NOT NULL,        -- 'YYYY-MM'
      variable         TEXT NOT NULL,        -- standard variable name (e.g. air_temperature_2m)
      value            REAL NOT NULL,        -- standard-unit value (unit column authoritative)
      unit             TEXT NOT NULL,        -- standard unit (degC / hPa / W/m2 / mm/day / ...)
      source_class     TEXT NOT NULL
          CHECK (source_class IN ('OBSERVATION','SATELLITE_RETRIEVAL','REANALYSIS','MODEL','ASSIMILATED_MODEL','DERIVED')),
      coverage         REAL NOT NULL,        -- valid in-region pixel fraction
      uncertainty      REAL,                 -- provider formal error (NULL if none, never 0)
      revision_state   TEXT NOT NULL DEFAULT 'final'
          CHECK (revision_state IN ('preliminary','final','superseded','withdrawn')),
      provider         TEXT NOT NULL,        -- issuing centre (ECMWF for ERA5-Land)
      lineage_id       INTEGER,
      PRIMARY KEY(region_id, dataset_id, dataset_version, variable, month),
      FOREIGN KEY(dataset_id) REFERENCES dataset_registry(dataset_id),
      FOREIGN KEY(lineage_id) REFERENCES dataset_lineage(lineage_id));
    CREATE INDEX ix_climate_region ON climate_monthly(region_id, variable, date);
    CREATE INDEX ix_climate_dataset ON climate_monthly(dataset_id, dataset_version, variable);

    -- ===================================================================
    -- Observed water-surface temperature (INWO-M3-THERMAL-001)
    -- Per-OVERPASS OBSERVED reservoir water-surface temperature (satellite
    -- thermal retrieval) over the reservoir WATER SURFACE ONLY. The FIRST
    -- producer is Landsat C2 L2 ST (source_class SATELLITE_RETRIEVAL); a
    -- second thermal provider plugs into this SAME table without a schema
    -- change. This is the PRIMARY record (evaporation heat-storage needs the
    -- sub-monthly obs); wst_monthly is a downstream monthly handle.
    -- Scientific integrity (binding): WST is SATELLITE_RETRIEVAL (OBSERVED) --
    -- a modelled/interpolated WST would be a DIFFERENT source class + method
    -- id, NEVER filed here. A cloud-contaminated / low-water-fraction scene is
    -- flagged WST_LOW_COVERAGE and is NEVER presented as reservoir-wide WST.
    -- units are explicit (degC); day vs night overpass retained; NO fabricated
    -- WST on a date without a valid retrieval (absence first-class; see
    -- data_gap). observation_uncertainty stays NULL if the product publishes
    -- none (never 0). Index names use ix_ so dump_schema keeps them.
    -- ===================================================================
    CREATE TABLE wst_observation(
      reservoir_id      TEXT NOT NULL,        -- reservoirs.yaml id (GERD, TANA, ...)
      sensor            TEXT NOT NULL,        -- e.g. LANDSAT_8_TIRS / LANDSAT_9_TIRS / LANDSAT_7_ETM
      product_id        TEXT NOT NULL,        -- dataset_id (e.g. landsat_c2_l2_st)
      product_version   TEXT NOT NULL,        -- collection/version token
      acquisition_time  TEXT NOT NULL,        -- ISO-8601 UTC scene acquisition instant
      month             TEXT NOT NULL,        -- 'YYYY-MM' of the acquisition (roll-up key)
      overpass          TEXT NOT NULL         -- day | night (retained, thermal differs)
          CHECK (overpass IN ('day','night')),
      valid_water_fraction  REAL NOT NULL,    -- valid-water-clear / reservoir-water pixels
      cloud_fraction        REAL NOT NULL,    -- 1 - clear-water/reservoir-water over the water surface
      quality_flags     TEXT NOT NULL,        -- comma-joined (WST_OK / WST_LOW_COVERAGE / ...)
      spatial_aggregation_method TEXT NOT NULL,
      wst_mean_c        REAL NOT NULL,        -- degC over valid-water-clear pixels
      wst_median_c      REAL NOT NULL,        -- degC
      wst_std_c         REAL NOT NULL,        -- degC (population std over valid-water-clear pixels)
      observation_uncertainty_c REAL,         -- provider per-scene error (NULL if none, never 0)
      n_valid_pixels    INTEGER NOT NULL,     -- valid-water-clear pixel count
      unit              TEXT NOT NULL DEFAULT 'degC',
      source_class      TEXT NOT NULL         -- SATELLITE_RETRIEVAL (OBSERVED), never modelled
          CHECK (source_class IN ('OBSERVATION','SATELLITE_RETRIEVAL','REANALYSIS','MODEL','ASSIMILATED_MODEL','DERIVED')),
      provider          TEXT NOT NULL,
      scene_id          TEXT,                 -- provider scene/image id (provenance)
      lineage_id        INTEGER,
      PRIMARY KEY(reservoir_id, product_id, product_version, sensor, acquisition_time),
      FOREIGN KEY(product_id) REFERENCES dataset_registry(dataset_id),
      FOREIGN KEY(lineage_id) REFERENCES dataset_lineage(lineage_id));
    CREATE INDEX ix_wst_obs_reservoir ON wst_observation(reservoir_id, acquisition_time);
    CREATE INDEX ix_wst_obs_product ON wst_observation(product_id, product_version, month);

    CREATE TABLE wst_monthly(
      reservoir_id      TEXT NOT NULL,
      product_id        TEXT NOT NULL,
      product_version   TEXT NOT NULL,
      month             TEXT NOT NULL,        -- 'YYYY-MM'
      n_observations    INTEGER NOT NULL,     -- CLEAN scenes only (WST_LOW_COVERAGE excluded)
      wst_mean_of_means_c REAL NOT NULL,      -- degC (mean of per-scene means)
      wst_min_c         REAL NOT NULL,        -- degC
      wst_max_c         REAL NOT NULL,        -- degC
      coverage          REAL NOT NULL,        -- mean per-scene valid_water_fraction (honesty handle)
      unit              TEXT NOT NULL DEFAULT 'degC',
      source_class      TEXT NOT NULL
          CHECK (source_class IN ('OBSERVATION','SATELLITE_RETRIEVAL','REANALYSIS','MODEL','ASSIMILATED_MODEL','DERIVED')),
      provider          TEXT NOT NULL,
      lineage_id        INTEGER,
      PRIMARY KEY(reservoir_id, product_id, product_version, month),
      FOREIGN KEY(product_id) REFERENCES dataset_registry(dataset_id),
      FOREIGN KEY(lineage_id) REFERENCES dataset_lineage(lineage_id));
    CREATE INDEX ix_wst_monthly_reservoir ON wst_monthly(reservoir_id, month);
    """)
    c.execute(
        "INSERT INTO schema_migrations(version,name,applied_at) "
        "VALUES(1,'baseline_schema_metadata',strftime('%Y-%m-%dT%H:%M:%SZ','now'))"
    )
    c.execute("PRAGMA user_version = 1")
    add_geom(conn, spatial, "reservoir_assets", "GEOMETRY")
    add_geom(conn, spatial, "insitu_stations", "POINT")
    add_geom(conn, spatial, "seismicity", "POINT")

    # ---- dataset_registry (from config/datasets.yaml) --------------------
    # Config-as-source-of-truth: only products with REAL ingested data are
    # seeded here (grace/era5 arrive with their milestones). source_class is
    # validated against the controlled vocabulary at load time.
    load_source_classes()                       # validate vocabulary early
    DATASETS = load_datasets()
    for did, d in DATASETS.items():
        c.execute(
            "INSERT INTO dataset_registry(dataset_id,title,provider,variable,unit,"
            "source_class,native_support,temporal_res,is_anomaly,requires_baseline,"
            "storage_kind,derived_from,license,config_ref,notes) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (did, d["title"], d["provider"], d["variable"], d["unit"],
             d["source_class"], d["native_support"], d["temporal_res"],
             int(d.get("is_anomaly", 0)), int(d.get("requires_baseline", d.get("is_anomaly", 0))),
             d.get("storage_kind", "tabular"),
             json.dumps(d["derived_from"]) if d.get("derived_from") else None,
             d.get("license"), f"config/datasets.yaml:{did}", d.get("notes")))

    # ---- lineage recorder -------------------------------------------------
    # Writes one ingestion_run + one dataset_lineage row per REAL product that
    # is actually ingested below, reusing that ingest's real checksum, time
    # span, and git commit. Registry metadata (variable/unit/native_support/
    # source_class/provider) is inherited from dataset_registry so the
    # classification stays single-sourced. Additive to the flat `provenance`
    # log, which is still written verbatim by every ingest path.
    def record_lineage(dataset_id, dataset_version, time_start, time_end,
                       checksum, *, provider=None, spatial_support=None,
                       processing_method="", coverage=1.0, n_written=None,
                       quality_flags=None):
        reg = DATASETS[dataset_id]              # KeyError => product not registered (intentional guard)
        provider = provider or reg["provider"]
        spatial_support = spatial_support or reg["native_support"]
        proc_ver = f"inwo-observatory-build@{commit}"
        # Deterministic run identity: same (dataset_version, params) => same run_id.
        param_hash = hashlib.sha256(
            f"{dataset_id}|{dataset_version}|{spatial_support}|{checksum}".encode()
        ).hexdigest()
        run_id = f"{dataset_id}:{dataset_version}:{param_hash[:12]}"
        c.execute(
            "INSERT OR IGNORE INTO ingestion_run(run_id,dataset_id,dataset_version,"
            "processing_version,param_hash,status,attempt,started_at,finished_at,"
            "git_commit,n_expected,n_written,cursor,error) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (run_id, dataset_id, dataset_version, proc_ver, param_hash, "completed",
             1, None, None, commit, n_written, n_written, None, None))
        c.execute(
            "INSERT INTO dataset_lineage(dataset_id,dataset_version,provider,variable,"
            "unit,time_start,time_end,spatial_support,source_class,processing_method,"
            "processing_version,baseline_period,quality_flags,coverage,uncertainty,"
            "revision_state,ingestion_run_id,checksum,git_commit,superseded_by) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (dataset_id, dataset_version, provider, reg["variable"], reg["unit"],
             str(time_start), str(time_end), spatial_support, reg["source_class"],
             processing_method, proc_ver,
             None,                              # baseline_period: NULL (no anomaly products yet)
             json.dumps(quality_flags) if quality_flags else None,
             float(coverage),
             None,                              # uncertainty: NULL = unknown (never 0)
             "final", run_id, checksum, commit, None))

    # ---- reservoirs -------------------------------------------------------
    res_rows = []
    for r in RESERVOIRS:
        wkt = r["geom"].wkt
        c.execute(
            "INSERT INTO reservoir_assets(id,name,country,fsl_m,dead_m,hypsometry_json,"
            "thresholds_json,geom_wkt) VALUES(?,?,?,?,?,?,?,?)",
            (r["id"], r["name"], r["country"], r["fsl_m"], r["dead_m"],
             json.dumps(r["hypsometry"]), json.dumps(r["thresholds"]), wkt))
        res_rows.append({"id": r["id"], "name": r["name"], "country": r["country"],
                         "geometry": r["geom"]})
    if spatial:
        c.execute("UPDATE reservoir_assets SET geom=GeomFromText(geom_wkt,4326);")

    # ---- stations (from catalog) -----------------------------------------
    stn_rows = []
    for e in load_catalog():
        loc = e.get("location", {})
        dat = e.get("datum", {})
        acc = e.get("source", {}).get("access", {})
        lat, lon = loc.get("lat"), loc.get("lon")
        c.execute(
            "INSERT INTO insitu_stations(id,reservoir_id,station_class,station_type,lat,lon,"
            "vertical_ref,datum_offset_m,provider,endpoint,license,status,fusion_role,"
            "source_json,geom_wkt) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (e["id"], (None if e["reservoir"] == "MULTI" else e["reservoir"]),
             e["class"], e["type"], lat, lon,
             dat.get("vertical_ref"), dat.get("offset_to_reservoir_datum_m"),
             e["source"].get("provider"), acc.get("endpoint"), acc.get("license"),
             e["status"], e.get("binding", {}).get("role"),
             json.dumps(e["source"]), (Point(lon, lat).wkt if lat and lon else None)))
        if lat and lon:
            stn_rows.append({"id": e["id"], "reservoir_id": e["reservoir"], "type": e["type"],
                             "status": e["status"], "provider": e["source"].get("provider"),
                             "geometry": Point(lon, lat)})
    if spatial:
        c.execute("UPDATE insitu_stations SET geom=GeomFromText(geom_wkt,4326) WHERE geom_wkt IS NOT NULL;")

    # ---- altimetry readings ----------------------------------------------
    for fname, (sid, rid, prov) in ALTI_FILES.items():
        p = ALT / fname
        if not p.exists():
            continue
        d = pd.read_csv(p)
        d["date"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
        unc = d["uncertainty_m"] if "uncertainty_m" in d else pd.Series([None] * len(d))
        conn.executemany(
            "INSERT OR IGNORE INTO altimetry_readings VALUES(?,?,?,?,?,?)",
            [(sid, rid, dt, lv, (u if pd.notna(u) else None), prov)
             for dt, lv, u in zip(d["date"], d["level_m"], unc)])
        cks = sha256(p)
        conn.execute("INSERT INTO provenance VALUES(?,?,?,?,?,?,?,?,?)",
                     (f"altimetry:{sid}", prov, len(d), d["date"].min(), d["date"].max(),
                      "pulled", commit, cks, f"{fname}"))
        record_lineage("altimetry_water_level", sid, d["date"].min(), d["date"].max(),
                       cks, provider=prov, spatial_support="point",
                       processing_method=f"radar altimetry virtual station ({fname})",
                       n_written=len(d))

    # ---- JRC area ---------------------------------------------------------
    ap = CAL / "jrc_monthly_area.csv"
    if ap.exists():
        a = pd.read_csv(ap)
        a["date"] = pd.to_datetime(a["date"]).dt.strftime("%Y-%m-%d")
        conn.executemany("INSERT OR IGNORE INTO jrc_area VALUES(?,?,?,?,?)",
                         [("NASSER_NUBIA", dt, ar, vv, cv) for dt, ar, vv, cv in
                          zip(a["date"], a["area_km2"], a["valid_km2"], a["coverage"])])
        cks = sha256(ap)
        conn.execute("INSERT INTO provenance VALUES(?,?,?,?,?,?,?,?,?)",
                     ("jrc_area:NASSER_NUBIA", "JRC/GSW1_4/MonthlyHistory", len(a),
                      a["date"].min(), a["date"].max(), "computed", commit, cks,
                      "monthly water area over Nasser+Nubia ROI (Toshka excluded)"))
        record_lineage("jrc_surface_area", "NASSER_NUBIA", a["date"].min(),
                       a["date"].max(), cks,
                       processing_method="JRC GSW monthly area over Nasser+Nubia ROI (Toshka excluded)",
                       n_written=len(a))

    # ---- hypsometry curve -------------------------------------------------
    cp = CAL / "hypsometry_v1.csv"
    if cp.exists():
        cu = pd.read_csv(cp)
        conn.executemany("INSERT OR IGNORE INTO hypsometry_curve VALUES(?,?,?,?,?,?)",
                         [("NASSER_NUBIA", "nasser_hypsometry_v1", lm, ar, vo, int(n))
                          for lm, ar, vo, n in zip(cu["level_m"], cu["area_km2"],
                                                   cu["volume_km3"], cu["n_obs"])])
        cks = sha256(cp)
        conn.execute("INSERT INTO provenance VALUES(?,?,?,?,?,?,?,?,?)",
                     ("hypsometry:NASSER_NUBIA:v1", "JRC area x altimetry", len(cu),
                      f"{cu.level_m.min()}", f"{cu.level_m.max()}", "built", commit,
                      cks, "derived A(H) + hydrostatic V(H); FSL-anchored"))
        record_lineage("hypsometry_curve", "nasser_hypsometry_v1",
                       f"{cu.level_m.min()}", f"{cu.level_m.max()}", cks,
                       provider="JRC area x altimetry", spatial_support="reservoir_polygon",
                       processing_method="derived A(H) + hydrostatic V(H); FSL-anchored",
                       n_written=len(cu))

    # ---- hypsometry v2 (bathymetric surveys, 2013 + 1963) -----------------
    cp2 = CAL / "hypsometry_v2_bathymetric.csv"
    if cp2.exists():
        b = pd.read_csv(cp2)
        for ep, ac, vc in [("2013", "area_km2_2013", "volume_km3_2013"),
                           ("1963", "area_km2_1963", "volume_km3_1963")]:
            conn.executemany("INSERT OR IGNORE INTO hypsometry_curve VALUES(?,?,?,?,?,?)",
                             [("NASSER_NUBIA", f"nasser_hypsometry_v2_{ep}", lm, ar, vo, None)
                              for lm, ar, vo in zip(b.level_m, b[ac], b[vc])])
        cks = sha256(cp2)
        conn.execute("INSERT INTO provenance VALUES(?,?,?,?,?,?,?,?,?)",
                     ("hypsometry:NASSER_NUBIA:v2", "NRI bathymetry 1963+2013", len(b) * 2,
                      f"{b.level_m.min()}", f"{b.level_m.max()}", "built", commit,
                      cks, "DEM hypsometry from bathymetric bed-grids; area "
                      "validated vs v1 within ~5%; volume lower-bound (deep flattening)"))
        record_lineage("hypsometry_curve", "nasser_hypsometry_v2_bathymetric",
                       f"{b.level_m.min()}", f"{b.level_m.max()}", cks,
                       provider="NRI bathymetry 1963+2013", spatial_support="reservoir_polygon",
                       processing_method="DEM hypsometry from bathymetric bed-grids (1963+2013 epochs)",
                       n_written=len(b) * 2)

    # ---- hypsometry v3 (fused best-estimate; primary operational curve) ---
    cp3 = CAL / "hypsometry_v3_fused.csv"
    if cp3.exists():
        b3 = pd.read_csv(cp3)
        conn.executemany("INSERT OR IGNORE INTO hypsometry_curve VALUES(?,?,?,?,?,?)",
                         [("NASSER_NUBIA", "nasser_hypsometry_v3_fused", lm, ar, vo, None)
                          for lm, ar, vo in zip(b3.level_m, b3.area_km2, b3.volume_km3)])
        cks = sha256(cp3)
        conn.execute("INSERT INTO provenance VALUES(?,?,?,?,?,?,?,?,?)",
                     ("hypsometry:NASSER_NUBIA:v3", "fused v1(altimetry)+v2(bathymetry)",
                      len(b3), f"{b3.level_m.min()}", f"{b3.level_m.max()}", "built", commit,
                      cks, "PRIMARY curve; V(175)=122.0 vs published 121.6 (0.3%); "
                      "FSL-anchored; dead-storage zone uncertain"))
        record_lineage("hypsometry_curve", "nasser_hypsometry_v3_fused",
                       f"{b3.level_m.min()}", f"{b3.level_m.max()}", cks,
                       provider="fused v1(altimetry)+v2(bathymetry)",
                       spatial_support="reservoir_polygon",
                       processing_method="fused best-estimate curve (PRIMARY); FSL-anchored",
                       n_written=len(b3))

    # ---- Roseires / Merowe hypsometry (v1 from build_reservoir_quantity) --
    for rid in ["ROSEIRES", "MEROWE"]:
        rp = ROOT / "calibration" / rid.lower() / "hypsometry_v1.csv"
        if not rp.exists():
            continue
        rc = pd.read_csv(rp)
        ver = f"{rid.lower()}_hypsometry_v1"
        conn.executemany("INSERT OR IGNORE INTO hypsometry_curve VALUES(?,?,?,?,?,?)",
                         [(rid, ver, lm, ar, vo, None)
                          for lm, ar, vo in zip(rc.level_m, rc.area_km2, rc.volume_km3)])
        # curve_version comes from reservoirs.yaml (authoritative); no UPDATE needed.
        cks = sha256(rp)
        conn.execute("INSERT INTO provenance VALUES(?,?,?,?,?,?,?,?,?)",
                     (f"hypsometry:{rid}:v1", "JRC area x DAHITI altimetry", len(rc),
                      f"{rc.level_m.min()}", f"{rc.level_m.max()}", "built", commit,
                      cks, "FSL-anchored v1 curve (Roseires SRTM DEM invalid pre-1966; "
                      "Merowe DEM v2/v3 pending)"))
        record_lineage("hypsometry_curve", ver, f"{rc.level_m.min()}",
                       f"{rc.level_m.max()}", cks, provider="JRC area x DAHITI altimetry",
                       spatial_support="reservoir_polygon",
                       processing_method="FSL-anchored v1 curve (JRC area x DAHITI altimetry)",
                       n_written=len(rc))

    # ---- GERD hypsometry (existing calibrated fused curve, v6) ------------
    # GERD already had the v1->v3 method applied and refined to v6: observed
    # SAR+optical x DAHITI area (area_detected) + SRTM pre-dam DEM leg (area_dem)
    # fused into an FSL-anchored volume (74 km3 @ 640 m); benchmark RMSE 6.4 m.
    gerd_cp = ROOT / "calibration" / "hypsometry_v6.csv"
    if gerd_cp.exists():
        gc = pd.read_csv(gerd_cp, comment="#")
        conn.executemany("INSERT OR IGNORE INTO hypsometry_curve VALUES(?,?,?,?,?,?)",
                         [("GERD", "gerd_hypsometry_v6_fused", lm, ao, vo, None)
                          for lm, ao, vo in zip(gc.elevation_m, gc.area_detected_km2, gc.volume_km3)])
        conn.executemany("INSERT OR IGNORE INTO hypsometry_curve VALUES(?,?,?,?,?,?)",
                         [("GERD", "gerd_hypsometry_dem_leg", lm, ad, None, None)
                          for lm, ad in zip(gc.elevation_m, gc.area_dem_km2)])
        cks = sha256(gerd_cp)
        conn.execute("INSERT INTO provenance VALUES(?,?,?,?,?,?,?,?,?)",
                     ("hypsometry:GERD:v6", "observed(SAR+optical x DAHITI)+SRTM DEM, fused",
                      len(gc), f"{gc.elevation_m.min()}", f"{gc.elevation_m.max()}", "calibrated",
                      commit, cks, "PRIMARY GERD curve; FSL-anchored 74 km3 @640 m; "
                      "same method as Nasser v3; benchmark RMSE 6.4 m (calibration/metadata.yaml)"))
        record_lineage("hypsometry_curve", "gerd_hypsometry_v6_fused",
                       f"{gc.elevation_m.min()}", f"{gc.elevation_m.max()}", cks,
                       provider="observed(SAR+optical x DAHITI)+SRTM DEM, fused",
                       spatial_support="reservoir_polygon",
                       processing_method="PRIMARY GERD curve; FSL-anchored 74 km3 @640 m; benchmark RMSE 6.4 m",
                       n_written=len(gc))

    # ---- seismicity catalogs ---------------------------------------------
    for f, cat in [("aswan_catalog_1982_2016.csv", "Aswan_Stabile_1982_2016"),
                   ("egypt_catalog_1900_2014.csv", "Egypt_1900_2014")]:
        p = GT / "seismicity" / f
        if not p.exists():
            continue
        s = pd.read_csv(p)
        for col in ["lat", "lon", "depth_km", "magnitude"]:
            s[col] = pd.to_numeric(s[col], errors="coerce")
        rows = []
        for _, r in s.iterrows():
            mag = r.get("magnitude")
            qc = int(pd.notna(r["lat"]) and pd.notna(r["lon"]) and
                     (pd.isna(mag) or -1 <= mag <= 10) and
                     (pd.isna(r.get("depth_km")) or r["depth_km"] >= 0))  # flag impossible mags/depths
            rows.append((cat, str(r["event_id"]), str(r["date"]), r["lat"], r["lon"],
                         r.get("depth_km"), (mag if pd.notna(mag) else None),
                         r.get("mag_type"), qc, f"POINT({r['lon']} {r['lat']})"))
        conn.executemany("INSERT OR IGNORE INTO seismicity(catalog,event_id,date,lat,lon,"
                         "depth_km,magnitude,mag_type,qc_ok,geom_wkt) VALUES(?,?,?,?,?,?,?,?,?,?)", rows)
        n_qc = sum(1 for x in rows if x[8] == 0)
        cks = sha256(p)
        conn.execute("INSERT INTO provenance VALUES(?,?,?,?,?,?,?,?,?)",
                     (f"seismicity:{cat}", cat, len(rows), s["date"].min(), s["date"].max(),
                      "ingested", commit, cks, f"{n_qc} rows flagged qc_ok=0 (mag/depth range)"))
        record_lineage("seismicity_catalog", cat, s["date"].min(), s["date"].max(),
                       cks, provider=cat, spatial_support="point",
                       processing_method="instrumental earthquake catalog ingest",
                       coverage=1.0, n_written=len(rows),
                       quality_flags={"qc_flagged_rows": n_qc})
    if spatial:
        c.execute("UPDATE seismicity SET geom=GeomFromText(geom_wkt,4326) WHERE geom_wkt IS NOT NULL;")

    # ---- ground-truth altimetry (data_nile lake/river series) -------------
    for fname, (kind, wb, rid) in GT_SERIES.items():
        p = GT / "data_nile" / fname
        if not p.exists():
            continue
        recs = parse_hydroweb_lake(p) if kind == "lake" else parse_hydroweb_river(p)
        conn.executemany("INSERT OR IGNORE INTO ground_truth_altimetry VALUES(?,?,?,?,?,?,?,?)",
                         [(fname, kind, wb, rid, dt.strftime("%Y-%m-%dT%H:%M:%S"), lv, un, "Hydroweb")
                          for dt, lv, un in recs])
        if recs:
            cks = sha256(p)
            conn.execute("INSERT INTO provenance VALUES(?,?,?,?,?,?,?,?,?)",
                         (f"ground_truth:{fname}", "Hydroweb (data_nile)", len(recs),
                          recs[0][0].strftime("%Y-%m-%d"), recs[-1][0].strftime("%Y-%m-%d"),
                          "ingested", commit, cks, f"{kind} altimetry: {wb}"))
            record_lineage("ground_truth_altimetry", fname,
                           recs[0][0].strftime("%Y-%m-%d"), recs[-1][0].strftime("%Y-%m-%d"),
                           cks, provider="Hydroweb (data_nile)", spatial_support="point",
                           processing_method=f"{kind} altimetry ground-truth series: {wb}",
                           n_written=len(recs))

    # ---- water quality (Sentinel-2 monthly, Phase 2) ---------------------
    wqdir = ROOT / "data" / "water_quality"
    # The per-scene table arrives via migration v18; a recovery --force-rebuild
    # DB starts pre-migration, so the observation re-ingest is skipped (with a
    # hint) rather than crashing.
    has_wq_obs_table = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' "
        "AND name='water_quality_observation'").fetchone() is not None
    if not has_wq_obs_table:
        print("water_quality_observation table absent (pre-v18 DB): per-scene "
              "S2 re-ingest skipped; run scripts/migrate_observatory_db.py")
    for rid in [r["id"] for r in RESERVOIRS]:      # every reservoir in reservoirs.yaml with a CSV
        p = wqdir / f"{rid}_s2_monthly.csv"
        if not p.exists():
            continue
        try:
            w = pd.read_csv(p)
        except pd.errors.EmptyDataError:
            continue                      # headerless artifact from an all-skip run
        if w.empty:
            continue
        conn.executemany(
            "INSERT OR IGNORE INTO water_quality VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [(rid, r["date"], int(r["n_scenes"]), r.get("water_km2"), r.get("ndci_mean"),
              r.get("ndci_p90"), r.get("fai_mean"), r.get("red_mean"), r.get("bloom_km2"),
              r.get("bloom_frac"), r.get("bloom_scr_frac"), r.get("turbid_frac"),
              r.get("max_local_bloom_density"), r.get("hotspot_area_km2"),
              r.get("hotspot_lon"), r.get("hotspot_lat"), "Sentinel-2 SR")
             for _, r in w.iterrows()])
        cks = sha256(p)
        conn.execute("INSERT INTO provenance VALUES(?,?,?,?,?,?,?,?,?)",
                     (f"water_quality:{rid}", "COPERNICUS/S2_SR_HARMONIZED", len(w),
                      w["date"].min(), w["date"].max(), "computed", commit, cks,
                      "monthly NDCI/FAI/turbidity/bloom over MNDWI water; bloom=ndci>0.10&fai>0; "
                      "bloom_scr excludes turbid (red>0.08 or red>green) -- see GERD validation"))
        record_lineage("water_quality_s2", rid, w["date"].min(), w["date"].max(),
                       cks, provider="COPERNICUS/S2_SR_HARMONIZED", spatial_support="s2_20m",
                       processing_method="monthly S2 NDCI/FAI/turbidity/bloom over MNDWI water",
                       n_written=len(w),
                       quality_flags={"turbidity_proxy": "red_reflectance",
                                      "bloom_screened": True})

        hp = wqdir / f"{rid}_s2_hotspots.csv"
        if hp.exists():
            h = pd.read_csv(hp)
            conn.executemany(
                "INSERT OR IGNORE INTO water_quality_hotspot VALUES(?,?,?,?,?,?,?)",
                [(rid, r["date"], int(r["hotspot_rank"]), r["longitude"], r["latitude"],
                  r["local_score"], r["area_km2"])
                 for _, r in h.iterrows()])

        # Per-scene observation layer (schema v18): one row per real granule,
        # same no-network restore path as the monthly artifact above.
        po = wqdir / f"{rid}_s2_observations.csv"
        if has_wq_obs_table and po.exists():
            try:
                o = pd.read_csv(po)
            except pd.errors.EmptyDataError:
                o = pd.DataFrame()
            if not o.empty:
                conn.executemany(
                    "INSERT OR IGNORE INTO water_quality_observation "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    [(rid, r["scene_id"], r["acquisition_time"], r["month"],
                      r.get("platform"), r.get("tile"),
                      (r.get("cloudy_scene_pct")
                       if pd.notna(r.get("cloudy_scene_pct")) else None),
                      r.get("water_km2"),
                      *((r.get(k) if pd.notna(r.get(k)) else None) for k in (
                          "ndci_mean", "fai_mean", "red_mean", "bloom_frac",
                          "bloom_scr_frac", "turbid_frac", "valid_fraction")),
                      r["quality_flags"], "Sentinel-2 SR")
                     for _, r in o.iterrows()])

    # ---- SAR water area (Sentinel-1 monthly, re-ingested from committed CSVs) --
    # Cloud/turbidity-independent counterpart of water_quality.water_km2 built by
    # scripts/build_water_area_sar.py; a no-network rebuild restores the record.
    sardir = ROOT / "data" / "water_area_sar"
    # The per-pass table arrives via migration v17; a recovery --force-rebuild
    # DB starts pre-migration, so the observation re-ingest is skipped (with a
    # hint) rather than crashing -- run migrate_observatory_db.py then rebuild
    # or re-run the builder to restore the per-pass layer.
    has_sar_obs_table = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' "
        "AND name='water_area_sar_observation'").fetchone() is not None
    if not has_sar_obs_table:
        print("water_area_sar_observation table absent (pre-v17 DB): per-pass "
              "SAR re-ingest skipped; run scripts/migrate_observatory_db.py")
    for rid in [r["id"] for r in RESERVOIRS]:
        p = sardir / f"{rid}_s1_monthly.csv"
        if not p.exists():
            continue
        try:
            w = pd.read_csv(p)
        except pd.errors.EmptyDataError:
            continue                      # headerless artifact from an all-skip run
        if w.empty:
            continue
        conn.executemany(
            "INSERT OR IGNORE INTO water_area_sar VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            [(rid, r["date"], int(r["n_scenes"]), r.get("water_km2"),
              r.get("vv_threshold_db"), r.get("vv_threshold_method"),
              r.get("vv_otsu_quality"), r.get("vh_threshold_db"),
              r.get("vh_threshold_method"), r.get("vh_otsu_quality"),
              "Sentinel-1 GRD")
             for _, r in w.iterrows()])
        cks = sha256(p)
        conn.execute("INSERT INTO provenance VALUES(?,?,?,?,?,?,?,?,?)",
                     (f"water_area_sar:{rid}", "COPERNICUS/S1_GRD", len(w),
                      w["date"].min(), w["date"].max(), "computed", commit, cks,
                      "monthly S1 IW VV&VH median composite; edge-buffered Otsu per band "
                      "(dB fallback recorded); slope<25deg + JRC GSW max-extent 5km prior"))
        record_lineage("water_area_s1", rid, w["date"].min(), w["date"].max(),
                       cks, provider="COPERNICUS/S1_GRD", spatial_support="s1_100m",
                       processing_method="monthly S1 dual-pol Otsu water mask (VV AND VH)",
                       n_written=len(w),
                       quality_flags={"cloud_independent": True,
                                      "dual_pol_intersection": True})
        # Per-pass observation layer (schema v17): one row per real acquisition,
        # same no-network restore path as the monthly artifact above.
        po = sardir / f"{rid}_s1_observations.csv"
        if has_sar_obs_table and po.exists():
            try:
                o = pd.read_csv(po)
            except pd.errors.EmptyDataError:
                o = pd.DataFrame()
            if not o.empty:
                conn.executemany(
                    "INSERT OR IGNORE INTO water_area_sar_observation "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    [(rid, r["scene_id"], r["acquisition_time"], r["month"],
                      r.get("platform"), r.get("orbit_pass"),
                      (int(r["relative_orbit"])
                       if pd.notna(r.get("relative_orbit")) else None),
                      r.get("water_km2"),
                      (r.get("coverage_fraction")
                       if pd.notna(r.get("coverage_fraction")) else None),
                      r.get("vv_threshold_db"), r.get("vh_threshold_db"),
                      r.get("threshold_source"), r["quality_flags"],
                      "Sentinel-1 GRD")
                     for _, r in o.iterrows()])

    # ---- GRACE regional series/metrics/gaps (re-ingested from committed CSV) --
    # INWO-GRACE-006: build_grace_regional.py aggregates from GEE and ALSO writes
    # real, committed CSVs under data/grace/. Here we re-ingest them deterministically
    # (no GEE) so grace_regional / grace_regional_metric / data_gap -- and the Basin
    # Storage tab that consumes them -- survive a DB rebuild. source_class and the
    # baseline come STRAIGHT FROM THE CSV; NULL uncertainty stays NULL; absent
    # region-months stay absent. If the CSVs are missing (fresh checkout), it is a
    # no-op until build_grace_regional.py is run to emit them.
    grace_dir = ROOT / "data" / "grace"
    gc_counts = RS.reingest_regional_csvs(
        conn, grace_dir, git_commit=commit,
        processing_version=f"inwo-observatory-build@{commit}")
    if any(gc_counts.values()):
        for gid, csv_name in ((RS.MEAN_DATASET_ID, RS.SERIES_CSV),
                              (RS.METRIC_DATASET_ID, RS.METRICS_CSV)):
            p = grace_dir / csv_name
            if p.exists():
                conn.execute("INSERT INTO provenance VALUES(?,?,?,?,?,?,?,?,?)",
                             (f"grace_regional:{gid}", "JPL GRACE regional aggregate",
                              gc_counts["grace_regional"] if gid == RS.MEAN_DATASET_ID
                              else gc_counts["grace_regional_metric"],
                              None, None, "re-ingested", commit, sha256(p),
                              f"re-ingested from data/grace/{csv_name} (no GEE); "
                              "lineage re-derived; absence + NULLs preserved"))

    # ---- PO.DAAC GRACE (INWO-GRACE-RASTER-001a): re-link rasters/mascons from
    # the committed manifest + re-ingest the product-identified regional CSV, all
    # WITHOUT GEE / network / NetCDF. The raw granules + COG binaries are durable
    # (gitignored); only committed metadata (manifest JSON + regional CSV) is read,
    # so a no-network rebuild reproduces raster_asset / grace_mascon /
    # grace_month_availability / grace_source_snapshot refs and the CRI/standard
    # regional rows. No-op on a fresh checkout without an ingest.
    for product in (PDAAC.CRI, PDAAC.STANDARD):
        rl = PS.relink_from_manifest(
            conn, ROOT, product, git_commit=commit,
            processing_version=f"inwo-observatory-build@{commit}")
        if any(rl.values()):
            conn.execute("INSERT INTO provenance VALUES(?,?,?,?,?,?,?,?,?)",
                         (f"grace_podaac:{product.internal_id}",
                          f"PO.DAAC {product.collection_id}", rl["raster_asset"],
                          None, None, "re-linked", commit,
                          sha256(PDAAC.manifest_path(ROOT, product)),
                          f"raster refs re-linked from committed manifest (no network); "
                          f"CRI={product.coastline_resolution_improvement}"))
    pdaac_reg = PR.reingest_podaac_regional(
        conn, ROOT / "data" / "grace", git_commit=commit,
        processing_version=f"inwo-observatory-build@{commit}")

    # ---- Hydroclimate (INWO-M2-ERA5-001): re-ingest ERA5-Land (and any future
    # provider) monthly region aggregates from committed CSVs under data/climate/
    # WITHOUT GEE. Reproduces climate_monthly + data_gap and re-derives lineage.
    # source_class / unit / revision_state come STRAIGHT FROM THE CSV; absent
    # region-month-variables stay absent. No-op on a fresh checkout without an
    # ERA5 build. Extend CLIMATE_DATASETS as new providers land -- no schema change.
    climate_dir = ROOT / "data" / CS.CLIMATE_DIR_NAME
    # (dataset_id, provenance label, spatial_support) per climate product. New
    # providers (CHIRPS/IMERG precip, INWO-M2-PRECIP-001) plug in here -- no schema
    # change; each re-ingests its committed CSV WITHOUT GEE.
    CLIMATE_DATASETS = [
        ("era5_land_monthly", "ECMWF ERA5-Land (REANALYSIS)", "era5_land_0p1deg"),
        ("chirps_precip_monthly", "CHIRPS precip PRIMARY (SATELLITE_RETRIEVAL)",
         "chirps_0p05deg"),
        ("chirps3_precip_monthly",
         "CHIRPS v3 precip, v2->v3 migration lineage (SATELLITE_RETRIEVAL)",
         "chirps_0p05deg"),
        ("imerg_precip_monthly", "IMERG precip COMPARISON (SATELLITE_RETRIEVAL)",
         "imerg_0p1deg"),
        ("imerg_late_precip_monthly",
         "IMERG-Late precip NEAR-REAL-TIME (SATELLITE_RETRIEVAL)",
         "imerg_0p1deg"),
    ]
    for did, label, ssupport in CLIMATE_DATASETS:
        cc = CS.reingest_climate_csv(
            conn, climate_dir, did, git_commit=commit,
            spatial_support=ssupport,
            processing_method=(
                "monthly region aggregate (per-cell monthly total then "
                "area-weighted spatial mean for precip; area-weighted mean for "
                "state/flux intensities); explicit unit conversions; no infill "
                "[re-ingested from committed CSV; source_class + units from CSV]"),
            processing_version=f"inwo-observatory-build@{commit}")
        if cc["climate_monthly"]:
            sp = climate_dir / CS.series_csv_name(did)
            conn.execute("INSERT INTO provenance VALUES(?,?,?,?,?,?,?,?,?)",
                         (f"climate:{did}", label,
                          cc["climate_monthly"], None, None, "re-ingested", commit,
                          sha256(sp),
                          f"re-ingested from data/climate/{CS.series_csv_name(did)} "
                          "(no GEE); lineage re-derived; source_class from CSV; units "
                          "explicit; absence + NULLs preserved"))

    # ---- Daily ERA5-Land climate (v19 forcing layer): re-ingest the committed
    # gzipped per-reservoir daily CSVs WITHOUT GEE. A 3M-row giant, so it arrives
    # via migration v19; a pre-v19 --force-rebuild DB skips it (with a hint).
    daily_dir = climate_dir / "daily"
    has_daily = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='climate_daily'"
    ).fetchone() is not None
    if not has_daily:
        print("climate_daily table absent (pre-v19 DB): daily ERA5 re-ingest "
              "skipped; run scripts/migrate_observatory_db.py")
    elif daily_dir.exists():
        daily_total = 0
        for gz in sorted(daily_dir.glob("*_era5_daily.csv.gz")):
            try:
                d = pd.read_csv(gz, compression="gzip")
            except (pd.errors.EmptyDataError, OSError, EOFError):
                continue
            if d.empty:
                continue
            conn.executemany(
                "INSERT OR IGNORE INTO climate_daily(region_id,region_kind,dataset_id,"
                "dataset_version,date,variable,value,unit,source_class,coverage,"
                "uncertainty,revision_state,provider) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                [(r["region_id"], r["region_kind"], r["dataset_id"],
                  r["dataset_version"], r["date"], r["variable"], r["value"],
                  r["unit"], r["source_class"], r["coverage"],
                  (r["uncertainty"] if pd.notna(r.get("uncertainty")) else None),
                  r["revision_state"], r["provider"]) for _, r in d.iterrows()])
            daily_total += len(d)
        if daily_total:
            print(f"  climate_daily: {daily_total} rows re-ingested from "
                  f"data/climate/daily/*.csv.gz (no GEE)")

    # ---- Observed WST (INWO-M3-THERMAL-001): re-ingest per-overpass reservoir
    # water-surface temperature (Landsat C2 L2 ST, and any future thermal provider)
    # from committed CSVs under data/wst/ WITHOUT GEE. Reproduces wst_observation +
    # wst_monthly + data_gap and re-derives lineage. source_class (SATELLITE_RETRIEVAL)
    # + units (degC) come STRAIGHT FROM THE CSV; low-coverage scenes stay flagged;
    # absent overpasses/months stay absent. No-op on a fresh checkout without a WST
    # build. Extend WST_DATASETS as new thermal providers land -- no schema change.
    wst_dir = ROOT / "data" / WS.WST_DIR_NAME
    WST_DATASETS = [
        ("landsat_c2_l2_st", "Landsat C2 L2 ST WST (SATELLITE_RETRIEVAL, OBSERVED)",
         "landsat_30m"),
        ("s3_slstr_l2_lst",
         "Sentinel-3 SLSTR L2 LST WST (SATELLITE_RETRIEVAL, OBSERVED, CDSE direct)",
         "slstr_1km"),
    ]
    for did, label, ssupport in WST_DATASETS:
        wc = WS.reingest_wst_csv(
            conn, wst_dir, did, git_commit=commit, spatial_support=ssupport,
            processing_version=f"inwo-observatory-build@{commit}")
        if wc["wst_observation"]:
            op = wst_dir / WS.obs_csv_name(did)
            conn.execute("INSERT INTO provenance VALUES(?,?,?,?,?,?,?,?,?)",
                         (f"wst:{did}", label,
                          wc["wst_observation"], None, None, "re-ingested", commit,
                          sha256(op),
                          f"re-ingested from data/wst/{WS.obs_csv_name(did)} "
                          "(no GEE); per-overpass OBSERVED WST over water surface; "
                          "lineage re-derived; source_class + units (degC) from CSV; "
                          "low-coverage scenes flagged; absence + NULLs preserved"))

    # ---- Dekadal CLMS composites (CLMS LSWT -> wst_dekadal; CLMS LWQ ->
    # lwq_dekadal): re-ingest the committed per-asset-dekad CSVs WITHOUT network.
    # These PERIOD-composite tables are not covered by the per-overpass WST
    # re-ingest above; the CSV carries every per-row field, and the constant
    # columns (product_id / unit / source_class / provider / aggregation method)
    # come from the committed dataset_registry + these fixed strings. Absence
    # stays absence; INSERT OR REPLACE keyed on the natural PK is idempotent.
    import csv as _csv
    reservoir_ids = {r["id"] for r in RESERVOIRS}   # active basin's assets only
    _DEKADAL = [
        {"csv": ROOT / "data/wst/clms_lswt_dekadal.csv", "table": "wst_dekadal",
         "product_id": "clms_lswt_dekadal", "unit": "degC",
         "provider": "Copernicus Global Land (CGLOPS)",
         "agg": ("CGLOPS 1km lake-mask pixels in the asset bbox; quality_level>=4 "
                 "(GHRSST acceptable/best); mean/median/std degC"),
         "cols": ["reservoir_id", "sensor", "product_version", "period_start",
                  "period_end", "month", "wst_mean_c", "wst_median_c", "wst_std_c",
                  "observation_uncertainty_c", "n_valid_pixels", "n_lake_pixels",
                  "valid_fraction", "quality_flags", "scene_id"],
         "insert": ("INSERT OR REPLACE INTO wst_dekadal(reservoir_id,sensor,"
                    "product_id,product_version,period_start,period_end,month,"
                    "wst_mean_c,wst_median_c,wst_std_c,observation_uncertainty_c,"
                    "n_valid_pixels,n_lake_pixels,valid_fraction,quality_flags,"
                    "spatial_aggregation_method,unit,source_class,provider,scene_id)"
                    " VALUES(:reservoir_id,:sensor,:product_id,:product_version,"
                    ":period_start,:period_end,:month,:wst_mean_c,:wst_median_c,"
                    ":wst_std_c,:observation_uncertainty_c,:n_valid_pixels,"
                    ":n_lake_pixels,:valid_fraction,:quality_flags,:agg,:unit,"
                    ":source_class,:provider,:scene_id)")},
        {"csv": ROOT / "data/water_quality/clms_lwq300_dekadal.csv",
         "table": "lwq_dekadal", "product_id": "clms_lwq300_dekadal", "unit": None,
         "provider": "Copernicus Global Land (CGLOPS)",
         "agg": ("CGLOPS 300m lake-mask pixels in the asset bbox (DE Africa mirror "
                 "COG tiles, windowed); quality_flags==0; mean/median/std"),
         "cols": ["reservoir_id", "sensor", "product_version", "period_start",
                  "period_end", "month", "variable", "unit", "value_mean",
                  "value_median", "value_std", "uncertainty_mean", "n_valid_pixels",
                  "n_lake_pixels", "valid_fraction", "quality_flags", "scene_id"],
         "insert": ("INSERT OR REPLACE INTO lwq_dekadal(reservoir_id,sensor,"
                    "product_id,product_version,period_start,period_end,month,"
                    "variable,unit,value_mean,value_median,value_std,"
                    "uncertainty_mean,n_valid_pixels,n_lake_pixels,valid_fraction,"
                    "quality_flags,spatial_aggregation_method,source_class,provider,"
                    "scene_id) VALUES(:reservoir_id,:sensor,:product_id,"
                    ":product_version,:period_start,:period_end,:month,:variable,"
                    ":unit,:value_mean,:value_median,:value_std,:uncertainty_mean,"
                    ":n_valid_pixels,:n_lake_pixels,:valid_fraction,:quality_flags,"
                    ":agg,:source_class,:provider,:scene_id)")},
        {"csv": ROOT / "data/water_quality/clms_lwq300_archive_dekadal.csv",
         "table": "lwq_dekadal", "product_id": "clms_lwq300_archive", "unit": None,
         "provider": "Copernicus Global Land (CGLOPS)",
         "agg": ("CGLOPS 300m Calimnos archive: num_obs>0 observed-lake mask in the "
                 "asset bbox (DE Africa mirror COG tiles, windowed); turbidity_mean "
                 "finite-retrieval gate; mean/median/std; sigma=within-composite std"),
         "cols": ["reservoir_id", "sensor", "product_version", "period_start",
                  "period_end", "month", "variable", "unit", "value_mean",
                  "value_median", "value_std", "uncertainty_mean", "n_valid_pixels",
                  "n_lake_pixels", "valid_fraction", "quality_flags", "scene_id"],
         "insert": ("INSERT OR REPLACE INTO lwq_dekadal(reservoir_id,sensor,"
                    "product_id,product_version,period_start,period_end,month,"
                    "variable,unit,value_mean,value_median,value_std,"
                    "uncertainty_mean,n_valid_pixels,n_lake_pixels,valid_fraction,"
                    "quality_flags,spatial_aggregation_method,source_class,provider,"
                    "scene_id) VALUES(:reservoir_id,:sensor,:product_id,"
                    ":product_version,:period_start,:period_end,:month,:variable,"
                    ":unit,:value_mean,:value_median,:value_std,:uncertainty_mean,"
                    ":n_valid_pixels,:n_lake_pixels,:valid_fraction,:quality_flags,"
                    ":agg,:source_class,:provider,:scene_id)")},
    ]
    for d in _DEKADAL:
        if not d["csv"].exists():
            continue
        with d["csv"].open() as fh:
            rows = [r for r in _csv.DictReader(fh)
                    if r.get("reservoir_id") in reservoir_ids]
        if not rows:
            continue
        conn.execute(f"DELETE FROM {d['table']} WHERE product_id=?", (d["product_id"],))
        for r in rows:
            rec = {k: (r.get(k) or None) for k in d["cols"]}
            rec.update(product_id=d["product_id"], provider=d["provider"],
                       source_class="SATELLITE_RETRIEVAL", agg=d["agg"])
            if "unit" not in rec or rec.get("unit") is None:
                rec["unit"] = d["unit"]
            conn.execute(d["insert"], rec)
        n = conn.execute(f"SELECT COUNT(*) FROM {d['table']} WHERE product_id=?",
                         (d["product_id"],)).fetchone()[0]
        print(f"  [rebuild] {d['table']} <- {d['csv'].name}: {n} rows (no network)")

    # ---- Long-term JRC GSW surface-area records (jrc_area): re-ingest the
    # committed per-lake CSVs under data/water_area_jrc/ (from
    # build_lake_surface_area.py) for the ACTIVE basin's assets WITHOUT network.
    # The multi-decadal area trajectory for climate-critical natural lakes (Lake
    # Chad above all). Absence stays absence; months JRC did not observe are
    # simply not present. (NASSER's jrc_area is seeded separately, above.)
    jrc_dir = ROOT / "data" / "water_area_jrc"
    if jrc_dir.exists():
        for aid in sorted(reservoir_ids):
            jcsv = jrc_dir / f"{aid}_jrc_monthly.csv"
            if not jcsv.exists():
                continue
            with jcsv.open() as fh:
                jrows = [r for r in _csv.DictReader(fh) if r.get("date")]
            if not jrows:
                continue
            conn.execute("DELETE FROM jrc_area WHERE reservoir_id=?", (aid,))
            conn.executemany(
                "INSERT OR IGNORE INTO jrc_area(reservoir_id,date,area_km2,valid_km2,"
                "coverage) VALUES(?,?,?,?,?)",
                [(aid, r["date"][:10], float(r["area_km2"]), float(r["valid_km2"]),
                  float(r["coverage"])) for r in jrows])
            print(f"  [rebuild] jrc_area <- {jcsv.name}: {len(jrows)} months (no network)")

    # ---- Penman evaporation ENGINEERING BASELINE (INWO-M3-EVAP-BASELINE):
    # re-ingest the committed DERIVED evaporation CSV under data/evaporation/
    # WITHOUT GEE/ERA5 (pure disk read). Reproduces reservoir_evaporation +
    # re-derives one dataset_lineage + ingestion_run. method / heat_storage_status
    # / wst_source / source_class (DERIVED) come STRAIGHT FROM THE CSV; NULL
    # volume/uncertainty/WST stay NULL; absent reservoir-months stay absent. No-op
    # on a fresh checkout without an evaporation build. NOT the production default
    # (heat storage forced off; WST air-temp-substituted; both flagged).
    def _evap_register_lineage(dataset_id, dataset_version, time_start, time_end,
                               checksum, *, spatial_support, processing_method,
                               coverage, n_written, quality_flags):
        reg = DATASETS[dataset_id]         # KeyError => not registered (intentional guard)
        proc_ver = f"inwo-observatory-build@{commit}"
        param_hash = hashlib.sha256(
            f"{dataset_id}|{dataset_version}|{spatial_support}|{checksum}".encode()
        ).hexdigest()
        run_id = f"{dataset_id}:{dataset_version}:{param_hash[:12]}"
        c.execute(
            "INSERT OR REPLACE INTO ingestion_run(run_id,dataset_id,dataset_version,"
            "processing_version,param_hash,status,attempt,started_at,finished_at,"
            "git_commit,n_expected,n_written,cursor,error) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (run_id, dataset_id, dataset_version, proc_ver, param_hash, "completed",
             1, None, None, commit, n_written, n_written, None, None))
        cur = c.execute(
            "INSERT INTO dataset_lineage(dataset_id,dataset_version,provider,variable,"
            "unit,time_start,time_end,spatial_support,source_class,processing_method,"
            "processing_version,baseline_period,quality_flags,coverage,uncertainty,"
            "revision_state,ingestion_run_id,checksum,git_commit,superseded_by) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (dataset_id, dataset_version, reg["provider"], reg["variable"], reg["unit"],
             str(time_start), str(time_end), spatial_support, reg["source_class"],
             processing_method, proc_ver, None,
             json.dumps(quality_flags) if quality_flags else None,
             float(coverage), None, "final", run_id, checksum, commit, None))
        return run_id, cur.lastrowid

    evap_dir = ROOT / "data" / EVS.EVAP_DIR_NAME
    ec = EVS.reingest_csv(
        conn, evap_dir, git_commit=commit,
        processing_version=f"inwo-observatory-build@{commit}",
        spatial_support="reservoir_polygon",
        processing_method=(
            "Penman (1948) open-water combination, McMahon et al. (2013) form; "
            "G=0 (no heat storage; flagged); e_s at AIR temp (WST substitution; "
            "flagged); ERA5-Land REANALYSIS forcing x S2 dynamic water area; no "
            "infill [re-ingested from committed CSV; config/evaporation.yaml v1]"),
        register_lineage=_evap_register_lineage)
    if ec["reservoir_evaporation"]:
        ep = evap_dir / EVS.csv_name()
        conn.execute("INSERT INTO provenance VALUES(?,?,?,?,?,?,?,?,?)",
                     (f"evaporation:{EVS.DATASET_ID}",
                      "Penman open-water baseline (DERIVED; ERA5-Land x S2 area)",
                      ec["reservoir_evaporation"], None, None, "re-ingested", commit,
                      sha256(ep),
                      f"re-ingested from data/{EVS.EVAP_DIR_NAME}/{EVS.csv_name()} "
                      "(no GEE/ERA5); PENMAN_OPEN_WATER_NO_HEAT_STORAGE_V1 (NOT "
                      "production default; G=0 + WST air-temp substitution flagged); "
                      "lineage re-derived; source_class DERIVED from CSV; NULLs preserved"))

    # ---- Sanctioned supersession (INWO-GRACE-RASTER-001b): now that the CRI
    # PRIMARY regional series is ingested and QC is complete, mark the legacy GEE
    # regional lineage (grace_regional_twsa / JPL_RL06_V04_MASCON) superseded_by
    # the CRI lineage and record a revision_event. REPRODUCIBLE on a no-network
    # rebuild (not a one-off poke); idempotent; the GEE rows stay queryable.
    sup = PR.apply_gee_supersession(conn, git_commit=commit)
    if sup.get("superseded") or sup.get("revision_event"):
        print(f"  GRACE supersession: GEE regional lineage "
              f"{sup.get('old_lineage_id')} -> CRI lineage {sup.get('new_lineage_id')} "
              f"(revision_event={sup.get('revision_event')})")
    elif sup.get("reason"):
        print(f"  GRACE supersession skipped: {sup['reason']}")

    conn.commit()

    # ---- GIS exports (shapefile + GeoJSON) --------------------------------
    if res_rows:
        g = gpd.GeoDataFrame(res_rows, crs="EPSG:4326")
        g.to_file(GIS / "reservoir_assets.shp")
        g.to_file(GIS / "reservoir_assets.geojson", driver="GeoJSON")
    if stn_rows:
        g = gpd.GeoDataFrame(stn_rows, crs="EPSG:4326")
        g.to_file(GIS / "insitu_stations.shp")
        g.to_file(GIS / "insitu_stations.geojson", driver="GeoJSON")

    # ---- report -----------------------------------------------------------
    def n(t):
        return conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
    print(f"DB: {DB.relative_to(ROOT)}  (spatial={spatial})")
    for t in ["reservoir_assets", "insitu_stations", "altimetry_readings",
              "jrc_area", "hypsometry_curve", "water_quality", "water_area_sar",
              "seismicity",
              "ground_truth_altimetry", "provenance",
              "dataset_registry", "ingestion_run", "dataset_lineage",
              "revision_event", "data_gap", "raster_asset",
              "grace_regional", "grace_regional_metric",
              "grace_source_snapshot", "grace_month_availability",
              "grace_mascon", "grace_mascon_monthly", "climate_monthly",
              "wst_observation", "wst_monthly", "reservoir_evaporation"]:
        print(f"  {t:22s}: {n(t):6d} rows")
    print(f"GIS exports -> {GIS.relative_to(ROOT)}/ (reservoir_assets, insitu_stations; .shp + .geojson)")
    conn.close()

    # Derive reservoir kinematics so a full rebuild yields a COMPLETE, working DB.
    # The Water Quantity + Basin Kinematics tabs read reservoir_kinematics, which is
    # otherwise wiped by the DB.unlink() rebuild and only repopulated by a separate
    # build_kinematics run -- a recurring "empty tab after rebuild" footgun. This is
    # pure computation from the altimetry + curve rows just ingested (no GEE).
    import importlib.util
    _spec = importlib.util.spec_from_file_location(
        "build_kinematics", Path(__file__).resolve().parent / "build_kinematics.py")
    _bk = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_bk)
    _bk.main()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force-rebuild", action="store_true",
        help="destructively rebuild an existing DB from committed source artifacts",
    )
    main(force_rebuild=parser.parse_args().force_rebuild)
