#!/usr/bin/env python3
"""Create the read-only INWO preflight package for river-recession analysis.

It writes only to outputs/river_recession.  In particular, it never opens the
production INWO database for writing and does not manufacture water observations.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sqlite3
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from osgeo import ogr, osr

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "river_recession_study.yaml"
SOURCE_DB = ROOT / "data" / "inwo_observatory.sqlite"
OUT = ROOT / "outputs" / "river_recession"

DATE_COLUMNS = {
    "altimetry_readings": ("date",),
    "climate_monthly": ("month", "date"),
    "grace_mascon_monthly": ("month",),
    "grace_month_availability": ("month",),
    "grace_regional": ("month", "date"),
    "ground_truth_altimetry": ("date",),
    "jrc_area": ("date",),
    "raster_asset": ("datetime",),
    "reservoir_evaporation": ("month", "date"),
    "reservoir_kinematics": ("timestamp",),
    "water_quality": ("date",),
    "wst_monthly": ("month",),
    "wst_observation": ("acquisition_time", "month"),
}

TABLE_USE = {
    "reservoir_assets": "reservoir context geometry and registry",
    "altimetry_readings": "reservoir satellite water levels only",
    "jrc_area": "reservoir surface-area context only",
    "reservoir_kinematics": "reservoir level/storage context; do not infer inflow/outflow",
    "climate_monthly": "existing reservoir climate context; not yet contributing-basin extraction",
    "grace_regional": "regional TWSA context at mascon support",
    "grace_mascon_monthly": "native mascon TWSA context",
    "ground_truth_altimetry": "candidate river/lake altimetry; station identity must be verified",
    "raster_asset": "registered durable raster assets",
    "data_gap": "explicit coverage gaps",
    "dataset_registry": "dataset metadata",
    "dataset_lineage": "dataset source/processing lineage",
    "ingestion_run": "ingestion/build lineage",
    "wst_observation": "reservoir WST only",
    "wst_monthly": "reservoir WST monthly only",
    "reservoir_evaporation": "derived reservoir evaporation context",
    "water_quality": "reservoir optical quality metrics only",
}


def now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def config() -> dict[str, Any]:
    with CONFIG.open(encoding="utf-8") as source:
        return yaml.safe_load(source)


def db() -> sqlite3.Connection:
    if not SOURCE_DB.exists():
        raise FileNotFoundError(SOURCE_DB)
    return sqlite3.connect(f"file:{SOURCE_DB.resolve()}?mode=ro", uri=True)


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def db_table_rows(con: sqlite3.Connection) -> list[tuple[str, str]]:
    return con.execute(
        """
        SELECT name, type
        FROM sqlite_master
        WHERE type IN ('table', 'view')
          AND name NOT LIKE 'sqlite_%'
          AND (sql IS NULL OR sql NOT LIKE 'CREATE VIRTUAL TABLE%')
        ORDER BY type, name
        """
    ).fetchall()


def count_rows(con: sqlite3.Connection, table: str) -> int | None:
    try:
        quoted = table.replace('"', '""')
        return int(con.execute(f'SELECT COUNT(*) FROM "{quoted}"').fetchone()[0])
    except sqlite3.Error:
        return None


def range_rows(con: sqlite3.Connection, table: str) -> tuple[str, str]:
    quoted = table.replace('"', '""')
    for column in DATE_COLUMNS.get(table, ()):
        try:
            first, last = con.execute(
                f'SELECT MIN("{column}"), MAX("{column}") FROM "{quoted}"'
            ).fetchone()
            if first is not None or last is not None:
                return str(first or ""), str(last or "")
        except sqlite3.Error:
            continue
    return "", ""


def build_inventory() -> list[dict[str, Any]]:
    timestamp = now()
    rows: list[dict[str, Any]] = []
    with db() as con:
        schema_version = con.execute("PRAGMA user_version").fetchone()[0]
        rows.append({
            "inventory_id": "inwo_production_database",
            "asset_scope": "inwo_database",
            "asset_type": "spatialite_sqlite",
            "dataset_id": "inwo_observatory",
            "variable": "multiple",
            "source_class": "MULTIPLE",
            "provider": "INWO",
            "product_version": f"schema_user_version_{schema_version}",
            "time_start": "", "time_end": "", "temporal_resolution": "multiple",
            "spatial_support": "SpatiaLite/WKT",
            "local_path": str(SOURCE_DB.relative_to(ROOT)), "record_count": "",
            "geometry_status": "production_read_only",
            "access_status": "available_local_read_only",
            "quality_or_gap_reference": "schema_migrations; dataset_lineage; data_gap",
            "proposed_use": "source database; never an analysis-output destination",
            "generated_at": timestamp,
            "notes": "sha256:" + checksum(SOURCE_DB),
        })
        for table, kind in db_table_rows(con):
            first, last = range_rows(con, table)
            rows.append({
                "inventory_id": "db_" + table,
                "asset_scope": "inwo_database",
                "asset_type": kind,
                "dataset_id": table,
                "variable": "database_table_or_view",
                "source_class": "",
                "provider": "INWO",
                "product_version": f"schema_user_version_{schema_version}",
                "time_start": first, "time_end": last,
                "temporal_resolution": "see table schema",
                "spatial_support": "see table schema",
                "local_path": f"data/inwo_observatory.sqlite#{table}",
                "record_count": "" if kind != "table" or count_rows(con, table) is None else count_rows(con, table),
                "geometry_status": "see geometry_columns / geom_wkt where present",
                "access_status": "available_local_read_only",
                "quality_or_gap_reference": "dataset_lineage/data_gap where applicable",
                "proposed_use": TABLE_USE.get(table, "INWO metadata, support, or non-study table"),
                "generated_at": timestamp,
                "notes": "",
            })
    repository_assets = [
        ("repo_nile_subbasins", "vector", "hydrobasins_dissolved_l4", "HydroSHEDS/HydroBASINS", "data/gis/nile_subbasins.geojson", "available_local", "coarse contributing-basin context"),
        ("repo_nile_basin", "vector", "nile_basin", "INWO", "data/gis/nile_basin.geojson", "available_local", "overview map context"),
        ("repo_reservoir_water_masks", "vector_archive", "reservoir_water_mask_polygons", "INWO", "data/output_corrected/water_mask_polygons", "available_local_reservoir_only", "not fit for river-reach measurement without new extraction"),
        ("repo_grace_rasters", "raster_archive", "grace_twsa", "JPL", "data/rasters/grace_jpl_rl063m04_cri", "available_local", "regional GRACE context at native mascon support"),
        ("repo_altimetry", "tabular_archive", "altimetry", "DAHITI/Hydroweb/ICESat-2", "data/altimetry", "available_local", "reservoir and candidate river-altimetry review"),
    ]
    for iid, kind, dataset, provider, local, status, use in repository_assets:
        rows.append({
            "inventory_id": iid, "asset_scope": "repository_source", "asset_type": kind,
            "dataset_id": dataset, "variable": "multiple", "source_class": "see lineage",
            "provider": provider, "product_version": "see database lineage",
            "time_start": "", "time_end": "", "temporal_resolution": "multiple",
            "spatial_support": "see asset metadata", "local_path": local, "record_count": "",
            "geometry_status": "existing repository asset", "access_status": status,
            "quality_or_gap_reference": "see source asset metadata", "proposed_use": use,
            "generated_at": timestamp, "notes": "path_exists=" + str((ROOT / local).exists()).lower(),
        })
    return rows


def external_plan() -> list[dict[str, str]]:
    fields = ["dataset_id", "provider", "product_name", "product_version", "source_class", "spatial_resolution", "temporal_resolution", "estimated_download_scope", "access_status", "priority", "official_landing_or_download", "constraints"]
    raw = [
        ("hydrorivers_v10_af", "HydroSHEDS", "HydroRIVERS v1.0 Africa", "HydroRIVERS_v10_af_shp", "HYDROGRAPHY", "15 arc-second derived network", "static", "108 MB compressed", "public_terms_required", "required_before_centerline", "https://data.hydrosheds.org/file/HydroRIVERS/HydroRIVERS_v10_af_shp.zip", "Initial centerline/topology; subset to planning envelopes."),
        ("hydrobasins_af", "HydroSHEDS", "HydroBASINS", "version_to_verify", "BASIN_BOUNDARY", "nested polygons", "static", "bounded subset only", "public_terms_required", "required_for_reach_specific_subbasins", "https://www.hydrosheds.org/products/hydrobasins", "Existing dissolved L4 layer is coarse context only."),
        ("landsat_c2_l2", "USGS/NASA", "Landsat Collection 2 Level-2", "C2_L2", "SATELLITE_RETRIEVAL", "30 m", "scene", "catalog query then AOI-clipped scenes", "public", "required", "https://www.usgs.gov/landsat-missions/landsat-collection-2", "Do not download national/full-basin mosaics."),
        ("sentinel_1_grd", "ESA/Copernicus", "Sentinel-1 GRD", "collection_to_verify", "SATELLITE_RETRIEVAL", "10 m ground-range product", "scene", "catalog query then AOI-clipped scenes", "account_and_terms_required", "required_recent", "https://dataspace.copernicus.eu/", "Retain orbit, polarization, incidence angle, and valid coverage."),
        ("sentinel_2_l2a", "ESA/Copernicus", "Sentinel-2 Level-2A", "collection_to_verify", "SATELLITE_RETRIEVAL", "10–20 m", "scene", "catalog query then AOI-clipped scenes", "account_and_terms_required", "required_recent", "https://dataspace.copernicus.eu/", "Use scene cloud/shadow and valid-pixel records."),
        ("jrc_gsw_monthly_history", "European Commission JRC", "Global Surface Water Monthly History", "1.4_or_current_to_verify", "SATELLITE_RETRIEVAL", "30 m", "monthly", "AOI-clipped tiles", "public_terms_required", "historical_context", "https://global-surface-water.appspot.com/", "Context only; retain product/version and no-data."),
        ("imerg_precip", "NASA GPM", "IMERG Final daily/monthly", "V07_or_successor_to_verify", "SATELLITE_RETRIEVAL", "0.1 degree", "daily/monthly", "four contributing basins only", "earthdata_auth_required", "required", "https://disc.gsfc.nasa.gov/datasets/GPM_3IMERGDF_07/summary", "Verify product/version and latest completed data at acquisition."),
        ("chirps_precip", "UCSB-CHG", "CHIRPS v2.0", "v2.0", "SATELLITE_RETRIEVAL", "0.05 degree", "daily/monthly", "four contributing basins only", "public_terms_required", "required", "https://www.chc.ucsb.edu/data/chirps", "Keep product separate from IMERG and ERA5-Land."),
        ("era5_land", "ECMWF/Copernicus", "ERA5-Land", "dataset_revision_to_verify", "REANALYSIS", "0.1 degree CDS grid", "hourly/monthly", "four contributing basins only", "cds_account_and_terms_required", "required_comparison", "https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land", "Model/reanalysis classification is mandatory."),
        ("grdc", "GRDC", "River discharge stations", "release_to_verify", "OBSERVATION", "station", "daily/monthly", "only approved stations", "license_or_request_required", "conditional", "https://www.bafg.de/GRDC/EN/Home/homepage_node.html", "Do not ingest without permitted station metadata and terms."),
        ("glofas", "Copernicus/CEMS", "GloFAS river discharge", "version_to_verify", "MODEL", "model river network", "daily", "only relevant reaches", "terms_required", "conditional", "https://www.globalfloods.eu/glofas/", "Never label as station observation."),
        ("swot", "NASA/CNES", "SWOT hydrology products", "collection_to_verify", "SATELLITE_RETRIEVAL", "swath/product specific", "overpass", "only crossing reaches", "earthdata_auth_required", "conditional", "https://earthdata.nasa.gov/missions/swot", "Use only with retained track/product quality fields."),
        ("sentinel_3_altimetry", "ESA/Copernicus", "Sentinel-3 SRAL", "collection_to_verify", "SATELLITE_RETRIEVAL", "track", "overpass", "only track crossings", "account_and_terms_required", "conditional", "https://dataspace.copernicus.eu/", "Satellite retrieval, not a ground gauge."),
        ("icesat_2_atl13", "NASA NSIDC", "ICESat-2 ATL13", "release_to_verify", "SATELLITE_RETRIEVAL", "track", "overpass", "only track crossings", "earthdata_auth_required", "conditional", "https://nsidc.org/data/atl13", "Use only where track intersection and quality screening pass."),
    ]
    return [dict(zip(fields, row)) for row in raw]


def coverage() -> list[dict[str, Any]]:
    current: dict[tuple[str, str], tuple[str, str, int]] = {}
    with db() as con:
        for dataset in ("chirps_precip_monthly", "imerg_precip_monthly", "era5_land_monthly"):
            for region in ("blue_nile", "white_nile", "atbara", "main_nile"):
                lo, hi, n = con.execute(
                    "SELECT MIN(month), MAX(month), COUNT(*) FROM climate_monthly WHERE dataset_id=? AND region_id=?",
                    (dataset, region),
                ).fetchone()
                current[(dataset, region)] = (str(lo or ""), str(hi or ""), int(n))
        lo, hi, n = con.execute("SELECT MIN(month), MAX(month), COUNT(*) FROM grace_regional").fetchone()
        current[("grace_regional_twsa", "all_inwo_regions")] = (str(lo or ""), str(hi or ""), int(n))
        lo, hi, n = con.execute("SELECT MIN(date), MAX(date), COUNT(*) FROM altimetry_readings").fetchone()
        current[("altimetry_water_level", "all_inwo_stations")] = (str(lo or ""), str(hi or ""), int(n))
    raw = [
        ("landsat_c2_l2", "Landsat", "1984", "catalog_query_pending", "No river-reach scenes are stored locally."),
        ("sentinel_1_grd", "Sentinel-1", "2014", "catalog_query_pending", "No river-reach scenes are stored locally."),
        ("sentinel_2_l2a", "Sentinel-2", "2015", "catalog_query_pending", "No river-reach scenes are stored locally."),
        ("jrc_gsw_monthly_history", "JRC GSW", "1984", "catalog_query_pending", "No study-reach subset is stored locally."),
        ("chirps_precip_monthly", "CHIRPS", "2001", "available_local_basin_monthly", "Monthly precipitation exists for four dissolved INWO basin regions; daily source-gridded extraction remains pending."),
        ("imerg_precip_monthly", "IMERG", "2001", "available_local_basin_monthly", "Monthly precipitation exists for four dissolved INWO basin regions; daily source-gridded extraction remains pending."),
        ("era5_land_monthly", "ERA5-Land", "2015", "available_local_basin_monthly", "Monthly precipitation reanalysis and ancillary variables exist for four dissolved INWO basin regions; daily extraction remains pending."),
        ("grace_regional_twsa", "GRACE", "2002-04", "available_local", "Regional records exist for INWO dissolved basin regions."),
        ("altimetry_water_level", "DAHITI/Hydroweb", "1992", "available_local_reservoir_and_candidate_river_series", "Station/track suitability needs spatial verification."),
    ]
    rows = []
    basin_datasets = {"chirps_precip_monthly", "imerg_precip_monthly", "era5_land_monthly"}
    for dataset, sensor, start, status, notes in raw:
        scopes = ("blue_nile", "white_nile", "atbara", "main_nile") if dataset in basin_datasets else ("all_inwo_regions",)
        if dataset in {"landsat_c2_l2", "sentinel_1_grd", "sentinel_2_l2a", "jrc_gsw_monthly_history"}:
            scopes = ("all_configured_reaches",)
        if dataset == "altimetry_water_level":
            scopes = ("all_inwo_stations",)
        for scope in scopes:
            lo, hi, n = current.get((dataset, scope), ("", "", ""))
            rows.append({
                "dataset_id": dataset, "sensor_or_product": sensor,
                "study_scope": scope,
                "candidate_start": start, "local_time_start": lo, "local_time_end": hi,
                "local_record_count": n,
                "temporal_level": "scene" if dataset in {"landsat_c2_l2", "sentinel_1_grd", "sentinel_2_l2a"} else "monthly_or_irregular",
                "coverage_status": status,
                "missingness_status": "not_assessed_for_study_scope" if "catalog_query" in status else "see data_gap and source-specific gap files",
                "next_action": "bounded catalog/asset query" if "catalog_query" in status else "spatially subset and verify study applicability",
                "notes": notes,
            })
    return rows


def srs() -> osr.SpatialReference:
    reference = osr.SpatialReference()
    reference.ImportFromEPSG(4326)
    return reference


def make_gpkg(path: Path, layers: list[dict[str, Any]]) -> None:
    if path.exists():
        path.unlink()
    dataset = ogr.GetDriverByName("GPKG").CreateDataSource(str(path))
    if dataset is None:
        raise RuntimeError(f"Cannot create {path}")
    for item in layers:
        layer = dataset.CreateLayer(item["name"], srs(), item["geometry_type"])
        for field_name, field_type, width in item["fields"]:
            field = ogr.FieldDefn(field_name, field_type)
            if width:
                field.SetWidth(width)
            layer.CreateField(field)
        definition = layer.GetLayerDefn()
        for values, geometry in item["features"]:
            feature = ogr.Feature(definition)
            for name, value in values.items():
                if value is not None:
                    feature.SetField(name, value)
            if geometry is not None:
                feature.SetGeometry(geometry)
            if layer.CreateFeature(feature) != 0:
                raise RuntimeError(f"Cannot add feature to {item['name']}")
            feature = None
    dataset = None


def bbox_polygon(bbox: list[float]) -> ogr.Geometry:
    xmin, ymin, xmax, ymax = bbox
    ring = ogr.Geometry(ogr.wkbLinearRing)
    for lon, lat in ((xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax), (xmin, ymin)):
        ring.AddPoint(lon, lat)
    polygon = ogr.Geometry(ogr.wkbPolygon)
    polygon.AddGeometry(ring)
    return polygon


def candidate_point(lon: float, lat: float) -> ogr.Geometry:
    geometry = ogr.Geometry(ogr.wkbPoint)
    geometry.AddPoint(lon, lat)
    return geometry


def local_subbasins() -> list[tuple[dict[str, Any], ogr.Geometry]]:
    source = ogr.Open(str(ROOT / "data" / "gis" / "nile_subbasins.geojson"), 0)
    if source is None:
        return []
    layer = source.GetLayer(0)
    features = []
    for item in layer:
        geometry = item.GetGeometryRef()
        features.append(({
            "basin_id": item.GetField("id"),
            "name_en": item.GetField("name"),
            "source": item.GetField("source"),
            "status": "available_coarse_context",
        }, geometry.Clone() if geometry else None))
    source = None
    return features


def spatial_previews(cfg: dict[str, Any]) -> None:
    reach_fields = [
        ("reach_id", ogr.OFTString, 64), ("name_en", ogr.OFTString, 96), ("name_ar", ogr.OFTString, 128),
        ("geometry_status", ogr.OFTString, 64), ("creation_method", ogr.OFTString, 80),
        ("not_for_measurement", ogr.OFTInteger, 0), ("notes", ogr.OFTString, 254),
    ]
    aoi_features = []
    for reach in cfg["reaches"]:
        aoi_features.append(({
            "reach_id": reach["reach_id"], "name_en": reach["name_en"], "name_ar": reach["name_ar"],
            "geometry_status": "PENDING_HYDROGRAPHY_REVIEW", "creation_method": "config_planning_bbox",
            "not_for_measurement": 1,
            "notes": "Planning envelope only; not a centerline or satellite-derived water extent.",
        }, bbox_polygon(reach["planning_bbox_wgs84"])))
    basin_fields = [
        ("basin_id", ogr.OFTString, 64), ("name_en", ogr.OFTString, 128),
        ("source", ogr.OFTString, 160), ("status", ogr.OFTString, 64),
    ]
    make_gpkg(OUT / "vectors" / "spatial_scope_preview.gpkg", [
        {"name": "study_aoi_preview", "geometry_type": ogr.wkbPolygon, "fields": reach_fields, "features": aoi_features},
        {"name": "river_reaches_preview", "geometry_type": ogr.wkbLineString, "fields": reach_fields, "features": []},
        {"name": "river_centerline_preview", "geometry_type": ogr.wkbLineString, "fields": reach_fields, "features": []},
        {"name": "study_subbasins_preview", "geometry_type": ogr.wkbUnknown, "fields": basin_fields, "features": local_subbasins()},
    ])

    points = [
        ("KH_WN_001", "white_nile_jebel_aulia_to_khartoum", "Jebel Aulia", 32.486, 15.251, "urban_or_confluence"),
        ("KH_WN_002", "white_nile_jebel_aulia_to_khartoum", "South Khartoum", 32.520, 15.505, "urban_or_confluence"),
        ("KH_BN_001", "blue_nile_upstream_khartoum", "Wad Medani vicinity", 33.521, 14.400, "urban_or_confluence"),
        ("KH_BN_002", "blue_nile_upstream_khartoum", "Soba", 32.611, 15.530, "urban_or_confluence"),
        ("KH_CF_001", "khartoum_confluence", "Confluence upstream split", 32.530, 15.620, "urban_or_confluence"),
        ("KH_CF_002", "khartoum_confluence", "Confluence downstream", 32.540, 15.640, "urban_or_confluence"),
        ("MN_KS_001", "main_nile_khartoum_to_shendi", "Bahri", 32.570, 15.660, "braided_or_island"),
        ("MN_KS_002", "main_nile_khartoum_to_shendi", "Shendi", 33.432, 16.691, "braided_or_island"),
        ("MN_SA_001", "shendi_to_atbara", "Shendi downstream", 33.470, 16.730, "braided_or_island"),
        ("MN_SA_002", "shendi_to_atbara", "Atbara vicinity", 33.980, 17.700, "braided_or_island"),
        ("AT_CF_001", "atbara_confluence", "Atbara confluence candidate", 33.930, 17.700, "braided_or_island"),
        ("MN_AH_001", "atbara_to_abu_hamad", "Berber vicinity", 33.980, 18.020, "other"),
        ("MN_AH_002", "atbara_to_abu_hamad", "Abu Hamad", 33.334, 19.534, "other"),
        ("MN_AM_001", "abu_hamad_to_merowe", "Kareima/Merowe vicinity", 31.850, 18.480, "other"),
        ("MN_MD_001", "merowe_to_dongola", "Dongola", 30.480, 19.180, "braided_or_island"),
        ("MN_DH_001", "dongola_to_wadi_halfa", "Wadi Halfa vicinity", 31.350, 21.800, "other"),
    ]
    candidate_fields = [
        ("cross_section_id", ogr.OFTString, 32), ("reach_id", ogr.OFTString, 64), ("candidate_name", ogr.OFTString, 96),
        ("chainage_km", ogr.OFTReal, 0), ("azimuth", ogr.OFTReal, 0), ("creation_method", ogr.OFTString, 96),
        ("centerline_version", ogr.OFTString, 96), ("proposed_length_m", ogr.OFTInteger, 0),
        ("active_status", ogr.OFTString, 48), ("quality_flag", ogr.OFTString, 80), ("notes", ogr.OFTString, 254),
    ]
    candidates = []
    for cross_id, reach_id, name, lon, lat, kind in points:
        length = cfg["cross_sections"]["default_lengths_m"][kind]
        candidates.append(({
            "cross_section_id": cross_id, "reach_id": reach_id, "candidate_name": name,
            "creation_method": "candidate_point_pending_centerline", "centerline_version": "PENDING_HYDROGRAPHY_REVIEW",
            "proposed_length_m": length, "active_status": "PENDING", "quality_flag": "NOT_A_CROSS_SECTION",
            "notes": "Point only. Chainage, azimuth, and line geometry remain null until topology and water-mask review.",
        }, candidate_point(lon, lat)))
    section_fields = [
        ("cross_section_id", ogr.OFTString, 32), ("reach_id", ogr.OFTString, 64), ("chainage_km", ogr.OFTReal, 0),
        ("azimuth", ogr.OFTReal, 0), ("creation_method", ogr.OFTString, 96), ("centerline_version", ogr.OFTString, 96),
        ("length_m", ogr.OFTReal, 0), ("active_status", ogr.OFTString, 48), ("quality_flag", ogr.OFTString, 80),
    ]
    make_gpkg(OUT / "cross_sections" / "cross_sections_preview.gpkg", [
        {"name": "cross_section_candidates", "geometry_type": ogr.wkbPoint, "fields": candidate_fields, "features": candidates},
        {"name": "cross_sections", "geometry_type": ogr.wkbLineString, "fields": section_fields, "features": []},
    ])


def processing_plan(cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "study_id": cfg["study"]["study_id"], "generated_at": now(),
        "status": "preflight_complete_heavy_processing_not_started",
        "production_database": {"path": str(SOURCE_DB.relative_to(ROOT)), "access": "read_only_uri", "uri": cfg["study"]["production_database_read_only_uri"]},
        "analysis_outputs": {"root": "outputs/river_recession", "database": "outputs/river_recession/database/river_recession_analysis.sqlite", "write_scope": "analysis package only"},
        "preflight_gate": [
            "Acquire/checksum HydroRIVERS Africa v1.0; subset to planning envelopes.",
            "Build connected centerlines from imported hydrography and record source features/revisions.",
            "Query bounded scene catalogs by reach; do not infer availability from the current date.",
            "Create fixed cross-section lines only after centerline and water-mask review.",
            "Pilot water masks in Khartoum, Shendi, Atbara, Merowe, and Dongola before full extraction.",
        ],
        "processing_stages": [
            {"stage": 0, "name": "repository_and_database_inventory", "status": "completed", "output": "tables/data_inventory.csv"},
            {"stage": 1, "name": "source_and_coverage_plan", "status": "completed_preliminary", "outputs": ["tables/external_data_plan.csv", "tables/coverage_matrix.csv"]},
            {"stage": 2, "name": "hydrography_and_fixed_cross_sections", "status": "blocked_by_required_source", "outputs": ["vectors/river_reaches.gpkg", "vectors/river_centerline.gpkg", "vectors/study_aoi.gpkg", "cross_sections/cross_sections.gpkg"]},
            {"stage": 3, "name": "sensor_specific_water_masks", "status": "not_started", "outputs": ["rasters/water_mask_s1", "rasters/water_mask_s2", "rasters/water_mask_landsat"]},
            {"stage": 4, "name": "water_extent_and_width_metrics", "status": "not_started", "outputs": ["tables/cross_section_observation.csv", "tables/reach_water_metric.csv"]},
            {"stage": 5, "name": "basin_rainfall_extraction", "status": "not_started", "outputs": ["tables/rainfall_basin_daily.csv", "tables/rainfall_basin_monthly.csv"]},
            {"stage": 6, "name": "INWO_reservoir_and_GRACE_context", "status": "not_started"},
            {"stage": 7, "name": "hydrology_station_and_model_series", "status": "not_started"},
            {"stage": 8, "name": "seasonal_and_historical_comparisons", "status": "not_started"},
            {"stage": 9, "name": "maps_figures_and_cross_section_panels", "status": "not_started"},
            {"stage": 10, "name": "quality_control", "status": "not_started"},
            {"stage": 11, "name": "manifest_and_reproducible_package", "status": "not_started"},
        ],
        "temporal_alignment": {
            "allowed_levels": ["scene", "daily", "pentad", "10_day", "monthly", "seasonal", "annual"],
            "rule": "Store actual observation times, aggregation start/end, valid scene/day count, and coverage; never create observations by temporal interpolation.",
        },
        "measurement_rules": {
            "area_crs": "approved local projected CRS per AOI, or a separately reviewed basin-scale area method",
            "distance_crs": "local UTM selected per reviewed reach",
            "forbidden": ["no_data_as_zero", "width_to_discharge_without_rating_curve", "storage_change_to_inflow_or_outflow", "sensor_blending_without_retained_source", "causal_attribution"],
        },
        "scientific_decisions_required": cfg["scientific_decisions_required"],
    }


def expected_outputs(cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "study_id": cfg["study"]["study_id"], "generated_at": now(), "package_root": "outputs/river_recession",
        "preflight_outputs": [
            "tables/data_inventory.csv", "tables/external_data_plan.csv", "vectors/spatial_scope_preview.gpkg",
            "cross_sections/cross_sections_preview.gpkg", "tables/coverage_matrix.csv", "manifest/processing_plan.yaml",
            "manifest/expected_outputs_manifest.yaml",
        ],
        "planned_analysis_database": "database/river_recession_analysis.sqlite",
        "planned_vectors": ["river_reaches.gpkg", "river_centerline.gpkg", "study_subbasins.gpkg", "study_aoi.gpkg", "cross_sections.gpkg"],
        "planned_tables": [
            "data_source_manifest.csv", "data_source_manifest.yaml", "calendar.csv", "cross_section_observation.csv",
            "reach_water_metric.csv", "rainfall_basin_daily.csv", "rainfall_basin_monthly.csv", "rainfall_product_comparison.csv",
            "hydrology_observation.csv", "reservoir_context_observation.csv", "grace_context_observation.csv",
            "seasonal_reference_statistics.csv", "data_availability_matrix.csv", "quality_matrix.csv", "processing_log.csv",
        ],
        "planned_maps": [f"MAP-{number:02d}" for number in range(1, 17)],
        "planned_figures": [f"FIG-{number:02d}" for number in range(1, 16)],
        "non_production_rules": ["No production-database mutation.", "No synthetic observations or temporal interpolation.", "No causal, political, or legal interpretation."],
        "status": "planned_outputs_not_yet_generated_except_preflight_outputs",
    }


def initial_analysis_database() -> None:
    target = OUT / "database" / "river_recession_analysis.sqlite"
    if target.exists():
        target.unlink()
    con = sqlite3.connect(target)
    con.executescript(
        """
        PRAGMA foreign_keys=ON;
        CREATE TABLE study_run (run_id TEXT PRIMARY KEY, started_at TEXT NOT NULL, status TEXT NOT NULL, config_checksum TEXT NOT NULL, source_db_sha256 TEXT NOT NULL, git_commit TEXT, notes TEXT);
        CREATE TABLE data_source (dataset_id TEXT PRIMARY KEY, provider TEXT, product_name TEXT, product_version TEXT, source_class TEXT, spatial_resolution TEXT, temporal_resolution TEXT, time_start TEXT, time_end TEXT, retrieval_date TEXT, local_path_or_asset_id TEXT, checksum TEXT, variables_used TEXT, units TEXT, license TEXT, citation TEXT, quality_notes TEXT, processing_status TEXT, ingestion_run_id TEXT);
        CREATE TABLE processing_method (method_id TEXT PRIMARY KEY, method_version TEXT, parameters_json TEXT, source_code_path TEXT, source_code_checksum TEXT);
        CREATE TABLE river_reach (reach_id TEXT PRIMARY KEY, name_en TEXT, name_ar TEXT, geometry_wkt TEXT, geometry_status TEXT, centerline_version TEXT, source_dataset_id TEXT, quality_flag TEXT);
        CREATE TABLE cross_section (cross_section_id TEXT PRIMARY KEY, reach_id TEXT REFERENCES river_reach(reach_id), chainage_km REAL, geometry_wkt TEXT, azimuth REAL, creation_method TEXT, centerline_version TEXT, length_m REAL, active_status TEXT, quality_flag TEXT);
        CREATE TABLE satellite_scene (scene_id TEXT PRIMARY KEY, sensor TEXT, observation_date TEXT, time_start TEXT, time_end TEXT, source_dataset_id TEXT, coverage_fraction REAL, valid_pixel_fraction REAL, quality_flags TEXT);
        CREATE TABLE water_extent_observation (observation_id TEXT PRIMARY KEY, reach_id TEXT, scene_id TEXT, mask_type TEXT, water_surface_area_km2 REAL, valid_area_fraction REAL, uncertainty_or_spread REAL, processing_method_id TEXT, quality_flags TEXT);
        CREATE TABLE cross_section_observation (observation_id TEXT PRIMARY KEY, cross_section_id TEXT, scene_id TEXT, total_wetted_width_m REAL, main_channel_width_m REAL, wetted_segment_count INTEGER, left_bank_position_m REAL, right_bank_position_m REAL, wetted_fraction REAL, valid_observation_fraction REAL, sensor TEXT, observation_date TEXT, quality_flags TEXT);
        CREATE TABLE reach_water_metric (metric_id TEXT PRIMARY KEY, reach_id TEXT, time_start TEXT, time_end TEXT, metric_name TEXT, value REAL, unit TEXT, sensor_coverage TEXT, observation_count INTEGER, uncertainty_or_spread REAL, quality_flags TEXT);
        CREATE TABLE rainfall_basin_daily (basin_id TEXT, date TEXT, dataset_id TEXT, daily_rainfall_mm REAL, valid_grid_fraction REAL, source_class TEXT, quality_flags TEXT, PRIMARY KEY(basin_id,date,dataset_id));
        CREATE TABLE rainfall_basin_monthly (basin_id TEXT, month TEXT, dataset_id TEXT, variable TEXT, value REAL, unit TEXT, monthly_total_mm REAL, anomaly_mm REAL, anomaly_percent REAL, historical_percentile REAL, valid_grid_fraction REAL, source_class TEXT, quality_flags TEXT, PRIMARY KEY(basin_id,month,dataset_id));
        CREATE TABLE hydrology_station (station_id TEXT PRIMARY KEY, station_name TEXT, river TEXT, latitude REAL, longitude REAL, source_class TEXT, provider TEXT, product_version TEXT, quality_flag TEXT);
        CREATE TABLE hydrology_observation (station_id TEXT, date TEXT, variable TEXT, value REAL, unit TEXT, source_class TEXT, provider TEXT, product_version TEXT, quality_flag TEXT, provisional_status TEXT, observation_or_model TEXT, ingestion_run_id TEXT, PRIMARY KEY(station_id,date,variable,provider,product_version));
        CREATE TABLE reservoir_context_observation (reservoir_id TEXT, observation_date TEXT, variable TEXT, value REAL, unit TEXT, source TEXT, source_class TEXT, uncertainty REAL, processing_version TEXT, quality_flags TEXT, PRIMARY KEY(reservoir_id,observation_date,variable,source));
        CREATE TABLE grace_context_observation (region_id TEXT, month TEXT, dataset_version TEXT, twsa_cm REAL, uncertainty_cm REAL, spatial_support TEXT, source_class TEXT, quality_flags TEXT, PRIMARY KEY(region_id,month,dataset_version));
        CREATE TABLE raster_asset (asset_id TEXT PRIMARY KEY, dataset_id TEXT, datetime TEXT, href TEXT, checksum TEXT, crs TEXT, nodata TEXT, processing_method_id TEXT, quality_flags TEXT);
        CREATE TABLE vector_asset (asset_id TEXT PRIMARY KEY, dataset_id TEXT, path TEXT, layer_name TEXT, crs TEXT, geometry_version TEXT, checksum TEXT, quality_flags TEXT);
        CREATE TABLE figure_asset (asset_id TEXT PRIMARY KEY, figure_id TEXT, path TEXT, source_dataset_ids TEXT, time_start TEXT, time_end TEXT, quality_notes TEXT);
        CREATE TABLE quality_flag (flag_id TEXT PRIMARY KEY, severity TEXT, description TEXT, applies_to TEXT);
        CREATE TABLE processing_log (log_id INTEGER PRIMARY KEY, run_id TEXT, timestamp TEXT, stage TEXT, status TEXT, message TEXT, source_ref TEXT);
        """
    )
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
    except subprocess.SubprocessError:
        commit = "unavailable"
    run_id = "river_recession_preflight_" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    con.execute("INSERT INTO study_run VALUES (?,?,?,?,?,?,?)", (run_id, now(), "preflight_complete", checksum(CONFIG), checksum(SOURCE_DB), commit, "No scientific-observation rows inserted during preflight."))
    con.execute("INSERT INTO processing_log (run_id,timestamp,stage,status,message,source_ref) VALUES (?,?,?,?,?,?)", (run_id, now(), "preflight", "complete", "Created independent analysis schema; production database was read only.", str(SOURCE_DB.relative_to(ROOT))))
    con.commit()
    con.close()


def check_existing_package() -> dict[str, Any]:
    """Verify the frozen preflight package without regenerating any artifact."""

    required = [
        OUT / "tables" / "data_inventory.csv",
        OUT / "tables" / "external_data_plan.csv",
        OUT / "vectors" / "spatial_scope_preview.gpkg",
        OUT / "cross_sections" / "cross_sections_preview.gpkg",
        OUT / "tables" / "coverage_matrix.csv",
        OUT / "manifest" / "processing_plan.yaml",
        OUT / "manifest" / "expected_outputs_manifest.yaml",
        OUT / "database" / "river_recession_analysis.sqlite",
        OUT / "metadata" / "blockers.yaml",
        OUT / "metadata" / "technical_status.yaml",
    ]
    absent = [str(path.relative_to(ROOT)) for path in required if not path.is_file()]
    if absent:
        raise SystemExit("CHECK_FAILED: missing outputs: " + ", ".join(absent))
    cfg = config()
    if len(cfg.get("reaches", [])) != 10:
        raise SystemExit("CHECK_FAILED: configured reach count is not 10")

    def layer_count(path: Path, layer_name: str) -> int:
        dataset = ogr.Open(str(path), 0)
        if dataset is None:
            raise SystemExit(f"CHECK_FAILED: cannot open {path.relative_to(ROOT)}")
        layer = dataset.GetLayerByName(layer_name)
        if layer is None:
            raise SystemExit(f"CHECK_FAILED: missing layer {layer_name}")
        count = int(layer.GetFeatureCount())
        dataset = None
        return count

    counts = {
        "study_aoi_preview": layer_count(required[2], "study_aoi_preview"),
        "river_centerline_preview": layer_count(required[2], "river_centerline_preview"),
        "candidate_reference_points": layer_count(required[3], "cross_section_candidates"),
        "actual_cross_sections": layer_count(required[3], "cross_sections"),
    }
    expected = {
        "study_aoi_preview": 10,
        "river_centerline_preview": 0,
        "candidate_reference_points": 16,
        "actual_cross_sections": 0,
    }
    if counts != expected:
        raise SystemExit(f"CHECK_FAILED: frozen geometry counts differ: {counts}")
    if (OUT / "vectors" / "river_centerline.gpkg").exists() or (
        OUT / "cross_sections" / "cross_sections.gpkg"
    ).exists():
        raise SystemExit("CHECK_FAILED: blocked final geometry unexpectedly exists")
    with sqlite3.connect(
        f"file:{(OUT / 'database' / 'river_recession_analysis.sqlite').resolve()}?mode=ro",
        uri=True,
    ) as connection:
        table_count = connection.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchone()[0]
    if table_count != 20:
        raise SystemExit(f"CHECK_FAILED: analysis schema has {table_count} tables, expected 20")
    return {
        "status": "ok",
        "mode": "read_only_check",
        "outputs": [str(path.relative_to(ROOT)) for path in required],
        "geometry_counts": counts,
        "analysis_table_count": table_count,
        "production_database_sha256": checksum(SOURCE_DB),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="Verify the existing frozen preflight outputs read-only; do not regenerate them.",
    )
    mode.add_argument(
        "--rebuild-analysis-db-only",
        action="store_true",
        help="Rebuild only the gitignored analysis SQLite schema; preserve baseline planning files.",
    )
    args = parser.parse_args()
    if args.check:
        print(json.dumps(check_existing_package(), ensure_ascii=False))
        return 0
    if args.rebuild_analysis_db_only:
        (OUT / "database").mkdir(parents=True, exist_ok=True)
        initial_analysis_database()
        print(
            json.dumps(
                {
                    "status": "analysis_database_rebuilt",
                    "path": str((OUT / "database" / "river_recession_analysis.sqlite").relative_to(ROOT)),
                    "production_database_sha256": checksum(SOURCE_DB),
                },
                ensure_ascii=False,
            )
        )
        return 0
    cfg = config()
    for name in ("manifest", "database", "tables", "vectors", "cross_sections", "logs", "qc", "metadata"):
        (OUT / name).mkdir(parents=True, exist_ok=True)
    inventory_fields = ["inventory_id", "asset_scope", "asset_type", "dataset_id", "variable", "source_class", "provider", "product_version", "time_start", "time_end", "temporal_resolution", "spatial_support", "local_path", "record_count", "geometry_status", "access_status", "quality_or_gap_reference", "proposed_use", "generated_at", "notes"]
    write_csv(OUT / "tables" / "data_inventory.csv", build_inventory(), inventory_fields)
    plan_fields = ["dataset_id", "provider", "product_name", "product_version", "source_class", "spatial_resolution", "temporal_resolution", "estimated_download_scope", "access_status", "priority", "official_landing_or_download", "constraints"]
    write_csv(OUT / "tables" / "external_data_plan.csv", external_plan(), plan_fields)
    coverage_fields = ["dataset_id", "sensor_or_product", "study_scope", "candidate_start", "local_time_start", "local_time_end", "local_record_count", "temporal_level", "coverage_status", "missingness_status", "next_action", "notes"]
    write_csv(OUT / "tables" / "coverage_matrix.csv", coverage(), coverage_fields)
    spatial_previews(cfg)
    with (OUT / "manifest" / "processing_plan.yaml").open("w", encoding="utf-8") as target:
        yaml.safe_dump(processing_plan(cfg), target, allow_unicode=True, sort_keys=False)
    with (OUT / "manifest" / "expected_outputs_manifest.yaml").open("w", encoding="utf-8") as target:
        yaml.safe_dump(expected_outputs(cfg), target, allow_unicode=True, sort_keys=False)
    initial_analysis_database()
    return 0


if __name__ == "__main__":
    sys.exit(main())
