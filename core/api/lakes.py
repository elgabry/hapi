"""FastAPI routes for the independent INWO Northern Lakes Observatory."""
from __future__ import annotations

import os
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query, Response

from core.lakes.service import LakeService

router = APIRouter(prefix="/api/v1", tags=["northern-lakes"])
ROOT = Path(__file__).resolve().parents[2]
DB_PATH = Path(os.getenv("INWO_DB", ROOT / "data" / "inwo_observatory.sqlite"))

LAYER_STYLES = {
    "sentinel1_water_ascending": (0.0, 1.0, ((0, 0, 0), (34, 211, 238))),
    "sentinel1_water_descending": (0.0, 1.0, ((0, 0, 0), (14, 165, 233))),
    "sentinel2_water_mndwi": (0.0, 1.0, ((0, 0, 0), (6, 182, 212))),
    "sentinel2_mndwi": (-1.0, 1.0, ((120, 53, 15), (241, 245, 249), (2, 132, 199))),
    "sentinel2_awei": (-1.0, 1.0, ((120, 53, 15), (241, 245, 249), (2, 132, 199))),
    "sentinel2_ndci_proxy": (-0.3, 0.5, ((14, 116, 144), (250, 204, 21), (190, 24, 93))),
    "sentinel2_fai_proxy": (-0.1, 0.2, ((15, 118, 110), (250, 204, 21), (220, 38, 38))),
    "sentinel2_turbidity_proxy": (0.02, 0.20, ((5, 35, 63), (138, 109, 59), (212, 160, 23))),
    "sentinel2_aquatic_vegetation_candidate": (0.0, 1.0, ((0, 0, 0), (34, 197, 94))),
    "landsat_water_extent": (0.0, 1.0, ((0, 0, 0), (14, 165, 233))),
    "landsat_wst": (10.0, 40.0, ((30, 64, 175), (250, 204, 21), (185, 28, 28))),
    "jrc_historical_water_occurrence": (0.0, 100.0, ((255, 255, 255), (14, 165, 233))),
    "jrc_historical_water_envelope": (0.0, 1.0, ((0, 0, 0), (96, 165, 250))),
}

VARIABLE_GROUPS = {
    "water-quality": (
        "ndci",
        "fai",
        "turbidity_proxy",
        "red_reflectance_proxy",
        "suspended_material_proxy",
        "raw_bloom_fraction",
        "sediment_screened_bloom_fraction",
        "hotspot_count",
        "hotspot_area_km2",
    ),
    "vegetation": (
        "aquatic_vegetation_candidate_area_km2",
        "emergent_vegetation_area_km2",
        "floating_vegetation_area_km2",
        "vegetation_water_transition_area_km2",
        "seasonal_vegetation_fraction",
    ),
    "thermal": (
        "wst_mean_c",
        "wst_median_c",
        "wst_anomaly_c",
        "valid_thermal_coverage",
        "hot_area_fraction",
    ),
    "climate": (
        "rainfall_daily_mm",
        "rainfall_7_day_mm",
        "rainfall_30_day_mm",
        "rainfall_monthly_mm",
        "air_temperature_c",
        "wind_speed_m_s",
        "wind_direction_deg",
        "dewpoint_temperature_c",
        "net_radiation_w_m2",
    ),
}


def _service() -> LakeService:
    return LakeService(DB_PATH)


def _known(service: LakeService, lake_id: str):
    try:
        return service.lake(lake_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc


def _metric_group(lake_id: str, group: str, zone_id: str) -> dict:
    service = _service()
    lake = _known(service, lake_id)
    products = []
    for variable in VARIABLE_GROUPS[group]:
        rows = service.repository.timeseries(lake.lake_id, variable, zone_id=zone_id)
        products.append(
            {
                "variable": variable,
                "status": "AVAILABLE" if rows else "NO_DATA",
                "latest": rows[-1] if rows else None,
                "series": rows,
            }
        )
    return {
        "lake_id": lake.lake_id,
        "zone_id": zone_id,
        "group": group,
        "status": "AVAILABLE" if any(item["status"] == "AVAILABLE" for item in products) else "NO_DATA",
        "products": products,
        "proxy_warning": (
            "Satellite retrievals and proxies are not field measurements or laboratory concentrations."
        ),
        "field_validation_status": lake.calibration.get("field_status", "NOT_YET_INTEGRATED"),
        "operational_status": "PROVISIONAL" if group in {"water-quality", "vegetation"} else "MVP",
        "calibration_status": (
            "NOT_FIELD_CALIBRATED" if group == "water-quality" else lake.calibration.get("field_status")
        ),
        "geometry_role": lake.geometry.provisional_role,
        "geometry_version": lake.geometry.provisional_version,
    }


def _asset(lake_id: str, layer: str, date: str) -> dict | None:
    service = _service()
    assets = service.repository.raster_assets(lake_id)
    matches = [
        item for item in assets
        if item["layer_id"] == layer and str(item["period_start"])[:7] == date[:7]
    ]
    return matches[-1] if matches else None


def _tile_bounds(z: int, x: int, y: int) -> tuple[float, float, float, float]:
    import math

    size = 2**z
    lon_min = x / size * 360.0 - 180.0
    lon_max = (x + 1) / size * 360.0 - 180.0

    def latitude(tile_y: int) -> float:
        return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * tile_y / size))))

    return lon_min, latitude(y + 1), lon_max, latitude(y)


def _render_lake_tile(path: Path, layer: str, z: int, x: int, y: int) -> bytes:
    import io

    import numpy as np
    import rasterio
    from PIL import Image
    from rasterio.enums import Resampling
    from rasterio.warp import transform_bounds
    from rasterio.windows import from_bounds

    rgba = np.zeros((256, 256, 4), dtype="uint8")
    with rasterio.open(path) as dataset:
        bounds = transform_bounds("EPSG:4326", dataset.crs, *_tile_bounds(z, x, y), densify_pts=0)
        if (
            bounds[2] <= dataset.bounds.left or bounds[0] >= dataset.bounds.right
            or bounds[3] <= dataset.bounds.bottom or bounds[1] >= dataset.bounds.top
        ):
            buffer = io.BytesIO()
            Image.fromarray(rgba, "RGBA").save(buffer, format="PNG")
            return buffer.getvalue()
        window = from_bounds(*bounds, transform=dataset.transform)
        if layer == "sentinel2_true_colour" and dataset.count >= 3:
            data = dataset.read(
                [3, 2, 1], window=window, out_shape=(3, 256, 256), boundless=True,
                fill_value=np.nan, resampling=Resampling.bilinear,
            ).astype("float32")
            valid = np.all(np.isfinite(data), axis=0)
            rgb = np.clip(data / 0.30 * 255, 0, 255).astype("uint8")
            rgba[..., :3] = np.moveaxis(rgb, 0, -1)
            rgba[..., 3] = np.where(valid, 255, 0).astype("uint8")
        else:
            data = dataset.read(
                1, window=window, out_shape=(256, 256), boundless=True,
                fill_value=np.nan, resampling=Resampling.nearest,
            ).astype("float32")
            valid = np.isfinite(data)
            if not valid.any():
                buffer = io.BytesIO()
                Image.fromarray(rgba, "RGBA").save(buffer, format="PNG")
                return buffer.getvalue()
            fallback = (
                float(np.nanpercentile(data, 2)),
                float(np.nanpercentile(data, 98)),
                ((15, 23, 42), (34, 211, 238)),
            )
            low, high, colours = LAYER_STYLES.get(layer, fallback)
            fraction = np.clip((data - low) / (high - low or 1), 0, 1)
            stops = np.linspace(0, 1, len(colours))
            for channel in range(3):
                rgba[..., channel] = np.interp(fraction, stops, [colour[channel] for colour in colours]).astype("uint8")
            rgba[..., 3] = np.where(valid, 220, 0).astype("uint8")
    buffer = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buffer, format="PNG")
    return buffer.getvalue()


@router.get("/lakes")
def list_lakes():
    return _service().list_lakes()


@router.get("/lakes/{lake_id}/summary")
def lake_summary(lake_id: str):
    service = _service()
    _known(service, lake_id)
    return service.summary(lake_id)


@router.get("/lakes/{lake_id}/geometry")
def lake_geometry(lake_id: str):
    service = _service()
    lake = _known(service, lake_id)
    if not lake.geometry.approved:
        return {
            "lake_id": lake.lake_id,
            "status": "PROVISIONAL_BOUNDARY_GENERATION_PENDING",
            "boundary": None,
            "query_aoi": {
                "status": lake.geometry.query_aoi_status,
                "bbox": list(lake.geometry.query_aoi_bbox),
                "analytical_area_use": "PROHIBITED",
            },
            "provisional_boundary": {
                "status": lake.geometry.provisional_status,
                "method_id": lake.geometry.provisional_method_id,
                "baseline_start": lake.geometry.baseline_start,
                "baseline_end": lake.geometry.baseline_end,
            },
            "authoritative_boundary_status": lake.geometry.authoritative_status,
        }
    import geopandas as gpd

    frame = gpd.read_file(lake.geometry.provisional_path)
    return {
        "lake_id": lake.lake_id,
        "status": "SATELLITE_DERIVED_PROVISIONAL_BOUNDARY",
        "geometry_role": lake.geometry.provisional_role,
        "boundary_source": lake.geometry.boundary_source,
        "boundary_version": lake.geometry.boundary_version,
        "boundary": frame.__geo_interface__,
        "authoritative_boundary_status": lake.geometry.authoritative_status,
        "disclosure": (
            "This boundary supports INWO monitoring and does not represent an official legal, "
            "administrative, or final ecological boundary."
        ),
    }


@router.get("/lakes/{lake_id}/timeseries")
def lake_timeseries(
    lake_id: str,
    variable: str = Query(...),
    zone_id: str = Query("WHOLE_LAKE"),
):
    service = _service()
    _known(service, lake_id)
    return service.timeseries(lake_id, variable, zone_id)


@router.get("/lakes/{lake_id}/comparisons")
def lake_comparisons(
    lake_id: str,
    variable: str = Query("open_water_area_km2"),
    zone_id: str = Query("WHOLE_LAKE"),
):
    service = _service()
    _known(service, lake_id)
    return service.comparisons(lake_id, variable, zone_id)


@router.get("/lakes/{lake_id}/seasonal")
def lake_seasonal(
    lake_id: str,
    variable: str = Query("open_water_area_km2"),
    zone_id: str = Query("WHOLE_LAKE"),
):
    service = _service()
    _known(service, lake_id)
    return service.seasonal(lake_id, variable, zone_id)


@router.get("/lakes/{lake_id}/zones")
def lake_zones(lake_id: str):
    service = _service()
    lake = _known(service, lake_id)
    zones = service.repository.zones(lake.lake_id)
    return {
        "lake_id": lake.lake_id,
        "status": "WHOLE_LAKE_ONLY",
        "zones": [{
            "zone_id": "WHOLE_LAKE",
            "zone_type": "whole_lake",
            "status": "ENABLED" if lake.geometry.provisional_available else "BOUNDARY_GENERATION_PENDING",
            "geometry_role": lake.geometry.provisional_role,
        }, *zones],
        "named_zones_status": "PENDING_EXTERNAL_APPROVAL",
        "configured_zone_count": len(service.configured_zones.get(lake.lake_id, ())),
    }


@router.get("/lakes/{lake_id}/zones/{zone_id}/summary")
def lake_zone_summary(lake_id: str, zone_id: str):
    service = _service()
    lake = _known(service, lake_id)
    zones = {"WHOLE_LAKE", *(item["zone_id"] for item in service.repository.zones(lake.lake_id))}
    if zone_id not in zones:
        raise HTTPException(404, f"unknown or unapproved zone {zone_id!r}")
    latest = service.repository.latest_observations(lake.lake_id, zone_id=zone_id)
    return {
        "lake_id": lake.lake_id,
        "zone_id": zone_id,
        "status": "AVAILABLE" if latest else "NO_DATA",
        "metrics": latest,
    }


@router.get("/lakes/{lake_id}/water-quality")
def lake_water_quality(lake_id: str, zone_id: str = Query("WHOLE_LAKE")):
    return _metric_group(lake_id, "water-quality", zone_id)


@router.get("/lakes/{lake_id}/vegetation")
def lake_vegetation(lake_id: str, zone_id: str = Query("WHOLE_LAKE")):
    return _metric_group(lake_id, "vegetation", zone_id)


@router.get("/lakes/{lake_id}/thermal")
def lake_thermal(lake_id: str, zone_id: str = Query("WHOLE_LAKE")):
    return _metric_group(lake_id, "thermal", zone_id)


@router.get("/lakes/{lake_id}/climate")
def lake_climate(lake_id: str, zone_id: str = Query("WHOLE_LAKE")):
    return _metric_group(lake_id, "climate", zone_id)


@router.get("/lakes/{lake_id}/drains-outlets")
def lake_drains_outlets(lake_id: str):
    service = _service()
    lake = _known(service, lake_id)
    zones = [
        zone
        for zone in service.repository.zones(lake.lake_id)
        if zone["zone_type"] in {"drain_entry", "sea_outlet"}
    ]
    return {
        "lake_id": lake.lake_id,
        "status": "SCHEMA_READY_DATA_PENDING",
        "operational_analytics": "DISABLED",
        "zones": zones,
        "warning": "No discharge or physical blockage is inferred from spectral width or water presence.",
    }


@router.get("/lakes/{lake_id}/field-samples")
def lake_field_samples(lake_id: str):
    service = _service()
    lake = _known(service, lake_id)
    samples = service.repository.field_samples(lake.lake_id)
    return {
        "lake_id": lake.lake_id,
        "status": "FIELD_VALIDATED" if samples else "NO_FIELD_DATA",
        "samples": samples,
    }


@router.get("/lakes/{lake_id}/rasters/availability")
def lake_raster_availability(lake_id: str):
    service = _service()
    lake = _known(service, lake_id)
    assets = service.repository.raster_assets(lake.lake_id)
    return {
        "lake_id": lake.lake_id,
        "status": "AVAILABLE" if assets else "NO_RASTER_ASSETS",
        "assets": assets,
    }


@router.get("/lakes/{lake_id}/identify")
def lake_identify(lake_id: str, longitude: float, latitude: float, layer: str, date: str):
    service = _service()
    lake = _known(service, lake_id)
    asset = _asset(lake.lake_id, layer, date)
    if asset:
        import rasterio
        from rasterio.warp import transform

        path = Path(asset["asset_uri"]).resolve()
        if path.exists() and path.is_relative_to(ROOT):
            with rasterio.open(path) as dataset:
                xs, ys = transform("EPSG:4326", dataset.crs, [longitude], [latitude])
                values = next(dataset.sample([(xs[0], ys[0])], masked=True))
                value = None if values.mask.all() else [float(item) for item in values.filled(float("nan"))]
            return {
                "lake_id": lake.lake_id, "longitude": longitude, "latitude": latitude,
                "layer": layer, "date": date, "status": "AVAILABLE", "value": value,
                "source_class": asset["source_class"], "processing_method": asset["processing_method"],
                "processing_version": asset["processing_version"],
                "geometry_role": asset["geometry_role"], "geometry_version": asset["geometry_version"],
                "operational_status": asset["status"],
            }
    return {
        "lake_id": lake.lake_id,
        "longitude": longitude,
        "latitude": latitude,
        "layer": layer,
        "date": date,
        "status": "NO_DATA",
        "value": None,
        "message": "No current provisional raster is available for identification.",
    }


@router.get("/tiles/lakes/{lake_id}/{layer}/{date}/{z}/{x}/{y}.png")
def lake_tile(lake_id: str, layer: str, date: str, z: int, x: int, y: int):
    service = _service()
    lake = _known(service, lake_id)
    asset = _asset(lake.lake_id, layer, date)
    if not asset:
        raise HTTPException(404, "no provisional lake raster tile is available")
    path = Path(asset["asset_uri"]).resolve()
    if not path.exists() or not path.is_relative_to(ROOT):
        raise HTTPException(404, "registered lake raster is unavailable on this node")
    return Response(
        _render_lake_tile(path, layer, z, x, y),
        media_type="image/png",
        headers={"Cache-Control": "public, max-age=3600"},
    )
