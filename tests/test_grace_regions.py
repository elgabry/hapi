"""GRACE region geometry + config guardrails (INWO-GRACE-002).

GEE-free, fast. Validates the exported Nile basin / major-subbasin polygons and
the exposed-regions config. These regions are what GRACE TWSA is later aggregated
over (by a separate task); the scientific policy is basin + major subbasins ONLY,
never per reservoir, and every region must carry an `effective_support` tag so
display can never imply finer physical resolution.

Covers:
  - both GeoJSONs parse and contain valid (multi)polygons,
  - the basin polygon covers the Nile region (reservoir water bodies +
    observatory basin bbox interior),
  - every major subbasin lies within the basin,
  - every region (GeoJSON feature + config entry) carries `effective_support`,
  - config/grace_regions.yaml lists ONLY basin + subbasin ids -- NO per-reservoir
    (GERD/Roseires/Nasser/Merowe/Tana) ids.

Shapely is required for the geometry checks (present in the project venv); the
geometry tests SKIP (never false-fail) if shapely is unavailable. The config /
tag guardrails need only PyYAML.
"""
import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
BASIN_GEOJSON = ROOT / "data" / "gis" / "nile_basin.geojson"
SUBBASINS_GEOJSON = ROOT / "data" / "gis" / "nile_subbasins.geojson"
REGIONS_YAML = ROOT / "config" / "grace_regions.yaml"

# Per-reservoir ids that MUST NEVER appear as a GRACE region (below GRACE support).
FORBIDDEN_RESERVOIR_IDS = {
    "GERD",
    "ROSEIRES",
    "NASSER_NUBIA",
    "NASSER",
    "NUBIA",
    "MEROWE",
    "TANA",
}

# Representative reservoir water-body points (lon, lat) that must fall in the basin.
RESERVOIR_POINTS = {
    "GERD": (35.121, 11.1824),
    "NASSER_NUBIA": (31.7697, 22.4398),
    "ROSEIRES": (34.4083, 11.7652),
    "MEROWE": (31.8, 18.7),
}

# Observatory basin bbox used by the GIS tab (core/api/gis_tiles.py BASIN_BBOX).
OBS_BASIN_BBOX = (28.8, 9.8, 36.2, 24.6)

shapely = pytest.importorskip("shapely", reason="shapely not installed")
from shapely.geometry import Point, box, shape  # noqa: E402


def _load(path):
    assert path.exists(), f"missing export: {path}"
    return json.loads(path.read_text())


def _features(fc):
    assert fc["type"] == "FeatureCollection"
    feats = fc["features"]
    assert feats, "empty FeatureCollection"
    return feats


def test_basin_geojson_valid_polygon():
    feats = _features(_load(BASIN_GEOJSON))
    assert len(feats) == 1, "basin file must hold exactly one basin feature"
    geom = shape(feats[0]["geometry"])
    assert geom.geom_type in ("Polygon", "MultiPolygon")
    assert geom.is_valid
    assert geom.area > 0


def test_subbasins_geojson_valid_polygons():
    feats = _features(_load(SUBBASINS_GEOJSON))
    assert 2 <= len(feats) <= 8, "expected a handful of major subbasins, not hundreds"
    for f in feats:
        geom = shape(f["geometry"])
        assert geom.geom_type in ("Polygon", "MultiPolygon"), f["properties"]["id"]
        assert geom.is_valid, f["properties"]["id"]
        assert geom.area > 0, f["properties"]["id"]


def test_basin_covers_nile_region():
    basin = shape(_features(_load(BASIN_GEOJSON))[0]["geometry"]).buffer(0)
    # every reservoir water body sits inside the hydrological Nile basin
    for name, (lon, lat) in RESERVOIR_POINTS.items():
        assert basin.contains(Point(lon, lat)), f"{name} not inside basin"
    # the basin's own extent spans the Nile bbox region
    minx, miny, maxx, maxy = basin.bounds
    assert minx <= OBS_BASIN_BBOX[0] and maxx >= OBS_BASIN_BBOX[2]
    assert miny <= OBS_BASIN_BBOX[1] and maxy >= OBS_BASIN_BBOX[3]
    # and it covers the bulk of the observatory bbox interior (rectangular AOI
    # corners legitimately spill over the watershed divide, so allow < 100%)
    obb = box(*OBS_BASIN_BBOX)
    frac = basin.intersection(obb).area / obb.area
    assert frac > 0.8, f"basin covers only {frac:.2%} of observatory bbox"


def test_every_subbasin_within_basin():
    basin = shape(_features(_load(BASIN_GEOJSON))[0]["geometry"]).buffer(0.02)
    for f in _features(_load(SUBBASINS_GEOJSON)):
        geom = shape(f["geometry"]).buffer(0)
        assert basin.contains(geom), f"{f['properties']['id']} not within basin"


def test_every_feature_has_effective_support():
    for fc in (_load(BASIN_GEOJSON), _load(SUBBASINS_GEOJSON)):
        for f in _features(fc):
            props = f["properties"]
            assert props.get("effective_support"), props.get("id")
            assert props.get("id")
            assert props.get("name")


def test_config_lists_only_basin_and_subbasins():
    cfg = yaml.safe_load(REGIONS_YAML.read_text())
    ids = {cfg["basin"]["id"]}
    ids |= {s["id"] for s in cfg["subbasins"]}
    # NO per-reservoir region may appear (case-insensitive)
    upper = {i.upper() for i in ids}
    assert not (upper & FORBIDDEN_RESERVOIR_IDS), (
        f"per-reservoir GRACE region(s) leaked into config: "
        f"{upper & FORBIDDEN_RESERVOIR_IDS}"
    )
    assert cfg["basin"]["id"] == "nile_basin"
    assert 1 <= len(cfg["subbasins"]) <= 8


def test_config_every_region_has_effective_support():
    cfg = yaml.safe_load(REGIONS_YAML.read_text())
    assert cfg["basin"].get("effective_support")
    for s in cfg["subbasins"]:
        assert s.get("effective_support"), s.get("id")


def test_config_ids_match_geojson_ids():
    cfg = yaml.safe_load(REGIONS_YAML.read_text())
    geo_basin_id = _features(_load(BASIN_GEOJSON))[0]["properties"]["id"]
    geo_sub_ids = {f["properties"]["id"] for f in _features(_load(SUBBASINS_GEOJSON))}
    assert cfg["basin"]["id"] == geo_basin_id
    assert {s["id"] for s in cfg["subbasins"]} == geo_sub_ids
