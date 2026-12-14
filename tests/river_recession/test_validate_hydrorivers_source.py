from __future__ import annotations

import json
from pathlib import Path

import pytest

# GDAL is absent from the GEE-free CI env -- skip the module, never
# interrupt collection (pattern: tests/test_grace_raster_api.py).
pytest.importorskip("osgeo")
from osgeo import ogr, osr  # noqa: E402

from scripts.river_recession import validate_hydrorivers_source as validator


def _srs() -> osr.SpatialReference:
    value = osr.SpatialReference()
    value.ImportFromEPSG(4326)
    value.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    return value


def _polygon(min_x: float, min_y: float, max_x: float, max_y: float) -> ogr.Geometry:
    ring = ogr.Geometry(ogr.wkbLinearRing)
    for x, y in (
        (min_x, min_y),
        (max_x, min_y),
        (max_x, max_y),
        (min_x, max_y),
        (min_x, min_y),
    ):
        ring.AddPoint_2D(x, y)
    result = ogr.Geometry(ogr.wkbPolygon)
    result.AddGeometry(ring)
    return result


def _create_references(root: Path) -> tuple[Path, Path]:
    aoi = root / "planning.gpkg"
    driver = ogr.GetDriverByName("GPKG")
    dataset = driver.CreateDataSource(str(aoi))
    layer = dataset.CreateLayer("study_aoi_preview", _srs(), ogr.wkbPolygon)
    layer.CreateField(ogr.FieldDefn("reach_id", ogr.OFTString))
    for index, reach_id in enumerate(validator.EXPECTED_REACH_IDS):
        feature = ogr.Feature(layer.GetLayerDefn())
        feature.SetField("reach_id", reach_id)
        feature.SetGeometry(_polygon(float(index), 0.0, float(index + 1), 1.0))
        assert layer.CreateFeature(feature) == ogr.OGRERR_NONE
    dataset = None

    nile = root / "nile_basin.geojson"
    driver = ogr.GetDriverByName("GeoJSON")
    dataset = driver.CreateDataSource(str(nile))
    layer = dataset.CreateLayer("nile_basin", _srs(), ogr.wkbPolygon)
    layer.CreateField(ogr.FieldDefn("id", ogr.OFTString))
    feature = ogr.Feature(layer.GetLayerDefn())
    feature.SetField("id", "nile")
    feature.SetGeometry(_polygon(-1.0, -1.0, 11.0, 2.0))
    assert layer.CreateFeature(feature) == ogr.OGRERR_NONE
    dataset = None
    return aoi, nile


def _create_source(
    root: Path,
    *,
    suffix: str = ".gpkg",
    omit_fields: set[str] | None = None,
    duplicate_id: bool = False,
    with_crs: bool = True,
) -> Path:
    omit_fields = omit_fields or set()
    drivers = {".gpkg": "GPKG", ".shp": "ESRI Shapefile", ".geojson": "GeoJSON"}
    target = root / f"HydroRIVERS_v10_af{suffix}"
    dataset = ogr.GetDriverByName(drivers[suffix]).CreateDataSource(str(target))
    layer = dataset.CreateLayer("HydroRIVERS_v10_af", _srs() if with_crs else None, ogr.wkbLineString)
    field_types = {
        "HYRIV_ID": ogr.OFTInteger64,
        "NEXT_DOWN": ogr.OFTInteger64,
        "MAIN_RIV": ogr.OFTInteger64,
        "LENGTH_KM": ogr.OFTReal,
        "DIST_DN_KM": ogr.OFTReal,
        "ORD_STRA": ogr.OFTInteger,
        "UPLAND_SKM": ogr.OFTReal,
        "HYBAS_L12": ogr.OFTInteger64,
        "DIST_UP_KM": ogr.OFTReal,
        "CATCH_SKM": ogr.OFTReal,
        "ENDORHEIC": ogr.OFTInteger,
        "DIS_AV_CMS": ogr.OFTReal,
        "ORD_CLAS": ogr.OFTInteger,
        "ORD_FLOW": ogr.OFTInteger,
    }
    for name, field_type in field_types.items():
        if name not in omit_fields:
            assert layer.CreateField(ogr.FieldDefn(name, field_type)) == ogr.OGRERR_NONE

    for index in range(10):
        feature = ogr.Feature(layer.GetLayerDefn())
        identifier = 100 if duplicate_id and index in {0, 1} else 100 + index
        values = {
            "HYRIV_ID": identifier,
            "NEXT_DOWN": 100 + index + 1 if index < 9 else 0,
            "MAIN_RIV": 100,
            "LENGTH_KM": 1.0,
            "DIST_DN_KM": float(9 - index),
            "ORD_STRA": 6,
            "UPLAND_SKM": 1000.0 + index,
            "HYBAS_L12": 101001001001,
            "DIST_UP_KM": float(index),
            "CATCH_SKM": 10.0,
            "ENDORHEIC": 0,
            "DIS_AV_CMS": 50.0,
            "ORD_CLAS": 6,
            "ORD_FLOW": 6,
        }
        for name, value in values.items():
            if name not in omit_fields:
                feature.SetField(name, value)
        geometry = ogr.Geometry(ogr.wkbLineString)
        geometry.AddPoint_2D(index + 0.1, 0.5)
        geometry.AddPoint_2D(index + 0.9, 0.5)
        feature.SetGeometry(geometry)
        assert layer.CreateFeature(feature) == ogr.OGRERR_NONE
    dataset = None
    return target


def _checks(report: dict) -> dict[str, dict]:
    return {row["check_id"]: row for row in report["checks"]}


@pytest.mark.parametrize("suffix", [".gpkg", ".geojson", ".shp"])
def test_valid_local_vector_formats_pass(tmp_path: Path, suffix: str):
    aoi, nile = _create_references(tmp_path)
    source = _create_source(tmp_path, suffix=suffix)

    report = validator.validate_source(source, aoi_path=aoi, nile_basin_path=nile)

    assert report["status"] == "SOURCE_VALIDATED"
    assert report["network_access_attempted"] is False
    assert report["centerline_created"] is False
    assert report["summary"]["essential_failure_count"] == 0
    assert _checks(report)["HR-COV-001"]["result"] == {
        reach_id: 1 for reach_id in validator.EXPECTED_REACH_IDS
    }


def test_directory_input_resolves_officially_named_shapefile(tmp_path: Path):
    package = tmp_path / "hydrorivers_africa_v10"
    package.mkdir()
    aoi, nile = _create_references(tmp_path)
    _create_source(package, suffix=".shp")

    report = validator.validate_source(package, aoi_path=aoi, nile_basin_path=nile)

    assert report["status"] == "SOURCE_VALIDATED"
    assert report["source"]["input_kind"] == "shp"
    required_files = {
        "HydroRIVERS_v10_af.shp",
        "HydroRIVERS_v10_af.shx",
        "HydroRIVERS_v10_af.dbf",
        "HydroRIVERS_v10_af.prj",
    }
    assert required_files <= set(report["source"]["companion_files"])


def test_missing_topology_field_is_essential_failure(tmp_path: Path):
    aoi, nile = _create_references(tmp_path)
    source = _create_source(tmp_path, omit_fields={"NEXT_DOWN"})

    report = validator.validate_source(source, aoi_path=aoi, nile_basin_path=nile)

    assert report["status"] == "SOURCE_VALIDATION_FAILED"
    schema_check = _checks(report)["HR-FLD-001"]
    assert schema_check["status"] == "FAIL"
    assert "NEXT_DOWN" in schema_check["result"]
    assert report["summary"]["centerline_processing_allowed"] is False


def test_duplicate_hyriv_identifier_is_essential_failure(tmp_path: Path):
    aoi, nile = _create_references(tmp_path)
    source = _create_source(tmp_path, duplicate_id=True)

    report = validator.validate_source(source, aoi_path=aoi, nile_basin_path=nile)

    assert report["status"] == "SOURCE_VALIDATION_FAILED"
    duplicate_check = _checks(report)["HR-GEO-002"]
    assert duplicate_check["status"] == "FAIL"
    assert duplicate_check["result"]["duplicate_hyriv_id_count"] == 1


def test_dry_run_writes_nothing_and_rejects_remote_input(tmp_path: Path, capsys):
    source = _create_source(tmp_path)
    output = tmp_path / "qc"

    code = validator.main(["--input", str(source), "--output-dir", str(output), "--dry-run"])
    dry_run = json.loads(capsys.readouterr().out)
    assert code == 0
    assert dry_run["status"] == "DRY_RUN"
    assert dry_run["network_access_attempted"] is False
    assert not output.exists()

    code = validator.main(["--input", "https://example.invalid/HydroRIVERS.shp", "--dry-run"])
    rejected = json.loads(capsys.readouterr().out)
    assert code == 2
    assert rejected["status"] == "SOURCE_VALIDATION_FAILED"
    assert "REMOTE_INPUT_PROHIBITED" in rejected["error"]


def test_check_mode_emits_consistent_csv_and_json(tmp_path: Path):
    aoi, nile = _create_references(tmp_path)
    source = _create_source(tmp_path)
    output = tmp_path / "qc"
    source_checksum_before = validator.sha256_file(source)

    code = validator.main(
        [
            "--input",
            str(source),
            "--aoi",
            str(aoi),
            "--nile-basin",
            str(nile),
            "--output-dir",
            str(output),
            "--check",
        ]
    )

    assert code == 0
    csv_path = output / validator.DEFAULT_CSV
    json_path = output / validator.DEFAULT_JSON
    assert csv_path.exists()
    assert json_path.exists()
    stored = json.loads(json_path.read_text(encoding="utf-8"))
    assert stored["status"] == "SOURCE_VALIDATED"
    assert stored["summary"]["check_count"] > 10
    assert validator.sha256_file(source) == source_checksum_before
    assert not (output / "river_centerline.gpkg").exists()
