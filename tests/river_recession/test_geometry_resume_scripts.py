from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

# GDAL is absent from the GEE-free CI env -- skip the module, never
# interrupt collection (pattern: tests/test_grace_raster_api.py).
pytest.importorskip("osgeo")
from osgeo import ogr, osr  # noqa: E402

from scripts.river_recession import build_cross_sections as cross_sections
from scripts.river_recession import build_river_centerline as centerline


REACH_ID = "white_nile_jebel_aulia_to_khartoum"


def _srs() -> osr.SpatialReference:
    value = osr.SpatialReference()
    value.ImportFromEPSG(4326)
    value.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    return value


def _line(points: list[tuple[float, float]]) -> ogr.Geometry:
    result = ogr.Geometry(ogr.wkbLineString)
    for x, y in points:
        result.AddPoint_2D(x, y)
    return result


def _write_config(path: Path) -> Path:
    path.write_text(
        "\n".join(
            [
                "reaches:",
                f"  - reach_id: {REACH_ID}",
                "    class: khartoum",
                "    planning_bbox_wgs84: [32.49, 15.49, 32.61, 15.51]",
                "    cross_section_spacing_km: [2, 5]",
                "cross_sections:",
                "  default_lengths_m:",
                "    khartoum: 6000",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return path


def _write_hydrorivers(path: Path) -> Path:
    dataset = ogr.GetDriverByName("GPKG").CreateDataSource(str(path))
    layer = dataset.CreateLayer("HydroRIVERS_v10_af", _srs(), ogr.wkbLineString)
    for name, kind in (
        ("HYRIV_ID", ogr.OFTInteger64),
        ("NEXT_DOWN", ogr.OFTInteger64),
        ("DIS_AV_CMS", ogr.OFTReal),
        ("LENGTH_KM", ogr.OFTReal),
        ("ORD_CLAS", ogr.OFTInteger),
    ):
        assert layer.CreateField(ogr.FieldDefn(name, kind)) == ogr.OGRERR_NONE
    segments = [
        (101, 102, 32.50, 32.53),
        (102, 103, 32.53, 32.56),
        (103, 0, 32.56, 32.59),
    ]
    for identifier, next_down, start_x, end_x in segments:
        feature = ogr.Feature(layer.GetLayerDefn())
        feature.SetField("HYRIV_ID", identifier)
        feature.SetField("NEXT_DOWN", next_down)
        feature.SetField("DIS_AV_CMS", 100.0)
        feature.SetField("LENGTH_KM", 3.2)
        feature.SetField("ORD_CLAS", 6)
        feature.SetGeometry(_line([(start_x, 15.50), (end_x, 15.50)]))
        assert layer.CreateFeature(feature) == ogr.OGRERR_NONE
    dataset = None
    return path


def _write_centerline(path: Path) -> Path:
    dataset = ogr.GetDriverByName("GPKG").CreateDataSource(str(path))
    layer = dataset.CreateLayer("centerline_by_reach", _srs(), ogr.wkbMultiLineString)
    for name in ("reach_id", "source_version", "centerline_version"):
        assert layer.CreateField(ogr.FieldDefn(name, ogr.OFTString)) == ogr.OGRERR_NONE
    feature = ogr.Feature(layer.GetLayerDefn())
    feature.SetField("reach_id", REACH_ID)
    feature.SetField("source_version", "TEST_ONLY")
    feature.SetField("centerline_version", "TEST_ONLY:v1")
    geometry = ogr.Geometry(ogr.wkbMultiLineString)
    geometry.AddGeometry(_line([(32.50, 15.50), (32.60, 15.50)]))
    feature.SetGeometry(geometry)
    assert layer.CreateFeature(feature) == ogr.OGRERR_NONE
    dataset = None
    return path


def _write_centerline_manifest(
    path: Path, source: Path, **overrides: object
) -> Path:
    payload: dict[str, object] = {
        "status": "AUTHORITATIVE_SOURCE_CENTERLINE_BUILT",
        "centerline_path": str(source.resolve()),
        "centerline_sha256": cross_sections.sha256(source),
        "approved_for_cross_sections": True,
        "candidate_reference_points_used": False,
    }
    payload.update(overrides)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _build_args(*arguments: str):
    return centerline.parser().parse_args(list(arguments))


def _cross_section_args(*arguments: str):
    return cross_sections.parser().parse_args(list(arguments))


def test_matching_source_validated_qc_is_accepted(tmp_path: Path):
    source = tmp_path / "HydroRIVERS_v10_af.gpkg"
    source.write_bytes(b"local test source")
    qc = tmp_path / "hydrorivers_source_qc.json"
    payload = {
        "status": "SOURCE_VALIDATED",
        "summary": {
            "essential_failure_count": 0,
            "centerline_processing_allowed": True,
        },
        "source": {
            "input_path": str(source.resolve()),
            "layer_name": "HydroRIVERS_v10_af",
            "file_sha256": {source.name: centerline.sha256(source)},
        },
    }
    qc.write_text(json.dumps(payload), encoding="utf-8")

    accepted = centerline.require_matching_source_qc(qc, source.resolve())

    assert accepted == payload


def test_source_validated_qc_allows_a_test_only_centerline_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    source = _write_hydrorivers(tmp_path / "HydroRIVERS_v10_af.gpkg")
    config = _write_config(tmp_path / "study.yaml")
    qc = tmp_path / "hydrorivers_source_qc.json"
    qc.write_text(
        json.dumps(
            {
                "status": "SOURCE_VALIDATED",
                "summary": {
                    "essential_failure_count": 0,
                    "centerline_processing_allowed": True,
                },
                "source": {
                    "input_path": str(source.resolve()),
                    "layer_name": "HydroRIVERS_v10_af",
                    "file_sha256": {source.name: centerline.sha256(source)},
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(centerline, "BUILD_QC", tmp_path / "unused_build_qc.csv")

    result = centerline.build(
        _build_args(
            "--source",
            str(source),
            "--config",
            str(config),
            "--qc-json",
            str(qc),
            "--output",
            str(tmp_path / "must_not_exist.gpkg"),
            "--reach-id",
            REACH_ID,
            "--dry-run",
            "--check",
        )
    )

    report = json.loads(capsys.readouterr().out)
    assert result == 0
    assert report["status"] == "DRY_RUN_PASS"
    assert report["reaches"][REACH_ID]["feature_count"] == 3
    assert not (tmp_path / "must_not_exist.gpkg").exists()
    assert not (tmp_path / "unused_build_qc.csv").exists()


@pytest.mark.parametrize(
    ("status", "failure_count", "allowed"),
    [
        ("SOURCE_VALIDATION_FAILED", 1, False),
        ("SOURCE_VALIDATED", 1, True),
        ("SOURCE_VALIDATED", 0, False),
    ],
)
def test_invalid_source_qc_is_rejected(
    tmp_path: Path, status: str, failure_count: int, allowed: bool
):
    source = tmp_path / "HydroRIVERS_v10_af.gpkg"
    source.write_bytes(b"local test source")
    qc = tmp_path / "hydrorivers_source_qc.json"
    qc.write_text(
        json.dumps(
            {
                "status": status,
                "summary": {
                    "essential_failure_count": failure_count,
                    "centerline_processing_allowed": allowed,
                },
                "source": {
                    "input_path": str(source.resolve()),
                    "file_sha256": {source.name: centerline.sha256(source)},
                },
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="does not report SOURCE_VALIDATED"):
        centerline.require_matching_source_qc(qc, source.resolve())


def test_source_qc_rejects_a_different_path_or_checksum(tmp_path: Path):
    source = tmp_path / "HydroRIVERS_v10_af.gpkg"
    source.write_bytes(b"local test source")
    other = tmp_path / "different.gpkg"
    other.write_bytes(source.read_bytes())
    qc = tmp_path / "hydrorivers_source_qc.json"
    payload = {
        "status": "SOURCE_VALIDATED",
        "summary": {
            "essential_failure_count": 0,
            "centerline_processing_allowed": True,
        },
        "source": {
            "input_path": str(other.resolve()),
            "file_sha256": {source.name: centerline.sha256(source)},
        },
    }
    qc.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(RuntimeError, match="different vector file"):
        centerline.require_matching_source_qc(qc, source.resolve())

    payload["source"]["input_path"] = str(source.resolve())
    payload["source"]["file_sha256"][source.name] = "0" * 64
    qc.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(RuntimeError, match="checksum differs"):
        centerline.require_matching_source_qc(qc, source.resolve())


def test_source_qc_detects_a_changed_shapefile_companion(tmp_path: Path):
    source = tmp_path / "HydroRIVERS_v10_af.shp"
    attributes = tmp_path / "HydroRIVERS_v10_af.dbf"
    source.write_bytes(b"test geometry bytes")
    attributes.write_bytes(b"validated attribute bytes")
    qc = tmp_path / "hydrorivers_source_qc.json"
    payload = {
        "status": "SOURCE_VALIDATED",
        "summary": {
            "essential_failure_count": 0,
            "centerline_processing_allowed": True,
        },
        "source": {
            "input_path": str(source.resolve()),
            "file_sha256": {
                source.name: centerline.sha256(source),
                attributes.name: centerline.sha256(attributes),
            },
        },
    }
    qc.write_text(json.dumps(payload), encoding="utf-8")
    assert centerline.require_matching_source_qc(qc, source.resolve()) == payload

    attributes.write_bytes(b"attributes changed after validation")
    with pytest.raises(RuntimeError, match=r"companion checksum differs.*\.dbf"):
        centerline.require_matching_source_qc(qc, source.resolve())


def test_centerline_build_rejects_missing_source(tmp_path: Path):
    missing = tmp_path / "missing_hydrorivers.gpkg"

    with pytest.raises(SystemExit, match="SOURCE_VALIDATION_FAILED"):
        centerline.build(
            _build_args(
                "--source",
                str(missing),
                "--qc-json",
                str(tmp_path / "missing_qc.json"),
                "--dry-run",
            )
        )


def test_choose_chain_selects_the_connected_major_path():
    features = {
        101: {"next_down": 102, "discharge": 100.0, "length_km": 2.0},
        102: {"next_down": 103, "discharge": 110.0, "length_km": 3.0},
        103: {"next_down": None, "discharge": 120.0, "length_km": 4.0},
        201: {"next_down": 102, "discharge": 10.0, "length_km": 20.0},
    }

    selected, detail = centerline.choose_chain(features)

    assert selected == [101, 102, 103]
    assert detail["status"] == "PASS"
    assert detail["reason"] == "SELECTED_CONNECTED_SOURCE_PATH"
    assert detail["major_count"] == 3


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        (-1.0, (0.0, 0.0)),
        (50.0, (50.0, 0.0)),
        (150.0, (100.0, 50.0)),
        (250.0, (100.0, 100.0)),
    ],
)
def test_point_at_follows_polyline_distance(
    target: float, expected: tuple[float, float]
):
    line = _line([(0.0, 0.0), (100.0, 0.0), (100.0, 100.0)])

    assert cross_sections.point_at(line, target) == pytest.approx(expected)


def test_cross_section_run_rejects_missing_centerline(tmp_path: Path):
    config = _write_config(tmp_path / "study.yaml")

    with pytest.raises(SystemExit, match="AUTHORITATIVE_CENTERLINE_MISSING"):
        cross_sections.run(
            _cross_section_args(
                "--config",
                str(config),
                "--centerline",
                str(tmp_path / "missing.gpkg"),
                "--output",
                str(tmp_path / "unused.gpkg"),
                "--dry-run",
            )
        )


def test_cross_section_run_requires_an_authoritative_manifest(tmp_path: Path):
    config = _write_config(tmp_path / "study.yaml")
    source = _write_centerline(tmp_path / "centerline.gpkg")

    with pytest.raises(SystemExit, match="AUTHORITATIVE_CENTERLINE_MANIFEST_MISSING"):
        cross_sections.run(
            _cross_section_args(
                "--config",
                str(config),
                "--centerline",
                str(source),
                "--centerline-manifest",
                str(tmp_path / "missing_manifest.json"),
                "--output",
                str(tmp_path / "unused.gpkg"),
                "--dry-run",
            )
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"centerline_sha256": "0" * 64},
        {"candidate_reference_points_used": True},
        {"approved_for_cross_sections": False},
        {"status": "UNAPPROVED_TEST_CENTERLINE"},
    ],
)
def test_cross_section_run_rejects_manifest_lineage_mismatch(
    tmp_path: Path, overrides: dict[str, object]
):
    config = _write_config(tmp_path / "study.yaml")
    source = _write_centerline(tmp_path / "centerline.gpkg")
    manifest = _write_centerline_manifest(
        tmp_path / "centerline_manifest.json", source, **overrides
    )

    with pytest.raises(SystemExit, match="AUTHORITATIVE_CENTERLINE_MANIFEST_INVALID"):
        cross_sections.run(
            _cross_section_args(
                "--config",
                str(config),
                "--centerline",
                str(source),
                "--centerline-manifest",
                str(manifest),
                "--output",
                str(tmp_path / "unused.gpkg"),
                "--dry-run",
            )
        )


def test_generated_sections_are_locally_perpendicular_and_test_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    config = _write_config(tmp_path / "study.yaml")
    source = _write_centerline(tmp_path / "centerline.gpkg")
    manifest = _write_centerline_manifest(
        tmp_path / "centerline_manifest.json", source
    )
    output = tmp_path / "cross_sections.gpkg"
    qc_output = tmp_path / "cross_sections_qc.csv"
    monkeypatch.setattr(cross_sections, "QC_OUTPUT", qc_output)

    result = cross_sections.run(
        _cross_section_args(
            "--config",
            str(config),
            "--centerline",
            str(source),
            "--centerline-manifest",
            str(manifest),
            "--output",
            str(output),
            "--check",
        )
    )

    assert result == 0
    assert output.exists()
    assert qc_output.exists()
    dataset = ogr.Open(str(output), 0)
    layer = dataset.GetLayerByName("cross_sections")
    assert layer is not None
    assert layer.GetFeatureCount() > 0
    feature = next(iter(layer))
    section = feature.GetGeometryRef().Clone()
    envelope = section.GetEnvelope()
    projected = cross_sections.utm_for(
        (envelope[0] + envelope[1]) / 2.0,
        (envelope[2] + envelope[3]) / 2.0,
    )
    section_projected = cross_sections.transformed(section, _srs(), projected)
    source_line = cross_sections.transformed(
        _line([(32.50, 15.50), (32.60, 15.50)]), _srs(), projected
    )
    sx = section_projected.GetX(1) - section_projected.GetX(0)
    sy = section_projected.GetY(1) - section_projected.GetY(0)
    tx = source_line.GetX(1) - source_line.GetX(0)
    ty = source_line.GetY(1) - source_line.GetY(0)
    normalized_dot = abs(sx * tx + sy * ty) / (
        math.hypot(sx, sy) * math.hypot(tx, ty)
    )
    expected_gis_azimuth = (90.0 - math.degrees(math.atan2(sy, sx))) % 360.0
    stored_gis_azimuth = feature.GetFieldAsDouble("azimuth")

    assert normalized_dot < 1e-6
    assert section_projected.Length() == pytest.approx(6000.0, abs=0.05)
    assert stored_gis_azimuth == pytest.approx(expected_gis_azimuth, abs=1e-6)
    assert min(stored_gis_azimuth, 360.0 - stored_gis_azimuth) < 1.0
    dataset = None
