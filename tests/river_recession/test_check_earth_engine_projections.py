from __future__ import annotations

import json
import sys
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from scripts.river_recession import check_earth_engine_projections as smoke


SIGNED_URL = (
    "https://earthengine.googleapis.com/v1alpha/projects/test/thumbnails/"
    "signed?token=DO_NOT_LOG_OR_FETCH"
)


class _ServerValue:
    def __init__(self, value: Any, error: BaseException | None = None) -> None:
        self.value = value
        self.error = error

    def getInfo(self) -> Any:
        if self.error is not None:
            raise self.error
        return self.value


class _GeometryValue(_ServerValue):
    pass


class _GeometryFacade:
    def __init__(self, owner: "_FakeEE") -> None:
        self.owner = owner

    def BBox(self, west: float, south: float, east: float, north: float) -> _GeometryValue:
        self.owner.bbox_calls.append((west, south, east, north))
        return _GeometryValue(
            {
                "type": "Polygon",
                "coordinates": [
                    [
                        [west, south],
                        [east, south],
                        [east, north],
                        [west, north],
                        [west, south],
                    ]
                ],
            },
            self.owner.geometry_error,
        )

    def Rectangle(self, *_args: Any, **_kwargs: Any) -> None:  # pragma: no cover - must never be reached
        self.owner.rectangle_calls += 1
        raise AssertionError("Geometry.Rectangle is prohibited by the projection contract")


class _ProjectionValue(_ServerValue):
    pass


class _ReductionValue(_ServerValue):
    def get(self, key: str) -> _ServerValue:
        if self.error is not None:
            return _ServerValue(None, self.error)
        value = self.value.get(key) if isinstance(self.value, Mapping) else None
        return _ServerValue(value)


class _ImageValue:
    def __init__(self, owner: "_FakeEE", kind: str) -> None:
        self.owner = owner
        self.kind = kind

    def toUint8(self) -> "_ImageValue":
        self.owner.uint8_calls += 1
        return self

    def rename(self, _name: str) -> "_ImageValue":
        return self

    def clip(self, _geometry: _GeometryValue) -> "_ImageValue":
        return self

    def getDownloadURL(self, parameters: Mapping[str, Any]) -> str:
        self.owner.download_url_calls.append(dict(parameters))
        if self.owner.download_url_error is not None:
            raise self.owner.download_url_error
        return SIGNED_URL

    def reduceRegion(self, **parameters: Any) -> _ReductionValue:
        self.owner.reduce_region_calls.append(dict(parameters))
        return _ReductionValue(
            {"constant": 900.0},
            self.owner.area_reduction_error,
        )


class _ImageFacade:
    def __init__(self, owner: "_FakeEE") -> None:
        self.owner = owner

    def constant(self, value: int) -> _ImageValue:
        self.owner.constant_values.append(value)
        return _ImageValue(self.owner, "constant")

    def pixelArea(self) -> _ImageValue:
        self.owner.pixel_area_calls += 1
        return _ImageValue(self.owner, "pixel_area")


class _ReducerFacade:
    @staticmethod
    def sum() -> tuple[str]:
        return ("sum",)


class _ExportTrap:
    def __init__(self, owner: "_FakeEE") -> None:
        self.owner = owner

    def __getattr__(self, _name: str) -> Any:  # pragma: no cover - must never be reached
        self.owner.batch_export_calls += 1
        raise AssertionError("Earth Engine batch export is prohibited in the smoke test")


class _BatchTrap:
    def __init__(self, owner: "_FakeEE") -> None:
        self.Export = _ExportTrap(owner)


class _FakeEE:
    def __init__(
        self,
        *,
        initialization_error: BaseException | None = None,
        geometry_error: BaseException | None = None,
        projection_error_for: str | None = None,
        download_url_error: BaseException | None = None,
        area_reduction_error: BaseException | None = None,
    ) -> None:
        self.initialization_error = initialization_error
        self.geometry_error = geometry_error
        self.projection_error_for = projection_error_for
        self.download_url_error = download_url_error
        self.area_reduction_error = area_reduction_error
        self.initialize_calls: list[dict[str, Any]] = []
        self.bbox_calls: list[tuple[float, float, float, float]] = []
        self.rectangle_calls = 0
        self.projection_calls: list[str] = []
        self.constant_values: list[int] = []
        self.uint8_calls = 0
        self.pixel_area_calls = 0
        self.download_url_calls: list[dict[str, Any]] = []
        self.reduce_region_calls: list[dict[str, Any]] = []
        self.batch_export_calls = 0
        self.Geometry = _GeometryFacade(self)
        self.Image = _ImageFacade(self)
        self.Reducer = _ReducerFacade()
        self.batch = _BatchTrap(self)

    def Initialize(self, **kwargs: Any) -> None:
        self.initialize_calls.append(dict(kwargs))
        if self.initialization_error is not None:
            raise self.initialization_error

    def Projection(self, crs: str) -> _ProjectionValue:
        self.projection_calls.append(crs)
        error = None
        if crs == self.projection_error_for:
            error = RuntimeError("Projection: The CRS of a map projection could not be parsed")
        return _ProjectionValue({"type": "Projection", "crs": crs}, error)


def _run(fake: _FakeEE, **overrides: Any) -> dict[str, Any]:
    parameters: dict[str, Any] = {
        "ee_module": fake,
        "project_id": "gerd-498707",
        "bbox": (32.47, 15.55, 32.49, 15.57),
        "geometry_crs": "EPSG:4326",
        "output_crs": "EPSG:32636",
        "area_crs": "EPSG:32636",
    }
    parameters.update(overrides)
    return smoke.run_projection_smoke_test(**parameters)


def test_successful_smoke_check_uses_only_bounded_non_export_operations(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    network_fetches: list[str] = []

    def reject_url_fetch(url: Any, *_args: Any, **_kwargs: Any) -> None:
        network_fetches.append(str(url))
        raise AssertionError("the signed URL must not be downloaded")

    monkeypatch.setattr(urllib.request, "urlopen", reject_url_fetch)
    fake = _FakeEE()

    result = _run(fake)

    assert result["initialized"] is True
    assert result["project_id"] == "gerd-498707"
    assert result["geometry_bbox_evaluated"] is True
    assert result["epsg_4326_parsed"] is True
    assert result["epsg_32636_parsed"] is True
    assert result["epsg_6933_parsed"] is True
    assert result["bounded_download_url_generated"] is True
    assert result["signed_url_logged"] is False
    assert result["area_reduction_evaluated"] is True
    assert result["area_reduction_crs"] == "EPSG:32636"
    assert result["batch_tasks_submitted"] == 0
    assert result["error_type"] is None
    assert result["error_message_sanitized"] is None
    assert result["overall_status"] == "PASS"
    assert result["checked_at"]
    assert fake.initialize_calls == [{"project": "gerd-498707"}]
    assert fake.bbox_calls == [(32.47, 15.55, 32.49, 15.57)]
    assert fake.rectangle_calls == 0
    assert fake.projection_calls == ["EPSG:4326", "EPSG:32636", "EPSG:6933"]
    assert fake.constant_values == [1]
    assert fake.uint8_calls == 1
    assert len(fake.download_url_calls) == 1
    download_request = fake.download_url_calls[0]
    assert download_request["region"] is not None
    assert download_request["crs"] == "EPSG:32636"
    assert download_request["scale"] == 10
    assert download_request["format"] == "GEO_TIFF"
    assert len(fake.reduce_region_calls) == 1
    reduction_request = fake.reduce_region_calls[0]
    assert reduction_request["geometry"] is not None
    assert reduction_request["crs"] == "EPSG:32636"
    assert reduction_request["scale"] == 30
    assert fake.batch_export_calls == 0
    assert network_fetches == []
    assert SIGNED_URL not in json.dumps(result, sort_keys=True)
    captured = capsys.readouterr()
    assert SIGNED_URL not in captured.out
    assert SIGNED_URL not in captured.err
    assert smoke.result_exit_code(result) == 0


@pytest.mark.parametrize(
    ("field", "value", "expected_error"),
    [
        ("geometry_crs", None, "GEOMETRY_CRS_FAILED"),
        ("geometry_crs", "EPSG::4326", "GEOMETRY_CRS_FAILED"),
        ("output_crs", {"crs": "EPSG:32636"}, "OUTPUT_GRID_REQUEST_FAILED"),
        ("output_crs", "EPSG:32636\n", "OUTPUT_GRID_REQUEST_FAILED"),
        ("area_crs", 32636, "AREA_REDUCTION_REQUEST_FAILED"),
        ("area_crs", "WKT[EPSG:32636]", "AREA_REDUCTION_REQUEST_FAILED"),
    ],
)
def test_malformed_crs_fails_before_earth_engine_initialization(
    field: str,
    value: Any,
    expected_error: str,
) -> None:
    fake = _FakeEE()

    result = _run(fake, **{field: value})

    assert result["initialized"] is False
    assert result["overall_status"] == "FAIL"
    assert result["error_type"] == expected_error
    assert result["error_message_sanitized"]
    assert fake.initialize_calls == []
    assert fake.bbox_calls == []
    assert fake.projection_calls == []
    assert fake.download_url_calls == []
    assert fake.reduce_region_calls == []
    assert fake.batch_export_calls == 0
    assert smoke.result_exit_code(result) != 0


@pytest.mark.parametrize(
    ("fake", "expected_error", "expected_initialized"),
    [
        (
            _FakeEE(initialization_error=RuntimeError("credential initialization failed")),
            "EARTH_ENGINE_INITIALIZATION_FAILED",
            False,
        ),
        (
            _FakeEE(geometry_error=RuntimeError("Geometry projection evaluation failed")),
            "GEOMETRY_CRS_FAILED",
            True,
        ),
        (
            _FakeEE(projection_error_for="EPSG:32636"),
            "PROJECTION_SERVER_PARSE_FAILED",
            True,
        ),
        (
            _FakeEE(download_url_error=RuntimeError("output grid request failed")),
            "OUTPUT_GRID_REQUEST_FAILED",
            True,
        ),
        (
            _FakeEE(area_reduction_error=RuntimeError("area projection failed")),
            "AREA_REDUCTION_REQUEST_FAILED",
            True,
        ),
    ],
)
def test_each_failure_stage_has_the_exact_classification(
    fake: _FakeEE,
    expected_error: str,
    expected_initialized: bool,
) -> None:
    result = _run(fake)

    assert result["overall_status"] == "FAIL"
    assert result["error_type"] == expected_error
    assert result["error_type"] != "EARTH_ENGINE_CATALOG_QUERY_FAILED"
    assert result["initialized"] is expected_initialized
    assert result["batch_tasks_submitted"] == 0
    assert fake.batch_export_calls == 0
    assert smoke.result_exit_code(result) != 0


def test_exit_code_is_nonzero_if_any_required_success_field_is_missing_or_invalid() -> None:
    valid = _run(_FakeEE())
    required_successes = (
        "initialized",
        "geometry_bbox_evaluated",
        "epsg_4326_parsed",
        "epsg_32636_parsed",
        "bounded_download_url_generated",
        "area_reduction_evaluated",
    )

    for field in required_successes:
        invalid = dict(valid)
        invalid[field] = False
        assert smoke.result_exit_code(invalid) != 0, field

    signed_url_leak = dict(valid, signed_url_logged=True)
    assert smoke.result_exit_code(signed_url_leak) != 0
    submitted_task = dict(valid, batch_tasks_submitted=1)
    assert smoke.result_exit_code(submitted_task) != 0
    wrong_project = dict(valid, project_id="wrong-project")
    assert smoke.result_exit_code(wrong_project) != 0
    wrong_area_crs = dict(valid, area_reduction_crs="EPSG:6933")
    assert smoke.result_exit_code(wrong_area_crs) != 0
    latent_error = dict(valid, error_type="PROJECTION_SERVER_PARSE_FAILED")
    assert smoke.result_exit_code(latent_error) != 0
    wrong_status = dict(valid, overall_status="FAIL")
    assert smoke.result_exit_code(wrong_status) != 0


def test_source_contract_prohibits_rectangle_downloads_and_batch_exports() -> None:
    source = Path(smoke.__file__).read_text(encoding="utf-8")

    assert "Geometry.BBox" in source
    assert "Geometry.Rectangle" not in source
    assert "urlopen(" not in source
    assert "requests.get(" not in source
    assert "requests.request(" not in source
    assert ".start()" not in source
    assert "batch.Export" not in source
    assert "EARTH_ENGINE_CATALOG_QUERY_FAILED" not in source


def test_main_writes_qc_but_never_persists_or_prints_signed_url(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake = _FakeEE()
    target = tmp_path / "earth_engine_projection_smoke_qc.json"
    monkeypatch.setitem(sys.modules, "ee", fake)

    exit_code = smoke.main(["--check", "--output", str(target)])

    assert exit_code == 0
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["overall_status"] == "PASS"
    assert payload["signed_url_logged"] is False
    assert SIGNED_URL not in target.read_text(encoding="utf-8")
    captured = capsys.readouterr()
    assert SIGNED_URL not in captured.out
    assert SIGNED_URL not in captured.err
    assert fake.batch_export_calls == 0


def test_legacy_epsg_6933_failure_is_diagnostic_and_does_not_skip_production_checks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeEE(projection_error_for="EPSG:6933")
    target = tmp_path / "earth_engine_projection_smoke_qc.json"
    monkeypatch.setitem(sys.modules, "ee", fake)

    exit_code = smoke.main(["--check", "--output", str(target)])

    assert exit_code == 0
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["overall_status"] == "PASS"
    assert payload["error_type"] is None
    assert payload["epsg_6933_parsed"] is False
    assert payload["legacy_epsg_6933_supported"] is False
    assert payload["legacy_epsg_6933_error_type"] == "LEGACY_AREA_CRS_UNSUPPORTED"
    assert payload["bounded_download_url_generated"] is True
    assert payload["area_reduction_evaluated"] is True
    assert payload["area_reduction_crs"] == "EPSG:32636"
    assert payload["batch_tasks_submitted"] == 0
    assert len(fake.download_url_calls) == 1
    assert len(fake.reduce_region_calls) == 1
    assert fake.batch_export_calls == 0


def test_output_grid_failure_does_not_skip_epsg_32636_area_reduction() -> None:
    fake = _FakeEE(download_url_error=RuntimeError("output request failed"))

    result = _run(fake)

    assert result["overall_status"] == "FAIL"
    assert result["error_type"] == "OUTPUT_GRID_REQUEST_FAILED"
    assert result["bounded_download_url_generated"] is False
    assert result["area_reduction_evaluated"] is True
    assert result["area_reduction_crs"] == "EPSG:32636"
    assert len(fake.reduce_region_calls) == 1
    assert fake.batch_export_calls == 0


def test_epsg_32636_projection_failure_does_not_skip_independent_requests() -> None:
    fake = _FakeEE(projection_error_for="EPSG:32636")

    result = _run(fake)

    assert result["overall_status"] == "FAIL"
    assert result["error_type"] == "PROJECTION_SERVER_PARSE_FAILED"
    assert result["epsg_32636_parsed"] is False
    assert result["bounded_download_url_generated"] is True
    assert result["area_reduction_evaluated"] is True
    assert result["area_reduction_crs"] == "EPSG:32636"
    assert len(fake.download_url_calls) == 1
    assert len(fake.reduce_region_calls) == 1
    assert fake.batch_export_calls == 0
