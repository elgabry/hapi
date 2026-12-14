from __future__ import annotations

import builtins
import importlib
import sys
from collections.abc import Callable
from pathlib import Path

import pytest


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def offline_contract_functions() -> tuple[
    Callable[[object], str],
    Callable[[BaseException | str], str],
]:
    """Import only the offline contracts while prohibiting any ``ee`` import."""
    earth_engine_modules_before = {
        name for name in sys.modules if name == "ee" or name.startswith("ee.")
    }
    earth_engine_import_attempts: list[str] = []
    real_import = builtins.__import__

    def guarded_import(
        name: str,
        globals_: dict[str, object] | None = None,
        locals_: dict[str, object] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> object:
        if name == "ee" or name.startswith("ee."):
            earth_engine_import_attempts.append(name)
            raise AssertionError("Earth Engine import is prohibited in this offline test")
        return real_import(name, globals_, locals_, fromlist, level)

    builtins.__import__ = guarded_import
    try:
        crs_module = importlib.import_module(
            "scripts.river_recession.earth_engine_crs"
        )
        access_module = importlib.import_module(
            "scripts.river_recession.check_earth_engine_access"
        )
    finally:
        builtins.__import__ = real_import

    assert earth_engine_import_attempts == []
    earth_engine_modules_after = {
        name for name in sys.modules if name == "ee" or name.startswith("ee.")
    }
    assert earth_engine_modules_after == earth_engine_modules_before
    assert "ee.Initialize" not in Path(crs_module.__file__).read_text(encoding="utf-8")

    canonicalizer = crs_module.canonicalize_earth_engine_crs
    classifier = access_module.classify_error
    assert callable(canonicalizer)
    assert callable(classifier)
    return canonicalizer, classifier


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("EPSG:4326", "EPSG:4326"),
        (" epsg:6933 ", "EPSG:6933"),
        ("\tEpSg:32636\t", "EPSG:32636"),
        ("EPSG:1234", "EPSG:1234"),
        ("EPSG:123456", "EPSG:123456"),
    ],
)
def test_canonicalize_earth_engine_crs_accepts_only_canonical_epsg_forms(
    offline_contract_functions: tuple[
        Callable[[object], str], Callable[[BaseException | str], str]
    ],
    value: str,
    expected: str,
) -> None:
    canonicalizer, _ = offline_contract_functions
    result = canonicalizer(value)
    assert result == expected
    assert type(result) is str


def test_canonicalize_earth_engine_crs_returns_builtin_str_for_subclass(
    offline_contract_functions: tuple[
        Callable[[object], str], Callable[[BaseException | str], str]
    ],
) -> None:
    class CrsString(str):
        pass

    canonicalizer, _ = offline_contract_functions
    result = canonicalizer(CrsString(" epsg:32636 "))
    assert result == "EPSG:32636"
    assert type(result) is str


@pytest.mark.parametrize(
    "value",
    [
        None,
        4326,
        4326.0,
        True,
        b"EPSG:4326",
        Path("EPSG:4326"),
        ["EPSG:4326"],
        {"crs": "EPSG:4326"},
    ],
)
def test_canonicalize_earth_engine_crs_rejects_non_strings(
    offline_contract_functions: tuple[
        Callable[[object], str], Callable[[BaseException | str], str]
    ],
    value: object,
) -> None:
    canonicalizer, _ = offline_contract_functions
    with pytest.raises((TypeError, ValueError)):
        canonicalizer(value)


@pytest.mark.parametrize(
    "value",
    [
        "",
        " ",
        "\t",
        "EPSG:123",
        "EPSG:1234567",
        "EPSG::4326",
        "EPSG:4326:3857",
        "EPSG: 4326",
        "EPSG 4326",
        "4326",
        "urn:ogc:def:crs:EPSG::4326",
        'GEOGCS["WGS 84",DATUM["WGS_1984"]]',
        'PROJCS["WGS 84 / UTM zone 36N",GEOGCS["WGS 84"]]',
    ],
)
def test_canonicalize_earth_engine_crs_rejects_non_epsg_strings(
    offline_contract_functions: tuple[
        Callable[[object], str], Callable[[BaseException | str], str]
    ],
    value: str,
) -> None:
    canonicalizer, _ = offline_contract_functions
    with pytest.raises((TypeError, ValueError)):
        canonicalizer(value)


@pytest.mark.parametrize(
    "value",
    [
        "EPSG:4326\n",
        "\nEPSG:4326",
        "EPSG:\n4326",
        "EPSG:4326\r",
        "EPSG:4326\r\n",
        "EPSG:4326\v",
        "EPSG:4326\f",
        "EPSG:4326\x85",
        "EPSG:4326\u2028",
        "EPSG:4326\u2029",
    ],
)
def test_canonicalize_earth_engine_crs_rejects_line_breaks(
    offline_contract_functions: tuple[
        Callable[[object], str], Callable[[BaseException | str], str]
    ],
    value: str,
) -> None:
    canonicalizer, _ = offline_contract_functions
    with pytest.raises((TypeError, ValueError)):
        canonicalizer(value)


def test_projection_parse_errors_have_a_precise_classification_without_masking_network_or_auth(
    offline_contract_functions: tuple[
        Callable[[object], str], Callable[[BaseException | str], str]
    ],
) -> None:
    _, classify_error = offline_contract_functions

    assert (
        classify_error("Projection: The CRS of a map projection could not be parsed")
        == "EARTH_ENGINE_PROJECTION_PARSE_FAILED"
    )
    assert (
        classify_error("NameResolutionError: name resolution failed")
        == "EARTH_ENGINE_NETWORK_DNS_FAILED"
    )
    assert (
        classify_error("401 UNAUTHENTICATED: credentials rejected")
        == "EARTH_ENGINE_AUTHENTICATION_FAILED"
    )


def test_projection_preflight_proves_bbox_contract_without_importing_earth_engine() -> None:
    earth_engine_modules_before = {
        name for name in sys.modules if name == "ee" or name.startswith("ee.")
    }
    checker = importlib.import_module(
        "scripts.river_recession.check_khartoum_projection_contract"
    )
    report = checker.evaluate(checker.DEFAULT_EXECUTOR, checker.DEFAULT_HELPER)

    assert report["status"] == "PASS_OFFLINE_CONTRACT_ONLY"
    assert report["geometry_constructor_contract"]["status"] == "PASS"
    assert report["earth_engine_imported"] is False
    assert report["earth_engine_initialized"] is False
    assert report["earth_engine_tasks_submitted"] == 0
    assert report["network_requests_attempted"] == 0
    assert {
        name for name in sys.modules if name == "ee" or name.startswith("ee.")
    } == earth_engine_modules_before


def test_projection_preflight_rejects_the_failed_rectangle_serialization(
    tmp_path: Path,
) -> None:
    checker = importlib.import_module(
        "scripts.river_recession.check_khartoum_projection_contract"
    )
    source = checker.DEFAULT_EXECUTOR.read_text(encoding="utf-8")
    old = "geometry = ee.Geometry.BBox(*(float(value) for value in bbox))"
    new = (
        "geometry = ee.Geometry.Rectangle("
        "bbox, canonicalize_earth_engine_crs(GEOMETRY_CRS), False)"
    )
    assert source.count(old) == 1
    mutated = tmp_path / "executor_with_failed_projection_serialization.py"
    mutated.write_text(source.replace(old, new), encoding="utf-8")

    report = checker.evaluate(mutated, checker.DEFAULT_HELPER)

    assert report["status"] == "FAIL_OFFLINE_PROJECTION_CONTRACT"
    assert any(
        error.startswith("PROHIBITED_GEOMETRY_RECTANGLE_PROJECTION_SERIALIZATION")
        for error in report["errors"]
    )
    assert report["earth_engine_imported"] is False
    assert report["earth_engine_tasks_submitted"] == 0
