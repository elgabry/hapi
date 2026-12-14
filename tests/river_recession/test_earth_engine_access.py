from __future__ import annotations

import json
from pathlib import Path

from scripts.river_recession import check_earth_engine_access as access


class _Value:
    def __init__(self, value):
        self.value = value

    def getInfo(self):
        return self.value


class _Collection:
    def __init__(self, count: int):
        self.count = count
        self.bounds = None
        self.period = None

    def filterBounds(self, geometry):
        self.bounds = geometry
        return self

    def filterDate(self, start, end):
        self.period = (start, end)
        return self

    def size(self):
        return _Value(self.count)


class _Geometry:
    @staticmethod
    def Rectangle(values):
        return ("rectangle", tuple(values))


class _FakeEE:
    Geometry = _Geometry

    def __init__(self, count=7, initialize_error=None):
        self.count = count
        self.initialize_error = initialize_error
        self.initialized_with = "NOT_CALLED"
        self.collection_id = None
        self.collection = None

    def Initialize(self, **kwargs):
        if self.initialize_error:
            raise self.initialize_error
        self.initialized_with = kwargs

    def ImageCollection(self, collection_id):
        self.collection_id = collection_id
        self.collection = _Collection(self.count)
        return self.collection


def test_configured_project_prefers_inwo_yaml(tmp_path, monkeypatch):
    config = tmp_path / "config.yaml"
    config.write_text("gee:\n  project_id: configured-project\n", encoding="utf-8")
    monkeypatch.setenv("GEE_PROJECT_ID", "environment-project")
    assert access.configured_project_id(config) == "configured-project"


def test_run_access_check_is_bounded_count_only():
    fake = _FakeEE(count=9)
    ticks = iter((10.0, 10.125))
    result = access.run_access_check(
        ee_module=fake,
        project_id="approved-project",
        auth_mode="EXISTING_EARTH_ENGINE_OR_APPLICATION_DEFAULT_CREDENTIALS",
        collection_id="COPERNICUS/S2_SR_HARMONIZED",
        aoi_id="test_aoi",
        bbox=(32.4, 15.1, 32.6, 15.7),
        start="2024-01-01",
        end="2024-02-01",
        clock=lambda: next(ticks),
    )

    assert result["initialized"] is True
    assert result["catalog_query_success"] is True
    assert result["image_count"] == 9
    assert result["execution_time"] == 0.125
    assert fake.initialized_with == {"project": "approved-project"}
    assert fake.collection_id == "COPERNICUS/S2_SR_HARMONIZED"
    assert fake.collection.period == ("2024-01-01", "2024-02-01")
    assert not hasattr(fake, "Export")


def test_access_check_sanitizes_authentication_failure():
    token_marker = "access_" + "token=unit-test-placeholder"
    failure = RuntimeError(
        "401 credential=/home/user/.config/earthengine/credentials "
        + token_marker + " person@example.org"
    )
    fake = _FakeEE(initialize_error=failure)
    result = access.run_access_check(
        ee_module=fake,
        project_id="approved-project",
        auth_mode="EXISTING_EARTH_ENGINE_OR_APPLICATION_DEFAULT_CREDENTIALS",
        collection_id="COPERNICUS/S2_SR_HARMONIZED",
        aoi_id="test_aoi",
        bbox=(32.4, 15.1, 32.6, 15.7),
        start="2024-01-01",
        end="2024-02-01",
    )

    assert result["initialized"] is False
    assert result["catalog_query_success"] is False
    assert result["error_type"] == "EARTH_ENGINE_AUTHENTICATION_FAILED"
    message = result["error_message_sanitized"]
    assert "unit-test-placeholder" not in message
    assert "/home/user" not in message
    assert "person@example.org" not in message


def test_validate_period_rejects_unbounded_check():
    try:
        access.validate_period("2024-01-01", "2024-05-01")
    except ValueError as exc:
        assert "bounded limit" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("unbounded access check should fail")


def test_dns_failure_has_distinct_non_authentication_status():
    error = RuntimeError("NameResolutionError: failed to resolve oauth2.googleapis.com")
    assert access.classify_error(error) == "EARTH_ENGINE_NETWORK_DNS_FAILED"


def test_atomic_qc_write_has_required_fields(tmp_path):
    target = tmp_path / "qc" / "access.json"
    payload = {
        "initialized": True,
        "project_id": "approved-project",
        "authentication_mode": "EXISTING",
        "catalog_query_success": True,
        "tested_collection": "collection",
        "tested_aoi": "aoi",
        "tested_period": {"start": "2024-01-01", "end_exclusive": "2024-02-01"},
        "image_count": 1,
        "execution_time": 0.1,
        "error_type": None,
        "error_message_sanitized": None,
        "test_timestamp": "2026-01-01T00:00:00Z",
    }
    access.write_json_atomic(target, payload)
    assert json.loads(target.read_text(encoding="utf-8")) == payload
    assert not (target.parent / ".access.json.tmp").exists()
