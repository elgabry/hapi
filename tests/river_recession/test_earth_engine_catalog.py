from __future__ import annotations

import csv
import json

from scripts.river_recession import query_earth_engine_catalog as catalog


def _aoi():
    return {
        "study_aoi_id": "test_aoi",
        "reach_id": "test_reach",
        "bbox": [32.4, 15.1, 32.6, 15.7],
    }


def _spec():
    return catalog.CollectionSpec(
        collection_id="TEST/COLLECTION",
        sensor="TestSensor",
        start="2024-01-01",
        end="2024-04-01",
        quality_property="CLOUD_COVER",
        quality_maximum=70,
        orbit_properties=("WRS_PATH",),
    )


def test_monthly_windows_include_zero_candidate_months():
    assert catalog.monthly_windows("2024-01-15", "2024-03-02") == [
        ("2024-01-15", "2024-02-01"),
        ("2024-02-01", "2024-03-01"),
        ("2024-03-01", "2024-03-02"),
    ]


def test_build_rows_keeps_missing_month_as_zero_not_missing_query():
    def query_fn(_ee, _spec, _bbox, _start, _end):
        return {
            "image_count": 5,
            "first_available_date": "2024-01-10",
            "last_available_date": "2024-03-20",
            "monthly_counts": {"2024-01": 2, "2024-03": 3},
            "estimated_usable_count": 3,
            "monthly_usable_counts": {"2024-01": 1, "2024-03": 2},
            "orbit_or_path": {"WRS_PATH": {"173": 5}},
        }

    coverage, monthly = catalog.build_rows(
        aois=[_aoi()], specs=[_spec()], ee_module=object(),
        timestamp="2026-07-18T00:00:00Z", query_fn=query_fn,
    )

    assert len(coverage) == 1
    assert coverage[0]["query_status"] == "COMPLETE"
    assert coverage[0]["image_count"] == 5
    assert json.loads(coverage[0]["monthly_image_count"]) == {
        "max": 3, "median": 2.0, "min": 0,
        "nonzero_months": 2, "queried_months": 3,
    }
    assert [row["image_count"] for row in monthly] == [2, 0, 3]
    assert [row["estimated_cloud_usable_count"] for row in monthly] == [1, 0, 2]
    assert all(row["query_status"] == "COMPLETE" for row in monthly)


def test_query_failure_is_blank_and_never_misreported_as_no_data():
    def failing_query(*_args):
        raise RuntimeError("403 permission denied")

    coverage, monthly = catalog.build_rows(
        aois=[_aoi()], specs=[_spec()], ee_module=object(),
        timestamp="2026-07-18T00:00:00Z", query_fn=failing_query,
    )

    assert coverage[0]["query_status"] == "EARTH_ENGINE_PERMISSION_DENIED"
    assert coverage[0]["image_count"] == ""
    assert monthly[0]["image_count"] == ""
    assert monthly[0]["estimated_usable_fraction"] == ""
    assert all(row["query_status"] == "EARTH_ENGINE_PERMISSION_DENIED" for row in monthly)


def test_csv_write_is_atomic_and_idempotent(tmp_path):
    target = tmp_path / "coverage.csv"
    first = [{field: "first" for field in catalog.COVERAGE_FIELDS}]
    second = [{field: "second" for field in catalog.COVERAGE_FIELDS}]
    catalog.write_csv_atomic(target, catalog.COVERAGE_FIELDS, first)
    catalog.write_csv_atomic(target, catalog.COVERAGE_FIELDS, second)
    with target.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert set(rows[0].values()) == {"second"}
    assert not (target.parent / ".coverage.csv.tmp").exists()


def test_access_qc_gate_requires_same_project(tmp_path):
    path = tmp_path / "access.json"
    path.write_text(json.dumps({
        "initialized": True,
        "catalog_query_success": True,
        "project_id": "different-project",
    }), encoding="utf-8")
    try:
        catalog.verify_access_qc(path, "approved-project")
    except RuntimeError as exc:
        assert str(exc) == "EARTH_ENGINE_CONNECTION_PROJECT_MISMATCH"
    else:  # pragma: no cover
        raise AssertionError("project mismatch must block catalog query")


class _Computed:
    def __init__(self, value):
        self.value = value


class _FakeImage:
    def get(self, _name):
        return 0

    def set(self, _name, _value):
        return self


class _FakeCollection:
    def __init__(self, operations):
        self.operations = operations

    def filterBounds(self, value):
        self.operations.append(("filterBounds", value))
        return self

    def filterDate(self, start, end):
        self.operations.append(("filterDate", start, end))
        return self

    def map(self, function):
        function(_FakeImage())
        self.operations.append(("map", "month_metadata"))
        return self

    def filter(self, value):
        self.operations.append(("filter", value))
        return self

    def size(self):
        return _Computed(2)

    def aggregate_min(self, name):
        return _Computed(1704067200000 if name == "system:time_start" else None)

    def aggregate_max(self, name):
        return _Computed(1706745600000 if name == "system:time_start" else None)

    def aggregate_histogram(self, name):
        values = {
            "_rr_catalog_month": {"2024-01": 2},
            "WRS_PATH": {"173": 2},
        }
        return _Computed(values.get(name, {}))


def _resolve(value):
    if isinstance(value, _Computed):
        return _resolve(value.value)
    if isinstance(value, dict):
        return {key: _resolve(item) for key, item in value.items()}
    return value


class _FakeDictionary:
    def __init__(self, value):
        self.value = value

    def getInfo(self):
        return _resolve(self.value)


class _FakeDate:
    def __init__(self, _value):
        pass

    def format(self, _pattern):
        return "2024-01"


class _FakeGeometry:
    @staticmethod
    def Rectangle(values):
        return tuple(values)


class _FakeFilter:
    @staticmethod
    def lte(name, value):
        return ("lte", name, value)


class _FakeEE:
    Geometry = _FakeGeometry
    Filter = _FakeFilter
    Date = _FakeDate

    def __init__(self):
        self.operations = []

    def ImageCollection(self, collection_id):
        self.operations.append(("ImageCollection", collection_id))
        return _FakeCollection(self.operations)

    def Dictionary(self, value):
        return _FakeDictionary(value)


def test_ee_summary_uses_metadata_operations_only():
    fake = _FakeEE()
    summary = catalog._ee_collection_summary(
        fake, _spec(), _aoi()["bbox"], "2024-01-01", "2024-02-01"
    )

    assert summary["image_count"] == 2
    assert summary["monthly_counts"] == {"2024-01": 2}
    assert summary["orbit_or_path"] == {"WRS_PATH": {"173": 2}}
    assert ("filterDate", "2024-01-01", "2024-02-01") in fake.operations
    assert not hasattr(fake, "Export")
