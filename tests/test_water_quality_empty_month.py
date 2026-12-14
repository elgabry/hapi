"""Water-quality edge cases that do not require live Earth Engine access."""

from scripts import build_water_quality


class _ZeroSceneCount:
    def getInfo(self):
        return 0


class _EmptyCollection:
    def size(self):
        return _ZeroSceneCount()

    def median(self):  # pragma: no cover - proves the empty branch stops here
        raise AssertionError("an empty collection must not build a composite")


def test_empty_sentinel2_month_is_a_valid_no_observation(monkeypatch):
    monkeypatch.setattr(
        build_water_quality,
        "_sentinel2_collection",
        lambda _roi, _start, _end: _EmptyCollection(),
    )

    assert build_water_quality.month_wq(
        object(), "2026-08-01", "2026-09-01"
    ) == {"n_scenes": 0}


class _FeatureCollection:
    def __init__(self, count):
        self.count = count
        self.to_list_calls = []

    def size(self):
        return _FeatureCount(self.count)

    def toList(self, count):
        self.to_list_calls.append(count)
        return ["feature"] * count


class _FeatureCount:
    def __init__(self, count):
        self.count = count

    def getInfo(self):
        return self.count


def test_empty_hotspot_collection_does_not_call_to_list_with_zero(monkeypatch):
    features = _FeatureCollection(0)
    monkeypatch.setattr(build_water_quality.ee, "List", lambda values: values)

    assert build_water_quality._feature_list_or_empty(features) == []
    assert features.to_list_calls == []


def test_nonempty_hotspot_collection_materializes_all_features():
    features = _FeatureCollection(2)

    assert build_water_quality._feature_list_or_empty(features) == ["feature", "feature"]
    assert features.to_list_calls == [2]
