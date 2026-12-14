"""Regression coverage for the Manzala Landsat boundary-envelope mapper."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest

from core.analytics.lakes.boundary import _end_exclusive, _landsat_water
from core.lakes.config import load_lakes

FAILING_LANDSAT_9_SCENE = "LANDSAT/LC09/C02/T1_L2/LC09_176038_20211108"


class _StrictElement:
    """Generic EE element returned by methods such as copyProperties."""

    def __init__(self, value, *, properties, log, band_name, mask_image):
        self.value = value
        self.properties = properties
        self.log = log
        self.band_name = band_name
        self.mask_image = mask_image


class _StrictImage:
    """Small image-algebra fake that rejects scalar image comparisons."""

    def __init__(self, value=None, *, properties=None, log=None, band_name=None):
        self.value = value
        self.properties = dict(properties or {})
        self.log = log if log is not None else []
        self.band_name = band_name
        self.mask_image = None

    def _derived(self, *, band_name=None):
        return _StrictImage(
            self.value,
            properties=self.properties,
            log=self.log,
            band_name=self.band_name if band_name is None else band_name,
        )

    def select(self, band_name):
        return self._derived(band_name=band_name)

    def bitwiseAnd(self, value):
        self.log.append(("bitwiseAnd", value))
        return self._derived()

    def eq(self, other):
        assert isinstance(other, _StrictImage), "Image.eq received a scalar operand"
        self.log.append(("eq", other.value))
        return self._derived()

    def And(self, other):
        assert isinstance(other, _StrictImage)
        return self._derived()

    def multiply(self, value):
        return self._derived()

    def add(self, value):
        return self._derived()

    def subtract(self, other):
        assert isinstance(other, _StrictImage)
        return self._derived()

    def divide(self, other):
        assert isinstance(other, _StrictImage)
        return self._derived()

    def gt(self, other):
        assert isinstance(other, _StrictImage), "Image.gt received a scalar operand"
        self.log.append(("gt", other.value))
        return self._derived()

    def updateMask(self, mask):
        assert isinstance(mask, _StrictImage)
        result = self._derived()
        result.mask_image = mask
        return result

    def rename(self, band_name):
        result = self._derived(band_name=band_name)
        result.mask_image = self.mask_image
        return result

    def get(self, name):
        return self.properties[name]

    def copyProperties(self, source, names):
        result = self._derived()
        result.mask_image = self.mask_image
        for name in names:
            result.properties[name] = source.properties[name]
        self.log.append(("copyProperties", tuple(names)))
        return _StrictElement(
            result.value,
            properties=result.properties,
            log=result.log,
            band_name=result.band_name,
            mask_image=result.mask_image,
        )


class _ImageFactory:
    def __call__(self, value):
        if isinstance(value, _StrictImage):
            return value
        if isinstance(value, _StrictElement):
            value.log.append(("castElementToImage",))
            result = _StrictImage(
                value.value,
                properties=value.properties,
                log=value.log,
                band_name=value.band_name,
            )
            result.mask_image = value.mask_image
            return result
        return _StrictImage(value)

    @staticmethod
    def constant(value):
        return _StrictImage(value)


def test_exact_landsat_9_failure_scene_uses_image_comparison_operands(monkeypatch):
    fake_ee = SimpleNamespace(Image=_ImageFactory())
    monkeypatch.setitem(sys.modules, "ee", fake_ee)
    source = _StrictImage(
        FAILING_LANDSAT_9_SCENE,
        properties={
            "inwo:mndwi_threshold": 0,
            "system:time_start": 1_636_329_600_000,
            "system:index": "LC09_176038_20211108",
        },
    )

    mapped = _landsat_water(source)

    assert isinstance(mapped, _StrictImage)
    assert mapped.band_name == "water"
    assert mapped.mask_image is not None
    assert [entry for entry in mapped.log if entry[0] == "eq"] == [("eq", 0)] * 3
    assert ("gt", 0) in mapped.log
    assert mapped.properties["system:time_start"] == 1_636_329_600_000
    assert mapped.properties["system:index"] == "LC09_176038_20211108"
    assert ("copyProperties", ("system:time_start", "system:index")) in mapped.log
    assert ("castElementToImage",) in mapped.log


@pytest.mark.skipif(
    os.environ.get("INWO_RUN_LIVE_EE_TESTS") != "1",
    reason="set INWO_RUN_LIVE_EE_TESTS=1 on an authenticated Earth Engine host",
)
def test_live_landsat_mapper_on_regression_scene_l8_and_bounded_collection():
    import ee

    lake = load_lakes()[0]
    project = os.environ["GEE_PROJECT_ID"]
    ee.Initialize(project=project)
    aoi = ee.Geometry.Rectangle(
        list(lake.geometry.query_aoi_bbox),
        proj="EPSG:4326",
        geodesic=False,
    ).buffer(lake.geometry.query_aoi_buffer_m)
    threshold = float(lake.geometry.generation_parameters["landsat_mndwi_min"])
    end_exclusive = _end_exclusive(lake.geometry.baseline_end)

    landsat8 = (
        ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
        .filterBounds(aoi)
        .filterDate(lake.geometry.baseline_start, end_exclusive)
        .sort("system:time_start")
    )
    landsat8_source = ee.Image(landsat8.first())
    landsat8_id = landsat8_source.get("system:id").getInfo()
    assert landsat8_id

    collection = (
        ee.ImageCollection("LANDSAT/LC09/C02/T1_L2")
        .merge(ee.ImageCollection("LANDSAT/LC08/C02/T1_L2"))
        .filterBounds(aoi)
        .filterDate(lake.geometry.baseline_start, end_exclusive)
        .map(lambda image: image.set("inwo:mndwi_threshold", threshold))
    )

    def mapper_report(image):
        mapped = ee.Image(_landsat_water(ee.Image(image).set("inwo:mndwi_threshold", threshold)))
        return ee.Dictionary(
            {
                "object_type": ee.Algorithms.ObjectType(mapped),
                "band_names": mapped.bandNames(),
                "band_types": mapped.bandTypes(),
                "mask_band_names": mapped.mask().bandNames(),
                "valid_mask_pixels": mapped.mask()
                .reduceRegion(
                    reducer=ee.Reducer.sum(),
                    geometry=aoi,
                    scale=60,
                    maxPixels=10_000_000,
                )
                .get("water"),
                "system_time_start": mapped.get("system:time_start"),
                "system_index": mapped.get("system:index"),
            }
        ).getInfo()

    landsat9_report = mapper_report(ee.Image(FAILING_LANDSAT_9_SCENE))
    landsat8_report = mapper_report(landsat8_source)
    for report in (landsat9_report, landsat8_report):
        assert report["object_type"] == "Image"
        assert report["band_names"] == ["water"]
        assert report["mask_band_names"] == ["water"]
        assert set(report["band_types"]) == {"water"}
        assert report["band_types"]["water"]["precision"] in {"int", "float", "double"}
        assert report["valid_mask_pixels"] > 0
        assert report["system_time_start"] is not None
        assert report["system_index"]
    assert landsat9_report["band_types"] == landsat8_report["band_types"]

    mapped_collection = ee.ImageCollection(collection.map(_landsat_water))
    mapped_first = ee.Image(mapped_collection.first())
    reduced = ee.Image(mapped_collection.mean())
    collection_report = ee.Dictionary(
        {
            "source_count": collection.size(),
            "mapped_count": mapped_collection.size(),
            "with_time_start": mapped_collection.filter(ee.Filter.notNull(["system:time_start"])).size(),
            "with_system_index": mapped_collection.filter(ee.Filter.notNull(["system:index"])).size(),
            "first_object_type": ee.Algorithms.ObjectType(mapped_first),
            "first_band_names": mapped_first.bandNames(),
            "first_band_types": mapped_first.bandTypes(),
            "first_mask_band_names": mapped_first.mask().bandNames(),
            "first_system_time_start": mapped_first.get("system:time_start"),
            "first_system_index": mapped_first.get("system:index"),
            "reduced_object_type": ee.Algorithms.ObjectType(reduced),
            "reduced_band_names": reduced.bandNames(),
            "reduced_band_types": reduced.bandTypes(),
        }
    ).getInfo()
    assert collection_report["source_count"] > 0
    assert collection_report["mapped_count"] == collection_report["source_count"]
    assert collection_report["with_time_start"] == collection_report["source_count"]
    assert collection_report["with_system_index"] == collection_report["source_count"]
    assert collection_report["first_object_type"] == "Image"
    assert collection_report["first_band_names"] == ["water"]
    assert collection_report["first_mask_band_names"] == ["water"]
    assert set(collection_report["first_band_types"]) == {"water"}
    assert collection_report["first_system_time_start"] is not None
    assert collection_report["first_system_index"]
    assert collection_report["reduced_object_type"] == "Image"
    assert collection_report["reduced_band_names"] == ["water"]
    assert set(collection_report["reduced_band_types"]) == {"water"}
