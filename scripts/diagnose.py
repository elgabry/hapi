#!/usr/bin/env python3
"""
Diagnostic script to identify issues in the GERD monitoring pipeline.
"""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import ee

def main():
    print("=" * 60)
    print("GERD Pipeline Diagnostics")
    print("=" * 60)

    # 1. Test GEE initialization
    print("\n1. Testing GEE initialization...")
    try:
        ee.Initialize()
        print("   [OK] GEE initialized successfully")
    except Exception as e:
        print(f"   [FAIL] GEE initialization failed: {e}")
        print("   Run: earthengine authenticate")
        return

    # 2. Test ROI
    print("\n2. Testing ROI geometry...")
    from config.settings import get_config
    config = get_config()

    roi = ee.Geometry.Rectangle([
        config.roi.lon_min, config.roi.lat_min,
        config.roi.lon_max, config.roi.lat_max
    ])
    print(f"   ROI bounds: {config.roi.bounds}")
    area = roi.area().getInfo()
    print(f"   ROI area: {area / 1e6:.2f} km²")
    print("   [OK] ROI created")

    # 3. Test DEM loading
    print("\n3. Testing DEM loading...")
    try:
        dem = ee.Image("USGS/SRTMGL1_003").select("elevation").clip(roi)
        stats = dem.reduceRegion(
            reducer=ee.Reducer.minMax(),
            geometry=roi,
            scale=30,
            maxPixels=1e9
        ).getInfo()
        print(f"   DEM elevation range: {stats}")
        print("   [OK] DEM loaded")
    except Exception as e:
        print(f"   [FAIL] DEM loading failed: {e}")

    # 4. Test Sentinel-2 availability
    print("\n4. Testing Sentinel-2 data availability...")
    try:
        s2 = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED") \
            .filterBounds(roi) \
            .filterDate("2020-07-01", "2020-07-31") \
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 70))

        count = s2.size().getInfo()
        print(f"   S2 scenes in July 2020: {count}")

        if count > 0:
            # Get first image info
            first = ee.Image(s2.first())
            bands = first.bandNames().getInfo()
            print(f"   Available bands: {bands[:5]}...")
            print("   [OK] Sentinel-2 data available")
        else:
            print("   [WARN] No Sentinel-2 scenes found!")
    except Exception as e:
        print(f"   [FAIL] Sentinel-2 query failed: {e}")

    # 5. Test Sentinel-1 availability
    print("\n5. Testing Sentinel-1 data availability...")
    try:
        s1 = ee.ImageCollection("COPERNICUS/S1_GRD") \
            .filterBounds(roi) \
            .filterDate("2020-07-01", "2020-07-31") \
            .filter(ee.Filter.eq("instrumentMode", "IW"))

        count = s1.size().getInfo()
        print(f"   S1 scenes in July 2020: {count}")

        if count > 0:
            first = ee.Image(s1.first())
            bands = first.bandNames().getInfo()
            print(f"   Available bands: {bands}")
            print("   [OK] Sentinel-1 data available")
        else:
            print("   [WARN] No Sentinel-1 scenes found!")
    except Exception as e:
        print(f"   [FAIL] Sentinel-1 query failed: {e}")

    # 6. Test water detection on a single month
    print("\n6. Testing water detection for July 2020...")
    try:
        # Simple water detection test
        s2_composite = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED") \
            .filterBounds(roi) \
            .filterDate("2020-07-01", "2020-07-31") \
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 70)) \
            .median() \
            .clip(roi)

        # Calculate NDWI
        green = s2_composite.select("B3").divide(10000)
        nir = s2_composite.select("B8").divide(10000)
        ndwi = green.subtract(nir).divide(green.add(nir)).rename("NDWI")

        # Simple threshold
        water = ndwi.gt(0)

        # Calculate area
        water_area = water.multiply(ee.Image.pixelArea()).reduceRegion(
            reducer=ee.Reducer.sum(),
            geometry=roi,
            scale=30,
            maxPixels=1e9
        ).get("NDWI")

        area_km2 = ee.Number(water_area).divide(1e6).getInfo()
        print(f"   Water area (simple NDWI > 0): {area_km2:.2f} km²")

        if area_km2 > 0:
            print("   [OK] Water detection working")
        else:
            print("   [WARN] No water detected - check thresholds")

    except Exception as e:
        print(f"   [FAIL] Water detection failed: {e}")
        import traceback
        traceback.print_exc()

    # 7. Test the actual fusion module
    print("\n7. Testing fusion module...")
    try:
        from src.fusion.water_detection import WaterDetectionFusion
        fusion = WaterDetectionFusion(config)

        result = fusion.create_monthly_water_mask(2020, 7)
        water_mask = result["water_mask"]

        area_km2 = fusion.compute_water_area(water_mask).getInfo()
        print(f"   Fused water area (July 2020): {area_km2}")

        if area_km2 and area_km2 > 0:
            print("   [OK] Fusion module working")
        else:
            print("   [WARN] Fusion returned zero/null area")
            print("   Checking individual components...")

            # Check optical
            optical_mask = result.get("optical_mask")
            if optical_mask:
                opt_area = fusion.compute_water_area(optical_mask).getInfo()
                print(f"   - Optical mask area: {opt_area}")

            # Check SAR
            sar_mask = result.get("sar_mask")
            if sar_mask:
                sar_area = fusion.compute_water_area(sar_mask).getInfo()
                print(f"   - SAR mask area: {sar_area}")

    except Exception as e:
        print(f"   [FAIL] Fusion module failed: {e}")
        import traceback
        traceback.print_exc()

    # 8. Test water level estimation
    print("\n8. Testing water level estimation...")
    try:
        from src.dem.processing import DEMProcessor
        from src.analysis.water_level import WaterLevelEstimator

        dem_proc = DEMProcessor(config)
        dem = dem_proc.load_dem()
        estimator = WaterLevelEstimator(dem, config)

        # Create a simple test mask (all elevations below 600m)
        test_mask = dem.lt(600)
        level = estimator.estimate_water_level_shoreline(test_mask).getInfo()
        print(f"   Test water level (elev < 600m mask): {level} m")

        if level:
            print("   [OK] Water level estimation working")
        else:
            print("   [WARN] Water level estimation returned null")

    except Exception as e:
        print(f"   [FAIL] Water level estimation failed: {e}")
        import traceback
        traceback.print_exc()

    print("\n" + "=" * 60)
    print("Diagnostics complete")
    print("=" * 60)


if __name__ == "__main__":
    main()
