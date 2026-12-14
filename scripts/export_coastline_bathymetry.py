#!/usr/bin/env python3
"""
GERD Reservoir Coastline and Bathymetry Export

Generates:
1. Seasonal coastlines (shorelines) as GeoJSON files for wet and dry seasons
2. Lake bathymetry as GeoTIFF (underwater topography from DEM)

The coastline represents the water-land boundary at different water levels.
Bathymetry shows the underwater terrain of the reservoir.

Usage:
    python export_coastline_bathymetry.py [--start-year YEAR] [--end-year YEAR]

Example:
    python export_coastline_bathymetry.py --start-year 2020 --end-year 2025

Output:
    - coastlines/seasonal_coastlines.json (all coastlines)
    - coastlines/coastline_YYYY_wet.geojson (wet season shoreline)
    - coastlines/coastline_YYYY_dry.geojson (dry season shoreline)
    - bathymetry/GERD_bathymetry.tif (underwater DEM)
"""

import os
import sys
import json
import argparse
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Tuple, Optional

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import ee
import numpy as np
from tqdm import tqdm

from config.settings import get_config, PipelineConfig
from src.dem.processing import DEMProcessor, initialize_ee
from src.fusion.water_detection import WaterDetectionFusion
from src.analysis.corrected_water_level import CorrectedStorageCurve


# Seasonal definitions for GERD region (Ethiopia)
# Wet season: June-September (Kiremt - main rainy season)
# Dry season: December-February (Bega - dry season)
WET_SEASON_MONTH = 9   # September - peak water level
DRY_SEASON_MONTH = 3   # March - lowest water level


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="GERD Coastline and Bathymetry Export"
    )
    parser.add_argument(
        "--start-year", type=int, default=2020,
        help="Start year (default: 2020, when filling began)"
    )
    parser.add_argument(
        "--end-year", type=int, default=datetime.now().year,
        help="End year (default: current year)"
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Output directory"
    )
    parser.add_argument(
        "--gee-project", type=str, default=None,
        help="Google Earth Engine project ID"
    )
    parser.add_argument(
        "--scale", type=int, default=30,
        help="Processing scale in meters (default: 30)"
    )
    parser.add_argument(
        "--simplify-tolerance", type=float, default=0.001,
        help="Coastline simplification tolerance in degrees (default: 0.001, min: 0.001)"
    )
    parser.add_argument(
        "--bathymetry-reference", type=str, default="latest",
        choices=["latest", "fsl", "average"],
        help="Water level reference for bathymetry (default: latest)"
    )
    parser.add_argument(
        "--export-bathymetry", action="store_true", default=True,
        help="Export bathymetry GeoTIFF (default: True)"
    )
    parser.add_argument(
        "--force-refresh", action="store_true",
        help="Force recalculation, ignore cached data"
    )
    return parser.parse_args()


def get_seasonal_dates(start_year: int, end_year: int) -> List[Dict]:
    """
    Generate list of seasonal dates for coastline extraction.

    Args:
        start_year: Start year
        end_year: End year

    Returns:
        List of dicts with year, month, and season type
    """
    dates = []

    for year in range(start_year, end_year + 1):
        # Skip pre-filling period
        if year < 2020:
            continue
        if year == 2020:
            # First filling started in July 2020
            dates.append({
                "year": year,
                "month": WET_SEASON_MONTH,
                "season": "wet",
                "description": f"{year} Wet Season (September)"
            })
        else:
            # Dry season (March)
            dates.append({
                "year": year,
                "month": DRY_SEASON_MONTH,
                "season": "dry",
                "description": f"{year} Dry Season (March)"
            })
            # Wet season (September)
            if year <= end_year and (year < end_year or datetime.now().month >= WET_SEASON_MONTH):
                dates.append({
                    "year": year,
                    "month": WET_SEASON_MONTH,
                    "season": "wet",
                    "description": f"{year} Wet Season (September)"
                })

    return dates


def extract_coastline(
    water_mask: ee.Image,
    roi: ee.Geometry,
    scale: int = 30,
    simplify_tolerance: float = 0.001
) -> Optional[Dict]:
    """
    Extract coastline (shoreline) from water mask as LineString.

    The coastline is the boundary between water and land pixels.

    Args:
        water_mask: Binary water mask (1 = water, 0 = land)
        roi: Region of interest
        scale: Processing scale in meters
        simplify_tolerance: Simplification tolerance in degrees

    Returns:
        GeoJSON dict with coastline geometry, or None if extraction fails
    """
    try:
        # Convert water mask to vector polygons
        vectors = water_mask.selfMask().reduceToVectors(
            geometry=roi,
            scale=scale,
            geometryType='polygon',
            eightConnected=True,
            labelProperty='water',
            maxPixels=1e9
        )

        # Get the largest polygon (main reservoir)
        def add_area(feature):
            return feature.set('area', feature.geometry().area(scale))

        vectors_with_area = vectors.map(add_area)
        largest = vectors_with_area.sort('area', False).first()

        # Get the boundary (coastline) of the polygon
        coastline = largest.geometry().bounds().buffer(-1).bounds()
        polygon_geom = largest.geometry()

        # Simplify geometry
        simplified_polygon = polygon_geom.simplify(simplify_tolerance)

        # Extract boundary as LineString
        # For a polygon, the boundary is the exterior ring
        coords = simplified_polygon.coordinates().getInfo()

        # Handle different geometry types
        geom_type = simplified_polygon.type().getInfo()

        if geom_type == 'Polygon':
            # Get exterior ring as LineString
            exterior_ring = coords[0] if coords else []
            coastline_geom = {
                "type": "LineString",
                "coordinates": exterior_ring
            }
        elif geom_type == 'MultiPolygon':
            # Get all exterior rings
            all_rings = []
            for polygon in coords:
                if polygon and len(polygon) > 0:
                    all_rings.append(polygon[0])
            coastline_geom = {
                "type": "MultiLineString",
                "coordinates": all_rings
            }
        else:
            coastline_geom = {
                "type": "LineString",
                "coordinates": coords if isinstance(coords[0], (int, float)) else coords[0]
            }

        # Also return the polygon for area calculation
        polygon_geojson = simplified_polygon.getInfo()

        return {
            "coastline": coastline_geom,
            "polygon": polygon_geojson,
            "area_km2": largest.get('area').getInfo() / 1e6 if largest else 0
        }

    except Exception as e:
        print(f"  Warning: Could not extract coastline: {e}")
        return None


def compute_water_level_from_area(
    area_km2: float,
    storage_curve: CorrectedStorageCurve
) -> Optional[float]:
    """
    Estimate water level from detected area using storage curve.

    Args:
        area_km2: Detected water area in km²
        storage_curve: Hypsometric storage curve

    Returns:
        Estimated water level in meters, or None if cannot estimate
    """
    try:
        if area_km2 and area_km2 > 0:
            return storage_curve.get_elevation_from_area(area_km2)
    except:
        pass
    return None


def process_seasonal_coastlines(
    config: PipelineConfig,
    dates: List[Dict],
    scale: int = 30,
    simplify_tolerance: float = 0.001,
    storage_curve: CorrectedStorageCurve = None
) -> List[Dict]:
    """
    Process coastlines for all seasonal dates.

    Args:
        config: Pipeline configuration
        dates: List of seasonal date dicts
        scale: Processing scale
        simplify_tolerance: Coastline simplification tolerance
        storage_curve: Optional storage curve for water level estimation

    Returns:
        List of coastline results
    """
    results = []

    fusion = WaterDetectionFusion(config)
    roi = ee.Geometry.Rectangle([
        config.roi.lon_min, config.roi.lat_min,
        config.roi.lon_max, config.roi.lat_max
    ])

    print(f"\nProcessing {len(dates)} seasonal coastlines...")

    for date_info in tqdm(dates, desc="Extracting coastlines"):
        year = date_info["year"]
        month = date_info["month"]
        season = date_info["season"]

        try:
            # Create monthly water mask
            mask_result = fusion.create_monthly_water_mask(year, month)
            water_mask = mask_result["water_mask"]

            # Extract coastline
            coastline_result = extract_coastline(
                water_mask, roi, scale, simplify_tolerance
            )

            if coastline_result is None:
                tqdm.write(f"  {year}-{month:02d} ({season}): Could not extract coastline")
                continue

            # Estimate water level if storage curve available
            water_level_m = None
            if storage_curve and coastline_result["area_km2"]:
                water_level_m = compute_water_level_from_area(
                    coastline_result["area_km2"],
                    storage_curve
                )

            result = {
                "year": year,
                "month": month,
                "season": season,
                "description": date_info["description"],
                "date_str": f"{year}-{month:02d}",
                "coastline": coastline_result["coastline"],
                "polygon": coastline_result["polygon"],
                "area_km2": coastline_result["area_km2"],
                "water_level_m": water_level_m,
                "sensors_used": mask_result.get("sensors_used", [])
            }

            results.append(result)

            level_str = f", Level: {water_level_m:.1f}m" if water_level_m else ""
            tqdm.write(f"  {year}-{month:02d} ({season}): {coastline_result['area_km2']:.1f} km²{level_str}")

        except Exception as e:
            tqdm.write(f"  Error processing {year}-{month:02d}: {e}")
            continue

    return results


def export_coastlines_geojson(
    results: List[Dict],
    output_dir: str
):
    """
    Export coastlines as GeoJSON files.

    Creates:
    - Individual GeoJSON files for each coastline
    - Combined GeoJSON with all coastlines
    - Separate files for wet and dry seasons

    Args:
        results: List of coastline results
        output_dir: Output directory
    """
    coastline_dir = os.path.join(output_dir, "coastlines")
    os.makedirs(coastline_dir, exist_ok=True)

    # Export individual coastlines
    for result in results:
        filename = f"coastline_{result['year']}_{result['season']}.geojson"
        filepath = os.path.join(coastline_dir, filename)

        feature = {
            "type": "Feature",
            "properties": {
                "date": result["date_str"],
                "year": result["year"],
                "month": result["month"],
                "season": result["season"],
                "description": result["description"],
                "area_km2": result["area_km2"],
                "water_level_m": result["water_level_m"],
                "sensors": result.get("sensors_used", [])
            },
            "geometry": result["coastline"]
        }

        with open(filepath, 'w') as f:
            json.dump(feature, f, indent=2)

    # Export combined FeatureCollection with all coastlines
    all_coastlines = {
        "type": "FeatureCollection",
        "name": "GERD_Seasonal_Coastlines",
        "features": [
            {
                "type": "Feature",
                "properties": {
                    "date": r["date_str"],
                    "year": r["year"],
                    "month": r["month"],
                    "season": r["season"],
                    "description": r["description"],
                    "area_km2": r["area_km2"],
                    "water_level_m": r["water_level_m"]
                },
                "geometry": r["coastline"]
            }
            for r in results
        ]
    }

    combined_path = os.path.join(coastline_dir, "seasonal_coastlines.json")
    with open(combined_path, 'w') as f:
        json.dump(all_coastlines, f, indent=2)

    # Export wet and dry season collections separately
    wet_coastlines = [r for r in results if r["season"] == "wet"]
    dry_coastlines = [r for r in results if r["season"] == "dry"]

    if wet_coastlines:
        wet_collection = {
            "type": "FeatureCollection",
            "name": "GERD_Wet_Season_Coastlines",
            "features": [
                {
                    "type": "Feature",
                    "properties": {
                        "date": r["date_str"],
                        "year": r["year"],
                        "area_km2": r["area_km2"],
                        "water_level_m": r["water_level_m"]
                    },
                    "geometry": r["coastline"]
                }
                for r in wet_coastlines
            ]
        }
        with open(os.path.join(coastline_dir, "coastlines_wet_season.json"), 'w') as f:
            json.dump(wet_collection, f, indent=2)

    if dry_coastlines:
        dry_collection = {
            "type": "FeatureCollection",
            "name": "GERD_Dry_Season_Coastlines",
            "features": [
                {
                    "type": "Feature",
                    "properties": {
                        "date": r["date_str"],
                        "year": r["year"],
                        "area_km2": r["area_km2"],
                        "water_level_m": r["water_level_m"]
                    },
                    "geometry": r["coastline"]
                }
                for r in dry_coastlines
            ]
        }
        with open(os.path.join(coastline_dir, "coastlines_dry_season.json"), 'w') as f:
            json.dump(dry_collection, f, indent=2)

    print(f"\nCoastlines exported to: {coastline_dir}")
    print(f"  - {len(results)} individual coastline files")
    print(f"  - seasonal_coastlines.json (all coastlines)")
    print(f"  - coastlines_wet_season.json ({len(wet_coastlines)} coastlines)")
    print(f"  - coastlines_dry_season.json ({len(dry_coastlines)} coastlines)")


def create_bathymetry_geotiff(
    dem_processor: DEMProcessor,
    water_mask: ee.Image,
    config: PipelineConfig,
    output_path: str,
    water_level_m: float = None,
    scale: int = 30
) -> Optional[str]:
    """
    Create bathymetry GeoTIFF showing underwater terrain.

    Bathymetry is the DEM values for areas currently under water,
    representing the lake bed topography.

    Args:
        dem_processor: DEMProcessor with loaded DEM
        water_mask: Current water extent mask
        config: Pipeline configuration
        output_path: Output file path
        water_level_m: Current water level (for depth calculation)
        scale: Resolution in meters

    Returns:
        Path to created file, or None if failed
    """
    import requests
    import zipfile
    import tempfile

    try:
        dem = dem_processor.dem
        roi = dem_processor.roi

        # Create bathymetry: DEM values under water
        # Option 1: Just the underwater DEM elevations
        bathymetry = dem.updateMask(water_mask)

        # Option 2: If water level known, calculate depth
        if water_level_m:
            # Depth = water_level - bed_elevation
            depth = ee.Image.constant(water_level_m).subtract(dem).updateMask(water_mask)
            # Combine elevation and depth into multi-band image
            bathymetry = bathymetry.addBands(depth.rename('depth'))

        # Export the bathymetry
        print(f"\nExporting bathymetry GeoTIFF...")
        print(f"  Resolution: {scale}m")
        print(f"  Water level reference: {water_level_m:.1f}m" if water_level_m else "  Water level: not specified")

        # Get download URL
        url = bathymetry.getDownloadURL({
            'name': 'GERD_bathymetry',
            'region': roi,
            'scale': scale,
            'crs': 'EPSG:4326',
            'fileFormat': 'GeoTIFF'
        })

        print(f"  Downloading from Earth Engine...")

        # Download the file
        response = requests.get(url, stream=True)
        response.raise_for_status()

        # Save to temp zip file and extract
        with tempfile.NamedTemporaryFile(suffix='.zip', delete=False) as tmp_zip:
            for chunk in response.iter_content(chunk_size=8192):
                tmp_zip.write(chunk)
            tmp_zip_path = tmp_zip.name

        # Extract the GeoTIFF
        with zipfile.ZipFile(tmp_zip_path, 'r') as zip_ref:
            tif_files = [f for f in zip_ref.namelist() if f.endswith('.tif')]
            if tif_files:
                zip_ref.extract(tif_files[0], os.path.dirname(output_path))
                extracted_path = os.path.join(os.path.dirname(output_path), tif_files[0])
                os.rename(extracted_path, output_path)

        # Clean up
        os.unlink(tmp_zip_path)

        return output_path

    except Exception as e:
        print(f"  Error creating bathymetry: {e}")
        return None


def export_bathymetry_to_drive(
    dem_processor: DEMProcessor,
    water_mask: ee.Image,
    water_level_m: float = None,
    output_name: str = "GERD_bathymetry",
    folder_name: str = "GERD_Bathymetry",
    scale: int = 30
) -> ee.batch.Task:
    """
    Export bathymetry to Google Drive as GeoTIFF.

    Args:
        dem_processor: DEMProcessor with loaded DEM
        water_mask: Current water extent mask
        water_level_m: Current water level for depth calculation
        output_name: Output filename
        folder_name: Google Drive folder
        scale: Resolution in meters

    Returns:
        Export task
    """
    dem = dem_processor.dem
    roi = dem_processor.roi

    # Create bathymetry image
    bathymetry = dem.updateMask(water_mask).rename('elevation')

    if water_level_m:
        depth = ee.Image.constant(water_level_m).subtract(dem).updateMask(water_mask).rename('depth')
        bathymetry = bathymetry.addBands(depth)

    task = ee.batch.Export.image.toDrive(
        image=bathymetry,
        description=output_name,
        folder=folder_name,
        fileNamePrefix=output_name,
        region=roi,
        scale=scale,
        crs='EPSG:4326',
        fileFormat='GeoTIFF',
        maxPixels=1e10
    )
    task.start()
    return task


def main():
    """Main entry point."""
    args = parse_args()

    print("\n" + "=" * 70)
    print("GERD Coastline and Bathymetry Export")
    print("=" * 70)

    # Initialize configuration
    config = get_config()

    if args.output_dir:
        output_dir = args.output_dir
    else:
        output_dir = os.path.join(config.output.output_dir, "coastline_bathymetry")

    os.makedirs(output_dir, exist_ok=True)

    print(f"\nOutput directory: {output_dir}")
    print(f"Year range: {args.start_year} - {args.end_year}")
    print(f"Scale: {args.scale}m")

    # Initialize GEE
    print("\nInitializing Google Earth Engine...")
    try:
        initialize_ee(args.gee_project or config.gee.project_id)
        print("GEE initialized successfully")
    except Exception as e:
        print(f"Error initializing GEE: {e}")
        print("Please run 'earthengine authenticate' first")
        sys.exit(1)

    # Load DEM processor
    print("\nLoading DEM...")
    dem_processor = DEMProcessor(config)
    dem_processor.load_dem()

    # Try to load storage curve for water level estimation
    storage_curve = None
    storage_curve_path = os.path.join(
        os.path.dirname(config.output.output_dir),
        "output_corrected", "storage_curve_corrected.pkl"
    )
    if os.path.exists(storage_curve_path):
        import pickle
        print("Loading storage curve for water level estimation...")
        with open(storage_curve_path, 'rb') as f:
            data = pickle.load(f)
        storage_curve = CorrectedStorageCurve.from_arrays_with_inverse(
            data["elevations"], data["areas"], data["volumes"]
        )

    # Generate seasonal dates
    seasonal_dates = get_seasonal_dates(args.start_year, args.end_year)
    print(f"\nSeasonal periods to process: {len(seasonal_dates)}")
    for d in seasonal_dates:
        print(f"  - {d['description']}")

    # Process coastlines
    coastline_results = process_seasonal_coastlines(
        config,
        seasonal_dates,
        scale=args.scale,
        simplify_tolerance=args.simplify_tolerance,
        storage_curve=storage_curve
    )

    if not coastline_results:
        print("\nNo coastlines could be extracted!")
        sys.exit(1)

    print(f"\nSuccessfully extracted {len(coastline_results)} coastlines")

    # Export coastlines as GeoJSON
    export_coastlines_geojson(coastline_results, output_dir)

    # Export bathymetry
    if args.export_bathymetry:
        print("\n" + "-" * 50)
        print("Creating Bathymetry GeoTIFF")
        print("-" * 50)

        # Get the most recent water mask for bathymetry reference
        fusion = WaterDetectionFusion(config)

        if args.bathymetry_reference == "latest":
            # Use the latest coastline result
            latest = coastline_results[-1]
            ref_year, ref_month = latest["year"], latest["month"]
            water_level_m = latest.get("water_level_m")
        elif args.bathymetry_reference == "fsl":
            # Use Full Supply Level (640m)
            ref_year, ref_month = args.end_year, WET_SEASON_MONTH
            water_level_m = 640.0
        else:
            # Average of all results
            ref_year, ref_month = args.end_year, WET_SEASON_MONTH
            water_levels = [r["water_level_m"] for r in coastline_results if r.get("water_level_m")]
            water_level_m = np.mean(water_levels) if water_levels else None

        print(f"  Reference period: {ref_year}-{ref_month:02d}")
        print(f"  Water level: {water_level_m:.1f}m" if water_level_m else "  Water level: unknown")

        # Create water mask for bathymetry reference
        mask_result = fusion.create_monthly_water_mask(ref_year, ref_month)
        water_mask = mask_result["water_mask"]

        # Create bathymetry output directory
        bathymetry_dir = os.path.join(output_dir, "bathymetry")
        os.makedirs(bathymetry_dir, exist_ok=True)
        bathymetry_path = os.path.join(bathymetry_dir, "GERD_bathymetry.tif")

        # Try direct download first
        result_path = create_bathymetry_geotiff(
            dem_processor,
            water_mask,
            config,
            bathymetry_path,
            water_level_m=water_level_m,
            scale=args.scale
        )

        if result_path:
            file_size = os.path.getsize(result_path) / (1024 * 1024)
            print(f"\nBathymetry exported to: {result_path}")
            print(f"  File size: {file_size:.2f} MB")
        else:
            print("\nDirect download failed, trying Google Drive export...")
            task = export_bathymetry_to_drive(
                dem_processor,
                water_mask,
                water_level_m=water_level_m,
                scale=args.scale
            )
            print(f"Export task started: {task.id}")
            print("Bathymetry will be available in Google Drive folder: GERD_Bathymetry")

    # Print summary
    print("\n" + "=" * 70)
    print("Export Complete!")
    print("=" * 70)

    print(f"\nOutput directory: {output_dir}")
    print("\nGenerated files:")
    print(f"  Coastlines:")
    print(f"    - coastlines/seasonal_coastlines.json (combined)")
    print(f"    - coastlines/coastlines_wet_season.json")
    print(f"    - coastlines/coastlines_dry_season.json")
    print(f"    - coastlines/coastline_YYYY_[wet|dry].geojson (individual)")
    if args.export_bathymetry:
        print(f"  Bathymetry:")
        print(f"    - bathymetry/GERD_bathymetry.tif")

    # Summary statistics
    if coastline_results:
        print("\nCoastline Summary:")
        wet_results = [r for r in coastline_results if r["season"] == "wet"]
        dry_results = [r for r in coastline_results if r["season"] == "dry"]

        if wet_results:
            areas = [r["area_km2"] for r in wet_results]
            print(f"  Wet season (n={len(wet_results)}):")
            print(f"    Area range: {min(areas):.0f} - {max(areas):.0f} km²")
            levels = [r["water_level_m"] for r in wet_results if r.get("water_level_m")]
            if levels:
                print(f"    Level range: {min(levels):.1f} - {max(levels):.1f} m")

        if dry_results:
            areas = [r["area_km2"] for r in dry_results]
            print(f"  Dry season (n={len(dry_results)}):")
            print(f"    Area range: {min(areas):.0f} - {max(areas):.0f} km²")
            levels = [r["water_level_m"] for r in dry_results if r.get("water_level_m")]
            if levels:
                print(f"    Level range: {min(levels):.1f} - {max(levels):.1f} m")


if __name__ == "__main__":
    main()
