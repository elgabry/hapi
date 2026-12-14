#!/usr/bin/env python3
"""
Export GERD DEM as GeoTIFF in WGS84 coordinate system.

This script exports the Digital Elevation Model (DEM) for the GERD reservoir
region as a GeoTIFF file with WGS84 (EPSG:4326) projection.
"""

import os
import sys
import argparse
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import ee
import numpy as np

from config.settings import get_config
from src.dem.processing import DEMProcessor, initialize_ee


def export_dem_to_drive(dem_processor, output_name, folder_name="GERD_DEM"):
    """
    Export DEM to Google Drive as GeoTIFF.

    Args:
        dem_processor: DEMProcessor instance with loaded DEM
        output_name: Name for the output file
        folder_name: Google Drive folder name

    Returns:
        ee.batch.Task: The export task
    """
    task = ee.batch.Export.image.toDrive(
        image=dem_processor.dem,
        description=output_name,
        folder=folder_name,
        fileNamePrefix=output_name,
        region=dem_processor.roi,
        scale=30,  # 30m resolution (SRTM native)
        crs='EPSG:4326',  # WGS84
        fileFormat='GeoTIFF',
        maxPixels=1e10
    )
    task.start()
    return task


def download_dem_locally(dem_processor, output_path, scale=30):
    """
    Download DEM directly to local file using getDownloadURL.

    Args:
        dem_processor: DEMProcessor instance with loaded DEM
        output_path: Local path for output file
        scale: Resolution in meters

    Returns:
        str: Path to downloaded file
    """
    import requests
    import zipfile
    import tempfile

    # Get download URL
    url = dem_processor.dem.getDownloadURL({
        'name': 'GERD_DEM',
        'region': dem_processor.roi,
        'scale': scale,
        'crs': 'EPSG:4326',
        'fileFormat': 'GeoTIFF'
    })

    print(f"Downloading DEM from Earth Engine...")
    print(f"URL: {url[:100]}...")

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
        # Find the .tif file in the archive
        tif_files = [f for f in zip_ref.namelist() if f.endswith('.tif')]
        if tif_files:
            # Extract and rename
            zip_ref.extract(tif_files[0], os.path.dirname(output_path))
            extracted_path = os.path.join(os.path.dirname(output_path), tif_files[0])
            os.rename(extracted_path, output_path)

    # Clean up temp file
    os.unlink(tmp_zip_path)

    return output_path


def export_dem_via_computepixels(dem_processor, output_path, scale=30):
    """
    Export DEM using computePixels (newer GEE method).

    Args:
        dem_processor: DEMProcessor instance with loaded DEM
        output_path: Local path for output file
        scale: Resolution in meters

    Returns:
        str: Path to saved file
    """
    try:
        import rasterio
        from rasterio.transform import from_bounds
        from rasterio.crs import CRS
    except ImportError:
        print("rasterio not installed, using alternative method...")
        return None

    config = dem_processor.config
    roi = config.roi

    # Calculate dimensions
    width_deg = roi.lon_max - roi.lon_min
    height_deg = roi.lat_max - roi.lat_min

    # Approximate degrees to meters at this latitude (~11°N)
    # 1 degree latitude ≈ 111km, 1 degree longitude ≈ 109km at 11°N
    width_m = width_deg * 109000
    height_m = height_deg * 111000

    width_px = int(width_m / scale)
    height_px = int(height_m / scale)

    print(f"Image dimensions: {width_px} x {height_px} pixels at {scale}m resolution")

    # Get pixel data
    pixels = dem_processor.dem.sampleRectangle(
        region=dem_processor.roi,
        defaultValue=0
    ).getInfo()

    elevation_data = np.array(pixels['properties']['elevation'])

    # Create transform
    transform = from_bounds(
        roi.lon_min, roi.lat_min, roi.lon_max, roi.lat_max,
        elevation_data.shape[1], elevation_data.shape[0]
    )

    # Write GeoTIFF
    with rasterio.open(
        output_path, 'w',
        driver='GTiff',
        height=elevation_data.shape[0],
        width=elevation_data.shape[1],
        count=1,
        dtype=elevation_data.dtype,
        crs=CRS.from_epsg(4326),
        transform=transform,
        compress='lzw'
    ) as dst:
        dst.write(elevation_data, 1)
        dst.update_tags(
            TIFFTAG_IMAGEDESCRIPTION='GERD Reservoir DEM',
            TIFFTAG_SOFTWARE='GERD Monitoring Pipeline',
            SOURCE='SRTM 30m',
            CRS='EPSG:4326 (WGS84)'
        )

    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Export GERD DEM as GeoTIFF in WGS84"
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Output directory (default: data/output_corrected)"
    )
    parser.add_argument(
        "--output-name", type=str, default="GERD_DEM_WGS84",
        help="Output filename (without extension)"
    )
    parser.add_argument(
        "--scale", type=int, default=30,
        help="Resolution in meters (default: 30)"
    )
    parser.add_argument(
        "--method", type=str, default="download",
        choices=["download", "drive", "rasterio"],
        help="Export method (default: download)"
    )
    parser.add_argument(
        "--gee-project", type=str, default=None,
        help="Google Earth Engine project ID"
    )
    parser.add_argument(
        "--dem-source", type=str, default="SRTM",
        choices=["SRTM", "ALOS"],
        help="DEM source (default: SRTM)"
    )

    args = parser.parse_args()

    # Initialize configuration
    config = get_config()

    # Set output directory
    if args.output_dir:
        output_dir = args.output_dir
    else:
        output_dir = os.path.join(
            os.path.dirname(config.output.output_dir),
            "output_corrected"
        )

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{args.output_name}.tif")

    print("=" * 60)
    print("GERD DEM Export to GeoTIFF (WGS84)")
    print("=" * 60)
    print(f"\nOutput directory: {output_dir}")
    print(f"Output file: {output_path}")
    print(f"Resolution: {args.scale}m")
    print(f"DEM source: {args.dem_source}")
    print(f"CRS: EPSG:4326 (WGS84)")

    # Initialize Earth Engine
    print("\nInitializing Google Earth Engine...")
    try:
        initialize_ee(args.gee_project or config.gee.project_id)
        print("GEE initialized successfully")
    except Exception as e:
        print(f"Error initializing GEE: {e}")
        print("Please run 'earthengine authenticate' first")
        sys.exit(1)

    # Load DEM
    print(f"\nLoading {args.dem_source} DEM...")
    dem_processor = DEMProcessor(config)
    dem_processor.load_dem(args.dem_source)

    # Get elevation range for info
    try:
        elev_range = dem_processor.get_elevation_range()
        print(f"Elevation range: {elev_range[0]:.1f}m - {elev_range[1]:.1f}m")
    except:
        print("Could not determine elevation range")

    # Export based on method
    print(f"\nExporting DEM using method: {args.method}")

    if args.method == "download":
        try:
            result_path = download_dem_locally(dem_processor, output_path, args.scale)
            print(f"\nDEM exported successfully to: {result_path}")

            # Print file info
            file_size = os.path.getsize(result_path) / (1024 * 1024)
            print(f"File size: {file_size:.2f} MB")

        except Exception as e:
            print(f"\nDirect download failed: {e}")
            print("Trying Google Drive export instead...")
            args.method = "drive"

    if args.method == "drive":
        task = export_dem_to_drive(
            dem_processor,
            args.output_name,
            folder_name="GERD_DEM"
        )
        print(f"\nExport task started: {task.id}")
        print(f"Status: {task.status()}")
        print("\nThe GeoTIFF will be available in your Google Drive")
        print("in the folder: GERD_DEM")
        print("\nYou can check the status with:")
        print(f"  earthengine task info {task.id}")

    if args.method == "rasterio":
        try:
            result_path = export_dem_via_computepixels(dem_processor, output_path, args.scale)
            if result_path:
                print(f"\nDEM exported successfully to: {result_path}")
                file_size = os.path.getsize(result_path) / (1024 * 1024)
                print(f"File size: {file_size:.2f} MB")
            else:
                print("Rasterio method not available, trying download method...")
                result_path = download_dem_locally(dem_processor, output_path, args.scale)
                print(f"\nDEM exported successfully to: {result_path}")
        except Exception as e:
            print(f"Export failed: {e}")
            sys.exit(1)

    print("\n" + "=" * 60)
    print("Export Complete")
    print("=" * 60)

    # Print GeoTIFF metadata info
    print("\nGeoTIFF Properties:")
    print(f"  - Coordinate System: WGS84 (EPSG:4326)")
    print(f"  - Resolution: {args.scale}m")
    print(f"  - Bounds: [{config.roi.lon_min}, {config.roi.lat_min}] to [{config.roi.lon_max}, {config.roi.lat_max}]")
    print(f"  - Source: {args.dem_source}")


if __name__ == "__main__":
    main()
