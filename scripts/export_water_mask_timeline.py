#!/usr/bin/env python3
"""
GERD Reservoir Water Mask Timeline Visualization

Exports water mask polygons every 6 months and creates a single timeline figure
showing how the lake surface is increasing over time.

The visualization shows overlaid water body boundaries with a color gradient
from early (blue) to recent (red) time periods.

Usage:
    python export_water_mask_timeline.py [--start-year YEAR] [--end-year YEAR]

Example:
    python export_water_mask_timeline.py --start-year 2020 --end-year 2025
"""

import os
import sys
import argparse
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Tuple, Optional

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import ee
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
from matplotlib.collections import PolyCollection
import matplotlib.cm as cm
from tqdm import tqdm

from config.settings import get_config, PipelineConfig
from src.dem.processing import initialize_ee
from src.fusion.water_detection import WaterDetectionFusion


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="GERD Water Mask Timeline Visualization"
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
        "--interval-months", type=int, default=6,
        help="Interval between snapshots in months (default: 6)"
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
        "--scale", type=int, default=100,
        help="Export scale in meters (default: 100 for faster processing)"
    )
    parser.add_argument(
        "--simplify-tolerance", type=float, default=0.001,
        help="Polygon simplification tolerance in degrees (default: 0.001)"
    )
    parser.add_argument(
        "--export-geojson", action="store_true",
        help="Export polygons as GeoJSON files"
    )
    parser.add_argument(
        "--force-refresh", action="store_true",
        help="Force recalculation, ignore cached polygons"
    )
    return parser.parse_args()


def get_6month_dates(start_year: int, end_year: int, interval_months: int = 6) -> List[Tuple[int, int]]:
    """
    Generate list of (year, month) tuples at specified intervals.

    For GERD, we start from July 2020 (first filling) and use key months:
    - July/August: Peak wet season (maximum filling)
    - January: Dry season reference

    Known problematic months are replaced with nearby alternatives:
    - 2022-07: Heavy cloud cover -> use 2022-08 instead

    Args:
        start_year: Start year
        end_year: End year
        interval_months: Interval in months

    Returns:
        List of (year, month) tuples
    """
    # Known problematic months and their replacements
    # July has heavy cloud cover - September is wet season peak with better data
    # This matches the methodology in the publication (doi:10.1016/j.envsoft.2025.106451)
    MONTH_REPLACEMENTS = {
        (2020, 7): (2020, 9),  # Use September (wet season peak)
        (2021, 7): (2021, 9),  # Use September (wet season peak)
        (2022, 7): (2022, 9),  # Use September (wet season peak)
        (2023, 7): (2023, 9),  # Use September (wet season peak)
        (2024, 7): (2024, 9),  # Use September (wet season peak)
        (2025, 7): (2025, 9),  # Use September (wet season peak)
    }

    dates = []

    # Start from September 2020 (first filling peak, matches publication)
    if start_year < 2020:
        start_year = 2020

    year = start_year
    month = 9  # Start from September (wet season peak, per publication)

    while year < end_year or (year == end_year and month <= 12):
        # Check if this month has a known replacement
        if (year, month) in MONTH_REPLACEMENTS:
            replacement = MONTH_REPLACEMENTS[(year, month)]
            print(f"  Note: Using {replacement[0]}-{replacement[1]:02d} instead of {year}-{month:02d} (data quality)")
            dates.append(replacement)
        else:
            dates.append((year, month))

        # Advance by interval
        month += interval_months
        while month > 12:
            month -= 12
            year += 1

        # Stop if we've gone past the current date
        if year > end_year:
            break
        if year == end_year and month > datetime.now().month:
            break

    return dates


def extract_water_polygon(
    water_mask: ee.Image,
    roi: ee.Geometry,
    scale: int = 100,
    simplify_tolerance: float = 0.001
) -> Optional[Dict]:
    """
    Extract water body polygon from binary water mask.

    Args:
        water_mask: Binary water mask (1 = water, 0 = land)
        roi: Region of interest
        scale: Processing scale in meters
        simplify_tolerance: Simplification tolerance in degrees

    Returns:
        GeoJSON-like dict with polygon coordinates, or None if extraction fails
    """
    try:
        # Convert mask to vector
        vectors = water_mask.selfMask().reduceToVectors(
            geometry=roi,
            scale=scale,
            geometryType='polygon',
            eightConnected=True,
            labelProperty='water',
            maxPixels=1e9
        )

        # Get the largest polygon (main reservoir)
        # Sort by area descending
        def add_area(feature):
            return feature.set('area', feature.geometry().area(scale))

        vectors_with_area = vectors.map(add_area)
        largest = vectors_with_area.sort('area', False).first()

        # Simplify geometry
        simplified = largest.geometry().simplify(simplify_tolerance)

        # Get coordinates
        geojson = simplified.getInfo()

        return geojson

    except Exception as e:
        print(f"  Warning: Could not extract polygon: {e}")
        return None


def compute_water_area_and_bounds(
    fusion: WaterDetectionFusion,
    water_mask: ee.Image
) -> Tuple[float, Dict]:
    """
    Compute water area and bounding box.

    Args:
        fusion: WaterDetectionFusion instance
        water_mask: Binary water mask

    Returns:
        Tuple of (area_km2, bounds_dict)
    """
    area_km2 = fusion.compute_water_area(water_mask).getInfo()

    # Get bounds of water pixels
    bounds = water_mask.selfMask().geometry().bounds().getInfo()

    return area_km2, bounds


def load_cached_polygon(cache_dir: str, year: int, month: int) -> Optional[Dict]:
    """
    Load cached polygon from GeoJSON file if it exists.

    Args:
        cache_dir: Cache directory path
        year: Year
        month: Month

    Returns:
        Cached result dict or None if not cached
    """
    import json

    cache_file = os.path.join(cache_dir, f"water_mask_{year}-{month:02d}.geojson")

    if os.path.exists(cache_file):
        try:
            with open(cache_file, 'r') as f:
                feature = json.load(f)

            return {
                "year": year,
                "month": month,
                "date_str": f"{year}-{month:02d}",
                "area_km2": feature["properties"]["area_km2"],
                "polygon": feature["geometry"],
                "sensors": feature["properties"].get("sensors", []),
                "cached": True
            }
        except Exception as e:
            print(f"  Warning: Could not load cache for {year}-{month:02d}: {e}")
            return None

    return None


def save_polygon_to_cache(cache_dir: str, result: Dict):
    """
    Save polygon to cache as GeoJSON.

    Args:
        cache_dir: Cache directory path
        result: Result dict with polygon data
    """
    import json

    os.makedirs(cache_dir, exist_ok=True)

    cache_file = os.path.join(cache_dir, f"water_mask_{result['date_str']}.geojson")

    feature = {
        "type": "Feature",
        "properties": {
            "date": result['date_str'],
            "area_km2": result['area_km2'],
            "year": result['year'],
            "month": result['month'],
            "sensors": result.get('sensors', [])
        },
        "geometry": result['polygon']
    }

    with open(cache_file, 'w') as f:
        json.dump(feature, f)


def process_timeline_masks(
    config: PipelineConfig,
    dates: List[Tuple[int, int]],
    scale: int = 100,
    simplify_tolerance: float = 0.001,
    cache_dir: str = None,
    force_refresh: bool = False
) -> List[Dict]:
    """
    Process water masks for all timeline dates with caching.

    Uses local cache to avoid recalculating existing polygons.
    Only fetches from GEE for dates not in cache.

    Args:
        config: Pipeline configuration
        dates: List of (year, month) tuples
        scale: Processing scale
        simplify_tolerance: Polygon simplification tolerance
        cache_dir: Directory to cache polygons (default: output/timeline/cache)
        force_refresh: If True, ignore cache and recalculate all

    Returns:
        List of dicts with date, polygon, area info
    """
    # Set up cache directory
    if cache_dir is None:
        cache_dir = os.path.join(config.output.output_dir, "timeline", "cache")
    os.makedirs(cache_dir, exist_ok=True)

    results = []
    dates_to_fetch = []

    # First pass: check cache for each date
    print(f"\nChecking cache for {len(dates)} time periods...")

    for year, month in dates:
        if not force_refresh:
            cached = load_cached_polygon(cache_dir, year, month)
            if cached is not None:
                results.append(cached)
                print(f"  {year}-{month:02d}: Loaded from cache ({cached['area_km2']:.1f} km²)")
                continue

        dates_to_fetch.append((year, month))

    # Report cache status
    n_cached = len(results)
    n_to_fetch = len(dates_to_fetch)

    if n_cached > 0:
        print(f"\n  Found {n_cached} cached polygons")

    if n_to_fetch == 0:
        print("  All polygons loaded from cache - no GEE computation needed!")
        # Sort by date
        results.sort(key=lambda x: (x['year'], x['month']))
        return results

    print(f"  Need to fetch {n_to_fetch} periods from GEE...")

    # Second pass: fetch missing from GEE
    fusion = WaterDetectionFusion(config)
    roi = ee.Geometry.Rectangle([
        config.roi.lon_min, config.roi.lat_min,
        config.roi.lon_max, config.roi.lat_max
    ])

    for year, month in tqdm(dates_to_fetch, desc="Fetching from GEE"):
        try:
            # Create monthly water mask
            mask_result = fusion.create_monthly_water_mask(year, month)
            water_mask = mask_result["water_mask"]

            # Compute area
            area_km2 = fusion.compute_water_area(water_mask).getInfo()

            if area_km2 is None or area_km2 < 10:
                tqdm.write(f"  {year}-{month:02d}: Insufficient water area ({area_km2} km²), skipping")
                continue

            # Extract polygon
            polygon = extract_water_polygon(water_mask, roi, scale, simplify_tolerance)

            if polygon is None:
                tqdm.write(f"  {year}-{month:02d}: Could not extract polygon, skipping")
                continue

            result = {
                "year": year,
                "month": month,
                "date_str": f"{year}-{month:02d}",
                "area_km2": area_km2,
                "polygon": polygon,
                "sensors": mask_result.get("sensors_used", []),
                "cached": False
            }

            # Save to cache for future runs
            save_polygon_to_cache(cache_dir, result)

            results.append(result)
            tqdm.write(f"  {year}-{month:02d}: {area_km2:.1f} km² (saved to cache)")

        except Exception as e:
            tqdm.write(f"  Error processing {year}-{month:02d}: {e}")
            continue

    # Sort results by date
    results.sort(key=lambda x: (x['year'], x['month']))

    return results


def extract_polygon_coords(geojson: Dict) -> List[np.ndarray]:
    """
    Extract polygon coordinates from GeoJSON geometry.

    Args:
        geojson: GeoJSON geometry dict

    Returns:
        List of numpy arrays with [lon, lat] coordinates for each ring
    """
    coords_list = []

    geom_type = geojson.get('type', '')
    coordinates = geojson.get('coordinates', [])

    if geom_type == 'Polygon':
        # Single polygon - first ring is exterior, rest are holes
        for ring in coordinates:
            coords_list.append(np.array(ring))

    elif geom_type == 'MultiPolygon':
        # Multiple polygons
        for polygon in coordinates:
            for ring in polygon:
                coords_list.append(np.array(ring))

    return coords_list


def create_timeline_figure(
    results: List[Dict],
    config: PipelineConfig,
    output_path: str,
    show_filled: bool = True
) -> plt.Figure:
    """
    Create timeline figure showing water body expansion.

    Args:
        results: List of processed results with polygons
        config: Pipeline configuration
        output_path: Path to save figure
        show_filled: If True, show filled polygons; else show outlines only

    Returns:
        Matplotlib figure
    """
    if not results:
        print("No results to plot!")
        return None

    # Create figure with two subplots: map and area timeline
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 2, width_ratios=[2, 1], height_ratios=[3, 1],
                          hspace=0.25, wspace=0.15)

    ax_map = fig.add_subplot(gs[0, 0])
    ax_legend = fig.add_subplot(gs[0, 1])
    ax_area = fig.add_subplot(gs[1, :])

    # Color map: blue (oldest) to red (newest)
    n_periods = len(results)
    cmap = cm.get_cmap('coolwarm', n_periods)
    colors = [cmap(i) for i in range(n_periods)]

    # Plot polygons on map (oldest first, newest on top)
    for i, result in enumerate(results):
        polygon = result['polygon']
        color = colors[i]
        alpha = 0.3 if show_filled else 0.0

        coords_list = extract_polygon_coords(polygon)

        for coords in coords_list:
            if len(coords) > 0:
                lons = coords[:, 0]
                lats = coords[:, 1]

                if show_filled:
                    ax_map.fill(lons, lats, color=color, alpha=alpha,
                               edgecolor=color, linewidth=1.5)
                else:
                    ax_map.plot(lons, lats, color=color, linewidth=2,
                               label=result['date_str'] if i == 0 else "")

    # Plot only the boundary outlines for all periods
    for i, result in enumerate(results):
        polygon = result['polygon']
        color = colors[i]
        coords_list = extract_polygon_coords(polygon)

        for coords in coords_list:
            if len(coords) > 0:
                lons = coords[:, 0]
                lats = coords[:, 1]
                ax_map.plot(lons, lats, color=color, linewidth=1.5 + i*0.2,
                           alpha=0.8)

    # Set map extent
    ax_map.set_xlim(config.roi.lon_min, config.roi.lon_max)
    ax_map.set_ylim(config.roi.lat_min, config.roi.lat_max)
    ax_map.set_xlabel('Longitude (°E)', fontsize=11)
    ax_map.set_ylabel('Latitude (°N)', fontsize=11)
    ax_map.set_title('GERD Reservoir Expansion Timeline\n(Every 6 Months)',
                     fontsize=14, fontweight='bold')
    ax_map.grid(True, alpha=0.3, linestyle='--')
    ax_map.set_aspect('equal')

    # Add dam location marker
    dam_lon, dam_lat = 35.09, 11.215
    ax_map.scatter([dam_lon], [dam_lat], marker='^', s=150, c='black',
                   zorder=10, label='GERD Dam')
    ax_map.annotate('Dam', (dam_lon, dam_lat), xytext=(5, 5),
                    textcoords='offset points', fontsize=9, fontweight='bold')

    # Create legend in separate subplot
    ax_legend.axis('off')
    legend_elements = []

    for i, result in enumerate(results):
        color = colors[i]
        date_str = result['date_str']
        area = result['area_km2']
        legend_elements.append(
            Patch(facecolor=color, edgecolor=color, alpha=0.7,
                  label=f"{date_str}: {area:.0f} km²")
        )

    # Add dam marker to legend
    legend_elements.append(
        plt.Line2D([0], [0], marker='^', color='w', markerfacecolor='black',
                   markersize=10, label='GERD Dam')
    )

    ax_legend.legend(handles=legend_elements, loc='center left',
                     fontsize=10, title='Timeline (Date: Area)',
                     title_fontsize=11, frameon=True, fancybox=True)

    # Plot area timeline
    dates = [pd.Timestamp(year=r['year'], month=r['month'], day=15) for r in results]
    areas = [r['area_km2'] for r in results]

    # Create bar colors matching the map
    bar_colors = colors

    ax_area.bar(dates, areas, width=120, color=bar_colors, edgecolor='black',
                linewidth=0.5, alpha=0.8)
    ax_area.plot(dates, areas, 'k-o', markersize=6, linewidth=2, alpha=0.7)

    # Add area labels on bars
    for date, area, color in zip(dates, areas, bar_colors):
        ax_area.annotate(f'{area:.0f}', (date, area),
                        xytext=(0, 5), textcoords='offset points',
                        ha='center', fontsize=9, fontweight='bold')

    ax_area.set_xlabel('Date', fontsize=11)
    ax_area.set_ylabel('Water Surface Area (km²)', fontsize=11)
    ax_area.set_title('Surface Area Growth Over Time', fontsize=12, fontweight='bold')
    ax_area.grid(True, alpha=0.3, axis='y')

    # Format x-axis dates
    ax_area.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter('%Y-%m'))
    plt.setp(ax_area.xaxis.get_majorticklabels(), rotation=45, ha='right')

    # Add growth statistics
    if len(areas) > 1:
        growth = areas[-1] - areas[0]
        growth_pct = (growth / areas[0]) * 100 if areas[0] > 0 else 0
        stats_text = f"Total Growth: {growth:.0f} km² ({growth_pct:.0f}%)"
        ax_area.text(0.02, 0.95, stats_text, transform=ax_area.transAxes,
                    fontsize=10, fontweight='bold', verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    plt.tight_layout()

    # Save figure
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"\nTimeline figure saved to: {output_path}")

    return fig


def create_stacked_timeline_figure(
    results: List[Dict],
    config: PipelineConfig,
    output_path: str
) -> plt.Figure:
    """
    Create a stacked/layered view showing expansion progression.

    Shows each time period as a separate layer with transparency.

    Args:
        results: List of processed results
        config: Pipeline configuration
        output_path: Path to save figure

    Returns:
        Matplotlib figure
    """
    if not results:
        return None

    n_periods = len(results)

    # Create figure with subplots for each period
    n_cols = min(4, n_periods)
    n_rows = (n_periods + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4*n_cols, 4*n_rows))
    if n_periods == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)

    # Color map
    cmap = cm.get_cmap('coolwarm', n_periods)

    for idx, result in enumerate(results):
        row = idx // n_cols
        col = idx % n_cols
        ax = axes[row, col]

        color = cmap(idx)
        polygon = result['polygon']
        coords_list = extract_polygon_coords(polygon)

        # Plot filled polygon
        for coords in coords_list:
            if len(coords) > 0:
                lons = coords[:, 0]
                lats = coords[:, 1]
                ax.fill(lons, lats, color=color, alpha=0.5)
                ax.plot(lons, lats, color=color, linewidth=2)

        # Set extent and labels
        ax.set_xlim(config.roi.lon_min, config.roi.lon_max)
        ax.set_ylim(config.roi.lat_min, config.roi.lat_max)
        ax.set_title(f"{result['date_str']}\n{result['area_km2']:.0f} km²",
                     fontsize=11, fontweight='bold')
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3, linestyle='--')

        # Add dam marker
        ax.scatter([35.09], [11.215], marker='^', s=80, c='black', zorder=10)

    # Hide empty subplots
    for idx in range(n_periods, n_rows * n_cols):
        row = idx // n_cols
        col = idx % n_cols
        axes[row, col].axis('off')

    fig.suptitle('GERD Reservoir Expansion: 6-Month Intervals',
                 fontsize=16, fontweight='bold', y=1.02)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Stacked timeline figure saved to: {output_path}")

    return fig


def export_polygons_geojson(
    results: List[Dict],
    output_dir: str
):
    """
    Export water mask polygons as GeoJSON files.

    Args:
        results: List of processed results
        output_dir: Output directory
    """
    import json

    geojson_dir = os.path.join(output_dir, "water_mask_polygons")
    os.makedirs(geojson_dir, exist_ok=True)

    # Export individual files
    for result in results:
        filename = f"water_mask_{result['date_str']}.geojson"
        filepath = os.path.join(geojson_dir, filename)

        feature = {
            "type": "Feature",
            "properties": {
                "date": result['date_str'],
                "area_km2": result['area_km2'],
                "year": result['year'],
                "month": result['month']
            },
            "geometry": result['polygon']
        }

        with open(filepath, 'w') as f:
            json.dump(feature, f, indent=2)

    # Export combined FeatureCollection
    feature_collection = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {
                    "date": r['date_str'],
                    "area_km2": r['area_km2'],
                    "year": r['year'],
                    "month": r['month']
                },
                "geometry": r['polygon']
            }
            for r in results
        ]
    }

    combined_path = os.path.join(geojson_dir, "water_mask_timeline_all.geojson")
    with open(combined_path, 'w') as f:
        json.dump(feature_collection, f, indent=2)

    print(f"\nGeoJSON files exported to: {geojson_dir}")
    print(f"  - {len(results)} individual polygon files")
    print(f"  - Combined FeatureCollection: water_mask_timeline_all.geojson")


def export_summary_csv(
    results: List[Dict],
    output_dir: str
):
    """
    Export summary table as CSV.

    Args:
        results: List of processed results
        output_dir: Output directory
    """
    df = pd.DataFrame([
        {
            "date": r['date_str'],
            "year": r['year'],
            "month": r['month'],
            "area_km2": r['area_km2'],
            "sensors": ",".join(r.get('sensors', []))
        }
        for r in results
    ])

    csv_path = os.path.join(output_dir, "water_mask_timeline_summary.csv")
    df.to_csv(csv_path, index=False)
    print(f"Summary CSV saved to: {csv_path}")


def main():
    """Main entry point."""
    args = parse_args()

    print("\n" + "=" * 70)
    print("GERD Water Mask Timeline Visualization")
    print("=" * 70)

    # Initialize
    config = get_config()

    if args.output_dir:
        output_dir = args.output_dir
    else:
        output_dir = os.path.join(config.output.output_dir, "timeline")

    os.makedirs(output_dir, exist_ok=True)

    # Initialize GEE
    print("\nInitializing Google Earth Engine...")
    try:
        initialize_ee(args.gee_project or config.gee.project_id)
        print("GEE initialized successfully")
    except Exception as e:
        print(f"Error initializing GEE: {e}")
        print("Please run 'earthengine authenticate' first")
        sys.exit(1)

    # Generate timeline dates
    dates = get_6month_dates(args.start_year, args.end_year, args.interval_months)
    print(f"\nTimeline periods to process: {len(dates)}")
    for year, month in dates:
        print(f"  - {year}-{month:02d}")

    # Process water masks (with caching)
    cache_dir = os.path.join(output_dir, "cache")
    results = process_timeline_masks(
        config,
        dates,
        scale=args.scale,
        simplify_tolerance=args.simplify_tolerance,
        cache_dir=cache_dir,
        force_refresh=args.force_refresh
    )

    if not results:
        print("\nNo valid water masks could be extracted!")
        sys.exit(1)

    print(f"\nSuccessfully processed {len(results)} time periods")

    # Create main timeline figure
    main_fig_path = os.path.join(output_dir, "water_mask_timeline.png")
    create_timeline_figure(results, config, main_fig_path, show_filled=True)

    # Create stacked view figure
    stacked_fig_path = os.path.join(output_dir, "water_mask_timeline_stacked.png")
    create_stacked_timeline_figure(results, config, stacked_fig_path)

    # Export GeoJSON if requested
    if args.export_geojson:
        export_polygons_geojson(results, output_dir)

    # Export summary CSV
    export_summary_csv(results, output_dir)

    # Print summary
    print("\n" + "=" * 70)
    print("Timeline Generation Complete!")
    print("=" * 70)
    print(f"\nOutput directory: {output_dir}")
    print(f"\nGenerated files:")
    print(f"  - water_mask_timeline.png (overlaid polygons)")
    print(f"  - water_mask_timeline_stacked.png (individual panels)")
    print(f"  - water_mask_timeline_summary.csv (area data)")
    if args.export_geojson:
        print(f"  - water_mask_polygons/ (GeoJSON files)")

    # Show area growth
    if len(results) > 1:
        print(f"\nReservoir Growth Summary:")
        print(f"  First observation ({results[0]['date_str']}): {results[0]['area_km2']:.0f} km²")
        print(f"  Last observation ({results[-1]['date_str']}): {results[-1]['area_km2']:.0f} km²")
        growth = results[-1]['area_km2'] - results[0]['area_km2']
        print(f"  Total expansion: {growth:.0f} km² ({growth/results[0]['area_km2']*100:.0f}%)")


if __name__ == "__main__":
    main()
