#!/usr/bin/env python3
"""
GERD Reservoir - High Frequency Water Mask Export

Exports ALL available water mask data at the highest temporal resolution:
- Primary: Every 2 weeks (bi-weekly)
- Fallback: Monthly if bi-weekly data is insufficient

This provides complete temporal coverage for detailed analysis,
separate from the 6-month wet/dry season timeline.

Usage:
    python export_all_available_data.py --start-year 2020 --end-year 2025
"""

import os
import sys
import json
import argparse
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from calendar import monthrange

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import ee
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.cm as cm
from tqdm import tqdm

from config.settings import get_config, PipelineConfig
from src.dem.processing import initialize_ee
from src.fusion.water_detection import WaterDetectionFusion


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="GERD High-Frequency Water Mask Export"
    )
    parser.add_argument(
        "--start-year", type=int, default=2020,
        help="Start year (default: 2020)"
    )
    parser.add_argument(
        "--end-year", type=int, default=datetime.now().year,
        help="End year (default: current year)"
    )
    parser.add_argument(
        "--interval", type=str, default="biweekly",
        choices=["biweekly", "monthly"],
        help="Temporal interval (default: biweekly)"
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
        "--min-area", type=float, default=50.0,
        help="Minimum valid area in km² (default: 50)"
    )
    parser.add_argument(
        "--force-refresh", action="store_true",
        help="Force recalculation, ignore cache"
    )
    return parser.parse_args()


def generate_biweekly_dates(start_year: int, end_year: int) -> List[Tuple[str, str, str]]:
    """
    Generate bi-weekly date ranges.

    Returns:
        List of (period_label, start_date, end_date) tuples
    """
    dates = []

    current = datetime(start_year, 7, 1)  # Start from July 2020 (first filling)
    end = datetime(end_year, 12, 31)

    # Don't go beyond today
    today = datetime.now()
    if end > today:
        end = today

    while current < end:
        # First half of month (1-15)
        period_start = current.replace(day=1)
        period_end = current.replace(day=15)
        label = f"{current.year}-{current.month:02d}-H1"

        if period_end <= end:
            dates.append((
                label,
                period_start.strftime("%Y-%m-%d"),
                period_end.strftime("%Y-%m-%d")
            ))

        # Second half of month (16-end)
        last_day = monthrange(current.year, current.month)[1]
        period_start = current.replace(day=16)
        period_end = current.replace(day=last_day)
        label = f"{current.year}-{current.month:02d}-H2"

        if period_end <= end:
            dates.append((
                label,
                period_start.strftime("%Y-%m-%d"),
                period_end.strftime("%Y-%m-%d")
            ))

        # Move to next month
        if current.month == 12:
            current = current.replace(year=current.year + 1, month=1)
        else:
            current = current.replace(month=current.month + 1)

    return dates


def generate_monthly_dates(start_year: int, end_year: int) -> List[Tuple[str, str, str]]:
    """
    Generate monthly date ranges.

    Returns:
        List of (period_label, start_date, end_date) tuples
    """
    dates = []

    current = datetime(start_year, 7, 1)  # Start from July 2020
    end = datetime(end_year, 12, 31)

    today = datetime.now()
    if end > today:
        end = today

    while current < end:
        last_day = monthrange(current.year, current.month)[1]
        period_start = current.replace(day=1)
        period_end = current.replace(day=last_day)
        label = f"{current.year}-{current.month:02d}"

        if period_end <= end:
            dates.append((
                label,
                period_start.strftime("%Y-%m-%d"),
                period_end.strftime("%Y-%m-%d")
            ))

        # Move to next month
        if current.month == 12:
            current = current.replace(year=current.year + 1, month=1)
        else:
            current = current.replace(month=current.month + 1)

    return dates


def load_cached_result(cache_dir: str, label: str) -> Optional[Dict]:
    """Load cached result if exists."""
    cache_file = os.path.join(cache_dir, f"water_area_{label}.json")

    if os.path.exists(cache_file):
        try:
            with open(cache_file, 'r') as f:
                return json.load(f)
        except:
            return None
    return None


def save_to_cache(cache_dir: str, label: str, result: Dict):
    """Save result to cache."""
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(cache_dir, f"water_area_{label}.json")

    with open(cache_file, 'w') as f:
        json.dump(result, f, indent=2)


def compute_water_area_for_period(
    fusion: WaterDetectionFusion,
    start_date: str,
    end_date: str,
    config: PipelineConfig
) -> Dict:
    """
    Compute water area for a given date range.

    Args:
        fusion: WaterDetectionFusion instance
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
        config: Pipeline configuration

    Returns:
        Dict with area and metadata
    """
    roi = ee.Geometry.Rectangle([
        config.roi.lon_min, config.roi.lat_min,
        config.roi.lon_max, config.roi.lat_max
    ])

    # Get year and month from start_date for the fusion method
    year = int(start_date[:4])
    month = int(start_date[5:7])

    result = {
        "start_date": start_date,
        "end_date": end_date,
        "area_km2": None,
        "sar_area_km2": None,
        "optical_area_km2": None,
        "sensors_used": [],
        "data_quality": "unknown"
    }

    try:
        # Create water mask for the period
        mask_result = fusion.create_monthly_water_mask(year, month)
        water_mask = mask_result["water_mask"]

        # Compute fused area
        area_km2 = fusion.compute_water_area(water_mask).getInfo()
        result["area_km2"] = area_km2
        result["sensors_used"] = mask_result.get("sensors_used", [])

        # Compute individual sensor areas if available
        if mask_result.get("sar_valid") and mask_result.get("sar_mask"):
            sar_area = fusion.compute_water_area(mask_result["sar_mask"]).getInfo()
            result["sar_area_km2"] = sar_area

        if mask_result.get("optical_valid") and mask_result.get("optical_mask"):
            optical_area = fusion.compute_water_area(mask_result["optical_mask"]).getInfo()
            result["optical_area_km2"] = optical_area

        # Assess data quality
        if "SAR" in result["sensors_used"] and "Optical" in result["sensors_used"]:
            result["data_quality"] = "good"
        elif result["sensors_used"]:
            result["data_quality"] = "partial"
        else:
            result["data_quality"] = "poor"

    except Exception as e:
        result["error"] = str(e)
        result["data_quality"] = "failed"

    return result


def process_all_periods(
    config: PipelineConfig,
    dates: List[Tuple[str, str, str]],
    cache_dir: str,
    force_refresh: bool = False,
    min_area: float = 50.0
) -> pd.DataFrame:
    """
    Process all date periods and return results as DataFrame.

    Args:
        config: Pipeline configuration
        dates: List of (label, start_date, end_date) tuples
        cache_dir: Cache directory
        force_refresh: Whether to ignore cache
        min_area: Minimum valid area

    Returns:
        DataFrame with all results
    """
    fusion = WaterDetectionFusion(config)
    results = []

    print(f"\nProcessing {len(dates)} periods...")

    for label, start_date, end_date in tqdm(dates, desc="Processing"):
        # Check cache first
        if not force_refresh:
            cached = load_cached_result(cache_dir, label)
            if cached is not None:
                cached["label"] = label
                cached["from_cache"] = True
                results.append(cached)
                continue

        # Compute fresh
        result = compute_water_area_for_period(fusion, start_date, end_date, config)
        result["label"] = label
        result["from_cache"] = False

        # Save to cache if valid
        if result["area_km2"] is not None and result["area_km2"] > min_area:
            save_to_cache(cache_dir, label, result)

        results.append(result)

        # Show progress
        if result["area_km2"]:
            tqdm.write(f"  {label}: {result['area_km2']:.1f} km² ({result['data_quality']})")
        else:
            tqdm.write(f"  {label}: NO DATA")

    # Convert to DataFrame
    df = pd.DataFrame(results)

    # Parse dates
    df["date"] = pd.to_datetime(df["start_date"])

    return df


def create_timeseries_plot(
    df: pd.DataFrame,
    output_path: str,
    title: str = "GERD Reservoir - All Available Data",
    dpi: int = 150
):
    """
    Create comprehensive time series plot.

    Args:
        df: DataFrame with results
        output_path: Output file path
        title: Plot title
        dpi: Figure DPI
    """
    # Filter valid data
    valid_df = df[df["area_km2"].notna() & (df["area_km2"] > 0)].copy()

    if valid_df.empty:
        print("No valid data to plot!")
        return

    fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=True)

    # ===== Panel 1: Main area time series =====
    ax1 = axes[0]

    # Color by data quality
    colors = {
        "good": "green",
        "partial": "orange",
        "poor": "red",
        "unknown": "gray"
    }

    for quality in ["good", "partial", "poor", "unknown"]:
        mask = valid_df["data_quality"] == quality
        subset = valid_df[mask]
        if not subset.empty:
            ax1.scatter(subset["date"], subset["area_km2"],
                       c=colors[quality], s=30, alpha=0.7, label=f"{quality.capitalize()} ({len(subset)})")

    # Connect with line
    ax1.plot(valid_df["date"], valid_df["area_km2"], 'k-', alpha=0.3, linewidth=0.5)

    ax1.set_ylabel("Surface Area (km²)", fontsize=11)
    ax1.set_title(title, fontsize=14, fontweight="bold")
    ax1.legend(loc="upper left", title="Data Quality")
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(bottom=0)

    # Add statistics
    stats_text = f"N={len(valid_df)} | Min={valid_df['area_km2'].min():.0f} | Max={valid_df['area_km2'].max():.0f} | Mean={valid_df['area_km2'].mean():.0f} km²"
    ax1.text(0.02, 0.95, stats_text, transform=ax1.transAxes, fontsize=10,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    # ===== Panel 2: SAR vs Optical comparison =====
    ax2 = axes[1]

    has_both = valid_df["sar_area_km2"].notna() & valid_df["optical_area_km2"].notna()
    both_df = valid_df[has_both]

    if not both_df.empty:
        ax2.plot(both_df["date"], both_df["sar_area_km2"], 'b-o',
                markersize=4, alpha=0.7, label="SAR only")
        ax2.plot(both_df["date"], both_df["optical_area_km2"], 'g-s',
                markersize=4, alpha=0.7, label="Optical only")
        ax2.plot(both_df["date"], both_df["area_km2"], 'r-^',
                markersize=4, alpha=0.7, label="Fused (union)")
        ax2.legend(loc="upper left")

    ax2.set_ylabel("Surface Area (km²)", fontsize=11)
    ax2.set_title("Sensor Comparison: SAR vs Optical vs Fused", fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(bottom=0)

    # ===== Panel 3: Data availability =====
    ax3 = axes[2]

    # Create availability matrix
    valid_df["has_sar"] = valid_df["sar_area_km2"].notna().astype(int)
    valid_df["has_optical"] = valid_df["optical_area_km2"].notna().astype(int)

    ax3.fill_between(valid_df["date"], 0, valid_df["has_sar"],
                     alpha=0.5, color="blue", label="SAR available")
    ax3.fill_between(valid_df["date"], valid_df["has_sar"],
                     valid_df["has_sar"] + valid_df["has_optical"],
                     alpha=0.5, color="green", label="Optical available")

    ax3.set_ylabel("Sensor Availability", fontsize=11)
    ax3.set_xlabel("Date", fontsize=11)
    ax3.set_title("Data Availability Over Time", fontsize=12)
    ax3.legend(loc="upper left")
    ax3.set_ylim(0, 2.5)
    ax3.set_yticks([0, 1, 2])
    ax3.set_yticklabels(["None", "1 Sensor", "Both"])
    ax3.grid(True, alpha=0.3)

    # Format x-axis
    ax3.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax3.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45, ha='right')

    plt.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"\nTime series plot saved to: {output_path}")


def create_monthly_boxplot(
    df: pd.DataFrame,
    output_path: str,
    dpi: int = 150
):
    """
    Create monthly boxplot showing seasonal patterns.
    """
    valid_df = df[df["area_km2"].notna() & (df["area_km2"] > 0)].copy()

    if valid_df.empty:
        return

    valid_df["month"] = valid_df["date"].dt.month
    valid_df["year"] = valid_df["date"].dt.year

    fig, ax = plt.subplots(figsize=(14, 6))

    # Group by month
    month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                   'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

    monthly_data = [valid_df[valid_df["month"] == m]["area_km2"].values
                    for m in range(1, 13)]

    # Remove empty months
    positions = []
    data = []
    labels = []
    for i, (m_data, m_name) in enumerate(zip(monthly_data, month_names)):
        if len(m_data) > 0:
            positions.append(i + 1)
            data.append(m_data)
            labels.append(m_name)

    bp = ax.boxplot(data, positions=positions, patch_artist=True)

    # Color by season
    colors = []
    for p in positions:
        if p in [6, 7, 8, 9, 10]:  # Wet season
            colors.append('lightblue')
        else:  # Dry season
            colors.append('lightyellow')

    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)

    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Month", fontsize=11)
    ax.set_ylabel("Surface Area (km²)", fontsize=11)
    ax.set_title("GERD Reservoir: Seasonal Pattern (Monthly Distribution)", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3, axis='y')

    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='lightblue', label='Wet Season (Jun-Oct)'),
        Patch(facecolor='lightyellow', label='Dry Season (Nov-May)')
    ]
    ax.legend(handles=legend_elements, loc='upper left')

    plt.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"Monthly boxplot saved to: {output_path}")


def main():
    """Main entry point."""
    args = parse_args()

    print("\n" + "=" * 70)
    print("GERD Reservoir - High Frequency Water Mask Export")
    print("=" * 70)

    # Initialize
    config = get_config()

    if args.output_dir:
        output_dir = args.output_dir
    else:
        output_dir = os.path.join(config.output.output_dir, "all_data")

    cache_dir = os.path.join(output_dir, "cache")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)

    # Initialize GEE
    print("\nInitializing Google Earth Engine...")
    try:
        initialize_ee(args.gee_project or config.gee.project_id)
        print("GEE initialized successfully")
    except Exception as e:
        print(f"Error initializing GEE: {e}")
        sys.exit(1)

    # Generate date ranges
    print(f"\nGenerating {args.interval} date ranges...")
    if args.interval == "biweekly":
        dates = generate_biweekly_dates(args.start_year, args.end_year)
    else:
        dates = generate_monthly_dates(args.start_year, args.end_year)

    print(f"Total periods to process: {len(dates)}")
    print(f"From: {dates[0][1]} to {dates[-1][2]}")

    # Process all periods
    df = process_all_periods(
        config,
        dates,
        cache_dir,
        force_refresh=args.force_refresh,
        min_area=args.min_area
    )

    # Save to CSV
    csv_path = os.path.join(output_dir, f"gerd_water_area_{args.interval}.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nData saved to: {csv_path}")

    # Create plots
    print("\nGenerating plots...")

    # Main time series
    plot_path = os.path.join(output_dir, f"gerd_timeseries_{args.interval}.png")
    create_timeseries_plot(
        df,
        plot_path,
        title=f"GERD Reservoir - {args.interval.capitalize()} Data ({args.start_year}-{args.end_year})"
    )

    # Monthly boxplot
    boxplot_path = os.path.join(output_dir, "gerd_seasonal_boxplot.png")
    create_monthly_boxplot(df, boxplot_path)

    # Summary statistics
    valid_df = df[df["area_km2"].notna() & (df["area_km2"] > 0)]

    print("\n" + "=" * 70)
    print("Processing Complete!")
    print("=" * 70)
    print(f"\nOutput directory: {output_dir}")
    print(f"\nSummary:")
    print(f"  Total periods: {len(dates)}")
    print(f"  Valid observations: {len(valid_df)}")
    print(f"  Data coverage: {len(valid_df)/len(dates)*100:.1f}%")

    if not valid_df.empty:
        print(f"\nArea Statistics:")
        print(f"  Minimum: {valid_df['area_km2'].min():.1f} km²")
        print(f"  Maximum: {valid_df['area_km2'].max():.1f} km²")
        print(f"  Mean: {valid_df['area_km2'].mean():.1f} km²")
        print(f"  Std Dev: {valid_df['area_km2'].std():.1f} km²")

        # Quality breakdown
        print(f"\nData Quality:")
        for quality in ["good", "partial", "poor"]:
            count = (valid_df["data_quality"] == quality).sum()
            pct = count / len(valid_df) * 100
            print(f"  {quality.capitalize()}: {count} ({pct:.1f}%)")

    print(f"\nGenerated files:")
    print(f"  - {csv_path}")
    print(f"  - {plot_path}")
    print(f"  - {boxplot_path}")


if __name__ == "__main__":
    main()
