#!/usr/bin/env python3
"""
INWO Nile Basin Observatory Pipeline - Main Orchestration Script

This script runs the complete monitoring pipeline:
1. Initialize GEE and load configuration
2. Build storage curve from DEM (or load cached)
3. Process monthly water masks (2017-present)
4. Apply reservoir-specific masking with baseline correction
5. Estimate water level and storage for each month
6. Validate against DAHITI altimetry
7. Generate visualizations, GeoTIFF exports, and progress figures

Usage:
    python run_monitoring.py [--start-year YEAR] [--end-year YEAR] [--skip-validation]

Key Dates:
    - July 2020: First filling began (baseline should be ~0 before this)
    - July 2021: Second filling phase
    - July 2022: Third filling phase
    - July 2023: Fourth filling phase
"""

import os
import sys
import argparse
from datetime import datetime
from pathlib import Path
import json

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import ee
import pandas as pd
import numpy as np
from tqdm import tqdm

from config.settings import get_config, PipelineConfig
from src.dem.processing import DEMProcessor, initialize_ee
from src.fusion.water_detection import WaterDetectionFusion
from src.fusion.reservoir_mask import GERDReservoirMask, apply_reservoir_mask
from src.analysis.water_level import WaterLevelEstimator
from src.analysis.storage import StorageCurve, StorageCalculator, StorageCurveBuilder
from src.analysis.timeseries import ReservoirTimeSeries
from src.validation.dahiti import DAHITIClient, WaterLevelValidator
from src.utils.visualization import (
    TimeSeriesPlotter, ValidationPlotter, StorageCurvePlotter,
    export_results_csv, create_summary_dashboard
)
from src.utils.export import GeoTIFFExporter
from src.utils.progress_figures import (
    create_filling_progress_figure,
    create_area_timeline_figure,
    create_comparison_figure
)
from src.analysis.outlier_handling import (
    apply_quality_control,
    compute_baseline_statistics
)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="INWO Nile Basin Observatory Pipeline"
    )
    parser.add_argument(
        "--start-year", type=int, default=2017,
        help="Start year for monitoring (default: 2017)"
    )
    parser.add_argument(
        "--end-year", type=int, default=datetime.now().year,
        help="End year for monitoring (default: current year)"
    )
    parser.add_argument(
        "--start-month", type=int, default=1,
        help="Start month (default: 1)"
    )
    parser.add_argument(
        "--end-month", type=int, default=12,
        help="End month (default: 12)"
    )
    parser.add_argument(
        "--skip-validation", action="store_true",
        help="Skip DAHITI validation step"
    )
    parser.add_argument(
        "--dahiti-csv", type=str, default=None,
        help="Path to manually downloaded DAHITI CSV file for validation"
    )
    parser.add_argument(
        "--rebuild-storage-curve", action="store_true",
        help="Force rebuild of storage curve (ignore cache)"
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Output directory (default: data/output)"
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Enable verbose output for debugging"
    )
    parser.add_argument(
        "--gee-project", type=str, default=None,
        help="Google Earth Engine project ID"
    )
    parser.add_argument(
        "--export-geotiff", action="store_true",
        help="Export monthly water masks as GeoTIFF files to Google Drive"
    )
    parser.add_argument(
        "--geotiff-folder", type=str, default="GERD_water_masks",
        help="Google Drive folder for GeoTIFF exports (default: GERD_water_masks)"
    )
    parser.add_argument(
        "--baseline-correction", action="store_true", default=True,
        help="Apply baseline correction (subtract pre-filling river area)"
    )
    parser.add_argument(
        "--no-baseline-correction", action="store_false", dest="baseline_correction",
        help="Disable baseline correction"
    )
    return parser.parse_args()


def initialize_pipeline(args) -> PipelineConfig:
    """Initialize GEE and load configuration."""
    print("\n" + "=" * 60)
    print("INWO Nile Basin Observatory Pipeline")
    print("=" * 60)

    config = get_config()

    # Override output directory if specified
    if args.output_dir:
        config.output.output_dir = args.output_dir

    # Create output directory
    os.makedirs(config.output.output_dir, exist_ok=True)

    # Initialize Earth Engine
    print("\nInitializing Google Earth Engine...")
    try:
        initialize_ee(args.gee_project or config.gee.project_id)
        print("GEE initialized successfully")
    except Exception as e:
        print(f"Error initializing GEE: {e}")
        print("Please run 'earthengine authenticate' first")
        sys.exit(1)

    return config


def build_or_load_storage_curve(
    config: PipelineConfig,
    rebuild: bool = False
) -> StorageCurve:
    """Build storage curve from DEM or load from cache."""
    cache_path = os.path.join(config.output.output_dir, "storage_curve.pkl")

    if os.path.exists(cache_path) and not rebuild:
        print("\nLoading cached storage curve...")
        return StorageCurve.load(cache_path)

    print("\nBuilding storage curve from DEM...")
    print(f"  DEM source: {config.dem.primary_dem}")
    print(f"  Elevation range: {config.dem.min_elevation} - {config.dem.max_elevation} m")
    print(f"  Step: {config.dem.storage_curve_step} m")

    # Initialize DEM processor
    dem_processor = DEMProcessor(config)
    dem_processor.load_dem()

    # Build curve
    builder = StorageCurveBuilder(config)
    curve = builder.build_from_gee(dem_processor)

    # Cache for future use
    curve.save(cache_path)
    print(f"Storage curve saved to: {cache_path}")

    return curve


def process_monthly_timeseries(
    config: PipelineConfig,
    start_year: int,
    start_month: int,
    end_year: int,
    end_month: int,
    apply_baseline_correction: bool = True,
    export_geotiff: bool = False,
    geotiff_folder: str = "GERD_water_masks"
) -> pd.DataFrame:
    """
    Process monthly water masks and extract measurements.

    Args:
        config: Pipeline configuration
        start_year: Start year
        start_month: Start month
        end_year: End year
        end_month: End month
        apply_baseline_correction: If True, subtract baseline river area and set
                                   pre-filling (before July 2020) to ~0
        export_geotiff: If True, export monthly masks to Google Drive
        geotiff_folder: Google Drive folder for GeoTIFF exports
    """
    print("\n" + "-" * 40)
    print("Processing monthly water masks")
    print("-" * 40)

    fusion = WaterDetectionFusion(config)
    dem_processor = DEMProcessor(config)
    dem = dem_processor.load_dem()
    level_estimator = WaterLevelEstimator(dem, config)
    reservoir_mask = GERDReservoirMask(config)

    # Initialize GeoTIFF exporter if needed
    geotiff_exporter = None
    export_tasks = {}
    if export_geotiff:
        geotiff_exporter = GeoTIFFExporter(config)
        print(f"  GeoTIFF exports will be saved to Google Drive folder: {geotiff_folder}")

    # Baseline area (natural Blue Nile river in reservoir area)
    baseline_area_km2 = reservoir_mask.estimate_baseline_river_area()
    print(f"  Baseline river area: {baseline_area_km2:.1f} km²")
    print(f"  Filling start date: {reservoir_mask.get_filling_start_date()}")
    print(f"  Baseline correction: {'Enabled' if apply_baseline_correction else 'Disabled'}")

    results = []

    # Calculate total months
    total_months = (end_year - start_year) * 12 + (end_month - start_month + 1)

    year, month = start_year, start_month
    pbar = tqdm(total=total_months, desc="Processing months")

    while (year < end_year) or (year == end_year and month <= end_month):
        try:
            # Create monthly water mask
            mask_result = fusion.create_monthly_water_mask(year, month)
            water_mask = mask_result["water_mask"]

            # Compute raw area first
            area_result = fusion.compute_water_area(water_mask)
            raw_area_km2 = area_result.getInfo() if area_result else None

            if raw_area_km2 is None:
                raw_area_km2 = 0.0

            # Apply baseline correction
            if apply_baseline_correction:
                is_pre_fill = reservoir_mask.is_pre_filling(year, month)
                if is_pre_fill:
                    # Pre-filling: reservoir area should be 0
                    # (only natural river exists, which we don't count as "reservoir")
                    reservoir_area_km2 = 0.0
                else:
                    # Post-filling: subtract baseline river area
                    reservoir_area_km2 = max(0, raw_area_km2 - baseline_area_km2)
            else:
                reservoir_area_km2 = raw_area_km2

            # Only estimate water level if we have meaningful reservoir water
            level_m = None
            # For pre-filling, water level estimation doesn't make sense for reservoir
            if not (apply_baseline_correction and reservoir_mask.is_pre_filling(year, month)):
                if reservoir_area_km2 > 10.0:  # At least 10 km² of reservoir water
                    try:
                        level_result = level_estimator.estimate_water_level_shoreline(water_mask)
                        level_m = level_result.getInfo() if level_result else None
                    except Exception as level_err:
                        pbar.write(f"  Level estimation failed for {year}-{month:02d}: {level_err}")
                elif reservoir_area_km2 > 0:
                    pbar.write(f"  {year}-{month:02d}: Reservoir area too small ({reservoir_area_km2:.1f} km²) for level estimation")

            # Validate values are reasonable (GERD should be 500-650m range)
            if level_m is not None and (level_m < 500 or level_m > 660):
                pbar.write(f"  {year}-{month:02d}: Suspicious level {level_m:.1f}m - may be unreliable")

            # Get sensor info
            sensors_used = mask_result.get("sensors_used", [])
            data_source = mask_result.get("data_source", "unknown")

            results.append({
                "date": f"{year}-{month:02d}-15",  # Mid-month date
                "year": year,
                "month": month,
                "raw_water_area_km2": raw_area_km2,  # Before baseline correction
                "reservoir_area_km2": reservoir_area_km2,  # After baseline correction
                "water_level_m": level_m if level_m else np.nan,
                "is_pre_filling": reservoir_mask.is_pre_filling(year, month),
                "data_source": data_source,
                "sensors_used": ",".join(sensors_used) if sensors_used else "none"
            })

            pbar.set_postfix({
                "area": f"{reservoir_area_km2:.1f} km²",
                "level": f"{level_m:.1f} m" if level_m else "N/A",
                "src": data_source[:6]
            })

            # Export GeoTIFF if requested
            if geotiff_exporter:
                try:
                    task = geotiff_exporter.export_water_mask(
                        water_mask, year, month, folder=geotiff_folder
                    )
                    export_tasks[f"{year}-{month:02d}"] = task
                except Exception as export_err:
                    pbar.write(f"  GeoTIFF export failed for {year}-{month:02d}: {export_err}")

        except Exception as e:
            pbar.write(f"Warning: Error processing {year}-{month:02d}: {e}")
            import traceback
            pbar.write(f"  Traceback: {traceback.format_exc()}")
            results.append({
                "date": f"{year}-{month:02d}-15",
                "year": year,
                "month": month,
                "raw_water_area_km2": np.nan,
                "reservoir_area_km2": np.nan,
                "water_level_m": np.nan,
                "is_pre_filling": reservoir_mask.is_pre_filling(year, month),
                "data_source": "error",
                "sensors_used": "none"
            })

        month += 1
        if month > 12:
            month = 1
            year += 1

        pbar.update(1)

    pbar.close()

    if export_tasks:
        print(f"\n  Started {len(export_tasks)} GeoTIFF export tasks to Google Drive")
        print(f"  Check your Google Drive folder '{geotiff_folder}' for results")

    df = pd.DataFrame(results)
    df["date"] = pd.to_datetime(df["date"])

    # Apply quality control: detect and interpolate outliers
    if apply_baseline_correction:
        print("\n  Applying quality control (outlier detection)...")
        filling_start = reservoir_mask.get_filling_start_date()
        df, qc_stats = apply_quality_control(
            df, interpolate=True, filling_start=filling_start
        )

        if qc_stats["n_outliers_detected"] > 0:
            print(f"    Detected {qc_stats['n_outliers_detected']} outliers")
            print(f"    Outlier dates: {qc_stats['outlier_dates']}")
            print(f"    Interpolated: {qc_stats['n_interpolated']} values")

        # Compute baseline statistics for reference
        baseline_stats = compute_baseline_statistics(df, filling_start)
        if baseline_stats.get("n_baseline_observations", 0) > 0:
            print(f"    Baseline mean area: {baseline_stats['baseline_mean_area_km2']:.1f} km²")

    # Rename for backward compatibility
    df["water_area_km2"] = df["reservoir_area_km2"]

    return df


def add_storage_to_timeseries(
    df: pd.DataFrame,
    storage_curve: StorageCurve
) -> pd.DataFrame:
    """Add storage volume to time series using storage curve."""
    print("\nCalculating storage volumes...")

    df = df.copy()
    calculator = StorageCalculator(storage_curve)

    def compute_storage_with_baseline(row):
        """Compute storage, setting pre-filling to 0."""
        if "is_pre_filling" in row and row["is_pre_filling"]:
            return 0.0  # No reservoir storage before filling started
        if pd.notna(row["water_level_m"]):
            return calculator.compute_storage(row["water_level_m"])
        return np.nan

    df["storage_km3"] = df.apply(compute_storage_with_baseline, axis=1)

    return df


def run_validation(
    df: pd.DataFrame,
    config: PipelineConfig,
    dahiti_csv_path: str = None
) -> dict:
    """Run DAHITI validation."""
    print("\n" + "-" * 40)
    print("Validating against DAHITI altimetry")
    print("-" * 40)

    validator = WaterLevelValidator(config=config)

    # Load DAHITI data from CSV or fetch from API
    if dahiti_csv_path and os.path.exists(dahiti_csv_path):
        print(f"Loading DAHITI data from: {dahiti_csv_path}")
        from src.validation.dahiti import load_manual_dahiti_data
        dahiti_data = load_manual_dahiti_data(dahiti_csv_path)
        validator.dahiti_data = dahiti_data
    else:
        print("Fetching DAHITI data from API...")
        dahiti_data = validator.fetch_dahiti_data()

    if dahiti_data.empty:
        print("Warning: Could not fetch DAHITI data. Skipping validation.")
        print("  Tip: Download DAHITI data manually from https://dahiti.dgfi.tum.de/")
        print("       and use --dahiti-csv option to provide the CSV file.")
        return None

    print(f"Retrieved {len(dahiti_data)} DAHITI observations")

    # Run validation
    validation_result = validator.validate(df)

    # Generate report
    report = validator.generate_validation_report(validation_result)
    print("\n" + report)

    # Save report
    report_path = os.path.join(config.output.output_dir, "validation_report.txt")
    with open(report_path, "w") as f:
        f.write(report)
    print(f"\nValidation report saved to: {report_path}")

    return validation_result


def generate_outputs(
    df: pd.DataFrame,
    storage_curve: StorageCurve,
    validation_result: dict,
    config: PipelineConfig
):
    """Generate all output files and visualizations."""
    print("\n" + "-" * 40)
    print("Generating outputs")
    print("-" * 40)

    output_dir = config.output.output_dir

    # Export CSV
    csv_path = os.path.join(output_dir, "gerd_timeseries.csv")
    df.to_csv(csv_path, index=False)
    print(f"Time series exported to: {csv_path}")

    # Time series plots
    print("Generating time series plots...")
    ts_plotter = TimeSeriesPlotter(config)

    fig1 = ts_plotter.plot_timeseries(
        df,
        columns=["water_level_m", "water_area_km2", "storage_km3"],
        title="INWO Nile Basin Observatory — GERD (2017-Present)",
        save_path=os.path.join(output_dir, "timeseries.png")
    )

    fig2 = ts_plotter.plot_filling_curve(
        df,
        save_path=os.path.join(output_dir, "filling_curve.png")
    )

    # Storage curve plot
    print("Generating storage curve plot...")
    sc_plotter = StorageCurvePlotter(config)
    current_level = df["water_level_m"].dropna().iloc[-1] if not df["water_level_m"].dropna().empty else None
    fig3 = sc_plotter.plot_storage_curve(
        storage_curve.elevations,
        storage_curve.areas,
        storage_curve.volumes,
        current_level=current_level,
        save_path=os.path.join(output_dir, "storage_curve.png")
    )

    # Validation plots (if available)
    if validation_result:
        print("Generating validation plots...")
        val_plotter = ValidationPlotter(config)

        aligned = validation_result["aligned_data"]
        metrics = validation_result["metrics"]

        fig4 = val_plotter.plot_scatter_comparison(
            aligned["level_gee_m"].values,
            aligned["level_dahiti_m"].values,
            metrics=metrics,
            save_path=os.path.join(output_dir, "validation_scatter.png")
        )

        fig5 = val_plotter.plot_timeseries_comparison(
            aligned,
            save_path=os.path.join(output_dir, "validation_timeseries.png")
        )

    # Summary dashboard
    print("Generating summary dashboard...")
    fig6 = create_summary_dashboard(
        df,
        validation_metrics=validation_result["metrics"] if validation_result else None,
        storage_curve=storage_curve,
        config=config,
        save_path=os.path.join(output_dir, "dashboard.png")
    )

    # Progress figures with GERD filling events
    print("Generating annotated progress figures...")
    try:
        # Prepare dataframe for progress figures
        progress_df = df.copy()
        if "reservoir_area_km2" not in progress_df.columns:
            progress_df["reservoir_area_km2"] = progress_df["water_area_km2"]

        # Main filling progress figure (3 panels: area, level, volume)
        fig7 = create_filling_progress_figure(
            progress_df,
            area_column="reservoir_area_km2",
            level_column="water_level_m",
            volume_column="storage_km3",
            title="GERD Reservoir Filling Progress",
            save_path=os.path.join(output_dir, "filling_progress.png"),
            config=config
        )

        # Area timeline figure
        fig8 = create_area_timeline_figure(
            progress_df,
            area_column="reservoir_area_km2",
            title="GERD Reservoir Area Over Time",
            save_path=os.path.join(output_dir, "area_timeline.png")
        )

        # Raw vs corrected comparison (if both columns exist)
        if "raw_water_area_km2" in progress_df.columns:
            fig9 = create_comparison_figure(
                progress_df,
                raw_area_col="raw_water_area_km2",
                corrected_area_col="reservoir_area_km2",
                title="Raw vs Baseline-Corrected Reservoir Area",
                save_path=os.path.join(output_dir, "area_comparison.png")
            )
    except Exception as e:
        print(f"  Warning: Could not generate progress figures: {e}")

    print(f"\nAll outputs saved to: {output_dir}")

    # Print summary statistics
    print("\n" + "=" * 60)
    print("Summary Statistics")
    print("=" * 60)

    ts_manager = ReservoirTimeSeries(config)
    ts_manager.data = df.rename(columns={
        "water_level_m": "level_m",
        "water_area_km2": "area_km2",
        "storage_km3": "volume_km3"
    })

    stats = ts_manager.compute_statistics()
    print(f"\nDate range: {stats['date_range']['start']} to {stats['date_range']['end']}")
    print(f"Observations: {stats['date_range']['n_observations']}")

    if "level_m" in stats and stats['level_m']['n_valid'] > 0:
        print(f"\nWater Level:")
        print(f"  Min: {stats['level_m']['min']:.2f} m")
        print(f"  Max: {stats['level_m']['max']:.2f} m")
        level_valid = df['water_level_m'].dropna()
        if len(level_valid) > 0:
            print(f"  Current: {level_valid.iloc[-1]:.2f} m")
    else:
        print("\nWater Level: No valid observations")
        print("  (Water level extraction may have failed - check GEE processing)")

    if "volume_km3" in stats and stats['volume_km3']['n_valid'] > 0:
        print(f"\nStorage Volume:")
        print(f"  Min: {stats['volume_km3']['min']:.2f} km3")
        print(f"  Max: {stats['volume_km3']['max']:.2f} km3")
        vol_valid = df['storage_km3'].dropna()
        if len(vol_valid) > 0:
            print(f"  Current: {vol_valid.iloc[-1]:.2f} km3")
            print(f"  Current fill: {vol_valid.iloc[-1] / 74 * 100:.1f}% of design capacity")
    else:
        print("\nStorage Volume: No valid observations")

    # Check for data quality issues
    n_valid_levels = df['water_level_m'].notna().sum()
    n_total = len(df)
    if n_valid_levels < n_total * 0.5:
        print(f"\nWarning: Only {n_valid_levels}/{n_total} observations have valid water levels")
        print("  Possible causes:")
        print("  - Cloud cover affecting water detection")
        print("  - Water mask extraction issues")
        print("  - DEM sampling problems")


def main():
    """Main entry point."""
    args = parse_args()

    # Initialize
    config = initialize_pipeline(args)

    # Build or load storage curve
    storage_curve = build_or_load_storage_curve(
        config, rebuild=args.rebuild_storage_curve
    )

    # Process monthly time series
    df = process_monthly_timeseries(
        config,
        start_year=args.start_year,
        start_month=args.start_month,
        end_year=args.end_year,
        end_month=args.end_month,
        apply_baseline_correction=args.baseline_correction,
        export_geotiff=args.export_geotiff,
        geotiff_folder=args.geotiff_folder
    )

    # Add storage volumes
    df = add_storage_to_timeseries(df, storage_curve)

    # Validate (if not skipped)
    validation_result = None
    if not args.skip_validation:
        validation_result = run_validation(df, config, dahiti_csv_path=args.dahiti_csv)

    # Generate outputs
    generate_outputs(df, storage_curve, validation_result, config)

    print("\n" + "=" * 60)
    print("Pipeline completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
