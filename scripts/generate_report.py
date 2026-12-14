#!/usr/bin/env python3
"""
Generate analysis report from existing time series data.

Usage:
    python generate_report.py [--input CSV_PATH] [--output-dir DIR]
"""

import os
import sys
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np

from config.settings import get_config
from src.analysis.timeseries import ReservoirTimeSeries
from src.analysis.storage import StorageCurve, compute_uncertainty
from src.utils.visualization import (
    TimeSeriesPlotter, create_summary_dashboard, export_results_csv
)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate GERD monitoring report from time series data"
    )
    parser.add_argument(
        "--input", type=str, default=None,
        help="Input CSV file (default: data/output/gerd_timeseries.csv)"
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Output directory (default: data/output)"
    )
    parser.add_argument(
        "--storage-curve", type=str, default=None,
        help="Storage curve pickle file"
    )
    return parser.parse_args()


def generate_statistics_report(df: pd.DataFrame) -> str:
    """Generate text statistics report."""
    report = []
    report.append("=" * 60)
    report.append("INWO Nile Basin Observatory - Statistics Report")
    report.append("=" * 60)
    report.append(f"\nGenerated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")

    ts = ReservoirTimeSeries()
    ts.data = df.rename(columns={
        "water_level_m": "level_m",
        "water_area_km2": "area_km2",
        "storage_km3": "volume_km3"
    })

    # Basic statistics
    stats = ts.compute_statistics()

    report.append("\n" + "-" * 40)
    report.append("Data Coverage")
    report.append("-" * 40)
    report.append(f"Start date: {stats['date_range']['start']}")
    report.append(f"End date: {stats['date_range']['end']}")
    report.append(f"Total observations: {stats['date_range']['n_observations']}")

    for var_name, var_key in [("Water Level", "level_m"),
                               ("Surface Area", "area_km2"),
                               ("Storage Volume", "volume_km3")]:
        if var_key in stats:
            s = stats[var_key]
            units = {"level_m": "m", "area_km2": "km2", "volume_km3": "km3"}[var_key]
            report.append(f"\n{var_name}:")
            report.append(f"  Minimum: {s['min']:.2f} {units}")
            report.append(f"  Maximum: {s['max']:.2f} {units}")
            report.append(f"  Mean: {s['mean']:.2f} {units}")
            report.append(f"  Std Dev: {s['std']:.2f} {units}")
            report.append(f"  Valid observations: {s['n_valid']} ({100-s['pct_missing']:.1f}%)")

    # Trend analysis
    report.append("\n" + "-" * 40)
    report.append("Trend Analysis")
    report.append("-" * 40)

    trends = ts.compute_trends()
    for var_name, var_key in [("Water Level", "level_m"),
                               ("Surface Area", "area_km2"),
                               ("Storage Volume", "volume_km3")]:
        if var_key in trends:
            t = trends[var_key]
            units = {"level_m": "m/year", "area_km2": "km2/year", "volume_km3": "km3/year"}[var_key]
            report.append(f"\n{var_name}:")
            report.append(f"  Trend: {t['slope_per_year']:+.3f} {units}")
            report.append(f"  R-squared: {t['r_squared']:.4f}")
            report.append(f"  p-value: {t['p_value']:.2e}")

    # Filling statistics
    report.append("\n" + "-" * 40)
    report.append("Reservoir Filling Status")
    report.append("-" * 40)

    design_capacity = 74.0  # km3
    if "storage_km3" in df.columns or "volume_km3" in df.columns:
        vol_col = "storage_km3" if "storage_km3" in df.columns else "volume_km3"
        current_vol = df[vol_col].dropna().iloc[-1]
        max_vol = df[vol_col].max()
        min_vol = df[vol_col].min()

        report.append(f"Design capacity: {design_capacity:.1f} km3")
        report.append(f"Current storage: {current_vol:.2f} km3 ({current_vol/design_capacity*100:.1f}%)")
        report.append(f"Maximum observed: {max_vol:.2f} km3 ({max_vol/design_capacity*100:.1f}%)")
        report.append(f"Minimum observed: {min_vol:.2f} km3")
        report.append(f"Total change: {current_vol - min_vol:.2f} km3")

    # Seasonal pattern
    report.append("\n" + "-" * 40)
    report.append("Seasonal Pattern (Monthly Means)")
    report.append("-" * 40)

    seasonal = ts.compute_seasonal_pattern()
    report.append("\nMonth | Level (m) | Area (km2) | Volume (km3)")
    report.append("-" * 50)

    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    for _, row in seasonal.iterrows():
        m = int(row["month"])
        level = row.get("level_m_mean", np.nan)
        area = row.get("area_km2_mean", np.nan)
        vol = row.get("volume_km3_mean", np.nan)
        report.append(f"{month_names[m-1]:>5} | {level:>9.2f} | {area:>10.2f} | {vol:>11.2f}")

    report.append("\n" + "=" * 60)

    return "\n".join(report)


def main():
    """Main entry point."""
    args = parse_args()
    config = get_config()

    # Determine paths
    output_dir = args.output_dir or config.output.output_dir
    input_file = args.input or os.path.join(output_dir, "gerd_timeseries.csv")

    os.makedirs(output_dir, exist_ok=True)

    # Load data
    print(f"Loading data from: {input_file}")
    if not os.path.exists(input_file):
        print(f"Error: Input file not found: {input_file}")
        print("Run the monitoring pipeline first: python run_monitoring.py")
        sys.exit(1)

    df = pd.read_csv(input_file, parse_dates=["date"])
    print(f"Loaded {len(df)} observations")

    # Generate text report
    print("\nGenerating statistics report...")
    report = generate_statistics_report(df)
    print(report)

    report_path = os.path.join(output_dir, "statistics_report.txt")
    with open(report_path, "w") as f:
        f.write(report)
    print(f"\nReport saved to: {report_path}")

    # Generate plots
    print("\nGenerating plots...")
    plotter = TimeSeriesPlotter(config)

    # Rename columns for plotter
    df_plot = df.rename(columns={
        "water_level_m": "level_m",
        "water_area_km2": "area_km2",
        "storage_km3": "volume_km3"
    })

    plotter.plot_timeseries(
        df_plot,
        columns=["level_m", "area_km2", "volume_km3"],
        title="INWO Nile Basin Observatory",
        save_path=os.path.join(output_dir, "report_timeseries.png")
    )

    plotter.plot_filling_curve(
        df_plot.rename(columns={"volume_km3": "storage_km3"}),
        save_path=os.path.join(output_dir, "report_filling.png")
    )

    # Load storage curve if available
    storage_curve = None
    curve_path = args.storage_curve or os.path.join(output_dir, "storage_curve.pkl")
    if os.path.exists(curve_path):
        storage_curve = StorageCurve.load(curve_path)

    # Dashboard
    create_summary_dashboard(
        df_plot,
        storage_curve=storage_curve,
        config=config,
        save_path=os.path.join(output_dir, "report_dashboard.png")
    )

    print(f"\nAll outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
