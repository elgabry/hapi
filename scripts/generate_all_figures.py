#!/usr/bin/env python3
"""
INWO — Nile Basin Observatory - Comprehensive Figure Generator

Generates all possible visualization plots for the GERD reservoir analysis.

Outputs:
- Timeline visualizations (polygon overlays, stacked panels)
- Time series plots (area, level, storage)
- Storage curves (elevation-area-volume relationships)
- Seasonal analysis
- Validation comparisons
- Sensor comparison (SAR vs Optical)
- Publication comparison

Usage:
    python generate_all_figures.py --output-dir outnew
"""

import os
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Tuple, Optional

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.cm as cm
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# Set style
plt.style.use('seaborn-v0_8-whitegrid')


def parse_args():
    parser = argparse.ArgumentParser(description="Generate all GERD figures")
    parser.add_argument("--output-dir", type=str, default="outnew",
                        help="Output directory name")
    parser.add_argument("--dpi", type=int, default=150, help="Figure DPI")
    return parser.parse_args()


def load_cached_polygons(cache_dir: str) -> List[Dict]:
    """Load all cached polygons from GeoJSON files."""
    results = []

    if not os.path.exists(cache_dir):
        return results

    for filename in sorted(os.listdir(cache_dir)):
        if filename.endswith('.geojson'):
            filepath = os.path.join(cache_dir, filename)
            with open(filepath, 'r') as f:
                feature = json.load(f)

            props = feature.get('properties', {})
            results.append({
                'date_str': props.get('date', filename.replace('water_mask_', '').replace('.geojson', '')),
                'year': props.get('year'),
                'month': props.get('month'),
                'area_km2': props.get('area_km2', 0),
                'polygon': feature.get('geometry'),
                'sensors': props.get('sensors', [])
            })

    # Sort by date
    results.sort(key=lambda x: x['date_str'])
    return results


def extract_polygon_coords(geojson: Dict) -> List[np.ndarray]:
    """Extract polygon coordinates from GeoJSON."""
    coords_list = []
    if not geojson:
        return coords_list

    geom_type = geojson.get('type', '')
    coordinates = geojson.get('coordinates', [])

    if geom_type == 'Polygon':
        for ring in coordinates:
            coords_list.append(np.array(ring))
    elif geom_type == 'MultiPolygon':
        for polygon in coordinates:
            for ring in polygon:
                coords_list.append(np.array(ring))

    return coords_list


def load_dahiti_data(data_dir: str) -> pd.DataFrame:
    """Load DAHITI validation data."""
    dahiti_path = os.path.join(data_dir, 'dahiti_gerd_water_levels.csv')
    if os.path.exists(dahiti_path):
        df = pd.read_csv(dahiti_path)
        df['date'] = pd.to_datetime(df['date'])
        return df
    return pd.DataFrame()


def load_timeseries_data(data_dir: str) -> pd.DataFrame:
    """Load corrected time series data."""
    ts_path = os.path.join(data_dir, 'output_corrected', 'gerd_timeseries_corrected.csv')
    if os.path.exists(ts_path):
        df = pd.read_csv(ts_path)
        df['date'] = pd.to_datetime(df['date'])
        return df
    return pd.DataFrame()


# ============================================================================
# FIGURE 1: Timeline Polygon Overlay
# ============================================================================
def plot_timeline_overlay(results: List[Dict], output_path: str, dpi: int = 150):
    """Create timeline figure with overlaid polygons."""
    if not results:
        print("  No data for timeline overlay")
        return

    fig, ax = plt.subplots(figsize=(12, 10))

    n_periods = len(results)
    cmap = plt.colormaps.get_cmap('coolwarm')
    colors = [cmap(i / (n_periods - 1)) for i in range(n_periods)]

    # Plot polygons (oldest first)
    for i, result in enumerate(results):
        polygon = result['polygon']
        color = colors[i]
        coords_list = extract_polygon_coords(polygon)

        for coords in coords_list:
            if len(coords) > 0:
                ax.fill(coords[:, 0], coords[:, 1], color=color, alpha=0.3,
                       edgecolor=color, linewidth=1.5)

    # Dam marker
    ax.scatter([35.09], [11.215], marker='^', s=200, c='black', zorder=10)
    ax.annotate('GERD Dam', (35.09, 11.215), xytext=(5, 5),
                textcoords='offset points', fontsize=10, fontweight='bold')

    # Legend
    legend_elements = [Patch(facecolor=colors[i], edgecolor=colors[i], alpha=0.7,
                            label=f"{r['date_str']}: {r['area_km2']:.0f} km²")
                      for i, r in enumerate(results)]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=9)

    ax.set_xlim(35.0, 35.4)
    ax.set_ylim(10.5, 11.25)
    ax.set_xlabel('Longitude (°E)', fontsize=12)
    ax.set_ylabel('Latitude (°N)', fontsize=12)
    ax.set_title('GERD Reservoir Expansion Timeline\n(Polygon Overlay)', fontsize=14, fontweight='bold')
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")


# ============================================================================
# FIGURE 2: Stacked Timeline Panels
# ============================================================================
def plot_timeline_stacked(results: List[Dict], output_path: str, dpi: int = 150):
    """Create stacked panel view of timeline."""
    if not results:
        return

    n_periods = len(results)
    n_cols = min(4, n_periods)
    n_rows = (n_periods + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4*n_cols, 4*n_rows))
    if n_periods == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)

    cmap = plt.colormaps.get_cmap('coolwarm')

    for idx, result in enumerate(results):
        row, col = idx // n_cols, idx % n_cols
        ax = axes[row, col]

        color = cmap(idx / (n_periods - 1))
        coords_list = extract_polygon_coords(result['polygon'])

        for coords in coords_list:
            if len(coords) > 0:
                ax.fill(coords[:, 0], coords[:, 1], color=color, alpha=0.5)
                ax.plot(coords[:, 0], coords[:, 1], color=color, linewidth=2)

        ax.scatter([35.09], [11.215], marker='^', s=80, c='black', zorder=10)
        ax.set_xlim(35.0, 35.4)
        ax.set_ylim(10.5, 11.25)
        ax.set_title(f"{result['date_str']}\n{result['area_km2']:.0f} km²",
                    fontsize=11, fontweight='bold')
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)

    # Hide empty subplots
    for idx in range(n_periods, n_rows * n_cols):
        axes[idx // n_cols, idx % n_cols].axis('off')

    fig.suptitle('GERD Reservoir Expansion: 6-Month Intervals', fontsize=16, fontweight='bold')
    plt.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")


# ============================================================================
# FIGURE 3: Area Time Series Bar Chart
# ============================================================================
def plot_area_timeseries_bar(results: List[Dict], output_path: str, dpi: int = 150):
    """Create area time series bar chart."""
    if not results:
        return

    fig, ax = plt.subplots(figsize=(14, 6))

    dates = [pd.Timestamp(year=r['year'], month=r['month'], day=15) for r in results]
    areas = [r['area_km2'] for r in results]

    n_periods = len(results)
    cmap = plt.colormaps.get_cmap('coolwarm')
    colors = [cmap(i / (n_periods - 1)) for i in range(n_periods)]

    bars = ax.bar(dates, areas, width=50, color=colors, edgecolor='black', linewidth=0.5, alpha=0.8)
    ax.plot(dates, areas, 'k-o', markersize=8, linewidth=2, alpha=0.7)

    # Add value labels
    for date, area in zip(dates, areas):
        ax.annotate(f'{area:.0f}', (date, area), xytext=(0, 5),
                   textcoords='offset points', ha='center', fontsize=10, fontweight='bold')

    # Growth stats
    if len(areas) > 1:
        growth = areas[-1] - areas[0]
        growth_pct = (growth / areas[0]) * 100
        ax.text(0.02, 0.95, f'Total Growth: {growth:.0f} km² ({growth_pct:.0f}%)',
               transform=ax.transAxes, fontsize=11, fontweight='bold',
               verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Water Surface Area (km²)', fontsize=12)
    ax.set_title('GERD Reservoir Surface Area Growth', fontsize=14, fontweight='bold')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")


# ============================================================================
# FIGURE 4: Area Time Series Line Plot
# ============================================================================
def plot_area_timeseries_line(results: List[Dict], output_path: str, dpi: int = 150):
    """Create area time series line plot with seasonal pattern."""
    if not results:
        return

    fig, ax = plt.subplots(figsize=(14, 6))

    dates = [pd.Timestamp(year=r['year'], month=r['month'], day=15) for r in results]
    areas = [r['area_km2'] for r in results]

    ax.fill_between(dates, 0, areas, alpha=0.3, color='steelblue')
    ax.plot(dates, areas, 'o-', color='steelblue', markersize=8, linewidth=2, label='Surface Area')

    # Mark wet vs dry season
    for i, (date, area, r) in enumerate(zip(dates, areas, results)):
        month = r['month']
        marker = 's' if month in [9, 10, 11] else 'o'  # Square for wet season
        color = 'darkblue' if month in [9, 10, 11] else 'lightblue'
        ax.scatter([date], [area], marker=marker, s=100, c=color, zorder=5, edgecolor='black')

    # Legend
    legend_elements = [
        Line2D([0], [0], marker='s', color='w', markerfacecolor='darkblue', markersize=10, label='Wet Season (Sep-Nov)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='lightblue', markersize=10, label='Dry Season (Mar)')
    ]
    ax.legend(handles=legend_elements, loc='upper left')

    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Water Surface Area (km²)', fontsize=12)
    ax.set_title('GERD Reservoir Surface Area with Seasonal Pattern', fontsize=14, fontweight='bold')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")


# ============================================================================
# FIGURE 5: Filling Progress Curve
# ============================================================================
def plot_filling_progress(results: List[Dict], output_path: str, dpi: int = 150):
    """Create reservoir filling progress visualization."""
    if not results:
        return

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

    dates = [pd.Timestamp(year=r['year'], month=r['month'], day=15) for r in results]
    areas = [r['area_km2'] for r in results]

    # Estimate storage from area (approximate using typical reservoir shape)
    # Using rough relationship: Volume ≈ Area * mean_depth
    # For GERD: at 640m (FSL), Area ≈ 1800 km², Volume ≈ 74 km³ → mean depth ≈ 41m
    max_area = 1800  # km² at FSL
    max_volume = 74  # km³
    volumes = [(a / max_area) ** 1.5 * max_volume for a in areas]  # Approximate hypsometric relationship

    # Area subplot
    ax1.fill_between(dates, 0, areas, alpha=0.3, color='blue')
    ax1.plot(dates, areas, 'b-o', markersize=8, linewidth=2)
    ax1.axhline(y=max_area, color='red', linestyle='--', alpha=0.7, label=f'FSL Area (~{max_area} km²)')
    ax1.set_ylabel('Surface Area (km²)', fontsize=12)
    ax1.set_title('GERD Reservoir Filling Progress', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(bottom=0)

    # Add fill percentage on right axis
    ax1b = ax1.twinx()
    fill_pct_area = [a / max_area * 100 for a in areas]
    ax1b.set_ylabel('Area Fill %', color='green')
    ax1b.tick_params(axis='y', labelcolor='green')
    ax1b.set_ylim(0, 110)

    # Volume subplot
    ax2.fill_between(dates, 0, volumes, alpha=0.3, color='purple')
    ax2.plot(dates, volumes, 'purple', marker='o', markersize=8, linewidth=2)
    ax2.axhline(y=max_volume, color='red', linestyle='--', alpha=0.7, label=f'Design Capacity ({max_volume} km³)')
    ax2.set_xlabel('Date', fontsize=12)
    ax2.set_ylabel('Storage Volume (km³)', fontsize=12)
    ax2.legend(loc='upper left')
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(bottom=0)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')

    # Add fill percentage
    ax2b = ax2.twinx()
    fill_pct_vol = [v / max_volume * 100 for v in volumes]
    ax2b.set_ylabel('Volume Fill %', color='green')
    ax2b.tick_params(axis='y', labelcolor='green')
    ax2b.set_ylim(0, 110)

    plt.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")


# ============================================================================
# FIGURE 6: Publication Comparison
# ============================================================================
def plot_publication_comparison(results: List[Dict], output_path: str, dpi: int = 150):
    """Compare results with publication data."""
    # Publication reference data (from Figure gr4)
    pub_data = {
        '2020-09': 200,
        '2021-09': 350,
        '2022-09': 700,
        '2023-09': 1050,
        '2024-09': 1400
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Filter results to September only for comparison
    sept_results = [r for r in results if r['month'] == 9]

    if not sept_results:
        plt.close(fig)
        return

    # Comparison bar chart
    dates = [r['date_str'] for r in sept_results]
    our_areas = [r['area_km2'] for r in sept_results]
    pub_areas = [pub_data.get(d, 0) for d in dates]

    x = np.arange(len(dates))
    width = 0.35

    bars1 = ax1.bar(x - width/2, pub_areas, width, label='Publication', color='green', alpha=0.7)
    bars2 = ax1.bar(x + width/2, our_areas, width, label='Our Results', color='blue', alpha=0.7)

    # Add difference annotations
    for i, (ours, pub) in enumerate(zip(our_areas, pub_areas)):
        if pub > 0:
            diff_pct = (ours - pub) / pub * 100
            ax1.annotate(f'{diff_pct:+.0f}%', (i + width/2, ours),
                        xytext=(0, 5), textcoords='offset points',
                        ha='center', fontsize=9, color='red' if abs(diff_pct) > 15 else 'black')

    ax1.set_xlabel('Date', fontsize=12)
    ax1.set_ylabel('Surface Area (km²)', fontsize=12)
    ax1.set_title('Comparison with Publication\n(September Values)', fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(dates, rotation=45, ha='right')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')

    # Scatter plot comparison
    valid_pairs = [(ours, pub) for ours, pub, d in zip(our_areas, pub_areas, dates) if pub > 0]
    if valid_pairs:
        our_vals = [p[0] for p in valid_pairs]
        pub_vals = [p[1] for p in valid_pairs]

        ax2.scatter(pub_vals, our_vals, s=100, c='blue', alpha=0.7, edgecolor='black')

        # 1:1 line
        max_val = max(max(our_vals), max(pub_vals)) * 1.1
        ax2.plot([0, max_val], [0, max_val], 'k--', alpha=0.5, label='1:1 Line')

        # Regression
        if len(our_vals) > 1:
            z = np.polyfit(pub_vals, our_vals, 1)
            p = np.poly1d(z)
            ax2.plot([0, max_val], p([0, max_val]), 'r-', alpha=0.7,
                    label=f'Fit: y = {z[0]:.2f}x + {z[1]:.0f}')

        ax2.set_xlabel('Publication Area (km²)', fontsize=12)
        ax2.set_ylabel('Our Area (km²)', fontsize=12)
        ax2.set_title('Scatter Comparison', fontsize=12, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_aspect('equal')
        ax2.set_xlim(0, max_val)
        ax2.set_ylim(0, max_val)

    plt.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")


# ============================================================================
# FIGURE 7: Seasonal Comparison
# ============================================================================
def plot_seasonal_comparison(results: List[Dict], output_path: str, dpi: int = 150):
    """Compare wet vs dry season areas by year."""
    if not results:
        return

    # Group by year and season
    yearly_data = {}
    for r in results:
        year = r['year']
        month = r['month']
        area = r['area_km2']

        if year not in yearly_data:
            yearly_data[year] = {'wet': None, 'dry': None}

        if month in [9, 10, 11]:  # Wet season
            yearly_data[year]['wet'] = area
        elif month in [1, 2, 3]:  # Dry season
            yearly_data[year]['dry'] = area

    years = sorted(yearly_data.keys())
    wet_areas = [yearly_data[y].get('wet') for y in years]
    dry_areas = [yearly_data[y].get('dry') for y in years]

    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(years))
    width = 0.35

    # Only plot if we have data
    wet_valid = [a if a else 0 for a in wet_areas]
    dry_valid = [a if a else 0 for a in dry_areas]

    bars1 = ax.bar(x - width/2, wet_valid, width, label='Wet Season (Sep)', color='darkblue', alpha=0.8)
    bars2 = ax.bar(x + width/2, dry_valid, width, label='Dry Season (Mar)', color='lightblue', alpha=0.8)

    # Add seasonal difference annotations
    for i, (wet, dry) in enumerate(zip(wet_areas, dry_areas)):
        if wet and dry:
            diff = wet - dry
            ax.annotate(f'+{diff:.0f}', (i - width/2, wet), xytext=(0, 5),
                       textcoords='offset points', ha='center', fontsize=9, color='green')

    ax.set_xlabel('Year', fontsize=12)
    ax.set_ylabel('Surface Area (km²)', fontsize=12)
    ax.set_title('Seasonal Comparison: Wet vs Dry Season', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(years)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")


# ============================================================================
# FIGURE 8: Annual Growth Rate
# ============================================================================
def plot_annual_growth(results: List[Dict], output_path: str, dpi: int = 150):
    """Plot year-over-year growth rates."""
    # Get September values for each year
    sept_data = {r['year']: r['area_km2'] for r in results if r['month'] == 9}

    if len(sept_data) < 2:
        return

    years = sorted(sept_data.keys())
    areas = [sept_data[y] for y in years]

    # Calculate growth rates
    growth_rates = []
    growth_abs = []
    for i in range(1, len(areas)):
        rate = (areas[i] - areas[i-1]) / areas[i-1] * 100
        growth_rates.append(rate)
        growth_abs.append(areas[i] - areas[i-1])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Absolute growth
    x = np.arange(len(growth_abs))
    colors = ['green' if g > 0 else 'red' for g in growth_abs]
    ax1.bar(x, growth_abs, color=colors, alpha=0.7, edgecolor='black')
    ax1.axhline(y=0, color='black', linewidth=0.5)
    ax1.set_xlabel('Period', fontsize=12)
    ax1.set_ylabel('Area Change (km²)', fontsize=12)
    ax1.set_title('Year-over-Year Area Change', fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels([f'{years[i]}-{years[i+1]}' for i in range(len(growth_abs))], rotation=45, ha='right')
    ax1.grid(True, alpha=0.3, axis='y')

    # Add values on bars
    for i, g in enumerate(growth_abs):
        ax1.annotate(f'{g:+.0f}', (i, g), xytext=(0, 5 if g > 0 else -15),
                    textcoords='offset points', ha='center', fontsize=10, fontweight='bold')

    # Percentage growth
    ax2.bar(x, growth_rates, color=colors, alpha=0.7, edgecolor='black')
    ax2.axhline(y=0, color='black', linewidth=0.5)
    ax2.set_xlabel('Period', fontsize=12)
    ax2.set_ylabel('Growth Rate (%)', fontsize=12)
    ax2.set_title('Year-over-Year Growth Rate', fontsize=12, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels([f'{years[i]}-{years[i+1]}' for i in range(len(growth_rates))], rotation=45, ha='right')
    ax2.grid(True, alpha=0.3, axis='y')

    for i, g in enumerate(growth_rates):
        ax2.annotate(f'{g:+.0f}%', (i, g), xytext=(0, 5 if g > 0 else -15),
                    textcoords='offset points', ha='center', fontsize=10, fontweight='bold')

    plt.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")


# ============================================================================
# FIGURE 9: Combined Dashboard
# ============================================================================
def plot_dashboard(results: List[Dict], output_path: str, dpi: int = 150):
    """Create comprehensive dashboard with multiple panels."""
    if not results:
        return

    fig = plt.figure(figsize=(18, 14))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

    dates = [pd.Timestamp(year=r['year'], month=r['month'], day=15) for r in results]
    areas = [r['area_km2'] for r in results]
    n_periods = len(results)
    cmap = plt.colormaps.get_cmap('coolwarm')

    # Panel 1: Polygon overlay (spans 2 columns)
    ax1 = fig.add_subplot(gs[0, :2])
    for i, result in enumerate(results):
        color = cmap(i / (n_periods - 1))
        coords_list = extract_polygon_coords(result['polygon'])
        for coords in coords_list:
            if len(coords) > 0:
                ax1.fill(coords[:, 0], coords[:, 1], color=color, alpha=0.3,
                        edgecolor=color, linewidth=1)
    ax1.scatter([35.09], [11.215], marker='^', s=100, c='black', zorder=10)
    ax1.set_xlim(35.0, 35.4)
    ax1.set_ylim(10.5, 11.25)
    ax1.set_title('Reservoir Expansion', fontsize=12, fontweight='bold')
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)

    # Panel 2: Legend
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.axis('off')
    legend_elements = [Patch(facecolor=cmap(i / (n_periods - 1)), alpha=0.7,
                            label=f"{r['date_str']}: {r['area_km2']:.0f} km²")
                      for i, r in enumerate(results)]
    ax2.legend(handles=legend_elements, loc='center', fontsize=9, title='Timeline')

    # Panel 3: Area time series
    ax3 = fig.add_subplot(gs[1, :2])
    colors = [cmap(i / (n_periods - 1)) for i in range(n_periods)]
    ax3.bar(dates, areas, width=50, color=colors, edgecolor='black', alpha=0.8)
    ax3.plot(dates, areas, 'k-o', markersize=6)
    ax3.set_ylabel('Area (km²)', fontsize=11)
    ax3.set_title('Surface Area Over Time', fontsize=12, fontweight='bold')
    ax3.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45, ha='right')
    ax3.grid(True, alpha=0.3, axis='y')

    # Panel 4: Statistics
    ax4 = fig.add_subplot(gs[1, 2])
    ax4.axis('off')
    stats_text = [
        "Statistics",
        "-" * 25,
        f"Observations: {len(results)}",
        f"First: {results[0]['date_str']}",
        f"Last: {results[-1]['date_str']}",
        "",
        f"Min Area: {min(areas):.0f} km²",
        f"Max Area: {max(areas):.0f} km²",
        f"Growth: {areas[-1] - areas[0]:.0f} km²",
        f"Growth %: {(areas[-1]/areas[0]-1)*100:.0f}%"
    ]
    ax4.text(0.1, 0.9, '\n'.join(stats_text), transform=ax4.transAxes,
            fontsize=11, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    # Panel 5: Growth rate
    ax5 = fig.add_subplot(gs[2, :])
    if len(areas) > 1:
        growth = [areas[i] - areas[i-1] for i in range(1, len(areas))]
        growth_dates = dates[1:]
        colors_growth = ['green' if g > 0 else 'red' for g in growth]
        ax5.bar(growth_dates, growth, width=50, color=colors_growth, alpha=0.7, edgecolor='black')
        ax5.axhline(y=0, color='black', linewidth=0.5)
        ax5.set_xlabel('Date', fontsize=11)
        ax5.set_ylabel('Area Change (km²)', fontsize=11)
        ax5.set_title('Period-over-Period Change', fontsize=12, fontweight='bold')
        ax5.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        plt.setp(ax5.xaxis.get_majorticklabels(), rotation=45, ha='right')
        ax5.grid(True, alpha=0.3, axis='y')

    fig.suptitle('INWO Nile Basin Observatory', fontsize=16, fontweight='bold')
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")


# ============================================================================
# FIGURE 10: Water Level from DAHITI
# ============================================================================
def plot_dahiti_water_level(dahiti_df: pd.DataFrame, output_path: str, dpi: int = 150):
    """Plot DAHITI water level time series."""
    if dahiti_df.empty:
        return

    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(dahiti_df['date'], dahiti_df['water_level_m'], 'b-o', markersize=4,
            linewidth=1.5, alpha=0.8, label='DAHITI Satellite Altimetry')

    # Mark key milestones
    milestones = {
        'First Filling': (pd.Timestamp('2020-08-15'), 570),
        'Second Filling': (pd.Timestamp('2021-08-15'), 583),
        'Third Filling': (pd.Timestamp('2022-09-15'), 606),
        'Fourth Filling': (pd.Timestamp('2023-09-15'), 623),
        'Near FSL': (pd.Timestamp('2024-09-15'), 638),
    }

    for label, (date, level) in milestones.items():
        ax.axhline(y=level, color='gray', linestyle=':', alpha=0.5)
        ax.annotate(label, (date, level), xytext=(5, 5), textcoords='offset points',
                   fontsize=8, alpha=0.7)

    ax.axhline(y=640, color='red', linestyle='--', alpha=0.7, label='Full Supply Level (640m)')

    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Water Level (m a.s.l.)', fontsize=12)
    ax.set_title('GERD Water Level from DAHITI Satellite Altimetry', fontsize=14, fontweight='bold')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

    plt.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")


# ============================================================================
# FIGURE 11: Storage Curve Schematic
# ============================================================================
def plot_storage_curve_schematic(output_path: str, dpi: int = 150):
    """Plot theoretical storage curve based on publication."""
    # Approximate values from publication Figure gr10
    elevations = np.array([500, 520, 540, 560, 580, 600, 620, 640, 645])
    volumes = np.array([0, 2, 5, 12, 22, 38, 55, 74, 79])  # km³
    areas = np.array([0, 50, 120, 250, 450, 700, 1000, 1400, 1550])  # km² (approximate)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Elevation-Volume curve
    ax1.plot(volumes, elevations, 'b-o', linewidth=2, markersize=8)
    ax1.fill_betweenx(elevations, 0, volumes, alpha=0.2, color='blue')
    ax1.axhline(y=640, color='red', linestyle='--', alpha=0.7, label='FSL (640m)')
    ax1.axvline(x=74, color='red', linestyle='--', alpha=0.7)
    ax1.set_xlabel('Storage Volume (km³)', fontsize=12)
    ax1.set_ylabel('Elevation (m a.s.l.)', fontsize=12)
    ax1.set_title('Elevation-Storage Curve', fontsize=12, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Elevation-Area curve
    ax2.plot(areas, elevations, 'g-o', linewidth=2, markersize=8)
    ax2.fill_betweenx(elevations, 0, areas, alpha=0.2, color='green')
    ax2.axhline(y=640, color='red', linestyle='--', alpha=0.7, label='FSL (640m)')
    ax2.set_xlabel('Surface Area (km²)', fontsize=12)
    ax2.set_ylabel('Elevation (m a.s.l.)', fontsize=12)
    ax2.set_title('Elevation-Area Curve', fontsize=12, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.suptitle('GERD Reservoir Storage Curves (Based on Publication)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {output_path}")


# ============================================================================
# MAIN
# ============================================================================
def main():
    args = parse_args()

    print("\n" + "=" * 70)
    print("GERD Reservoir - Comprehensive Figure Generator")
    print("=" * 70)

    # Setup paths
    data_dir = os.path.join(PROJECT_ROOT, 'data')
    cache_dir = os.path.join(data_dir, 'output', 'timeline', 'cache')
    output_dir = os.path.join(PROJECT_ROOT, args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    print(f"\nOutput directory: {output_dir}")
    print(f"DPI: {args.dpi}")

    # Load data
    print("\nLoading data...")
    results = load_cached_polygons(cache_dir)
    print(f"  Loaded {len(results)} cached polygons")

    dahiti_df = load_dahiti_data(data_dir)
    print(f"  Loaded {len(dahiti_df)} DAHITI observations")

    ts_df = load_timeseries_data(data_dir)
    print(f"  Loaded {len(ts_df)} time series records")

    # Generate figures
    print("\nGenerating figures...")

    print("\n[1/11] Timeline Polygon Overlay...")
    plot_timeline_overlay(results, os.path.join(output_dir, '01_timeline_overlay.png'), args.dpi)

    print("[2/11] Timeline Stacked Panels...")
    plot_timeline_stacked(results, os.path.join(output_dir, '02_timeline_stacked.png'), args.dpi)

    print("[3/11] Area Time Series (Bar)...")
    plot_area_timeseries_bar(results, os.path.join(output_dir, '03_area_timeseries_bar.png'), args.dpi)

    print("[4/11] Area Time Series (Line)...")
    plot_area_timeseries_line(results, os.path.join(output_dir, '04_area_timeseries_line.png'), args.dpi)

    print("[5/11] Filling Progress...")
    plot_filling_progress(results, os.path.join(output_dir, '05_filling_progress.png'), args.dpi)

    print("[6/11] Publication Comparison...")
    plot_publication_comparison(results, os.path.join(output_dir, '06_publication_comparison.png'), args.dpi)

    print("[7/11] Seasonal Comparison...")
    plot_seasonal_comparison(results, os.path.join(output_dir, '07_seasonal_comparison.png'), args.dpi)

    print("[8/11] Annual Growth Rate...")
    plot_annual_growth(results, os.path.join(output_dir, '08_annual_growth.png'), args.dpi)

    print("[9/11] Dashboard...")
    plot_dashboard(results, os.path.join(output_dir, '09_dashboard.png'), args.dpi)

    print("[10/11] DAHITI Water Level...")
    plot_dahiti_water_level(dahiti_df, os.path.join(output_dir, '10_dahiti_water_level.png'), args.dpi)

    print("[11/11] Storage Curve Schematic...")
    plot_storage_curve_schematic(os.path.join(output_dir, '11_storage_curve.png'), args.dpi)

    # Summary
    print("\n" + "=" * 70)
    print("Figure Generation Complete!")
    print("=" * 70)
    print(f"\nAll figures saved to: {output_dir}")
    print(f"\nGenerated {11} figures:")
    for f in sorted(os.listdir(output_dir)):
        if f.endswith('.png'):
            size_kb = os.path.getsize(os.path.join(output_dir, f)) / 1024
            print(f"  - {f} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
