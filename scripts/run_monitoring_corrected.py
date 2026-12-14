#!/usr/bin/env python3
"""
INWO Nile Basin Observatory Pipeline - Corrected Version

This script implements the corrected monitoring pipeline that addresses
systematic overestimation issues in the original algorithm.

Key corrections implemented:
1. Area-based hypsometric inversion (not shoreline DEM sampling)
2. Reservoir-constrained basin definition (not elevation band)
3. Elevation-aware river baseline subtraction (not constant 40 km²)
4. Conservative sensor fusion options (intersection, not union)
5. Vertical datum harmonization (SRTM to GERD reference)

Reference benchmarks (ground truth, DAHITI target 27208):
Filling Phase:
- July/Aug 2020: ~564-569 m a.s.l. (First filling)
- July/Aug 2021: ~573-583 m a.s.l. (Second filling)
- Aug/Sep 2022: ~603-606 m a.s.l. (Third filling)
- Sep/Oct 2023: ~619-624 m a.s.l. (Fourth filling)
- Sep/Oct 2024: ~638 m a.s.l. (Fifth filling, near FSL)

Post-FSL Operation (ongoing):
- 2025-present: Operating at/near FSL (~635-640m) with seasonal fluctuations
- Dry season: ~630-635m (drawdown for power generation)
- Wet season: ~638-640m (refill during rainy season)

Usage:
    python run_monitoring_corrected.py [--start-year YEAR] [--end-year YEAR]
"""

import os
import sys
import argparse
from datetime import datetime
from pathlib import Path
import pickle
from typing import Dict

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import ee
import pandas as pd
import numpy as np
from tqdm import tqdm

import logging
from config.settings import load_config, PipelineConfig
from src.utils.logging_setup import setup_logging
from src.utils.provenance import write_provenance
from src.utils.database import GerdDatabaseManager
from src.utils.dates import bound_month_range_to_current, month_observation_date, month_period_status
from src.utils.pipeline_lock import acquire_lock, PipelineLockError
from src.validation.continuous import run_continuous_validation, ValidationError
from src.analysis.corrected_water_level import latest_calibration_version

LOG = logging.getLogger("gerd")
from src.dem.processing import DEMProcessor, initialize_ee
from src.fusion.water_detection import WaterDetectionFusion
from src.fusion.reservoir_mask import GERDReservoirMask
from src.analysis.corrected_water_level import (
    CorrectedStorageCurve,
    CorrectedBasinDefinition,
    CorrectedWaterLevelEstimator,
    ElevationAwareRiverBaseline,
    ConservativeSensorFusion,
    build_corrected_storage_curve,
    build_calibrated_storage_curve,
    build_storage_curve_from_dem_unrestricted,
    validate_against_benchmarks
)
from src.analysis.storage import StorageCalculator
from src.utils.visualization import TimeSeriesPlotter
from src.validation.dahiti import DAHITIClient


def _load_benchmarks() -> Dict:
    """
    Milestone benchmarks from the versioned artifact
    calibration/benchmarks.csv (audit E1: no benchmark values in code).
    """
    path = PROJECT_ROOT / "calibration" / "benchmarks.csv"
    if not path.exists():
        print(f"Warning: {path} missing — milestone validation disabled")
        return {}
    bm = pd.read_csv(path)
    return {
        str(row["date"]): {
            "level_m": float(row["level_m"]),
            "tolerance_m": float(row["tolerance_m"]),
            "description": row["description"],
        }
        for _, row in bm.iterrows()
    }


GERD_BENCHMARKS = _load_benchmarks()


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="INWO Nile Basin Observatory Pipeline - Corrected Version"
    )
    parser.add_argument(
        "--start-year", type=int, default=2020,
        help="Start year for monitoring (default: 2020)"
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
        "--rebuild-storage-curve", action="store_true",
        help="Force rebuild of corrected storage curve"
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Output directory (default: data/output_corrected)"
    )
    parser.add_argument(
        "--fusion-method", type=str, default=None,
        choices=["union", "intersection", "minimum", "average", "sar_only"],
        help="Sensor fusion method (default: config.yaml, then 'minimum')"
    )
    parser.add_argument(
        "--storage-curve", type=str, default=None,
        choices=["calibrated", "dem"],
        help="Storage curve: 'calibrated' (DAHITI-aligned empirical curve, "
             "datum offset forced to 0, no river baseline subtraction) or "
             "'dem' (SRTM-derived, needs datum offset and river baseline). "
             "Default: calibrated"
    )
    parser.add_argument(
        "--curve-version", type=str, default=None,
        help="Calibration artifact version for the calibrated curve, e.g. "
             "'v2' (default: latest in calibration/). Cite this version in "
             "any publication of the results."
    )
    parser.add_argument(
        "--datum-offset", type=float, default=None,
        help="Vertical datum offset in meters. Only valid with "
             "--storage-curve dem (the calibrated curve is already aligned "
             "with DAHITI). Default for dem curve: 0.0 until a calibrated "
             "value is derived (see TECHNICAL_AUDIT_REPORT_2026-07.md §4.3.8)"
    )
    parser.add_argument(
        "--gee-project", type=str, default=None,
        help="Google Earth Engine project ID"
    )
    parser.add_argument(
        "--compare-original", action="store_true",
        help="Also run original algorithm for comparison"
    )
    parser.add_argument(
        "--dahiti-csv", type=str, default=None,
        help="Local DAHITI CSV for validation (default: config.yaml)"
    )
    parser.add_argument(
        "--skip-validation", action="store_true",
        help="Skip altimetry validation (explicit choice; never silent)"
    )
    parser.add_argument(
        "--refresh-dahiti", action="store_true",
        help="Fetch fresh DAHITI data from the API instead of the local CSV "
             "(requires DAHITI credentials)"
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Bypass the incremental database check and re-run GEE "
             "processing for every month in the window, overwriting "
             "stored records"
    )
    args = parser.parse_args()

    # Single source of truth (audit E2): dataclass defaults < config.yaml
    # < CLI flags. `opts` already passed the yaml consistency checks.
    opts = load_config().options
    args.fusion_method = args.fusion_method or opts.fusion_method
    args.storage_curve = args.storage_curve or opts.storage_curve
    args.curve_version = args.curve_version or opts.curve_version
    if args.datum_offset is None:
        args.datum_offset = opts.datum_offset_m
    if args.dahiti_csv is None:
        args.dahiti_csv = str(PROJECT_ROOT / opts.dahiti_csv)
    if not opts.validate_dahiti:
        args.skip_validation = True

    # Current-month composites are valid month-to-date observations. They are
    # refreshed as new scenes arrive and remain PRELIMINARY until the month
    # closes. Only genuinely future months are excluded.
    requested_end = (args.end_year, args.end_month)
    try:
        (
            args.start_year,
            args.start_month,
            args.end_year,
            args.end_month,
            end_was_clamped,
        ) = bound_month_range_to_current(
            args.start_year,
            args.start_month,
            args.end_year,
            args.end_month,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if end_was_clamped:
        print(
            "Note: future end of window clamped to the current month "
            f"{args.end_year}-{args.end_month:02d} (was "
            f"{requested_end[0]}-{requested_end[1]:02d})."
        )
    if month_period_status(args.end_year, args.end_month) == "PRELIMINARY":
        print(
            f"Note: {args.end_year}-{args.end_month:02d} will be processed "
            "month-to-date and published as PRELIMINARY."
        )

    # Curve/offset/baseline consistency (audit finding C2): the calibrated
    # curve is fit against DAHITI, so a datum offset or river baseline on
    # top of it would double-correct.
    if args.storage_curve == "calibrated":
        if args.datum_offset not in (None, 0.0):
            parser.error(
                "--datum-offset cannot be used with --storage-curve calibrated "
                "(the calibrated curve is already DAHITI-aligned). "
                "Use --storage-curve dem for an adjustable offset."
            )
        args.datum_offset = 0.0
        args.subtract_river_baseline = False
    else:
        if args.datum_offset is None:
            args.datum_offset = 0.0
            print("Note: no datum offset configured for the DEM curve; using "
                  "0.0. A calibrated value should come from the altimetry "
                  "regression (audit §4.3.8), not hand-tuning.")
        args.subtract_river_baseline = (opts.river_baseline != "off")

    return args


def initialize_pipeline(args) -> PipelineConfig:
    """Initialize logging, GEE, and configuration."""
    config = load_config()

    # Override output directory
    if args.output_dir:
        config.output.output_dir = args.output_dir
    else:
        config.output.output_dir = os.path.join(
            os.path.dirname(config.output.output_dir),
            "output_corrected"
        )
    os.makedirs(config.output.output_dir, exist_ok=True)

    setup_logging(config.output.output_dir)

    LOG.info("=" * 70)
    LOG.info("INWO Nile Basin Observatory Pipeline - Corrected Version")
    LOG.info("=" * 70)
    LOG.info("Configuration:")
    LOG.info(f"  Storage curve: {args.storage_curve} "
             f"(version: {args.curve_version or 'latest'})")
    LOG.info(f"  River baseline subtraction: "
             f"{'ON' if args.subtract_river_baseline else 'OFF (folded into calibrated curve)'}")
    LOG.info(f"  Sensor fusion method: {args.fusion_method}")
    LOG.info(f"  Datum offset: {args.datum_offset}m")

    LOG.info("Initializing Google Earth Engine...")
    try:
        initialize_ee(args.gee_project or config.gee.project_id)
        LOG.info("GEE initialized successfully")
    except Exception as e:
        LOG.critical(f"GEE initialization failed: {e} — run "
                     "'earthengine authenticate' first")
        sys.exit(1)

    return config


def get_storage_curve(
    config: PipelineConfig,
    curve_type: str = "calibrated",
    rebuild: bool = False,
    curve_version: str = None
) -> CorrectedStorageCurve:
    """
    Get the storage curve selected by --storage-curve.

    'calibrated': versioned artifact from calibration/ (fast, no GEE
    round-trips). 'dem': SRTM-derived hypsometry, cached to disk.
    """
    if curve_type == "calibrated":
        LOG.info("\nLoading calibrated storage curve artifact...")
        curve = build_calibrated_storage_curve(version=curve_version)
        area_640 = curve.get_area_from_elevation(640)
        LOG.info(f"  Detected area at 640m: {area_640:.0f} km²")
        return curve

    return build_or_load_dem_storage_curve(config, rebuild)


def build_or_load_dem_storage_curve(
    config: PipelineConfig,
    rebuild: bool = False
) -> CorrectedStorageCurve:
    """
    Build corrected storage curve from DEM or load from cache.

    Uses the CORRECTED ROI (34.8-35.4°E, 10.3-11.25°N) which properly captures
    the full reservoir extent. Previous ROI was too small causing saturation at ~635 km².

    The DEM-derived curve is validated against GERD design specifications:
    - FSL (640m): ~1874 km² surface area, 74 km³ storage
    """
    cache_path = os.path.join(config.output.output_dir, "storage_curve_dem_derived.pkl")

    if os.path.exists(cache_path) and not rebuild:
        LOG.info("\nLoading cached DEM-derived storage curve...")
        with open(cache_path, "rb") as f:
            data = pickle.load(f)
        curve = CorrectedStorageCurve.from_arrays_with_inverse(
            data["elevations"], data["areas"], data["volumes"]
        )
        # Validate loaded curve
        area_640 = curve.get_area_from_elevation(640)
        vol_640 = curve.get_volume_from_elevation(640)
        LOG.info(f"  Loaded curve: {area_640:.0f} km² at 640m (design: 1874 km²)")
        return curve

    LOG.info("\nBuilding DEM-derived storage curve...")
    LOG.info(f"  ROI: {config.roi.lon_min}-{config.roi.lon_max}°E, {config.roi.lat_min}-{config.roi.lat_max}°N")
    LOG.info("  Method: Elevation-constrained hypsometry from SRTM DEM")

    # Initialize components
    dem_processor = DEMProcessor(config)
    dem_processor.load_dem()
    basin_definition = CorrectedBasinDefinition(config)

    # Build curve with corrected basin definition
    curve = build_corrected_storage_curve(
        dem_processor,
        basin_definition,
        min_elev=500.0,
        max_elev=647.0,  # Extended to cover flood max (645m)
        step=1.0  # 1m steps for better resolution
    )

    # Validate against design specifications
    area_640 = curve.get_area_from_elevation(640)
    vol_640 = curve.get_volume_from_elevation(640)
    LOG.info(f"\n  Design validation:")
    LOG.info(f"    Area at 640m: {area_640:.0f} km² (design: 1874 km², diff: {((area_640/1874)-1)*100:+.1f}%)")
    LOG.info(f"    Volume at 640m: {vol_640:.1f} km³ (design: 74 km³, diff: {((vol_640/74)-1)*100:+.1f}%)")

    # Cache for future use
    data = {
        "elevations": curve.elevations,
        "areas": curve.areas,
        "volumes": curve.volumes
    }
    with open(cache_path, "wb") as f:
        pickle.dump(data, f)
    LOG.info(f"\n  Storage curve saved to: {cache_path}")

    # Print curve summary
    LOG.info("\n  Storage curve summary (DEM-derived):")
    for elev in [560, 580, 600, 620, 640, 645]:
        area = curve.get_area_from_elevation(elev)
        vol = curve.get_volume_from_elevation(elev)
        LOG.info(f"    {elev}m: {area:.1f} km², {vol:.2f} km³")

    return curve


def export_footprint(
    mask: "ee.Image",
    roi_geometry: "ee.Geometry",
    config: PipelineConfig,
    year: int,
    month: int,
    properties: Dict
) -> str:
    """
    Export a simplified vector footprint of the month's detected water mask
    to <output>/footprints/water_mask_YYYY-MM.geojson.

    Coarse-scale vectorization + simplification keeps files small enough
    for the dashboard map to load instantly — the deliberate low-overhead
    alternative to live GEE tile rendering (which would need a scoped
    service account in a shared deployment).
    """
    opts = config.options
    vectors = mask.selfMask().reduceToVectors(
        geometry=roi_geometry,
        scale=opts.footprint_scale_m,
        geometryType="polygon",
        eightConnected=False,
        maxPixels=config.gee.max_pixels,
        bestEffort=True,
    )
    geometry = vectors.geometry().simplify(opts.footprint_simplify_m)
    geojson = {
        "type": "Feature",
        "geometry": geometry.getInfo(),
        "properties": {"date": f"{year}-{month:02d}", **properties},
    }
    out_dir = os.path.join(config.output.output_dir, "footprints")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"water_mask_{year}-{month:02d}.geojson")
    import json
    with open(path, "w") as f:
        json.dump(geojson, f)
    return path


def process_monthly_corrected(
    config: PipelineConfig,
    storage_curve: CorrectedStorageCurve,
    start_year: int,
    start_month: int,
    end_year: int,
    end_month: int,
    fusion_method: str = "minimum",
    datum_offset: float = 0.0,
    subtract_river_baseline: bool = False,
    storage_curve_type: str = "calibrated",
    curve_version: str = None,
    db: GerdDatabaseManager = None,
    force: bool = False
) -> pd.DataFrame:
    """
    Process monthly water masks with CORRECTED algorithms.

    Key differences from original:
    1. Uses hypsometric area → elevation inversion
    2. Applies elevation-dependent river baseline
    3. Uses conservative sensor fusion
    """
    LOG.info("\n" + "-" * 50)
    LOG.info("Processing monthly water masks (CORRECTED)")
    LOG.info("-" * 50)

    fusion = WaterDetectionFusion(config)
    reservoir_mask = GERDReservoirMask(config)
    river_baseline = ElevationAwareRiverBaseline()
    conservative_fusion = ConservativeSensorFusion(config)
    wet_season_months = config.options.wet_season_months

    level_estimator = CorrectedWaterLevelEstimator(
        storage_curve, config,
        datum_offset_m=datum_offset,
        subtract_river_baseline=subtract_river_baseline
    )

    LOG.info(f"  Fusion method: {fusion_method}")
    LOG.info(f"  Storage curve: {storage_curve_type}")
    LOG.info(f"  Datum offset: {datum_offset}m")
    LOG.info(f"  River baseline subtraction: {subtract_river_baseline}")
    LOG.info(f"  Filling start: {reservoir_mask.get_filling_start_date()}")

    legacy_csv = str(PROJECT_ROOT / "data" / "output_corrected"
                     / "gerd_timeseries_corrected.csv")
    n_cached = 0
    results = []
    total_months = (end_year - start_year) * 12 + (end_month - start_month + 1)

    year, month = start_year, start_month
    pbar = tqdm(total=total_months, desc="Processing (corrected)")

    while (year < end_year) or (year == end_year and month <= end_month):
        # Incremental accumulation: a usable record for this month with the
        # SAME engine parameters is served from the database instead of
        # re-running GEE ('no_data' gaps and error rows are always retried;
        # --force bypasses the check entirely).
        if db is not None and not force and db.month_exists(
                year, month, fusion_method, storage_curve_type, curve_version):
            results.append(db.get_month(
                year, month, fusion_method, storage_curve_type, curve_version))
            n_cached += 1
            pbar.set_postfix({"cached": f"{year}-{month:02d}"})
            month += 1
            if month > 12:
                month = 1
                year += 1
            pbar.update(1)
            continue

        try:
            # Create monthly water mask (using original fusion for raw masks)
            mask_result = fusion.create_monthly_water_mask(year, month)

            # Get individual sensor areas
            sar_valid = mask_result.get("sar_valid", False)
            optical_valid = mask_result.get("optical_valid", False)

            # Compute areas from individual sensors
            sar_area_km2 = None
            optical_area_km2 = None

            if sar_valid and mask_result.get("sar_mask") is not None:
                sar_area = fusion.compute_water_area(mask_result["sar_mask"])
                sar_area_km2 = sar_area.getInfo() if sar_area else None

            if optical_valid and mask_result.get("optical_mask") is not None:
                optical_area = fusion.compute_water_area(mask_result["optical_mask"])
                optical_area_km2 = optical_area.getInfo() if optical_area else None

            # Cross-sensor QC (audit M5 / §7): when both sensors report but
            # disagree strongly, one has collapsed LOW (optical under cloud,
            # SAR under wind/rain surface roughening — e.g. Oct 2023 water
            # backscatter reached ~-10 dB, unseparable from land). Collapse
            # is an omission failure, so the robust choice is the LARGER
            # sensor for that month; the flag records the intervention.
            if sar_valid and optical_valid and sar_area_km2 and optical_area_km2:
                sensor_ratio = (min(sar_area_km2, optical_area_km2)
                                / max(sar_area_km2, optical_area_km2))
                quality_flag = "ok" if sensor_ratio >= 0.6 else "sensor_collapse"
            elif sar_valid or optical_valid:
                sensor_ratio = None
                quality_flag = "single_sensor"
            else:
                sensor_ratio = None
                quality_flag = "no_data"

            # Apply CONSERVATIVE fusion for area. mask_used tracks the
            # water mask consistent with the reported area so the exported
            # footprint (below) shows what was actually measured.
            mask_used = None
            if fusion_method == "union":
                # Original method (for comparison)
                water_mask = mask_result["water_mask"]
                raw_area = fusion.compute_water_area(water_mask)
                raw_area_km2 = raw_area.getInfo() if raw_area else 0
                mask_used = water_mask
            elif fusion_method == "intersection":
                # Use only pixels detected by both sensors
                if sar_valid and optical_valid:
                    intersected = mask_result["sar_mask"].And(mask_result["optical_mask"])
                    raw_area = fusion.compute_water_area(intersected)
                    raw_area_km2 = raw_area.getInfo() if raw_area else 0
                    mask_used = intersected
                elif sar_valid:
                    raw_area_km2 = sar_area_km2
                    mask_used = mask_result["sar_mask"]
                elif optical_valid:
                    raw_area_km2 = optical_area_km2
                    mask_used = mask_result["optical_mask"]
                else:
                    raw_area_km2 = 0
            elif (fusion_method == "minimum" and sar_valid and sar_area_km2
                  and month in wet_season_months):
                # Wet-season SAR preference: monsoon cloud gaps make the
                # optical composite under-read by omission (up to 37% in the
                # 2020-2025 record) while SAR stayed within ±8% of the
                # DAHITI-implied area, so min(SAR, optical) inherits the
                # optical deficit whenever the ratio sits above the collapse
                # gate. SAR carries these months.
                if (quality_flag == "sensor_collapse" and optical_area_km2
                        and optical_area_km2 > sar_area_km2):
                    # SAR itself is the collapsed-low sensor this month
                    raw_area_km2 = optical_area_km2
                    mask_used = mask_result["optical_mask"]
                    quality_flag = "sensor_collapse_recovered"
                else:
                    raw_area_km2 = sar_area_km2
                    mask_used = mask_result["sar_mask"]
                    quality_flag = ("sensor_collapse_recovered"
                                    if quality_flag == "sensor_collapse"
                                    else "wet_season_sar_preferred")
            elif fusion_method == "minimum" and quality_flag == "sensor_collapse":
                # Robust minimum: under a flagged collapse take the larger
                # sensor — in every diagnosed collapse month the surviving
                # sensor matched the DAHITI-implied area within a few percent
                raw_area_km2 = max(sar_area_km2, optical_area_km2)
                mask_used = (mask_result["sar_mask"]
                             if sar_area_km2 >= optical_area_km2
                             else mask_result["optical_mask"])
                quality_flag = "sensor_collapse_recovered"
            else:
                # Conservative: use minimum, average, or weighted
                raw_area_km2 = conservative_fusion.compute_conservative_area(
                    sar_area_km2, optical_area_km2, method=fusion_method
                )
                if fusion_method == "minimum":
                    if sar_valid and optical_valid and sar_area_km2 and optical_area_km2:
                        mask_used = (mask_result["sar_mask"]
                                     if sar_area_km2 <= optical_area_km2
                                     else mask_result["optical_mask"])
                    elif sar_valid:
                        mask_used = mask_result["sar_mask"]
                    elif optical_valid:
                        mask_used = mask_result["optical_mask"]
                # average/weighted have no single representative mask

            # Area 1-sigma from sensor disagreement (lower bound: correlated
            # sensor errors are carried by the curve_sigma term, audit E9)
            if sar_valid and optical_valid and sar_area_km2 and optical_area_km2:
                area_sigma_km2 = abs(sar_area_km2 - optical_area_km2) / 2
            else:
                area_sigma_km2 = None

            if quality_flag == "no_data" or raw_area_km2 is None:
                # No valid sensor is a scientific gap, never a measured zero.
                raw_area_km2 = None
                level_result = {}
                level_m = None
                corrected_area = None
                baseline_used = None
                is_pre_filling = reservoir_mask.is_pre_filling(year, month)
                method_used = "no_valid_observation"
            else:
                # Use CORRECTED water level estimation only for observed area.
                level_result = level_estimator.estimate_water_level(
                    raw_area_km2,
                    year,
                    month,
                    apply_datum_correction=True,
                    area_sigma_km2=area_sigma_km2,
                )
                level_m = level_result.get("water_level_m")
                corrected_area = level_result.get("corrected_area_km2")
                baseline_used = level_result.get("river_baseline_km2")
                is_pre_filling = level_result.get("is_pre_filling", False)
                method_used = level_result.get("method", "unknown")

            # Compute storage from corrected level
            storage_km3 = None
            if level_m is not None:
                storage_km3 = storage_curve.get_volume_from_elevation(level_m)

            # Get sensors info
            sensors = []
            if sar_valid:
                sensors.append("SAR")
            if optical_valid:
                sensors.append("Optical")

            record = {
                "date": month_observation_date(year, month),
                "year": year,
                "month": month,
                "raw_area_km2": raw_area_km2,
                "sar_area_km2": sar_area_km2,
                "optical_area_km2": optical_area_km2,
                "river_baseline_km2": baseline_used,
                "baseline_applied": subtract_river_baseline,
                "corrected_area_km2": corrected_area,
                "water_level_m": level_m,
                "level_uncertainty_m": level_result.get("level_uncertainty_m"),
                "storage_km3": storage_km3,
                "storage_uncertainty_km3": level_result.get("storage_uncertainty_km3"),
                "is_pre_filling": is_pre_filling,
                "estimation_method": method_used,
                "fusion_method": fusion_method,
                "storage_curve": storage_curve_type,
                "curve_version": curve_version,
                "sensor_ratio": sensor_ratio,
                "quality_flag": quality_flag,
                "sensors_used": ",".join(sensors) if sensors else "none",
                "period_status": month_period_status(year, month),
            }
            results.append(record)
            if db is not None:
                # Atomic per-month persistence + immediate refresh of the
                # legacy aggregated view for downstream consumers
                db.write_month_record(record)
                db.export_csv(legacy_csv, fusion_method,
                              storage_curve_type, curve_version)

            # Vector footprint for the dashboard map (best-effort)
            if (config.options.export_footprints and mask_used is not None
                    and raw_area_km2 and raw_area_km2 > 5.0
                    and not is_pre_filling):
                try:
                    export_footprint(
                        mask_used, fusion.roi, config, year, month,
                        properties={
                            "area_km2": round(raw_area_km2, 1),
                            "water_level_m": round(level_m, 2) if level_m else None,
                            "quality_flag": quality_flag,
                            "fusion_method": fusion_method,
                        })
                except Exception as e:
                    LOG.warning(f"Footprint export failed for "
                                f"{year}-{month:02d}: {e}")

            pbar.set_postfix({
                "area": f"{corrected_area:.1f} km²" if corrected_area is not None else "N/A",
                "level": f"{level_m:.1f}m" if level_m else "N/A",
                "method": method_used[:8]
            })

        except Exception as e:
            pbar.write(f"Warning: Error processing {year}-{month:02d}: {e}")
            import traceback
            pbar.write(traceback.format_exc())

            error_record = {
                "date": month_observation_date(year, month),
                "year": year,
                "month": month,
                "raw_area_km2": np.nan,
                "corrected_area_km2": np.nan,
                "water_level_m": np.nan,
                "storage_km3": np.nan,
                "is_pre_filling": reservoir_mask.is_pre_filling(year, month),
                "estimation_method": "error",
                "fusion_method": fusion_method,
                "storage_curve": storage_curve_type,
                "curve_version": curve_version,
                "quality_flag": "no_data",
                "sensors_used": "none",
                "period_status": month_period_status(year, month),
            }
            results.append(error_record)
            if db is not None:
                # Recorded as a gap; month_exists() treats it as retryable
                db.write_month_record(error_record)

        month += 1
        if month > 12:
            month = 1
            year += 1
        pbar.update(1)

    pbar.close()
    if n_cached:
        LOG.info(f"Incremental accumulation: {n_cached}/{total_months} months "
                 "served from the database (use --force to reprocess)")

    df = pd.DataFrame(results)
    df["date"] = pd.to_datetime(df["date"])
    return df


def validate_results(df: pd.DataFrame) -> Dict:
    """
    Validate corrected results against GERD filling benchmarks.

    Returns validation metrics and pass/fail status for each benchmark.
    """
    LOG.info("\n" + "-" * 50)
    LOG.info("Validating against GERD filling milestones")
    LOG.info("-" * 50)

    validation_results = {}

    for date_key, benchmark in GERD_BENCHMARKS.items():
        year, month = map(int, date_key.split("-"))
        expected_level = benchmark["level_m"]
        tolerance = benchmark["tolerance_m"]

        # Find matching observation
        mask = (df["year"] == year) & (df["month"] == month)
        if mask.sum() == 0:
            LOG.info(f"  {date_key}: No data")
            validation_results[date_key] = {"status": "no_data"}
            continue

        row = df[mask].iloc[0]
        estimated_level = row["water_level_m"]

        if pd.isna(estimated_level):
            LOG.info(f"  {date_key}: Level estimation failed")
            validation_results[date_key] = {"status": "estimation_failed"}
            continue

        error = estimated_level - expected_level
        passed = abs(error) <= tolerance

        status = "PASS" if passed else "FAIL"
        LOG.info(f"  {date_key} ({benchmark['description']}):")
        LOG.info(f"    Expected: {expected_level}m, Estimated: {estimated_level:.1f}m")
        LOG.info(f"    Error: {error:+.1f}m (tolerance: ±{tolerance}m) [{status}]")

        validation_results[date_key] = {
            "status": status.lower(),
            "expected_level_m": expected_level,
            "estimated_level_m": estimated_level,
            "error_m": error,
            "tolerance_m": tolerance,
            "description": benchmark["description"]
        }

    # Summary
    n_pass = sum(1 for v in validation_results.values() if v.get("status") == "pass")
    n_fail = sum(1 for v in validation_results.values() if v.get("status") == "fail")
    n_total = len([v for v in validation_results.values() if v.get("status") in ["pass", "fail"]])

    LOG.info(f"\n  Summary: {n_pass}/{n_total} benchmarks passed")

    errors = [v["error_m"] for v in validation_results.values()
              if v.get("status") in ["pass", "fail"]]
    if errors:  # always report metrics, not only on failure (audit M2)
        rmse = np.sqrt(np.mean(np.array(errors)**2))
        mae = np.mean(np.abs(errors))
        bias = np.mean(errors)
        LOG.info(f"  RMSE: {rmse:.1f}m, MAE: {mae:.1f}m, Bias: {bias:+.1f}m")

    return validation_results


def generate_comparison_outputs(
    df_corrected: pd.DataFrame,
    df_original: pd.DataFrame = None,
    config: PipelineConfig = None
):
    """Generate comparison plots between corrected and original results."""
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    output_dir = config.output.output_dir

    # Export corrected CSV
    csv_path = os.path.join(output_dir, "gerd_timeseries_corrected.csv")
    df_corrected.to_csv(csv_path, index=False)
    LOG.info(f"\nCorrected time series exported to: {csv_path}")

    # Create comparison figure
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)

    # Plot water level
    ax1 = axes[0]
    valid = df_corrected["water_level_m"].notna()
    ax1.plot(df_corrected.loc[valid, "date"],
             df_corrected.loc[valid, "water_level_m"],
             'b-o', markersize=4, label="Corrected")

    if df_original is not None:
        valid_orig = df_original["water_level_m"].notna()
        ax1.plot(df_original.loc[valid_orig, "date"],
                 df_original.loc[valid_orig, "water_level_m"],
                 'r--s', markersize=3, alpha=0.7, label="Original")

    # Add benchmark points
    for date_key, benchmark in GERD_BENCHMARKS.items():
        year, month = map(int, date_key.split("-"))
        date = pd.Timestamp(year=year, month=month, day=15)
        ax1.axhline(y=benchmark["level_m"], color='green', linestyle=':',
                    alpha=0.5, linewidth=1)
        ax1.scatter([date], [benchmark["level_m"]], c='green', marker='*',
                    s=100, zorder=5, label=f"Benchmark {date_key}" if date_key == "2020-07" else "")

    ax1.set_ylabel("Water Level (m a.s.l.)")
    ax1.set_title("GERD Water Level - Corrected vs Original Algorithm")
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(500, 660)

    # Plot water area
    ax2 = axes[1]
    ax2.plot(df_corrected["date"], df_corrected["corrected_area_km2"],
             'b-o', markersize=4, label="Corrected Area")
    ax2.plot(df_corrected["date"], df_corrected["raw_area_km2"],
             'gray', alpha=0.5, label="Raw Area (before baseline)")

    if df_original is not None:
        ax2.plot(df_original["date"], df_original["water_area_km2"],
                 'r--', alpha=0.7, label="Original Area")

    ax2.set_ylabel("Water Area (km²)")
    ax2.set_title("Reservoir Water Area")
    ax2.legend(loc="upper left")
    ax2.grid(True, alpha=0.3)

    # Plot storage volume
    ax3 = axes[2]
    valid_vol = df_corrected["storage_km3"].notna() & (df_corrected["storage_km3"] > 0)
    ax3.plot(df_corrected.loc[valid_vol, "date"],
             df_corrected.loc[valid_vol, "storage_km3"],
             'b-o', markersize=4, label="Corrected")

    if df_original is not None and "storage_km3" in df_original.columns:
        valid_orig = df_original["storage_km3"].notna() & (df_original["storage_km3"] > 0)
        ax3.plot(df_original.loc[valid_orig, "date"],
                 df_original.loc[valid_orig, "storage_km3"],
                 'r--', alpha=0.7, label="Original")

    ax3.axhline(y=74, color='green', linestyle='--', alpha=0.7,
                label="Design capacity (74 km³)")
    ax3.set_ylabel("Storage Volume (km³)")
    ax3.set_xlabel("Date")
    ax3.set_title("Reservoir Storage Volume")
    ax3.legend(loc="upper left")
    ax3.grid(True, alpha=0.3)

    # Format x-axis
    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "comparison_corrected_vs_original.png"),
                dpi=150, bbox_inches='tight')
    LOG.info(f"Comparison plot saved to: {output_dir}/comparison_corrected_vs_original.png")

    # Create validation summary figure
    fig2, ax = plt.subplots(figsize=(10, 6))

    dates = []
    estimated = []
    expected = []
    errors = []

    for date_key, benchmark in GERD_BENCHMARKS.items():
        year, month = map(int, date_key.split("-"))
        mask = (df_corrected["year"] == year) & (df_corrected["month"] == month)
        if mask.sum() > 0:
            row = df_corrected[mask].iloc[0]
            if pd.notna(row["water_level_m"]):
                dates.append(pd.Timestamp(year=year, month=month, day=15))
                estimated.append(row["water_level_m"])
                expected.append(benchmark["level_m"])
                errors.append(row["water_level_m"] - benchmark["level_m"])

    if dates:
        x = np.arange(len(dates))
        width = 0.35

        bars1 = ax.bar(x - width/2, expected, width, label='Benchmark', color='green', alpha=0.7)
        bars2 = ax.bar(x + width/2, estimated, width, label='Estimated', color='blue', alpha=0.7)

        # Add error annotations
        for i, (est, exp, err) in enumerate(zip(estimated, expected, errors)):
            ax.annotate(f'{err:+.1f}m',
                        xy=(i + width/2, est),
                        ha='center', va='bottom' if err >= 0 else 'top',
                        fontsize=9, color='red' if abs(err) > 10 else 'black')

        ax.set_xlabel('Filling Milestone')
        ax.set_ylabel('Water Level (m a.s.l.)')
        ax.set_title('GERD Water Level: Benchmark vs Estimated (Corrected Algorithm)')
        ax.set_xticks(x)
        ax.set_xticklabels([d.strftime('%Y-%m') for d in dates], rotation=45)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "validation_benchmark_comparison.png"),
                    dpi=150, bbox_inches='tight')
        LOG.info(f"Validation plot saved to: {output_dir}/validation_benchmark_comparison.png")

    plt.close('all')


def main():
    """Main entry point for corrected pipeline."""
    args = parse_args()

    # Single-instance gate: CLI, run_inwo.sh, and the dashboard launcher
    # can all trigger the pipeline — two instances would contend for the
    # SQLite store and duplicate GEE spend. Fails loudly; stale locks from
    # dead processes are reclaimed automatically.
    try:
        acquire_lock(str(PROJECT_ROOT / "data" / ".pipeline.lock"))
    except PipelineLockError as e:
        print(f"REFUSED: {e}")
        sys.exit(3)

    # Initialize
    config = initialize_pipeline(args)

    # Resolve the calibration version up front: it keys database records
    # and provenance alike
    curve_version_used = None
    if args.storage_curve == "calibrated":
        curve_version_used = args.curve_version or latest_calibration_version()

    # Incremental store (pipeline.database_path; '' disables persistence)
    db = None
    if config.options.database_path:
        db = GerdDatabaseManager(str(PROJECT_ROOT / config.options.database_path))
        LOG.info(f"Incremental store: {db.db_path}"
                 + (" (--force: reprocessing all months)" if args.force else ""))

    # Build or load the selected storage curve
    storage_curve = get_storage_curve(
        config, curve_type=args.storage_curve,
        rebuild=args.rebuild_storage_curve, curve_version=args.curve_version
    )

    # Process with corrected algorithms
    df_corrected = process_monthly_corrected(
        config,
        storage_curve,
        start_year=args.start_year,
        start_month=args.start_month,
        end_year=args.end_year,
        end_month=args.end_month,
        fusion_method=args.fusion_method,
        datum_offset=args.datum_offset,
        subtract_river_baseline=args.subtract_river_baseline,
        storage_curve_type=args.storage_curve,
        curve_version=curve_version_used,
        db=db,
        force=args.force
    )

    # Load original results for comparison (if available and requested)
    df_original = None
    if args.compare_original:
        original_csv = os.path.join(
            os.path.dirname(config.output.output_dir),
            "output", "gerd_timeseries.csv"
        )
        if os.path.exists(original_csv):
            LOG.info(f"\nLoading original results from: {original_csv}")
            df_original = pd.read_csv(original_csv)
            df_original["date"] = pd.to_datetime(df_original["date"])

    # Validate against benchmarks
    validation_results = validate_results(df_corrected)

    # Run provenance shared by outputs and validation (audit E4)
    provenance = {
        "pipeline": "run_monitoring_corrected.py",
        "period": f"{args.start_year}-{args.start_month:02d} to "
                  f"{args.end_year}-{args.end_month:02d}",
        "period_status": month_period_status(args.end_year, args.end_month),
        "month_to_date_cutoff": month_observation_date(args.end_year, args.end_month),
        "storage_curve": args.storage_curve,
        "curve_version": curve_version_used,
        "datum_offset_m": args.datum_offset,
        "river_baseline_applied": args.subtract_river_baseline,
        "fusion_method": args.fusion_method,
        "gee_collections": ["COPERNICUS/S1_GRD", "COPERNICUS/S2_SR_HARMONIZED",
                            "USGS/LANDSAT", config.dem.srtm_dataset],
    }

    # Continuous validation stage (audit E7): every run is scored against
    # all available altimetry; skipping is an explicit choice.
    if not args.skip_validation:
        LOG.info("-" * 50)
        LOG.info("Continuous validation against satellite altimetry")
        LOG.info("-" * 50)

        sources_override = None
        if args.refresh_dahiti:
            try:
                dahiti_client = DAHITIClient(config=config)
                from src.altimetry import load_all_available
                sources_override = load_all_available(str(PROJECT_ROOT))
                sources_override["DAHITI"] = \
                    dahiti_client.get_water_level_timeseries()
                LOG.info(f"Fetched {len(sources_override['DAHITI'])} fresh "
                         "DAHITI observations from the API")
            except Exception as e:
                LOG.warning(f"DAHITI API fetch failed ({e}); using local files")
                sources_override = None

        try:
            run_continuous_validation(
                df_corrected, config.output.output_dir,
                project_root=str(PROJECT_ROOT),
                sources_override=sources_override,
                provenance=provenance,
            )
        except ValidationError as e:
            LOG.critical(f"Validation stage failed: {e}")
            sys.exit(2)  # a run that cannot be validated is a failed run

    # Generate outputs + provenance sidecar (audit E4)
    generate_comparison_outputs(df_corrected, df_original, config)
    csv_path = os.path.join(config.output.output_dir,
                            "gerd_timeseries_corrected.csv")
    sidecar = write_provenance(csv_path, provenance)
    LOG.info(f"Provenance sidecar: {sidecar}")

    # Final authoritative export of the ACCUMULATED active view to the
    # legacy path: generate_comparison_outputs wrote only this run's
    # window, which must not clobber months accumulated by earlier runs.
    if db is not None:
        legacy_csv = str(PROJECT_ROOT / "data" / "output_corrected"
                         / "gerd_timeseries_corrected.csv")
        n = db.export_csv(legacy_csv, args.fusion_method,
                          args.storage_curve, curve_version_used)
        LOG.info(f"Aggregated active view ({n} months) -> {legacy_csv}")

    # Print final summary
    LOG.info("\n" + "=" * 70)
    LOG.info("CORRECTED Pipeline Completed")
    LOG.info("=" * 70)

    valid_levels = df_corrected["water_level_m"].dropna()
    if len(valid_levels) > 0:
        LOG.info(f"\nLevel Statistics:")
        LOG.info(f"  Min: {valid_levels.min():.1f}m")
        LOG.info(f"  Max: {valid_levels.max():.1f}m")
        LOG.info(f"  Latest: {valid_levels.iloc[-1]:.1f}m")

    LOG.info(f"\nOutputs saved to: {config.output.output_dir}")


if __name__ == "__main__":
    main()
