"""
INWO — Nile Basin Observatory configuration settings

Central configuration for all pipeline parameters including ROI, date ranges,
sensor thresholds, and API credentials.
"""

import os
from datetime import datetime
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional


@dataclass
class ROIConfig:
    """Region of Interest configuration for GERD reservoir.

    IMPORTANT: The ROI must cover the full reservoir extent at FSL (640m).
    The reservoir extends significantly westward into the Blue Nile gorge.

    Original ROI (35.0-35.4, 10.5-11.25) was too small - only 1470 km² at 640m.
    Corrected ROI (34.8-35.4, 10.3-11.25) captures ~1914 km² at 640m (design: 1874 km²).
    """
    # Bounding box coordinates - CORRECTED to capture full reservoir extent
    lon_min: float = 34.80  # Extended west from 35.0 to capture western reservoir arm
    lon_max: float = 35.40
    lat_min: float = 10.30  # Extended south from 10.5 to capture southern extent
    lat_max: float = 11.25

    @property
    def bounds(self) -> List[float]:
        """Return bounds as [lon_min, lat_min, lon_max, lat_max]."""
        return [self.lon_min, self.lat_min, self.lon_max, self.lat_max]

    @property
    def center(self) -> Tuple[float, float]:
        """Return center point as (lon, lat)."""
        return (
            (self.lon_min + self.lon_max) / 2,
            (self.lat_min + self.lat_max) / 2
        )


@dataclass
class TimeConfig:
    """Temporal configuration for monitoring period."""
    start_date: str = "2017-01-01"
    end_date: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d"))
    composite_period: str = "monthly"  # Options: "monthly", "weekly", "per_scene"

    @property
    def start_datetime(self) -> datetime:
        return datetime.strptime(self.start_date, "%Y-%m-%d")

    @property
    def end_datetime(self) -> datetime:
        return datetime.strptime(self.end_date, "%Y-%m-%d")


@dataclass
class OpticalThresholds:
    """Thresholds for optical water detection."""
    ndwi_threshold: float = 0.0
    mndwi_threshold: float = 0.0
    ndvi_threshold: float = 0.3  # Water should have NDVI below this
    cloud_cover_max: float = 70.0  # Maximum cloud cover percentage to include scene


@dataclass
class SARConfig:
    """Sentinel-1 SAR configuration."""
    polarizations: List[str] = field(default_factory=lambda: ["VV", "VH"])
    orbit_pass: str = "BOTH"  # Options: "ASCENDING", "DESCENDING", "BOTH"
    instrument_mode: str = "IW"  # Interferometric Wide swath
    speckle_filter: str = "focal_median"  # Options: "focal_median", "lee", "none"
    speckle_kernel_size: int = 3  # Kernel size for speckle filter
    use_otsu: bool = True  # Use Otsu thresholding for water detection
    vv_threshold_fallback: float = -15.0  # dB threshold if Otsu fails
    vh_threshold_fallback: float = -22.0  # dB threshold if Otsu fails
    # Phase 5 detection fixes (audit H1/H2):
    dual_pol_method: str = "intersection"  # VV AND VH (union inflated area)
    slope_mask_deg: float = 25.0  # exclude slopes steeper than this
    # (radar shadow on canyon walls mimics water; pre-dam SRTM slopes under
    # today's water surface mean some shoreline pixels are lost too — that
    # systematic component is absorbed by the detected-area calibration)
    otsu_edge_buffered: bool = True  # histogram from water-edge buffer only
    otsu_edge_buffer_px: int = 5  # buffer radius in pixels (~150 m at 30 m)
    otsu_min_quality: float = 0.60  # min between-class/total variance ratio;
    # below this the histogram is not bimodal and the fallback dB threshold
    # is used instead of Otsu


@dataclass
class DEMConfig:
    """Digital Elevation Model configuration."""
    primary_dem: str = "SRTM"  # Options: "SRTM", "ALOS"
    srtm_dataset: str = "USGS/SRTMGL1_003"  # SRTM 30m
    alos_dataset: str = "JAXA/ALOS/AW3D30/V3_2"  # ALOS World 3D 30m
    elevation_percentile: float = 95.0  # Percentile for water level estimation
    storage_curve_step: float = 0.5  # Elevation step (m) for storage curve
    min_elevation: float = 500.0  # Approximate minimum reservoir elevation (m)
    max_elevation: float = 650.0  # Approximate maximum reservoir elevation (m)


@dataclass
class ValidationConfig:
    """DAHITI validation configuration."""
    dahiti_base_url: str = "https://dahiti.dgfi.tum.de/api/v1/"
    dahiti_api_key: str = field(default_factory=lambda: os.getenv("DAHITI_API_KEY", ""))
    dahiti_target_id: Optional[int] = None  # GERD reservoir target ID (to be determined)
    interpolation_method: str = "linear"  # For temporal alignment


@dataclass
class OutputConfig:
    """Output and export configuration."""
    output_dir: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "data", "output"
    ))
    export_format: str = "csv"  # Options: "csv", "geojson", "both"
    export_geotiff: bool = True
    figure_dpi: int = 150
    figure_format: str = "png"


@dataclass
class GEEConfig:
    """Google Earth Engine configuration."""
    project_id: Optional[str] = field(default_factory=lambda: os.getenv("GEE_PROJECT_ID"))
    scale: int = 30  # Default processing scale in meters
    max_pixels: int = 1e9  # Maximum pixels for exports


@dataclass
class PipelineOptions:
    """
    Run-level options with a single source of truth: config.yaml (audit E2).

    Resolution order: dataclass defaults < config.yaml < CLI flags.
    Consistency rules (calibrated curve => datum offset 0 and river
    baseline off) are enforced where these options are consumed.
    """
    fusion_method: str = "minimum"
    # Months where 'minimum' fusion prefers SAR over min(SAR, optical):
    # monsoon cloud makes optical monthly composites fail by OMISSION only
    # (unseen pixels count as land), while SAR is cloud-immune and its
    # commission risk is contained by intersection + slope masking. In the
    # 2020-2025 record, SAR matched DAHITI-implied areas within ±8% in all
    # Jun-Sep months while optical under-read by up to 37%.
    wet_season_months: List[int] = field(default_factory=lambda: [6, 7, 8, 9])
    storage_curve: str = "calibrated"  # "calibrated" or "dem"
    curve_version: Optional[str] = None  # e.g. "v3"; None = latest artifact
    datum_offset_m: Optional[float] = None  # only meaningful for dem curve
    river_baseline: str = "auto"  # "auto" (bound to curve type), "on", "off"
    validate_dahiti: bool = True
    dahiti_csv: str = "data/dahiti_gerd_water_levels.csv"
    # SQLite store for incremental accumulation: months already processed
    # with the same engine parameters are served from here instead of
    # re-running GEE. Empty string disables persistence entirely.
    database_path: str = "data/gerd_monitoring.db"
    # Export a simplified vector footprint of the detected water mask for
    # each month into <output>/footprints/ (loadable instantly by the
    # dashboard map — deliberately no live GEE rendering in the UI, which
    # would need a scoped service account in a shared deployment).
    export_footprints: bool = True
    footprint_scale_m: int = 120  # coarse vectorization scale
    footprint_simplify_m: float = 150.0


@dataclass
class PipelineConfig:
    """Master configuration combining all settings."""
    roi: ROIConfig = field(default_factory=ROIConfig)
    time: TimeConfig = field(default_factory=TimeConfig)
    optical: OpticalThresholds = field(default_factory=OpticalThresholds)
    sar: SARConfig = field(default_factory=SARConfig)
    dem: DEMConfig = field(default_factory=DEMConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    gee: GEEConfig = field(default_factory=GEEConfig)
    options: PipelineOptions = field(default_factory=PipelineOptions)


CONFIG_YAML_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.yaml")

# config.yaml top-level key -> (target dataclass attribute, key remapping)
_YAML_SECTIONS = {
    "roi": "roi",
    "optical": "optical",
    "sar": "sar",
    "dem": "dem",
    "output": "output",
    "gee": "gee",
    "pipeline": "options",
}


class ConfigError(ValueError):
    """Raised on unknown or inconsistent config.yaml content (audit E5)."""


def _apply_section(target, section_name: str, values: dict):
    for key, value in values.items():
        if not hasattr(target, key):
            raise ConfigError(
                f"config.yaml: unknown key '{section_name}.{key}' "
                f"(valid: {sorted(vars(target).keys())})")
        setattr(target, key, value)


def load_config(yaml_path: str = None) -> PipelineConfig:
    """
    Build the configuration: dataclass defaults overlaid with config.yaml.

    Unknown keys raise ConfigError — misspelled options must never be
    silently ignored. Scripts overlay CLI flags on top of the result.
    """
    cfg = PipelineConfig()
    path = yaml_path or CONFIG_YAML_PATH
    if not os.path.exists(path):
        return cfg

    import yaml
    with open(path) as f:
        data = yaml.safe_load(f) or {}

    for section, values in data.items():
        if section not in _YAML_SECTIONS:
            raise ConfigError(
                f"config.yaml: unknown section '{section}' "
                f"(valid: {sorted(_YAML_SECTIONS)})")
        if not isinstance(values, dict):
            raise ConfigError(f"config.yaml: section '{section}' must be a mapping")
        _apply_section(getattr(cfg, _YAML_SECTIONS[section]), section, values)

    if cfg.options.storage_curve not in ("calibrated", "dem"):
        raise ConfigError("pipeline.storage_curve must be 'calibrated' or 'dem'")
    if cfg.options.river_baseline not in ("auto", "on", "off"):
        raise ConfigError("pipeline.river_baseline must be 'auto', 'on' or 'off'")
    if (cfg.options.storage_curve == "calibrated"
            and cfg.options.datum_offset_m not in (None, 0.0)):
        raise ConfigError(
            "pipeline.datum_offset_m must be unset/0 with the calibrated "
            "curve (it is already DAHITI-aligned)")
    if (cfg.options.storage_curve == "calibrated"
            and cfg.options.river_baseline == "on"):
        raise ConfigError(
            "pipeline.river_baseline cannot be 'on' with the calibrated "
            "curve (the baseline is folded into the curve fit)")
    if cfg.options.database_path and not str(
            cfg.options.database_path).endswith(".db"):
        raise ConfigError(
            "pipeline.database_path must be a .db file path (or '' to "
            "disable persistence)")
    return cfg


# Default configuration instance
config = PipelineConfig()


def get_config() -> PipelineConfig:
    """Get the default pipeline configuration."""
    return config


def create_custom_config(**kwargs) -> PipelineConfig:
    """Create a custom configuration with overrides."""
    return PipelineConfig(**kwargs)
