"""Penman open-water evaporation -- ENGINEERING BASELINE (INWO-M3-EVAP-BASELINE).

Pure, GEE-free Penman combination math for open-water evaporation. This module
implements the **PENMAN_OPEN_WATER_NO_HEAT_STORAGE_V1** engineering baseline
sanctioned by the Advisor (decision SCI-M3-01) "to be completed first for
engineering verification".

  IMPORTANT -- THIS IS NOT THE PRODUCTION SCIENTIFIC DEFAULT. The production
  default will be Penman WITH heat storage (needs water-surface temperature
  (WST) + per-reservoir thermal parameters, arriving in later packets). This
  baseline forces the heat-storage flux G = 0 and substitutes AIR temperature
  for the (missing) water-surface temperature in the aerodynamic term. Both
  simplifications are FLAGGED on every output row.

Formulation (Penman 1948 combination, McMahon et al. 2013 open-water form):

    lambda E = [Delta/(Delta+gamma)] * (Rn - G) + [gamma/(Delta+gamma)] * Ea

Working in evaporation-depth units (mm/day), the two additive components are:

    energy term      E_rad = [Delta/(Delta+gamma)] * (Rn - G) / lambda_conv
    aerodynamic term Ea    = [gamma/(Delta+gamma)] * f_u(u2) * (e_s - e_a)

with G = 0 (this baseline), (e_s - e_a) evaluated at AIR temperature (WST
substitution), and f_u the Penman (1948) open-water wind function. ERA5-Land
10 m wind is adjusted to the wind-function's 2 m reference height with the
FAO-56 log profile.

All coefficients + the wind-function reference height come from the versioned
config/evaporation.yaml (config-as-source-of-truth); nothing is hardcoded here.

Scientific integrity (binding):
  - Evaporation is DERIVED (ERA5-Land forcing x dynamic water area), never an
    observation.
  - Method flag PENMAN_OPEN_WATER_NO_HEAT_STORAGE_V1 + heat_storage_status
    'unavailable' + NO_HEAT_STORAGE_FALLBACK on every row.
  - WST substitution flagged (WST_MISSING, wst_source='air_temp_substitution').
  - Monthly forcing (MONTHLY_FORCING), not sub-daily; no heat storage; no
    fabricated area / uncertainty / months.
  - Missing water area -> DEPTH computed, VOLUME NULL + AREA_LOW_CONFIDENCE
    (never fabricated). NULL uncertainty stays NULL (never 0).
  - Units explicit and tested against hand-computed values.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CONFIG_PATH = ROOT / "config" / "evaporation.yaml"

# Method / provenance anchors (mirror config/evaporation.yaml).
METHOD_ID = "PENMAN_OPEN_WATER_NO_HEAT_STORAGE_V1"
HEAT_STORAGE_STATUS = "unavailable"
WST_SOURCE = "air_temp_substitution"
ATMOSPHERIC_SOURCE = "era5_land_monthly"
SOURCE_CLASS = "DERIVED"

# Structural quality flags carried by EVERY row of this baseline product.
STRUCTURAL_FLAGS = (
    "PENMAN_OPEN_WATER_NO_HEAT_STORAGE_V1",
    "NO_HEAT_STORAGE_FALLBACK",
    "HEAT_STORAGE_UNAVAILABLE",
    "WST_MISSING",
    "MONTHLY_FORCING",
)
AREA_MISSING_FLAG = "AREA_LOW_CONFIDENCE"


# ===========================================================================
# Config
# ===========================================================================
@dataclass(frozen=True)
class EvapConfig:
    """Immutable, versioned Penman parameters loaded from config/evaporation.yaml."""
    version: int
    # Tetens / saturation-vapour-pressure
    tetens_a: float
    tetens_b: float
    tetens_c: float
    slope_num: float
    # constants
    lambda_fixed_mj_per_kg: float
    lambda_temperature_dependent: bool
    cp_mj_per_kg_degc: float
    epsilon: float
    water_density_kg_per_m3: float
    # wind function
    wind_a: float                 # mm/day/kPa
    wind_b: float                 # mm/day/kPa per (m/s)
    wind_ref_height_m: float      # height f_u expects (e.g. 2 m)
    wind_formulation: str
    wind_status: str
    # wind profile (measurement -> reference height)
    wind_measurement_height_m: float
    wind_profile_method: str
    method_id: str = METHOD_ID


def load_config(path: Optional[Path] = None) -> EvapConfig:
    """Load + validate the versioned evaporation config (config-as-source-of-truth)."""
    p = Path(path) if path else DEFAULT_CONFIG_PATH
    cfg = yaml.safe_load(p.read_text())
    t = cfg["tetens"]
    k = cfg["constants"]
    wf = cfg["wind_function"]
    wp = cfg["wind_profile"]
    m = cfg["method"]
    if m["id"] != METHOD_ID:
        raise ValueError(
            f"config method id {m['id']!r} != expected {METHOD_ID!r}; this "
            "module implements ONLY the no-heat-storage baseline")
    if m.get("heat_storage", False):
        raise ValueError("baseline config must have method.heat_storage: false "
                         "(G=0); heat storage arrives in a later packet")
    return EvapConfig(
        version=int(cfg["version"]),
        tetens_a=float(t["a"]), tetens_b=float(t["b"]), tetens_c=float(t["c"]),
        slope_num=float(t["slope_num"]),
        lambda_fixed_mj_per_kg=float(k["lambda_mj_per_kg"]),
        lambda_temperature_dependent=bool(k["lambda_temperature_dependent"]),
        cp_mj_per_kg_degc=float(k["cp_mj_per_kg_degc"]),
        epsilon=float(k["epsilon"]),
        water_density_kg_per_m3=float(k["water_density_kg_per_m3"]),
        wind_a=float(wf["a_wind"]), wind_b=float(wf["b_wind"]),
        wind_ref_height_m=float(wf["reference_height_m"]),
        wind_formulation=str(wf["formulation"]), wind_status=str(wf["status"]),
        wind_measurement_height_m=float(wp["measurement_height_m"]),
        wind_profile_method=str(wp["method"]),
    )


# ===========================================================================
# Penman derivations (each pure + independently testable, explicit units)
# ===========================================================================
def saturation_vapour_pressure_kpa(t_c: float, cfg: EvapConfig) -> float:
    """e_s(T) [kPa] -- FAO-56 Eq. 11 (Tetens/Murray).

    e_s(T) = a * exp(b*T / (T + c)),  a=0.6108 kPa, b=17.27, c=237.3 degC.
    """
    return cfg.tetens_a * math.exp(cfg.tetens_b * t_c / (t_c + cfg.tetens_c))


def actual_vapour_pressure_kpa(dewpoint_c: float, cfg: EvapConfig) -> float:
    """e_a [kPa] from dewpoint -- FAO-56 Eq. 14: e_a = e_s(T_dew)."""
    return saturation_vapour_pressure_kpa(dewpoint_c, cfg)


def delta_slope_kpa_per_degc(t_c: float, cfg: EvapConfig) -> float:
    """Delta = d e_s/dT [kPa/degC] at air temp -- FAO-56 Eq. 13.

    Delta = slope_num * e_s(T) / (T + c)^2,  slope_num = 4098.
    """
    es = saturation_vapour_pressure_kpa(t_c, cfg)
    return cfg.slope_num * es / (t_c + cfg.tetens_c) ** 2


def latent_heat_mj_per_kg(t_c: float, cfg: EvapConfig) -> float:
    """lambda [MJ/kg] -- fixed 2.45 or T-dependent (Harrison 1963, FAO-56).

    T-dependent: lambda = 2.501 - 2.361e-3 * T[degC].
    """
    if cfg.lambda_temperature_dependent:
        return 2.501 - 2.361e-3 * t_c
    return cfg.lambda_fixed_mj_per_kg


def psychrometric_constant_kpa_per_degc(pressure_kpa: float, lambda_mj_kg: float,
                                        cfg: EvapConfig) -> float:
    """gamma [kPa/degC] -- FAO-56 Eq. 8.

    gamma = cp * P / (epsilon * lambda),  P in kPa, lambda in MJ/kg.
    """
    return cfg.cp_mj_per_kg_degc * pressure_kpa / (cfg.epsilon * lambda_mj_kg)


def adjust_wind_to_reference_height(u_measured: float, cfg: EvapConfig) -> float:
    """Adjust ERA5 measurement-height wind to the wind-function reference height.

    FAO-56 Eq. 47 logarithmic profile:
        u2 = u_z * 4.87 / ln(67.8*z - 5.42),  z = measurement height [m].
    Standard FAO-56 case adjusts 10 m -> 2 m (factor ~0.748). If the wind
    function already expects the measurement height, this is a no-op (factor 1).
    """
    if abs(cfg.wind_ref_height_m - cfg.wind_measurement_height_m) < 1e-9:
        return u_measured
    if abs(cfg.wind_ref_height_m - 2.0) > 1e-6:
        raise ValueError(
            "FAO-56 log profile as configured targets a 2 m reference height; "
            f"wind_function.reference_height_m={cfg.wind_ref_height_m} needs a "
            "generalised profile (out of scope for v1)")
    z = cfg.wind_measurement_height_m
    factor = 4.87 / math.log(67.8 * z - 5.42)
    return u_measured * factor


def wind_function_mm_day_per_kpa(u2: float, cfg: EvapConfig) -> float:
    """f_u(u2) [mm/day/kPa] -- Penman (1948) open-water: a + b*u2 (u2 in m/s)."""
    return cfg.wind_a + cfg.wind_b * u2


def energy_mj_per_m2_to_depth_mm(energy_mj_m2: float, lambda_mj_kg: float,
                                 cfg: EvapConfig) -> float:
    """Convert an available-energy flux [MJ/m2] to evaporation depth [mm].

    depth[mm] = energy[MJ/m2] / (lambda[MJ/kg] * rho_water[kg/m3]) * 1000[mm/m].
    (1 kg water over 1 m2 = 1 mm depth, since rho = 1000 kg/m3.)
    Equivalently depth[mm] = energy[MJ/m2] / lambda[MJ/kg]  (rho=1000 -> the
    1000 mm/m and kg/m3 cancel), but we keep rho explicit for auditability.
    """
    depth_m = energy_mj_m2 / (lambda_mj_kg * cfg.water_density_kg_per_m3)
    return depth_m * 1000.0


# ===========================================================================
# Result container
# ===========================================================================
@dataclass
class EvapResult:
    """Per reservoir-month Penman baseline result (all units explicit).

    depth_mm : evaporation depth over the month [mm/month] (always computed when
               forcing is present). volume_m3 is NULL when water area is missing.
    """
    depth_mm: float
    energy_component_mm: float
    aerodynamic_component_mm: float
    volume_m3: Optional[float]
    water_area_m2: Optional[float]
    net_radiation_w_m2: float
    # intermediates (auditable / testable)
    delta_kpa_degc: float
    gamma_kpa_degc: float
    es_kpa: float
    ea_kpa: float
    vpd_kpa: float
    lambda_mj_kg: float
    u2_m_s: float
    depth_mm_per_day: float
    days_in_month: int
    quality_flags: list[str] = field(default_factory=list)
    heat_storage_flux_w_m2: Optional[float] = None      # NULL (G=0, no flux modelled)
    uncertainty_mm: Optional[float] = None              # NULL (not propagated in baseline)
    uncertainty_volume_m3: Optional[float] = None       # NULL


def penman_open_water_month(
    *,
    net_radiation_w_m2: float,
    air_temperature_c: float,
    dewpoint_temperature_c: float,
    wind_speed_ms: float,
    surface_pressure_hpa: float,
    days_in_month: int,
    water_area_m2: Optional[float],
    cfg: EvapConfig,
    vpd_kpa: Optional[float] = None,
) -> EvapResult:
    """Compute one reservoir-month of Penman open-water evaporation (baseline).

    Inputs (ERA5-Land monthly forcing, standard units):
      net_radiation_w_m2       : true-net radiation Rn [W/m2] (period mean)
      air_temperature_c        : 2 m air temperature Ta [degC]
      dewpoint_temperature_c   : 2 m dewpoint Td [degC]
      wind_speed_ms            : 10 m wind speed [m/s] (adjusted internally to 2 m)
      surface_pressure_hpa     : surface pressure [hPa]
      days_in_month            : real month length (leap-aware)
      water_area_m2            : dynamic reservoir water area [m2] or None
      vpd_kpa                  : optional ERA5 VPD [kPa]; if None, VPD = e_s - e_a
                                 is computed from Ta/Td (both are at AIR temp:
                                 the WST substitution). Provided only for
                                 cross-checking; the derived value is used for
                                 the split so e_s/e_a stay consistent.

    G = 0 (heat storage unavailable; flagged). e_s uses AIR temperature
    (Tw ~= Ta; WST substitution; flagged).

    Returns an EvapResult with depth (mm/month), the energy/aerodynamic split,
    volume (m3, NULL if area missing), and all intermediates.
    """
    if days_in_month <= 0:
        raise ValueError(f"days_in_month must be positive, got {days_in_month}")

    p_kpa = surface_pressure_hpa / 10.0                 # hPa -> kPa

    es = saturation_vapour_pressure_kpa(air_temperature_c, cfg)   # e_s(Ta): WST subst.
    ea = actual_vapour_pressure_kpa(dewpoint_temperature_c, cfg)  # e_a(Td)
    vpd = es - ea                                        # VPD at AIR temp
    lam = latent_heat_mj_per_kg(air_temperature_c, cfg)
    delta = delta_slope_kpa_per_degc(air_temperature_c, cfg)
    gamma = psychrometric_constant_kpa_per_degc(p_kpa, lam, cfg)

    # --- energy (radiation) term, in mm/day ---
    # Rn [W/m2] over one day -> MJ/m2/day: W/m2 * 86400 s / 1e6 J/MJ = *0.0864.
    # G = 0 (baseline).
    rn_mj_m2_day = net_radiation_w_m2 * 0.0864
    g_mj_m2_day = 0.0
    energy_avail_mm_day = energy_mj_per_m2_to_depth_mm(
        rn_mj_m2_day - g_mj_m2_day, lam, cfg)
    weight_energy = delta / (delta + gamma)
    e_rad_mm_day = weight_energy * energy_avail_mm_day

    # --- aerodynamic term, in mm/day ---
    u2 = adjust_wind_to_reference_height(wind_speed_ms, cfg)
    fu = wind_function_mm_day_per_kpa(u2, cfg)           # mm/day/kPa
    weight_aero = gamma / (delta + gamma)
    e_aero_mm_day = weight_aero * fu * vpd               # mm/day

    depth_mm_day = e_rad_mm_day + e_aero_mm_day
    energy_mm = e_rad_mm_day * days_in_month
    aero_mm = e_aero_mm_day * days_in_month
    depth_mm = depth_mm_day * days_in_month

    flags = list(STRUCTURAL_FLAGS)
    volume_m3: Optional[float] = None
    if water_area_m2 is not None and water_area_m2 > 0:
        # depth[mm] = depth[m]*1000 -> volume[m3] = depth_m * area_m2.
        volume_m3 = (depth_mm / 1000.0) * water_area_m2
    else:
        flags.append(AREA_MISSING_FLAG)               # depth kept, volume NULL

    return EvapResult(
        depth_mm=depth_mm,
        energy_component_mm=energy_mm,
        aerodynamic_component_mm=aero_mm,
        volume_m3=volume_m3,
        water_area_m2=(water_area_m2 if water_area_m2 and water_area_m2 > 0 else None),
        net_radiation_w_m2=net_radiation_w_m2,
        delta_kpa_degc=delta,
        gamma_kpa_degc=gamma,
        es_kpa=es,
        ea_kpa=ea,
        vpd_kpa=vpd,
        lambda_mj_kg=lam,
        u2_m_s=u2,
        depth_mm_per_day=depth_mm_day,
        days_in_month=days_in_month,
        quality_flags=flags,
        heat_storage_flux_w_m2=None,
        uncertainty_mm=None,
        uncertainty_volume_m3=None,
    )
