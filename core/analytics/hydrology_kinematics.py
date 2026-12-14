"""Hydro-kinematic analytics for the INWO reservoir DAG.

Percent-filled, mass-balance flow estimation, and propagation-lag by
cross-correlation. Pure functions over real observed series -- no synthetic data.

DATA-RESOLUTION HONESTY (read before using the lag):
  This observatory's level series are MONTHLY / irregular satellite altimetry
  (DAHITI ~10-27 day repeat). Cross-correlation therefore resolves lag only at
  the series' own step (months), NOT the sub-daily hydraulic propagation delay
  (~18 h GERD->Roseires). Use `nominal_lag_hours` from reservoirs.yaml as the
  physical prior; treat the computed lag as coarse storage co-variation and gate
  it on `correlation_coefficient`. Sub-daily lag needs sub-daily gauge data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def calculate_percent_filled(current_volume: float, max_capacity: float,
                             dead_storage: float = 0.0) -> float:
    """Effective operational capacity %  (usable volume / usable max)."""
    usable_max = max_capacity - dead_storage
    if usable_max <= 0:
        return float("nan")
    usable_vol = max(0.0, current_volume - dead_storage)
    return float(min(100.0, (usable_vol / usable_max) * 100.0))


def compute_dynamic_lag(upstream: pd.Series, downstream: pd.Series,
                        max_lag_steps: int = 3) -> tuple[int, float, int]:
    """Forward propagation lag (in SERIES STEPS) that best aligns upstream to downstream.

    Cross-correlates the two series' first differences (change rates), searching
    only non-negative lags up to ``max_lag_steps`` (downstream lags upstream).
    Returns (lag_steps, pearson_r_at_lag, n_overlap). Caller converts steps ->
    time using the series frequency. r is the confidence metric.

    Requires the two series to share a regular, aligned index (resample first).
    Returns (0, nan, 0) if there is not enough overlap.
    """
    df = pd.concat([upstream.rename("u"), downstream.rename("d")], axis=1)
    du = df["u"].diff()
    dd = df["d"].diff()
    best_lag, best_r, best_n = 0, float("nan"), 0
    for lag in range(0, max_lag_steps + 1):
        # downstream at t+lag responds to upstream at t
        pair = pd.concat([du, dd.shift(-lag)], axis=1).dropna()
        if len(pair) < 4:
            continue
        a, b = pair.iloc[:, 0].values, pair.iloc[:, 1].values
        if a.std() == 0 or b.std() == 0:
            continue
        r = float(np.corrcoef(a, b)[0, 1])
        if np.isnan(best_r) or r > best_r:
            best_lag, best_r, best_n = lag, r, len(pair)
    return best_lag, best_r, best_n


def net_flow_cms(volume_delta_km3: float, dt_seconds: float) -> float:
    """dV/dt as mean flow in m3/s. Positive = net storage gain (inflow>outflow)."""
    if dt_seconds <= 0:
        return float("nan")
    return (volume_delta_km3 * 1e9) / dt_seconds


def estimate_mass_balance(volume_delta_m3: float, dt_seconds: float,
                          evaporative_loss_m3: float = 0.0,
                          known_inflow_cms: float | None = None,
                          known_outflow_cms: float | None = None) -> tuple:
    """Solve dV/dt = Inflow - Outflow - Evaporation for the one missing flow.

    Real use requires ONE measured flow (a gauge) plus dV/dt from the fused curve
    and E from a thermal/evaporation module. With neither flow known -- the
    current INWO state -- only the NET dV/dt is observable; inflow and outflow
    CANNOT be separated. Returns (None, None) in that case rather than inventing
    a split.
    """
    dv_dt_cms = volume_delta_m3 / dt_seconds
    evap_cms = evaporative_loss_m3 / dt_seconds
    if known_inflow_cms is not None and known_outflow_cms is None:
        return known_inflow_cms, max(0.0, known_inflow_cms - dv_dt_cms - evap_cms)
    if known_outflow_cms is not None and known_inflow_cms is None:
        return max(0.0, dv_dt_cms + known_outflow_cms + evap_cms), known_outflow_cms
    return None, None            # underdetermined: only net dV/dt is known
