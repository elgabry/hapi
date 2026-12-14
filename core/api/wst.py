"""Read-only observed water-surface-temperature (WST) API.

Serves the ALREADY-STORED per-overpass thermal record (``wst_observation``) and
its monthly roll-up (``wst_monthly``) -- the first surface for data that was
ingested but had no endpoint. GEE-free and computation-free: it only reads the
DB, so it is mounted in both the full and the light (public) app.

Data-integrity notes carried into the response ``note``:
  * This is OBSERVED satellite retrieval (Landsat C2 L2 ST, Sentinel-3 SLSTR
    L2 LST), degC -- never modelled/interpolated WST.
  * ``SL_2_LST`` is a *Land* Surface Temperature product; over water it runs
    warm on daytime shore-contaminated scenes, which are flagged
    ``WST_LOW_COVERAGE`` and are NOT reservoir-wide WST. The observation series
    excludes them by default (``include_low_coverage`` to opt in); the monthly
    roll-up already excludes them.
"""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Optional

import yaml
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

router = APIRouter(prefix="/api/v1", tags=["wst"])
ROOT = Path(__file__).resolve().parents[2]
DB_PATH = Path(os.getenv("INWO_DB", ROOT / "data" / "inwo_observatory.sqlite"))
RESERVOIRS_PATH = Path(os.getenv("INWO_RESERVOIRS", str(ROOT / "reservoirs.yaml")))

LANDSAT_PRODUCT = "landsat_c2_l2_st"
LOW_COVERAGE_FLAG = "WST_LOW_COVERAGE"
WST_NOTE = (
    "Observed water-surface temperature (Landsat C2 L2 ST / Sentinel-3 SLSTR "
    "L2 LST), degC -- satellite retrieval, never modelled or interpolated. "
    "Shore-contaminated / low-water-fraction scenes are flagged WST_LOW_COVERAGE "
    "and excluded from the reservoir-wide signal by default."
)


class WSTPoint(BaseModel):
    date: str                                  # acquisition instant (obs) or month-01 (monthly)
    wst_c: float                               # per-scene mean (obs) / mean-of-means (monthly)
    sensor: Optional[str] = None
    overpass: Optional[str] = None             # day | night (observation rows)
    valid_water_fraction: Optional[float] = None
    cloud_fraction: Optional[float] = None
    quality_flags: Optional[str] = None
    low_coverage: Optional[bool] = None
    uncertainty_c: Optional[float] = None
    n_observations: Optional[int] = None       # monthly rows
    wst_min_c: Optional[float] = None
    wst_max_c: Optional[float] = None
    coverage: Optional[float] = None


class ReservoirWST(BaseModel):
    asset_id: str
    name: Optional[str] = None
    product: str
    products_available: list[str]
    unit: str = "degC"
    resolution: str                            # "monthly" | "observations" (what was served)
    observations_available: bool
    latest: Optional[dict] = None
    n: int
    series: list[WSTPoint]
    note: str = WST_NOTE


def _reservoirs() -> dict:
    return yaml.safe_load(RESERVOIRS_PATH.read_text(encoding="utf-8"))["reservoirs"]


def _conn() -> sqlite3.Connection:
    if not DB_PATH.exists():
        raise HTTPException(503, "observatory database is not available")
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def _table_exists(connection: sqlite3.Connection, name: str) -> bool:
    return connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (name,),
    ).fetchone() is not None


@router.get("/reservoir/{asset_id}/wst", response_model=ReservoirWST)
def reservoir_wst(
    asset_id: str,
    resolution: str = Query("monthly", pattern="^(monthly|observations)$"),
    product: Optional[str] = Query(None),
    overpass: Optional[str] = Query(None, pattern="^(day|night)$"),
    include_low_coverage: bool = Query(False),
):
    """Observed WST for a reservoir, monthly roll-up or per-overpass observations.

    ``observations_available`` reflects whether any per-overpass thermal record
    exists for this reservoir, independent of the requested resolution, so the UI
    shows the toggle only when it is real. Defaults to the monthly roll-up.
    """
    # Coerce FastAPI Query defaults when the route is called directly (not over
    # HTTP), matching the pattern in reservoir_quantity_comparisons.
    resolution = resolution if isinstance(resolution, str) else "monthly"
    product = product if isinstance(product, str) else None
    overpass = overpass if isinstance(overpass, str) else None
    include_low_coverage = include_low_coverage if isinstance(include_low_coverage, bool) else False
    reservoirs = _reservoirs()
    if asset_id not in reservoirs:
        raise HTTPException(404, f"unknown reservoir '{asset_id}'")
    connection = _conn()
    try:
        if not _table_exists(connection, "wst_observation"):
            raise HTTPException(503, "WST tables are not present; run build_wst.py")

        products = [
            row["product_id"]
            for row in connection.execute(
                "SELECT DISTINCT product_id FROM wst_observation WHERE reservoir_id=? "
                "ORDER BY product_id",
                (asset_id,),
            )
        ]
        chosen = product or (LANDSAT_PRODUCT if LANDSAT_PRODUCT in products else (products[0] if products else None))
        observations_available = bool(products) and chosen in products
        serve_observations = resolution == "observations" and observations_available

        series: list[WSTPoint] = []
        latest: Optional[dict] = None

        if serve_observations:
            sql = (
                "SELECT acquisition_time, sensor, overpass, valid_water_fraction, "
                "cloud_fraction, quality_flags, observation_uncertainty_c, wst_mean_c "
                "FROM wst_observation WHERE reservoir_id=? AND product_id=? "
            )
            params: list = [asset_id, chosen]
            if overpass:
                sql += "AND overpass=? "
                params.append(overpass)
            if not include_low_coverage:
                sql += f"AND quality_flags NOT LIKE '%{LOW_COVERAGE_FLAG}%' "
            sql += "ORDER BY acquisition_time"
            for row in connection.execute(sql, params):
                series.append(
                    WSTPoint(
                        date=row["acquisition_time"],
                        wst_c=round(row["wst_mean_c"], 2),
                        sensor=row["sensor"],
                        overpass=row["overpass"],
                        valid_water_fraction=row["valid_water_fraction"],
                        cloud_fraction=row["cloud_fraction"],
                        quality_flags=row["quality_flags"],
                        low_coverage=LOW_COVERAGE_FLAG in (row["quality_flags"] or ""),
                        uncertainty_c=row["observation_uncertainty_c"],
                    )
                )
        elif chosen and _table_exists(connection, "wst_monthly"):
            for row in connection.execute(
                "SELECT month, n_observations, wst_mean_of_means_c, wst_min_c, "
                "wst_max_c, coverage FROM wst_monthly "
                "WHERE reservoir_id=? AND product_id=? ORDER BY month",
                (asset_id, chosen),
            ):
                series.append(
                    WSTPoint(
                        date=f"{row['month']}-01",
                        wst_c=round(row["wst_mean_of_means_c"], 2),
                        n_observations=row["n_observations"],
                        wst_min_c=round(row["wst_min_c"], 2),
                        wst_max_c=round(row["wst_max_c"], 2),
                        coverage=row["coverage"],
                    )
                )

        if series:
            tail = series[-1]
            latest = {
                "date": tail.date,
                "wst_c": tail.wst_c,
                "product": chosen,
                "resolution": "observations" if serve_observations else "monthly",
            }
    finally:
        connection.close()

    return ReservoirWST(
        asset_id=asset_id,
        name=reservoirs[asset_id].get("display_name"),
        product=chosen or "",
        products_available=products,
        resolution="observations" if serve_observations else "monthly",
        observations_available=observations_available,
        latest=latest,
        n=len(series),
        series=series,
    )
