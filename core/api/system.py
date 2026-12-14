"""System data-health and last-publication API."""
from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query

router = APIRouter(prefix="/api/v1/system", tags=["system"])
ROOT = Path(__file__).resolve().parents[2]
DB_PATH = Path(os.getenv("INWO_DB", ROOT / "data" / "inwo_observatory.sqlite"))


@router.get("/basin-context")
def basin_context() -> dict:
    """Identify the ACTIVE basin so the shared dashboard brands itself correctly.

    A single index.html is served for every basin deployment (Nile, Rufiji,
    ...); it reads this to title itself with the real basin instead of a
    hardcoded 'INWO / Nile'. Hapi is the parent platform in every case.
    """
    label = os.getenv("INWO_BASIN_LABEL", "Nile")
    return {"basin_label": label, "platform": "Hapi", "is_nile": label.lower() == "nile"}
HEALTH_PATHS = {
    "basin": ROOT / "outputs" / "data_health" / "latest_basin_update.json",
    "manzala": ROOT / "outputs" / "data_health" / "latest_manzala_update.json",
}

PRODUCT_DATE_QUERIES = {
    "altimetry": {
        "label": "Altimetry observations",
        "source": "DAHITI / Hydroweb",
        "query": "SELECT MAX(date) FROM altimetry_readings",
    },
    "kinematics": {
        "label": "Reservoir quantity products",
        "source": "Altimetry × storage curves",
        "query": "SELECT MAX(timestamp) FROM reservoir_kinematics",
    },
    "sentinel2_quality": {
        "label": "Water area & quality",
        "source": "Sentinel-2",
        "query": "SELECT MAX(date) FROM water_quality",
    },
    "era5": {
        "label": "Meteorology",
        "source": "ERA5-Land",
        "query": (
            "SELECT MAX(date) FROM climate_monthly "
            "WHERE dataset_id='era5_land_monthly'"
        ),
    },
    "chirps": {
        "label": "Primary rainfall",
        "source": "CHIRPS v3",         # PRIMARY flipped v2->v3 on 2026-11-12
        "query": (
            "SELECT MAX(date) FROM climate_monthly "
            "WHERE dataset_id='chirps3_precip_monthly'"
        ),
    },
    "imerg": {
        "label": "Comparison rainfall",
        "source": "GPM IMERG",
        "query": (
            "SELECT MAX(date) FROM climate_monthly "
            "WHERE dataset_id='imerg_precip_monthly'"
        ),
    },
    "grace": {
        "label": "Basin storage anomaly",
        "source": "GRACE / GRACE-FO",
        "query": "SELECT MAX(date) FROM grace_regional",
    },
    "northern_lakes": {
        "label": "Northern-lake products",
        "source": "Satellite / field products",
        "query": "SELECT MAX(observation_time) FROM lake_observation WHERE is_current=1",
    },
}

PAGE_PRODUCT_DATES = {
    "kinematics": ("altimetry", "kinematics"),
    "quantity": ("altimetry", "kinematics", "sentinel2_quality"),
    "quality": ("sentinel2_quality",),
    "alarms": ("kinematics", "sentinel2_quality"),
    "gis": ("sentinel2_quality",),
    "basin_storage": ("grace",),
    "climate": ("era5", "chirps", "imerg"),
    "northern_lakes": ("northern_lakes",),
}


def _observed_date(value: str | None) -> str | None:
    """Return the source/product observation date without implying an update date."""
    return str(value)[:10] if value else None


def _snapshot_refreshed_at() -> str | None:
    """When the served database snapshot was last refreshed (not an observation date).

    This is the honest "update time" distinct from the per-product observation
    dates: the mtime of the live DB file. On the public light tier the slim DB is
    republished + rsynced daily, so this is the daily refresh instant; on-prem it
    is when the build/incremental last wrote the DB. Lets the UI show that the
    site is actively maintained even when a source's latest observation lags.
    """
    try:
        ts = DB_PATH.stat().st_mtime
    except OSError:
        return None
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%MZ")


@router.get("/data-health")
def data_health(scope: str = "basin"):
    """Latest scope-specific run, observation freshness, expected lags, and failures."""
    if scope not in HEALTH_PATHS:
        raise HTTPException(404, f"unknown data-health scope '{scope}'")
    health_path = HEALTH_PATHS[scope]
    if health_path.exists():
        try:
            report = json.loads(health_path.read_text(encoding="utf-8"))
            if report.get("last_daily_run") or not DB_PATH.exists():
                return report
            with sqlite3.connect(DB_PATH) as conn:
                conn.row_factory = sqlite3.Row
                run = conn.execute(
                    "SELECT * FROM daily_update_run WHERE daily_run_id=?",
                    (report.get("daily_run_id"),),
                ).fetchone()
            report["last_daily_run"] = dict(run) if run else None
            return report
        except (OSError, json.JSONDecodeError):
            pass
    if not DB_PATH.exists():
        raise HTTPException(503, "observatory database is unavailable")
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='daily_update_run'"
        ).fetchone()
        if not exists:
            raise HTTPException(503, "daily-update schema has not been migrated")
        scope_predicate = {
            "basin": (
                "d.dataset_id NOT LIKE 'lake_%' "
                "AND d.dataset_id != 'northern_lakes_configuration'"
            ),
            "manzala": (
                "(d.dataset_id LIKE 'lake_%' "
                "OR d.dataset_id = 'northern_lakes_configuration')"
            ),
        }[scope]
        run = conn.execute(
            f"""SELECT r.* FROM daily_update_run r
                WHERE EXISTS (
                    SELECT 1 FROM dataset_update_run d
                    WHERE d.daily_run_id=r.daily_run_id AND {scope_predicate}
                )
                ORDER BY r.started_at DESC LIMIT 1"""
        ).fetchone()
        if run is None:
            raise HTTPException(503, "no daily update has completed")
        datasets = [
            dict(row)
            for row in conn.execute(
                "SELECT * FROM dataset_update_run WHERE daily_run_id=? ORDER BY dataset_id",
                (run["daily_run_id"],),
            )
        ]
        return {
            "scope": {"type": "lake", "lake_ids": ["manzala"]}
            if scope == "manzala"
            else {"type": scope},
            "daily_run_id": run["daily_run_id"],
            "last_daily_run": dict(run),
            "overall_status": run["status"],
            "database_update_time": run["completed_at"],
            "api_publication_time": run["publication_time"],
            "datasets": datasets,
            "stale_datasets": [],
            "failed_datasets": [
                item["dataset_id"]
                for item in datasets
                if item["status"] in {"FAILED", "VALIDATION_FAILED"}
            ],
        }


@router.get("/product-dates")
def product_dates(page: str = Query(..., description="Dashboard product group")):
    """Latest observation period for each scientific product used by one page."""
    if page not in PAGE_PRODUCT_DATES:
        raise HTTPException(404, f"unknown dashboard page '{page}'")
    if not DB_PATH.exists():
        raise HTTPException(503, "observatory database is unavailable")
    products = []
    try:
        with sqlite3.connect(DB_PATH) as conn:
            for product_id in PAGE_PRODUCT_DATES[page]:
                definition = PRODUCT_DATE_QUERIES[product_id]
                value = conn.execute(definition["query"]).fetchone()[0]
                products.append(
                    {
                        "product_id": product_id,
                        "label": definition["label"],
                        "source": definition["source"],
                        "observation_date": _observed_date(value),
                        "status": "AVAILABLE" if value else "NO_DATA",
                    }
                )
    except sqlite3.OperationalError as exc:
        raise HTTPException(503, f"product-date schema unavailable: {exc}") from exc
    return {
        "page": page,
        "date_semantics": "latest observation/product period; not database update time",
        "last_updated": _snapshot_refreshed_at(),
        "refresh_cadence": "daily",
        "products": products,
    }
