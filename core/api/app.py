"""INWO FastAPI app -- mounts the kinematics router and serves the dashboard tab.

Run:  uvicorn core.api.app:app --reload
Then: http://localhost:8000/            (Basin Kinematics & Flow Routing tab)
      http://localhost:8000/api/v1/basin-flow   (raw JSON)
"""
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from core import __version__
from core.api.admin_status import router as admin_router
from core.api.alarms import router as alarms_router
from core.api.climate import router as climate_router
from core.api.gis_tiles import router as gis_router
from core.api.grace import router as grace_router
from core.api.grace import tiles_router as grace_tiles_router
from core.api.kinematics import router as kinematics_router
from core.api.lakes import router as lakes_router
from core.api.quality import router as quality_router
from core.api.quantity import router as quantity_router
from core.api.reservoir_state import router as reservoir_state_router
from core.api.sar import router as sar_router
from core.api.system import router as system_router
from core.api.wst import router as wst_router

app = FastAPI(title="INWO -- Nile Basin Observatory", version=__version__)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.middleware("http")
async def _no_cache_html_js(request, call_next):
    """Never let a browser serve a stale dashboard page or brand script.

    The dashboard HTML/JS is basin-branded at runtime; a cached copy from
    another basin (or a pre-Hapi build) would show the wrong brand. Force
    revalidation of HTML/JS so the current file is always fetched.
    """
    response = await call_next(request)
    path = request.url.path
    if path.endswith((".html", ".js", "/")) or path == "":
        response.headers["Cache-Control"] = "no-cache, must-revalidate"
    return response
app.include_router(kinematics_router)
app.include_router(quantity_router)
app.include_router(quality_router)
app.include_router(alarms_router)
app.include_router(gis_router)
app.include_router(grace_router)
app.include_router(grace_tiles_router)
app.include_router(climate_router)
app.include_router(system_router)
app.include_router(lakes_router)
app.include_router(reservoir_state_router)
app.include_router(sar_router)
app.include_router(wst_router)
app.include_router(admin_router)

ROOT = Path(__file__).resolve().parents[2]
GIS = ROOT / "data" / "gis"
if GIS.exists():                     # serve real shapefile-derived GeoJSON layers
    app.mount("/gis", StaticFiles(directory=GIS), name="gis")

ASSETS = ROOT / "assets"
if ASSETS.exists():                  # shared institutional branding for the web UI
    app.mount("/assets", StaticFiles(directory=ASSETS), name="assets")

STATIC = Path(__file__).resolve().parent / "static"
app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
