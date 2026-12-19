"""Hapi LIGHT -- the GEE-free, computation-free, read-only public web app.

This is the Tier-2 app of the two-tier split (see scripts/publish_light_db.py):

  * Tier 1 (on-prem): the full pipeline computes everything against Google Earth
    Engine and writes the authoritative observatory DB.
  * Tier 2 (this app, on the public website): DATABASE + VISUALISATION ONLY. It
    imports NO Earth Engine and NO raster/COG stack, runs no science, and serves
    a read-only snapshot published by publish_light_db.py.

Difference from core.api.app (the full on-prem dashboard): it mounts ONLY the
routers that read the SQLite DB and shape JSON -- and deliberately DOES NOT mount
the ones that need GEE or heavy binary raster deps:

  mounted (DB-only):  kinematics, quantity, quality, alarms, climate, system,
                      sar, grace (regional/mascon SERIES endpoints)
  NOT mounted:        gis_tiles (live Earth Engine S2 tiles),
                      grace tiles_router (rasterio/numpy COG tile rendering),
                      lakes (LakeService pulls rasterio/numpy; raster tab),
                      reservoir_state (heavy analytics + on-disk governance)

The GEE/raster dashboard tabs (gis.html, northern_lakes.html) and the separate
portal (hapi.html) are BLOCKED here and hidden from the nav via an injected
``window.HAPI_LIGHT`` flag -- no edits to the committed HTML. Everything the
light app needs is fastapi + uvicorn + pydantic + pyyaml + numpy (numpy is only
pulled transitively by the GRACE series import; there is still no GEE, no
rasterio).

Run (pointing at the published snapshot):
  INWO_DB=data/inwo_light.sqlite uvicorn core.api.app_light:app --port 8080
"""
import base64
import hmac
import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles

# DB-only routers (no GEE, no raster binaries at serve time).
from core import __version__                              # canonical package version (no heavy deps)
from core.api.admin_status import router as admin_router  # ops status (own password)
from core.api.alarms import router as alarms_router
from core.api.climate import router as climate_router
from core.api.grace import router as grace_router          # regional/mascon SERIES only
from core.api.hapi_portal import router as hapi_router      # African umbrella (all basins)
from core.api.kinematics import router as kinematics_router
from core.api.map_light import router as map_router        # GRACE choropleth + reservoir points
from core.api.quality import router as quality_router
from core.api.quantity import router as quantity_router
from core.api.sar import router as sar_router
from core.api.system import router as system_router
from core.api.wst import router as wst_router              # observed WST (DB-only)

# INTENTIONALLY NOT IMPORTED (Tier-1 only): gis_tiles (ee), grace.tiles_router
# (rasterio COG tiles), lakes (LakeService rasterio), reservoir_state (analytics).

app = FastAPI(title="Hapi (light) -- read-only Nile/African Water Observatory",
              version=__version__)
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["GET", "HEAD", "OPTIONS"], allow_headers=["*"])
# Compress on the wire -- decisive for slow links: the ~1.5 MB GRACE mascon
# geometry and the 785 KB vendored MapLibre bundle drop to a few hundred KB. Only
# bodies >= 1 KB are touched (tiny JSON/PNG logos are left alone).
app.add_middleware(GZipMiddleware, minimum_size=1024)

# Optional single-password gate (testing mode). Set HAPI_LIGHT_PASSWORD to enable
# HTTP Basic Auth over the WHOLE site -- one password, no registration, no
# accounts (any username is accepted; only the password is checked). Unset =
# open (so tests and local runs are unaffected). The /api/v1/deployment health
# endpoint stays open so the sync verify + uptime checks don't need the secret.
LIGHT_PASSWORD = os.getenv("HAPI_LIGHT_PASSWORD", "").strip()
# The separate ADMIN password (core.api.admin_status) must also pass the
# site-wide visitor gate, or the browser's single Basic credential could never
# satisfy both layers: admin endpoints then additionally require specifically
# the admin password. The visitor password never opens /admin.
ADMIN_PASSWORD = os.getenv("HAPI_ADMIN_PASSWORD", "").strip()
_AUTH_EXEMPT = frozenset({"/api/v1/deployment"})


@app.middleware("http")
async def _password_gate(request, call_next):
    if LIGHT_PASSWORD and request.url.path not in _AUTH_EXEMPT:
        ok = False
        header = request.headers.get("authorization", "")
        if header.startswith("Basic "):
            try:
                _user, _, pw = base64.b64decode(header[6:]).decode(
                    "utf-8", "replace").partition(":")
                ok = hmac.compare_digest(pw, LIGHT_PASSWORD) or (
                    bool(ADMIN_PASSWORD) and hmac.compare_digest(pw, ADMIN_PASSWORD))
            except Exception:
                ok = False
        if not ok:
            return Response(
                "Authentication required (site in testing).", status_code=401,
                headers={"WWW-Authenticate": 'Basic realm="Hapi (testing)"'})
    return await call_next(request)


@app.middleware("http")
async def _no_cache_html_js(request, call_next):
    """Force revalidation of the branded HTML/JS (mirrors core.api.app)."""
    response = await call_next(request)
    path = request.url.path
    if path.endswith((".html", ".js", "/")) or path == "":
        response.headers["Cache-Control"] = "no-cache, must-revalidate"
    return response


@app.middleware("http")
async def _drop_range(request, call_next):
    """Drop the Range request header before it reaches StaticFiles.

    GZipMiddleware (Starlette) has no Range guard: a 206 partial-content reply
    would carry a gzip-compressed body while its Content-Range still advertised
    identity byte offsets -- corrupt for any range-aware client (download/resume
    managers, caching proxies revalidating ranges). This read-only dashboard
    serves nothing that needs byte-range seeking, so we drop Range: every asset
    is then a full 200 that gzip compresses correctly, preserving the transfer
    win on the vendored MapLibre bundle and the GRACE geometry."""
    if "range" in request.headers:
        request.scope["headers"] = [
            (k, v) for (k, v) in request.scope["headers"] if k.lower() != b"range"]
    return await call_next(request)


app.include_router(kinematics_router)
app.include_router(quantity_router)
app.include_router(quality_router)
app.include_router(alarms_router)
app.include_router(climate_router)
app.include_router(grace_router)
app.include_router(map_router)
app.include_router(system_router)
app.include_router(sar_router)
app.include_router(wst_router)
app.include_router(admin_router)
app.include_router(hapi_router)   # /api/v1/hapi/* -- continental umbrella, all basins

ROOT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).resolve().parent / "static"

# Dashboard tabs that are safe in a GEE-free, DB-only build.
LIGHT_TABS = ("index.html", "quantity.html", "quality.html",
              "alarms.html", "climate.html", "map.html")
# Tabs that require live GEE / raster tiles -> not served. basin_storage.html is
# map/raster-driven (GRACE TWSA tiles + per-mascon click), which the light build
# has no rendering stack for, so it is blocked too. The GRACE regional series
# stays available via the API for a future chart-only view. (hapi.html -- the
# continental umbrella portal -- is now SERVED here; it is DB-only, no GEE.)
BLOCKED_TABS = ("gis.html", "northern_lakes.html", "basin_storage.html")

# Injected into every served tab: marks the build as light and hides the nav
# links to the blocked tabs. No edits to the committed HTML files.
_LIGHT_INJECT = """
<script>
window.HAPI_LIGHT = true;
document.addEventListener('DOMContentLoaded', function () {
  ['/gis.html', '/northern_lakes.html', '/basin_storage.html'].forEach(function (h) {
    document.querySelectorAll('a[href="' + h + '"]').forEach(function (a) {
      (a.closest('li') || a).style.display = 'none';
    });
  });
  var nav = document.querySelector('nav');
  if (nav && !nav.querySelector('a[href="/map.html"]')) {
    var a = document.createElement('a');
    a.href = '/map.html'; a.textContent = 'Map';
    nav.appendChild(a);
  }
  // Link back to the continental Hapi portal (all basins) from the Nile tabs.
  if (nav && !nav.querySelector('a[href="/"]')) {
    var h = document.createElement('a');
    h.href = '/'; h.textContent = '◉ All basins';
    nav.insertBefore(h, nav.firstChild);
  }
});
</script>
"""

_BLOCKED_PAGE = (
    "<!doctype html><meta charset='utf-8'>"
    "<title>Not in the light build</title>"
    "<body style='font-family:system-ui;background:#0a1220;color:#e6f7ff;"
    "padding:3rem;line-height:1.5'>"
    "<h1 style='color:#f5a623'>Not available in the light build</h1>"
    "<p>This view needs live Earth Engine tiles or on-demand raster rendering, "
    "which are disabled on the public (read-only) Hapi deployment. "
    "The database-backed charts remain available on the other tabs.</p>"
    "<p><a style='color:#22d3ee' href='/'>&larr; Back to the dashboard</a></p>"
    "</body>"
)


def _render_light(page: str) -> HTMLResponse:
    html = (STATIC / page).read_text(encoding="utf-8")
    if "</body>" in html:
        html = html.replace("</body>", _LIGHT_INJECT + "</body>", 1)
    else:
        html += _LIGHT_INJECT
    return HTMLResponse(html)


def _render_portal() -> HTMLResponse:
    """The Hapi umbrella portal (continental, every basin) -- served RAW, without
    the Nile-dashboard nav inject (the portal carries its own navigation). This is
    the public landing; the Nile operational dashboard lives at /index.html."""
    return HTMLResponse((STATIC / "hapi.html").read_text(encoding="utf-8"))


def _make_tab_handler(page: str):
    def handler():
        return _render_light(page)
    return handler


def _make_blocked_handler():
    def handler():
        return HTMLResponse(_BLOCKED_PAGE, status_code=404)
    return handler


# Explicit HTML routes FIRST so they take precedence over the "/" static mount.
# "/" is the continental Hapi portal; the Nile dashboard is at /index.html.
app.get("/", response_class=HTMLResponse)(_render_portal)
app.get("/hapi.html", response_class=HTMLResponse)(_render_portal)
for _tab in LIGHT_TABS:
    app.get(f"/{_tab}", response_class=HTMLResponse)(_make_tab_handler(_tab))
for _tab in BLOCKED_TABS:
    app.get(f"/{_tab}", response_class=HTMLResponse)(_make_blocked_handler())


@app.get("/api/v1/deployment")
def deployment():
    """Advertise the light, read-only, GEE-free nature of this deployment."""
    return {"mode": "light", "read_only": True, "earth_engine": False,
            "computation": False, "served_tabs": list(LIGHT_TABS)}


# Static assets (brand.css, any JS, GeoJSON vector overlays, branding) AFTER the
# explicit routes. GeoJSON under /gis powers the vector map overlays (no raster).
GIS = ROOT / "data" / "gis"
if GIS.exists():
    app.mount("/gis", StaticFiles(directory=GIS), name="gis")
ASSETS = ROOT / "assets"
if ASSETS.exists():
    app.mount("/assets", StaticFiles(directory=ASSETS), name="assets")
# The Nile tabs reference assets at the root (/brand.css); the Hapi portal
# (hapi.html) references them under /static/ (matching the standalone portal's
# own /static mount). Serve BOTH so one process satisfies both -- /static must
# precede the catch-all "/" mount or it would 404 under the root StaticFiles.
app.mount("/static", StaticFiles(directory=STATIC), name="static_prefixed")
app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
