"""Adversarial QC for the GRACE spatial-raster milestone (INWO-GRACE-RASTER-QC-001).

Independent falsification harness authored by codex-tank. These are NOT a rewrite
of tests/test_grace_podaac.py; they lock in the reconciliation + count facts an
independent reviewer must be able to re-derive, plus the ONE non-obvious finding
this QC surfaced: the CRI product carries per-cell spatial variation WITHIN a
single mascon_ID (the coastline-resolution-improvement gain), so the mascon-mean
served by identify / mascons-timeseries is a genuine spatial average -- NOT a
passthrough of one uniform value (which is only true for the standard product).

GEE-free. Every test GATES to skip when the reproduced artifacts (granule / COGs
/ DB) are absent, so CI without a PO.DAAC re-ingest stays green.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from core.ingestion import grace_podaac as P
from core.analytics import grace_podaac_regional as PR

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "data" / "inwo_observatory.sqlite"
RASTERS = ROOT / "data" / "rasters"

# Ratified record facts (the PO.DAAC RL06.3Mv04 record, NOT the old GEE product).
# The record end GROWS with JPL releases, so these are verified FLOORS (ratified
# at the 2026-06 release), never equality pins; reconciliation between count
# notions stays EXACT against whatever record the file/manifest actually holds.
FIRST_MONTH = "2002-04"
LAST_MONTH = "2026-06"
N_EXPECTED = 291
N_OBSERVED = 256
N_MISSING = 35
N_GAP_RUNS = 19
N_REGIONS = 5
CRI = "grace_jpl_rl063m04_cri"
STD = "grace_jpl_rl063m04_standard"

# Tolerance for the numerical reconciliation (independent recompute vs stored).
# The recompute and the store both operate on the SAME native float32 cells with
# a cos(lat) area weight, so agreement is float round-off only.
RECON_TOL_CM = 1e-6


def _granule(product: P.GraceProduct) -> Path | None:
    mp = P.manifest_path(ROOT, product)
    if not mp.exists():
        return None
    man = json.loads(mp.read_text())
    path = P.granule_path(ROOT, product, man["source"]["filename"])
    return path if path.exists() else None


def _has_grace_data_gaps() -> bool:
    """True only if the DB exists AND actually holds GRACE data_gap rows.

    On a fresh node the DB can be built (so _HAS_DB is True) WITHOUT the gitignored
    GRACE granules/COGs ever being ingested -- in which case the grace_regional /
    data_gap / grace_month_availability rows the CRI+standard tests assert on are
    absent. Gate on the presence of those rows so the tests SKIP (like the
    COG-gated tests) instead of FALSE-FAILing on a node without the GRACE binaries.
    """
    if not DB.exists():
        return False
    conn = sqlite3.connect(DB)
    try:
        return conn.execute(
            "SELECT COUNT(*) FROM data_gap WHERE dataset_id IN (?, ?)",
            (CRI, STD)).fetchone()[0] > 0
    except sqlite3.Error:
        return False
    finally:
        conn.close()


_HAS_GRANULE = _granule(P.CRI) is not None
_HAS_DB = DB.exists()
_HAS_COGS = (RASTERS / CRI / "twsa" / "2020" /
             f"{CRI}_twsa_2020-06.tif").exists()
# DB present but GRACE not ingested (fresh node, no COGs) -> GRACE rows absent.
_HAS_GRACE_DB = _HAS_DB and _has_grace_data_gaps()

needs_granule = pytest.mark.skipif(
    not _HAS_GRANULE, reason="no verified local GRACE granule (offline/no ingest)")
needs_db = pytest.mark.skipif(not _HAS_DB, reason="observatory DB absent")
needs_cogs = pytest.mark.skipif(not _HAS_COGS, reason="GRACE COGs absent")
needs_grace_db = pytest.mark.skipif(
    not _HAS_GRACE_DB,
    reason="GRACE data_gap/raster rows absent (DB built without GRACE COGs)")

_GRID_CACHE: dict[str, dict] = {}


def _grids(product: P.GraceProduct):
    key = product.internal_id
    if key not in _GRID_CACHE:
        _GRID_CACHE[key] = P.open_month_grids(_granule(product), product)
    return _GRID_CACHE[key]


# --------------------------------------------------------------------------- #
# Source record: independent download reaches AT LEAST the ratified floor
# FROM THE FILE (the record grows with JPL releases).
# --------------------------------------------------------------------------- #
@needs_granule
def test_record_reaches_ratified_floor_from_file():
    meta = P.read_netcdf_metadata(_granule(P.CRI), P.CRI)
    assert meta["first_month"] == FIRST_MONTH
    assert meta["last_month"] >= LAST_MONTH        # NOT stalled at 2024-09
    assert meta["n_observed"] >= N_OBSERVED


@needs_granule
def test_committed_checksum_matches_reproduced_download():
    for product in (P.CRI, P.STANDARD):
        man = json.loads(P.manifest_path(ROOT, product).read_text())
        local = P.sha256_file(_granule(product))
        assert local == man["source"]["sha256"], product.internal_id


# --------------------------------------------------------------------------- #
# Count reconciliation (resolves the 227/1135/105 vs 255/1275/35/19 question).
# --------------------------------------------------------------------------- #
@needs_granule
def test_month_counts_reconcile():
    meta = P.read_netcdf_metadata(_granule(P.CRI), P.CRI)
    observed = meta["observed_months"]
    last = meta["last_month"]
    expected = P.enumerate_expected_months(FIRST_MONTH, last)
    missing = P.find_missing_months(observed, FIRST_MONTH, last)
    gap_runs = P.contiguous_gaps(missing)
    # floors: the record only grows past the ratified 2026-06 release
    assert len(expected) >= N_EXPECTED
    assert len(observed) >= N_OBSERVED
    # exact reconciliation of the count notions for the ACTUAL record
    assert len(expected) == len(observed) + len(missing)
    assert len(missing) >= N_MISSING          # missing MONTHS (historic gaps persist)
    assert len(gap_runs) >= N_GAP_RUNS        # missing INTERVALS ("gaps")
    # the two "gap" notions are distinct: gap months collapse into fewer runs.
    assert len(missing) != len(gap_runs)


@needs_grace_db
def test_db_table_counts_reconcile():
    conn = sqlite3.connect(DB)
    try:
        for pid in (CRI, STD):
            # reconcile the DB EXACTLY against the committed manifest for
            # whatever record the current release holds (floored below)
            man = json.loads(P.manifest_path(ROOT, P.CRI if pid == CRI
                                             else P.STANDARD).read_text())
            av_man = man["availability"]
            n_obs = sum(1 for a in av_man if a["status"] == "observed")
            miss_months = [a["month"] for a in av_man if a["status"] == "missing"]
            n_gap_runs = len(P.contiguous_gaps(miss_months))
            assert n_obs >= N_OBSERVED, (pid, n_obs)
            n_reg = conn.execute(
                "SELECT COUNT(*) FROM grace_regional WHERE dataset_version=?",
                (pid,)).fetchone()[0]
            assert n_reg == n_obs * N_REGIONS, (pid, n_reg)
            n_ra = conn.execute(
                "SELECT COUNT(*) FROM raster_asset WHERE dataset_id=?",
                (pid,)).fetchone()[0]
            assert n_ra == n_obs * 4, (pid, n_ra)                # 4 bands
            n_av = conn.execute(
                "SELECT status, COUNT(*) FROM grace_month_availability "
                "WHERE internal_product_id=? GROUP BY status", (pid,)).fetchall()
            av = {s: n for s, n in n_av}
            assert av.get("observed") == n_obs
            assert av.get("missing") == len(miss_months)
            n_gap = conn.execute(
                "SELECT COUNT(*) FROM data_gap WHERE dataset_id=?",
                (pid,)).fetchone()[0]
            assert n_gap == n_gap_runs, (pid, n_gap)
    finally:
        conn.close()


@needs_db
def test_missing_months_have_no_regional_row_no_raster():
    conn = sqlite3.connect(DB)
    try:
        for m in ("2003-06", "2017-08", "2018-01"):
            n = conn.execute(
                "SELECT COUNT(*) FROM grace_regional "
                "WHERE dataset_version=? AND month=?", (CRI, m)).fetchone()[0]
            assert n == 0, f"missing month {m} must have NO regional row"
            n_ra = conn.execute(
                "SELECT COUNT(*) FROM raster_asset WHERE asset_id LIKE ?",
                (f"{CRI}_twsa_{m}",)).fetchone()[0]
            assert n_ra == 0, f"missing month {m} must have NO raster asset"
    finally:
        conn.close()


@needs_grace_db
def test_2017_2018_mission_gap_present():
    conn = sqlite3.connect(DB)
    try:
        row = conn.execute(
            "SELECT period_start, period_end, reason FROM data_gap "
            "WHERE dataset_id=? AND reason LIKE '%transition%'", (CRI,)).fetchone()
        assert row is not None, "GRACE/GRACE-FO 2017-18 transition gap must be present"
        ps, pe, _ = row
        assert ps <= "2017-08" and pe >= "2018-01"
    finally:
        conn.close()


# --------------------------------------------------------------------------- #
# Numerical reconciliation: independent recompute == stored DB + CSV.
# --------------------------------------------------------------------------- #
@needs_granule
@needs_db
def test_regional_recompute_matches_db_within_tolerance():
    grids = _grids(P.CRI)
    regions = PR.load_regions(
        ROOT / "config" / "grace_regions.yaml",
        ROOT / "data" / "gis" / "nile_basin.geojson",
        ROOT / "data" / "gis" / "nile_subbasins.geojson")
    masks = PR.build_region_masks(grids[sorted(grids)[-1]], regions)
    regional = PR.recompute_regional(grids, masks)

    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    try:
        max_abs = 0.0
        for reg in regions:
            rid = reg["region_id"]
            mine = {m["month"]: m["twsa_cm"] for m in regional[rid]}
            db = {r["month"]: r["twsa_cm"] for r in conn.execute(
                "SELECT month, twsa_cm FROM grace_regional "
                "WHERE region_id=? AND dataset_version=?", (rid, CRI)).fetchall()}
            assert set(mine) == set(db), rid       # same observed months, no infill
            for m, v in mine.items():
                max_abs = max(max_abs, abs(v - db[m]))
        assert max_abs <= RECON_TOL_CM, f"max abs diff {max_abs} > {RECON_TOL_CM}"
    finally:
        conn.close()


# --------------------------------------------------------------------------- #
# Raster fidelity: COG cells == DIRECT NetCDF samples (nearest, no smoothing).
# --------------------------------------------------------------------------- #
@needs_granule
@needs_cogs
def test_cog_values_match_direct_netcdf_no_interpolation():
    import rasterio
    import xarray as xr

    month, ti_month = "2020-06", "2020-06"
    cog = RASTERS / CRI / "twsa" / "2020" / f"{CRI}_twsa_{month}.tif"
    with rasterio.open(cog) as r:
        arr = r.read(1)
        T = r.transform
        H, W = arr.shape
        assert r.crs.to_string() == "EPSG:4326"
        assert np.isnan(r.nodata)
        assert abs(r.res[0] - 0.5) < 1e-9 and abs(r.res[1] - 0.5) < 1e-9
        assert r.bounds.bottom < r.bounds.top     # north-up (lat descending rows)

    with xr.open_dataset(_granule(P.CRI)) as ds:
        idx = int(np.where(
            [str(np.datetime64(t, "M")) == ti_month for t in ds.time.values])[0][0])
        lwe = ds["lwe_thickness"].isel(time=idx).values
        lat = ds.lat.values
        lon = ds.lon.values

    rr, cc = np.where(np.isfinite(arr))
    max_diff = 0.0
    for k in range(0, len(rr), max(1, len(rr) // 60)):
        rp, cp = rr[k], cc[k]
        lon_c = T.c + T.a * (cp + 0.5)
        lat_c = T.f + T.e * (rp + 0.5)
        src_lon = lon_c + 360 if lon_c < 0 else lon_c
        li = int(np.argmin(np.abs(lat - lat_c)))
        oi = int(np.argmin(np.abs(((lon - src_lon + 180) % 360) - 180)))
        max_diff = max(max_diff, abs(float(arr[rp, cp]) - float(lwe[li, oi])))
    assert max_diff < 1e-3, f"COG deviates from source cells by {max_diff} cm"


# --------------------------------------------------------------------------- #
# FINDING (locked in): CRI has per-cell variation WITHIN a mascon_ID; standard
# does not. The identify / mascon-timeseries value is therefore a SPATIAL MEAN,
# not a uniform passthrough, for the PRIMARY (CRI) product.
# --------------------------------------------------------------------------- #
@needs_granule
def test_cri_has_intramascon_spread_standard_does_not():
    def _spread(product):
        g = _grids(product)[LAST_MONTH]
        mid = np.asarray(g.mascon_id, dtype="float64")
        tw = np.asarray(g.twsa_cm, dtype="float64")
        n_spread = 0
        max_sp = 0.0
        for m in np.unique(mid[np.isfinite(mid)]).astype(int):
            v = tw[(mid.astype(int) == m) & np.isfinite(tw)]
            if v.size > 1:
                sp = float(v.max() - v.min())
                if sp > 1e-3:
                    n_spread += 1
                max_sp = max(max_sp, sp)
        return n_spread, max_sp

    cri_n, cri_max = _spread(P.CRI)
    std_n, std_max = _spread(P.STANDARD)
    # CRI redistributes water per-cell within a mascon (leakage correction gain),
    # so many mascons carry non-uniform cells; the standard product is ~uniform.
    assert cri_n >= 5 and cri_max > 10.0, (cri_n, cri_max)
    assert std_n <= 2, (std_n, std_max)
    # Guards the code docstring claim that "all cells of a mascon share the same
    # value" -- TRUE only for standard, FALSE for the primary CRI product.
    assert cri_n > std_n


@needs_db
@needs_cogs
def test_identify_mascon_mean_can_diverge_from_clicked_cell_cri():
    """The mascon-mean served by identify/timeseries can differ materially from
    the per-cell CRI raster value at the clicked pixel (documented QC finding)."""
    import rasterio

    month = "2020-06"
    with rasterio.open(RASTERS / CRI / "twsa" / "2020" /
                       f"{CRI}_twsa_{month}.tif") as r:
        tw = r.read(1)
    with rasterio.open(RASTERS / CRI / "mascon_id" / "2020" /
                       f"{CRI}_mascon_id_{month}.tif") as r:
        mid = r.read(1)
    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    try:
        mm = {row["mascon_id"]: row["twsa_cm"] for row in conn.execute(
            "SELECT mascon_id, twsa_cm FROM grace_mascon_monthly "
            "WHERE internal_product_id=? AND month=?", (CRI, month)).fetchall()}
    finally:
        conn.close()
    devs = []
    H, W = tw.shape
    for i in range(H):
        for j in range(W):
            if np.isfinite(tw[i, j]) and np.isfinite(mid[i, j]):
                m = int(mid[i, j])
                if m in mm:
                    devs.append(abs(float(tw[i, j]) - mm[m]))
    devs = np.array(devs)
    # There EXIST pixels whose per-cell value diverges from the mascon mean the
    # identify endpoint returns -- so a click can disagree with the pixel colour.
    assert devs.max() > 5.0, f"expected divergence >5cm, got {devs.max()}"


# --------------------------------------------------------------------------- #
# INWO-GRACE-RASTER-002 FIX: identify now returns the clicked CELL value (matches
# the tile) with the mascon spatial MEAN as labelled context. Verified against the
# real reproduced COGs + DB via an in-process TestClient (no uvicorn).
# --------------------------------------------------------------------------- #
def _grace_client():
    """TestClient bound to the REAL production DB/COGs.

    Other suites (test_grace_raster_api) reload core.api.grace against a tmp
    INWO_DB via monkeypatch; that mutates the module's DB_PATH/RASTERS_ROOT
    globals. Clear the override and reload so this client reads the real
    observatory the needs_db/needs_cogs gates verified.
    """
    import importlib
    import os
    from starlette.testclient import TestClient

    os.environ.pop("INWO_DB", None)
    import core.api.grace as gm
    importlib.reload(gm)
    import core.api.app as app_mod
    importlib.reload(app_mod)
    return TestClient(app_mod.app)


def _cog_cell_value(cog_path: Path, lon: float, lat: float) -> float:
    import rasterio
    from rasterio.windows import Window
    with rasterio.open(cog_path) as ds:
        row, col = ds.index(lon, lat)
        return float(ds.read(1, window=Window(col, row, 1, 1)).ravel()[0])


@needs_db
@needs_cogs
def test_identify_returns_exact_cri_cog_cell_and_differs_from_mascon_mean():
    """FIND-1 corrected: for a CRI COASTAL cell, /identify's primary twsa EXACTLY
    equals the COG cell value at (lon,lat) -- so it matches the tile -- and DIFFERS
    from mascon_mean_twsa (the ~76.8 cm case at mascon 1527, 2020-06)."""
    month = "2020-06"
    lon, lat = 38.25, 17.75                      # the max-divergence coastal cell
    cog = RASTERS / CRI / "twsa" / "2020" / f"{CRI}_twsa_{month}.tif"
    cell = _cog_cell_value(cog, lon, lat)

    b = _grace_client().get(
        f"/api/v1/grace/identify?month={month}&lon={lon}&lat={lat}&product=cri").json()
    assert b["in_basin"] is True
    assert b["mascon_id"] == 1527
    assert b["cell_value_status"] == "ok"
    assert b["value_type"] == "display_cell"
    # EXACT match to the COG cell (rounded to 4 dp as the endpoint returns it).
    assert b["twsa"] == round(cell, 4), (b["twsa"], cell)
    # ...and it DIFFERS materially from the mascon spatial mean (the FIND-1 case).
    assert b["mascon_mean_twsa"] is not None
    assert abs(b["twsa"] - b["mascon_mean_twsa"]) > 50.0, (
        b["twsa"], b["mascon_mean_twsa"])
    # honest framing: ~3 deg support, CRI redistribution, not a point observation.
    cav = b["caveat"].lower()
    assert "not an independent point observation" in cav and "~3 deg" in cav
    assert "not groundwater" in cav


@needs_db
@needs_cogs
def test_identify_standard_cell_equals_mascon_value_real_cog():
    """For the STANDARD product cells within a mascon are uniform, so the identify
    cell value equals the mascon value (verified on the real COG + DB)."""
    month = "2020-06"
    lon, lat = 38.25, 17.75
    cog = RASTERS / STD / "twsa" / "2020" / f"{STD}_twsa_{month}.tif"
    cell = _cog_cell_value(cog, lon, lat)
    b = _grace_client().get(
        f"/api/v1/grace/identify?month={month}&lon={lon}&lat={lat}"
        "&product=standard").json()
    assert b["cell_value_status"] == "ok"
    assert b["twsa"] == round(cell, 4)
    # uniform product: the clicked cell equals the mascon mean.
    assert abs(b["twsa"] - b["mascon_mean_twsa"]) < 1e-6, (
        b["twsa"], b["mascon_mean_twsa"])


@needs_db
def test_identify_missing_month_reports_no_value_but_keeps_mascon_id_real():
    """An OBSERVED-record gap month: twsa unavailable (never fabricated) but
    mascon_id is still returned (real DB)."""
    b = _grace_client().get(
        "/api/v1/grace/identify?month=2017-08&lon=38.25&lat=17.75&product=cri").json()
    assert b["observed"] is False
    assert b["twsa"] is None
    assert b["mascon_id"] is not None            # mascon_id honestly present
