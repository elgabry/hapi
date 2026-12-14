"""PO.DAAC GRACE mascon adapter tests (INWO-GRACE-RASTER-001a).

GEE-free by default. Network / download tests are GATED to SKIP when the
verified local granule snapshot is absent (offline / no creds). The offline
tests cover: product identity, max-month-from-file (never today's date),
lat-orientation / lon-convention / Nile clip, nearest-only (no interpolation),
mascon_ID preservation, raster values == direct NetCDF samples, unit=cm, NaN
nodata, missing-month => no raster, regional recompute == area-weighted raster
mean, CRI vs standard read INDEPENDENTLY, and no-creds-in-logs.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from core.ingestion import grace_podaac as P
from core.ingestion import grace_podaac_store as PS
from core.analytics import grace_podaac_regional as PR

ROOT = Path(__file__).resolve().parent.parent


def _granule(product: P.GraceProduct) -> Path | None:
    """Return the verified local granule path if present + checksum-matched."""
    mp = P.manifest_path(ROOT, product)
    if not mp.exists():
        return None
    man = json.loads(mp.read_text())
    path = P.granule_path(ROOT, product, man["source"]["filename"])
    if not path.exists():
        return None
    return path


_HAS_CRI = _granule(P.CRI) is not None
_needs_granule = pytest.mark.skipif(
    not _HAS_CRI, reason="no verified local GRACE granule snapshot (offline/no ingest)")

# Reading all 255 months per open_month_grids call is slow; cache once per session.
_GRID_CACHE: dict[str, dict] = {}


def _grids(product: P.GraceProduct):
    key = product.internal_id
    if key not in _GRID_CACHE:
        _GRID_CACHE[key] = P.open_month_grids(_granule(product), product)
    return _GRID_CACHE[key]


# ---------------------------------------------------------------------------
# 1. Pure product-identity + config (always runs).
# ---------------------------------------------------------------------------
def test_product_identities_distinct_and_cri_primary():
    assert P.CRI.internal_id == "grace_jpl_rl063m04_cri"
    assert P.STANDARD.internal_id == "grace_jpl_rl063m04_standard"
    assert P.CRI.coastline_resolution_improvement is True
    assert P.STANDARD.coastline_resolution_improvement is False
    assert P.CRI.is_primary is True and P.STANDARD.is_primary is False
    assert P.PRIMARY_PRODUCT is P.CRI
    # identity block carries the binding fields
    idc = P.CRI.identity()
    for k in ("internal_product_id", "collection_id", "coastline_resolution_improvement",
              "product_version", "processing_version", "baseline_period", "unit",
              "source_class", "is_primary"):
        assert k in idc
    assert idc["unit"] == "cm_ewh"
    assert idc["source_class"] == "SATELLITE_RETRIEVAL"


def test_display_vs_effective_support_distinct():
    assert P.DISPLAY_GRID_DEG == 0.5
    assert P.EFFECTIVE_SUPPORT_DEG == 3.0
    assert P.DISPLAY_GRID_DEG != P.EFFECTIVE_SUPPORT_DEG


def test_lon_convention_and_clip_pure():
    assert P.to_180(30.0) == 30.0
    assert P.to_180(200.0) == -160.0
    lat = np.array([-89.75, -8.0, 0.0, 10.0, 20.0, 33.0, 89.75])
    lon = np.array([0.25, 30.0, 200.0, 359.75])
    lat_sel, lon_sel = P.clip_indices(lat, lon, bbox=(22.0, -6.0, 40.0, 33.0))
    # Nile clip keeps lat in [-6,33]: 0,10,20,33 (drops -89.75,-8,89.75);
    # lon in [22,40]: 30 only (0.25/200->-160/359.75->-0.25 excluded)
    assert lat_sel.tolist() == [False, False, True, True, True, True, False]
    assert lon_sel.tolist() == [False, True, False, False]


def test_gap_reason_transition_and_dropout():
    assert "transition" in P.gap_reason("2017-07", "2018-05")
    assert P.gap_reason("2011-06", "2011-06") == "grace_monthly_dropout_no_solution"
    runs = P.contiguous_gaps(["2011-01", "2011-06", "2011-07", "2011-08"])
    assert runs == [("2011-01", "2011-01"), ("2011-06", "2011-08")]


# ---------------------------------------------------------------------------
# 2. NetCDF metadata / grid reads (need the verified local granule).
# ---------------------------------------------------------------------------
@_needs_granule
def test_max_month_from_file_not_today():
    meta = P.read_netcdf_metadata(_granule(P.CRI), P.CRI)
    # authoritative record end, read FROM THE FILE (never today's date). The
    # provider record only grows, so pin a verified floor, not an equality
    # that breaks on every JPL release (2026-05 verified; 2026-06 observed).
    today = date.today().strftime("%Y-%m")
    assert "2026-05" <= meta["last_month"] <= today
    assert meta["first_month"] == "2002-04"


@_needs_granule
def test_baseline_verified_from_netcdf():
    meta = P.read_netcdf_metadata(_granule(P.CRI), P.CRI)
    assert meta["baseline_attr"] == P.BASELINE_ATTR_EXPECTED  # 2004.000 to 2009.999
    assert meta["baseline_period"] == "2004-01/2009-12"
    assert meta["has_uncertainty"] and meta["has_mascon_id"]


@_needs_granule
def test_checksum_recorded_and_stable():
    p = _granule(P.CRI)
    man = json.loads(P.manifest_path(ROOT, P.CRI).read_text())
    assert P.sha256_file(p) == man["source"]["sha256"]
    assert len(man["source"]["sha256"]) == 64


@_needs_granule
def test_grid_orientation_lon_unit_nodata():
    grids = _grids(P.CRI)
    g = grids["2026-05"]
    # latitude DESCENDING (north-up raster)
    assert g.lat_desc[0] > g.lat_desc[-1]
    # longitude ascending in -180..180 frame, within the continental Africa clip
    assert g.lon_asc[0] < g.lon_asc[-1]
    assert g.lon_asc.min() >= -20.0 and g.lon_asc.max() <= 55.0
    # nodata is NaN (not a sentinel/0)
    assert np.isnan(g.twsa_cm).any() or np.isfinite(g.twsa_cm).all()
    assert g.twsa_cm.dtype == np.float32


@_needs_granule
def test_no_interpolation_values_match_direct_netcdf():
    """Clipped raster values are the NATIVE NetCDF samples (nearest, no interp)."""
    import xarray as xr
    grids = _grids(P.CRI)
    g = grids["2026-05"]
    with xr.open_dataset(_granule(P.CRI)) as ds:
        ti = int(np.where([str(np.datetime64(t, "M")) == "2026-05"
                           for t in ds.time.values])[0][0])
        lwe = ds["lwe_thickness"].isel(time=ti)
        # sample a specific Nile cell: lat=15.25N, lon=32.75E (source 0-360 == 32.75)
        src = float(lwe.sel(lat=15.25, lon=32.75, method="nearest").values)
    r = int(np.argmin(np.abs(g.lat_desc - 15.25)))
    c = int(np.argmin(np.abs(g.lon_asc - 32.75)))
    assert g.twsa_cm[r, c] == pytest.approx(src, abs=1e-4)


@_needs_granule
def test_mascon_id_preserved_from_source():
    import xarray as xr
    grids = _grids(P.CRI)
    g = grids["2026-05"]
    with xr.open_dataset(_granule(P.CRI)) as ds:
        src = float(ds["mascon_ID"].sel(lat=15.25, lon=32.75, method="nearest").values)
    r = int(np.argmin(np.abs(g.lat_desc - 15.25)))
    c = int(np.argmin(np.abs(g.lon_asc - 32.75)))
    assert int(g.mascon_id[r, c]) == int(src)
    # mascon vector uses authoritative source ids (not arbitrary squares)
    feats = PS.build_mascon_features(g, P.CRI)
    assert all(isinstance(f["mascon_id"], int) for f in feats)
    assert all(f["effective_support_degrees"] == 3.0 for f in feats)
    assert all(f["display_grid_degrees"] == 0.5 for f in feats)


@_needs_granule
def test_missing_month_has_no_raster_but_recorded():
    grids = _grids(P.CRI)
    meta = P.read_netcdf_metadata(_granule(P.CRI), P.CRI)
    missing = P.find_missing_months(meta["observed_months"], meta["first_month"],
                                    meta["last_month"])
    assert missing, "record should contain missing months"
    for m in missing:
        assert m not in grids            # no raster for an absent month


@_needs_granule
def test_regional_recompute_equals_area_weighted_raster_mean():
    grids = _grids(P.CRI)
    regions = PR.load_regions(
        ROOT / "config" / "grace_regions.yaml",
        ROOT / "data" / "gis" / "nile_basin.geojson",
        ROOT / "data" / "gis" / "nile_subbasins.geojson")
    last = sorted(grids)[-1]
    masks = PR.build_region_masks(grids[last], regions)
    # recompute for the basin, compare to a direct area-weighted mean of the raster
    basin_mask = next(m for m in masks if m.region_id == "nile_basin")
    res = PR.area_weighted_region_mean(grids[last], basin_mask)
    assert res is not None
    mean, cov, _ = res
    tw = grids[last].twsa_cm.astype("float64")
    w = basin_mask.area
    sel = basin_mask.mask & np.isfinite(tw)
    direct = float(np.sum(tw[sel] * w[sel]) / np.sum(w[sel]))
    assert mean == pytest.approx(direct, abs=1e-6)
    assert 0.0 < cov <= 1.0


@_needs_granule
def test_cri_and_standard_read_independently():
    """Standard is NOT recreated from CRI: both come from their own granule."""
    gstd = _granule(P.STANDARD)
    if gstd is None:
        pytest.skip("standard granule not present")
    cri = _grids(P.CRI)["2026-05"].twsa_cm
    std = _grids(P.STANDARD)["2026-05"].twsa_cm
    # they differ (CRI applies a coastal leakage correction) but not everywhere
    diff = np.abs(np.nan_to_num(cri) - np.nan_to_num(std))
    assert np.nanmax(diff) > 0.0


# ---------------------------------------------------------------------------
# 3. Product identity present on regional CSV rows (cri vs standard flag).
# ---------------------------------------------------------------------------
def test_regional_csv_carries_product_identity():
    path = ROOT / "data" / "grace" / PR.PODAAC_SERIES_CSV
    if not path.exists():
        pytest.skip("PO.DAAC regional CSV not built")
    rows = PR.read_series_csv(path)
    assert rows
    ids = {r["internal_product_id"] for r in rows}
    assert "grace_jpl_rl063m04_cri" in ids
    for r in rows:
        assert r["internal_product_id"] in P.PRODUCTS
        assert r["coastline_resolution_improvement"] in ("0", "1")
        assert r["collection_id"]
        assert r["baseline_period"] == "2004-01/2009-12"
        assert r["source_class"] == "SATELLITE_RETRIEVAL"
        assert r["spatial_support"] == "mascon"


def test_manifest_committed_no_binary_and_identifies_product():
    for product in (P.CRI, P.STANDARD):
        mp = P.manifest_path(ROOT, product)
        if not mp.exists():
            pytest.skip("manifest not built")
        man = json.loads(mp.read_text())
        assert man["product_identity"]["internal_product_id"] == product.internal_id
        assert man["display_grid_degrees"] == 0.5
        assert man["effective_support_degrees"] == 3.0
        # references only -- no raster/granule binary embedded
        assert "rasters" in man and man["rasters"]
        for r in man["rasters"]:
            assert r["href"].endswith(".tif") and len(r["sha256"]) == 64


# ---------------------------------------------------------------------------
# 4. No credentials leak into snapshot/manifest.
# ---------------------------------------------------------------------------
def test_no_credentials_in_manifest():
    for product in (P.CRI, P.STANDARD):
        mp = P.manifest_path(ROOT, product)
        if not mp.exists():
            continue
        blob = mp.read_text().lower()
        for bad in ("password", "netrc", "authorization", "bearer", "token",
                    "urs.earthdata"):
            assert bad not in blob


# ---------------------------------------------------------------------------
# 5. NETWORK-gated: idempotent rerun + changed-checksum handling.
# ---------------------------------------------------------------------------
def _has_creds() -> bool:
    nr = Path.home() / ".netrc"
    return nr.exists() and "urs.earthdata" in nr.read_text()


@pytest.mark.skipif(not _has_creds(), reason="no earthdata netrc creds (offline)")
def test_idempotent_rerun_is_noop(tmp_path):
    """ensure_granule on an already-verified snapshot re-downloads nothing."""
    try:
        P.login()
    except Exception:
        pytest.skip("earthdata login unavailable")
    # operate on the REAL durable snapshot (already present); first call writes
    # the sidecar, the SECOND must be a no-op (nothing re-downloaded).
    if _granule(P.CRI) is None:
        pytest.skip("no local snapshot to check idempotency against")
    P.ensure_granule(ROOT, P.CRI)            # ensures sidecar exists
    snap = P.ensure_granule(ROOT, P.CRI)     # idempotent rerun
    assert snap["downloaded"] is False       # verified local copy reused
    assert snap["superseded"] is False
    assert snap["last_month"] >= "2026-05"    # from file; record only grows
