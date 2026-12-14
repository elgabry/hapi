"""Coverage for the localized-bloom-hotspot pipeline additions (sprint part 1).

Validates the two new metrics -- max_local_bloom_density (95th-pct screened NDCI)
and hotspot_area_km2 -- in both the Sentinel-2 CSV outputs and the ingested DB.
Real data only: tests skip (not fail) when the pipeline hasn't been run yet, but
assert integrity on whatever real rows exist. No synthetic values tolerated.
"""
import glob
import sqlite3

import pandas as pd
import pytest

WQ_CSVS = glob.glob("data/water_quality/*_s2_monthly.csv")
DB = "data/inwo_observatory.sqlite"
HOTSPOT_COLS = ["max_local_bloom_density", "hotspot_area_km2"]


def _with_hotspots(paths):
    return [p for p in paths if set(HOTSPOT_COLS).issubset(pd.read_csv(p, nrows=0).columns)]


@pytest.mark.parametrize("path", _with_hotspots(WQ_CSVS) or [pytest.param("", marks=pytest.mark.skip(
    reason="no WQ CSV carries hotspot columns yet -- run build_water_quality.py"))])
def test_csv_hotspot_integrity(path):
    d = pd.read_csv(path)
    # hotspot area is a real, non-negative area no larger than the water surface
    ha = d["hotspot_area_km2"].dropna()
    assert (ha >= 0).all(), f"{path}: negative hotspot area"
    assert (ha <= d.loc[ha.index, "water_km2"] + 1e-6).all(), f"{path}: hotspot area exceeds water area"
    # peak-local density is a physically valid NDCI value (screened-water 95th pct;
    # NOT comparable to ndci_mean, which is over ALL water incl. sediment-inflated pixels)
    pk = d["max_local_bloom_density"].dropna()
    assert ((pk >= -1) & (pk <= 1)).all(), f"{path}: NDCI out of [-1,1]"
    # no synthetic sentinels
    assert not ha.isin([-9999, 9999.999]).any()
    assert not pk.isin([-9999, 9999.999]).any()


def test_hotspot_captures_washed_out_events():
    """The whole point: at least one real month has a hotspot while the mean ~ 0."""
    paths = _with_hotspots(WQ_CSVS)
    if not paths:
        pytest.skip("pipeline not run yet")
    found = False
    for p in paths:
        d = pd.read_csv(p)
        if ((d["ndci_mean"].abs() < 0.02) & (d["hotspot_area_km2"] > 1.0)).any():
            found = True
    assert found, "expected >=1 month with ~zero mean NDCI but a real localized hotspot"


@pytest.mark.skipif(not glob.glob(DB), reason="observatory DB not built")
def test_db_has_hotspot_columns_and_integrity():
    c = sqlite3.connect(DB)
    cols = [r[1] for r in c.execute("PRAGMA table_info(water_quality)")]
    for col in HOTSPOT_COLS:
        assert col in cols, f"water_quality missing {col}"
    bad = c.execute("SELECT COUNT(*) FROM water_quality WHERE hotspot_area_km2 < 0 "
                    "OR hotspot_area_km2 > water_km2 + 1e-6").fetchone()[0]
    c.close()
    assert bad == 0, f"{bad} rows with impossible hotspot area"


@pytest.mark.skipif(not glob.glob(DB), reason="observatory DB not built")
def test_db_hotspot_components_are_ranked_and_geographically_valid():
    c = sqlite3.connect(DB)
    tables = {row[0] for row in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "water_quality_hotspot" not in tables:
        c.close()
        pytest.skip("database predates multi-hotspot migration")
    bad = c.execute(
        """SELECT COUNT(*) FROM water_quality_hotspot
           WHERE hotspot_rank < 1 OR longitude NOT BETWEEN -180 AND 180
              OR latitude NOT BETWEEN -90 AND 90 OR local_score < 0 OR area_km2 <= 0"""
    ).fetchone()[0]
    duplicate_ranks = c.execute(
        """SELECT COUNT(*) FROM (
               SELECT reservoir_id,date,hotspot_rank,COUNT(*) n
               FROM water_quality_hotspot GROUP BY reservoir_id,date,hotspot_rank HAVING n > 1
           )"""
    ).fetchone()[0]
    c.close()
    assert bad == 0, f"{bad} invalid local-hotspot components"
    assert duplicate_ranks == 0, f"{duplicate_ranks} duplicate hotspot ranks"
