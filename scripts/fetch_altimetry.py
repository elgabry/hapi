#!/usr/bin/env python3
"""
Fetch/refresh altimetry sources for GERD calibration (audit §4.2, E10).

Subcommands (combinable):
  --refresh-dahiti     Refresh data/dahiti_gerd_water_levels.csv from the
                       DAHITI API v2 (needs DAHITI_API_KEY).
  --fetch-icesat2      Order a Harmony spatial subset of ATL13 over the
                       reservoir (needs ~/.netrc Earthdata login) into
                       data/altimetry/icesat2_raw/.
  --extract-icesat2    Extract data/altimetry/icesat2_gerd.csv from the
                       downloaded ATL13 granules.

Not automatable (documented for manual download):
  G-REALM   https://ipad.fas.usda.gov/cropexplorer/global_reservoir/
            10-day height file -> data/altimetry/grealm_gerd.txt
  Hydroweb  https://hydroweb.next.theia-land.fr (Theia account)
            lake export -> data/altimetry/hydroweb_gerd.txt
"""

import argparse
import glob
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

import pandas as pd  # noqa: E402

ATL13_COLLECTION = "C3565574351-NSIDC_CPRD"  # v007, NSIDC Earthdata Cloud
ATLAS_EPOCH = pd.Timestamp("2018-01-01T00:00:00")
RAW_DIR = Path("data/altimetry/icesat2_raw")
BEAMS = ["gt1l", "gt1r", "gt2l", "gt2r", "gt3l", "gt3r"]

# Per-crossing QC for a flat reservoir surface
MIN_POINTS_PER_DAY = 10
FLAT_CLIP_M = 1.0  # points farther than this from the cluster median
PLAUSIBLE = (480.0, 650.0)  # broad sanity band for raw segments
MIN_RESERVOIR_LEVEL = 525.0  # dominant clusters below this are the Blue Nile
# tailwater downstream of the dam (~491 m), not the reservoir
RESERVOIR_START = "2020-07-01"  # no reservoir surface exists before this


def refresh_dahiti():
    from src.validation.dahiti import DAHITIClient

    df = DAHITIClient().get_water_level_timeseries()
    out = pd.DataFrame(
        {
            "date": df.date.dt.strftime("%Y-%m-%d"),
            "water_level_m": df.level_m.round(3),
            "uncertainty_m": df.uncertainty_m,
            "source": "DAHITI",
        }
    )
    path = "data/dahiti_gerd_water_levels.csv"
    out.to_csv(path, index=False)
    print(f"DAHITI refreshed: {len(out)} obs ({df.date.min().date()} to {df.date.max().date()}) -> {path}")


def fetch_icesat2(start="2018-10-01", stop="2026-12-31", *, overwrite=True):
    from datetime import datetime

    from harmony import BBox, Client, Collection, Request

    from config.settings import load_config

    roi = load_config().roi
    client = Client()  # ~/.netrc
    req = Request(
        collection=Collection(id=ATL13_COLLECTION),
        spatial=BBox(roi.lon_min, roi.lat_min, roi.lon_max, roi.lat_max),
        temporal={"start": datetime.fromisoformat(start), "stop": datetime.fromisoformat(stop)},
    )
    job_id = client.submit(req)
    print(f"Harmony job {job_id} — waiting for subsetting...")
    client.wait_for_processing(job_id, show_progress=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    futures = client.download_all(job_id, directory=str(RAW_DIR), overwrite=overwrite)
    paths = [f.result() for f in futures]
    print(f"Downloaded {len(paths)} subsetted granules -> {RAW_DIR}")
    return paths


def extract_icesat2():
    """
    ATL13 granules -> point CSV for src/altimetry/sources.py.

    QC per crossing day (the reservoir surface is flat; the bbox also
    contains the sloping Blue Nile and its ~491 m tailwater downstream of
    the dam, and err_ht_water_surf is fill-valued in v007 so it cannot be
    used as a gate):
    1. reservoir period only (>= 2020-07-01), broad plausibility band
    2. dominant 1-m height cluster of the day = the water surface the
       track actually crossed; keep points within FLAT_CLIP_M of it
    3. dominant cluster must be >= 525 m (rejects tailwater-only crossings)
    4. require >= 10 surviving points
    """
    import h5py

    files = sorted(glob.glob(str(RAW_DIR / "*.h5")))
    if not files:
        raise SystemExit(f"No granules in {RAW_DIR}; run --fetch-icesat2 first")

    records = []
    for path in files:
        try:
            with h5py.File(path, "r") as f:
                for beam in BEAMS:
                    if beam not in f or "ht_ortho" not in f[beam]:
                        continue
                    g = f[beam]
                    n = g["ht_ortho"].shape[0]
                    if n == 0:
                        continue
                    records.append(
                        pd.DataFrame(
                            {
                                "ht_ortho": g["ht_ortho"][:],
                                "delta_time": g["delta_time"][:],
                            }
                        )
                    )
        except OSError as e:
            print(f"  WARNING: unreadable granule skipped: {path}: {e}")

    pts = pd.concat(records, ignore_index=True)
    pts["date"] = (ATLAS_EPOCH + pd.to_timedelta(pts["delta_time"], unit="s")).dt.normalize()
    n0 = len(pts)

    pts = pts[pts["ht_ortho"].between(*PLAUSIBLE) & (pts["date"] >= pd.Timestamp(RESERVOIR_START))]

    daily = []
    for day, grp in pts.groupby("date"):
        # Dominant 1-m height cluster = the flat surface actually crossed
        dominant_bin = grp["ht_ortho"].round(0).mode()
        if dominant_bin.empty:
            continue
        near = grp[(grp["ht_ortho"] - dominant_bin.iloc[0]).abs() <= 1.5]
        med = near["ht_ortho"].median()
        cluster = grp[(grp["ht_ortho"] - med).abs() <= FLAT_CLIP_M]
        if med >= MIN_RESERVOIR_LEVEL and len(cluster) >= MIN_POINTS_PER_DAY:
            daily.append(cluster[["date", "ht_ortho"]])

    if not daily:
        raise SystemExit("No ATL13 crossing survived QC")
    out = pd.concat(daily, ignore_index=True)
    out_path = "data/altimetry/icesat2_gerd.csv"
    with open(out_path, "w") as f:
        f.write(
            f"# ATL13 v007 Harmony subset, {len(files)} granules; "
            f"{n0} raw points -> {len(out)} after QC "
            f"(reservoir period >={RESERVOIR_START}, dominant 1-m "
            f"cluster >= {MIN_RESERVOIR_LEVEL} m, flat-clip "
            f"{FLAT_CLIP_M} m, >={MIN_POINTS_PER_DAY} pts/day)\n"
        )
        out.to_csv(f, index=False)
    n_days = out["date"].nunique()
    print(
        f"ICESat-2 extracted: {len(out)} points on {n_days} crossing days "
        f"({out.date.min().date()} to {out.date.max().date()}) -> {out_path}"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--refresh-dahiti", action="store_true")
    p.add_argument("--fetch-icesat2", action="store_true")
    p.add_argument("--extract-icesat2", action="store_true")
    args = p.parse_args()
    if not any(vars(args).values()):
        p.print_help()
        return
    if args.refresh_dahiti:
        refresh_dahiti()
    if args.fetch_icesat2:
        fetch_icesat2()
    if args.extract_icesat2:
        extract_icesat2()


if __name__ == "__main__":
    main()
