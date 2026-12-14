#!/usr/bin/env python
"""Continental + per-basin hydroclimate (ERA5-Land) for the whole Hapi platform.

Climate is a BASIN-scale signal -- the reservoir-resolved caveat in core/api/
climate.py applies (ERA5-Land ~9 km, CHIRPS/IMERG coarser do not resolve one
lake). So this builds one climate region PER Hapi basin (the basin's AOI = the
bbox union of its registry waterbodies) plus one CONTINENTAL Africa region,
and reduces the ERA5-Land monthly reanalysis over each: air temperature, VPD,
wind, net radiation, and reanalysis precipitation, among the standard variables.

Reuses the exact ERA5 science (core/ingestion/era5.Era5Provider) -- same per-
variable reducers and unit conversions as the Nile build -- and writes ONE
committed CSV (data/climate_africa/era5_climate_monthly.csv). No infill: a month
ERA5-Land does not publish is simply absent; `coverage` records the in-region
valid fraction. The Hapi portal serves it as a continental climate panel.

Usage:
  python scripts/build_africa_climate.py                 # 2003-01..latest, all basins
  python scripts/build_africa_climate.py --start 2010-01 --regions africa nile zambezi
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import ee
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.ingestion import climate as C  # noqa: E402
from core.ingestion import era5 as E  # noqa: E402

BASINS_YAML = ROOT / "config" / "hapi_basins.yaml"
OUT = ROOT / "data" / "climate_africa"
# Continental clip -- same footprint family as the GRACE Africa raster.
AFRICA_BBOX = [-20.0, -36.0, 52.0, 38.0]
DEFAULT_START = "2003-01"


def basin_regions() -> list[C.ClimateRegion]:
    """One basin-scale region per Hapi basin (bbox union of its waterbodies),
    plus a continental Africa region first."""
    cfg = yaml.safe_load(BASINS_YAML.read_text())
    regions = [C.ClimateRegion(region_id="africa", kind=C.REGION_BASIN,
                               name="Africa (continental)",
                               geometry=C._bbox_polygon(AFRICA_BBOX))]
    for bid, b in (cfg.get("basins") or {}).items():
        reg_path = ROOT / b["reservoirs"]
        if not reg_path.exists():
            continue
        rc = yaml.safe_load(reg_path.read_text())["reservoirs"]
        boxes = [r["bbox"] for r in rc.values() if r.get("bbox")]
        if not boxes:
            continue
        union = [min(x[0] for x in boxes), min(x[1] for x in boxes),
                 max(x[2] for x in boxes), max(x[3] for x in boxes)]
        regions.append(C.ClimateRegion(
            region_id=bid, kind=C.REGION_BASIN,
            name=b.get("label", bid), geometry=C._bbox_polygon(union)))
    return regions


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=DEFAULT_START, help="first month YYYY-MM")
    ap.add_argument("--end", default=None, help="last month YYYY-MM (default: collection latest)")
    ap.add_argument("--regions", nargs="*", default=None, help="subset of region ids")
    args = ap.parse_args()

    ee.Initialize()
    provider = E.Era5Provider()
    first_month, last_month, _ = provider.endpoint_bounds()
    end = args.end or last_month
    if end > last_month:
        print(f"[africa-climate] clamping --end {end} to {last_month} (no fabricated months)")
        end = last_month
    regions = basin_regions()
    if args.regions:
        want = set(args.regions)
        regions = [r for r in regions if r.region_id in want]
    print(f"[africa-climate] ERA5-Land {args.start}..{end}; "
          f"{len(regions)} regions x {len(E.VARIABLES)} variables")

    rows = []
    for reg in regions:
        months = provider.reduce_region_months(
            reg, start=args.start, end=end, last_month=last_month)
        present = sorted({m.month for m in months})
        for m in months:
            rows.append({"region_id": m.region_id, "region_name": reg.name,
                         "kind": reg.kind, "month": m.month, "variable": m.variable,
                         "value": round(m.value, 4), "unit": m.unit,
                         "coverage": round(m.coverage, 3),
                         "revision_state": m.revision_state})
        print(f"  {reg.region_id:10s} [{reg.kind}]: {len(present):3d} months "
              f"x {len(E.VARIABLES)} vars = {len(months):4d} values", flush=True)

    if not rows:
        sys.exit("[africa-climate] provider returned no values -- aborting (no infill).")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "era5_climate_monthly.csv"
    fields = ["region_id", "region_name", "kind", "month", "variable",
              "value", "unit", "coverage", "revision_state"]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"[africa-climate] wrote {path.relative_to(ROOT)} ({len(rows)} rows, "
          f"{len({r['region_id'] for r in rows})} regions)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
