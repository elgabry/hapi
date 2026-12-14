#!/usr/bin/env python
"""Long-term JRC GSW surface-area record for climate-critical lakes.

For natural lakes where AREA -- not water level or "% full" -- is the meaningful
signal (Lake Chad above all: it collapsed from ~25,000 km2 in the 1960s), this
extracts the JRC Global Surface Water Monthly History (1984-2021) over the lake
AOI: monthly open-water area, valid (observed) area, and annual means that show
the multi-decadal trajectory. Complements the operational Sentinel-1 SAR and
Sentinel-2 optical area records (2019+) with the long climate baseline.

Committed CSV per lake: data/water_area_jrc/<res>_jrc_monthly.csv. No synthetic
infill -- months JRC did not observe are simply absent; `coverage` records the
observed fraction so partial-scene months can be screened downstream.

Usage (env-scoped to the active basin):
  INWO_RESERVOIRS=config/reservoirs_chad.yaml python scripts/build_lake_surface_area.py CHAD
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import ee
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.basin import reservoirs_path  # noqa: E402

# reuse the batched, AOI-scaled JRC extractor from the quantity builder
_spec = importlib.util.spec_from_file_location(
    "brq", ROOT / "scripts" / "build_reservoir_quantity.py")
_brq = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_brq)
jrc_area = _brq.jrc_area

OUT = ROOT / "data" / "water_area_jrc"


def main(reservoirs):
    cfg = yaml.safe_load(reservoirs_path().read_text())["reservoirs"]
    ee.Initialize()
    OUT.mkdir(parents=True, exist_ok=True)
    for res in reservoirs:
        if res not in cfg:
            print(f"[jrc-area] unknown reservoir {res}"); continue
        bbox = cfg[res]["bbox"]
        print(f"=== {res} surface area (JRC GSW 1984-2021, bbox {bbox}) ===", flush=True)
        df = jrc_area(bbox, res)
        if df.empty:
            print(f"  {res}: no JRC observations"); continue
        df = df[["date", "area_km2", "valid_km2", "coverage"]].copy()
        path = OUT / f"{res}_jrc_monthly.csv"
        df.to_csv(path, index=False)
        # decadal trajectory (clean scenes only)
        clean = df[df.coverage >= 0.85].copy()
        clean["year"] = pd.to_datetime(clean.date).dt.year
        ann = clean.groupby("year").area_km2.agg(["mean", "min", "max"]).round(0)
        print(f"  wrote {path} ({len(df)} months; {len(clean)} clean)")
        print(f"  full-record open water: min {df.area_km2.min():.0f} / "
              f"mean {df.area_km2.mean():.0f} / max {df.area_km2.max():.0f} km2")
        print("  annual mean open-water area (clean scenes):")
        for y, r in ann.iterrows():
            bar = "#" * int(r["mean"] / max(1, ann["max"].max()) * 40)
            print(f"    {y}  {r['mean']:6.0f} km2  {bar}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["CHAD"])
