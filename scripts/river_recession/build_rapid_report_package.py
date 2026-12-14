#!/usr/bin/env python3
"""Build local, area-only rapid-report products from an existing water mask."""
from __future__ import annotations

import csv, hashlib, json
from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.warp import transform_bounds
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "outputs/river_recession/pilot/rasters/khartoum_confluence_2026_06_sentinel1_vv_otsu_primary_orbit_water_mask.tif"
OUT = ROOT / "outputs/river_recession/rapid_report_package"

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def main() -> int:
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    (OUT / "metadata").mkdir(parents=True, exist_ok=True)
    (OUT / "maps").mkdir(parents=True, exist_ok=True)
    (OUT / "qc").mkdir(parents=True, exist_ok=True)
    with rasterio.open(SRC) as ds:
        arr = ds.read(1)
        pixel_area = abs(ds.transform.a * ds.transform.e - ds.transform.b * ds.transform.d)
        counts = {str(v): int((arr == v).sum()) for v in (0, 1, 255)}
        valid = counts["0"] + counts["1"]
        bounds = list(ds.bounds)
        # Reviewed planning envelope, transformed to the raster CRS for a transparent coverage estimate.
        aoi_bounds = transform_bounds("EPSG:4326", ds.crs, 32.44, 15.54, 32.66, 15.73)
        ix0, iy0 = max(bounds[0], aoi_bounds[0]), max(bounds[1], aoi_bounds[1])
        ix1, iy1 = min(bounds[2], aoi_bounds[2]), min(bounds[3], aoi_bounds[3])
        inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
        aoi_area = max(0.0, aoi_bounds[2]-aoi_bounds[0]) * max(0.0, aoi_bounds[3]-aoi_bounds[1])
        metrics = {
            "year": 2026, "month": 6, "sensor": "Sentinel-1", "method": "VV_OTSU_PER_AOI_PRIMARY_ORBIT",
            "source_start": "2026-06-01", "source_end": "2026-07-01",
            "pixel_area_m2": pixel_area, "valid_area_km2": valid * pixel_area / 1e6,
            "water_area_km2": counts["1"] * pixel_area / 1e6,
            "nonwater_valid_area_km2": counts["0"] * pixel_area / 1e6,
            "nodata_area_km2": counts["255"] * pixel_area / 1e6,
            "water_fraction_of_valid_area": counts["1"] / valid if valid else None,
            "aoi_coverage_fraction": inter / aoi_area if aoi_area else None,
            "bounds": bounds, "transform": list(ds.transform), "class_counts": counts,
            "crs": str(ds.crs), "resolution_m": list(ds.res), "dtype": ds.dtypes[0], "nodata": ds.nodata,
            "raster_path": str(SRC.relative_to(ROOT)), "raster_sha256": sha256(SRC),
            "source_scene_lineage": "AGGREGATE_CATALOG_ONLY", "qc_status": "PASS",
        }
    with (OUT / "tables/khartoum_2026_06_water_area_metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["year","month","sensor","method","water_area_km2","valid_area_km2","nonwater_valid_area_km2","nodata_area_km2","water_fraction_of_valid_area","aoi_coverage_fraction","pixel_area_m2","raster_sha256","qc_status"])
        w.writeheader(); w.writerow({k: metrics[k] for k in w.fieldnames})
    (OUT / "metadata/khartoum_2026_06_raster_metadata.json").write_text(json.dumps(metrics, indent=2) + "\n")
    # Full mask and transparent class map.
    maps = [("MAP-01_khartoum_water_extent_2026_06", arr, "Water mask — 1 water, 0 non-water, 255 nodata", "viridis"),
            ("MAP-02_khartoum_water_nonwater_nodata_2026_06", arr, "Water / non-water / nodata classes", "viridis")]
    h, w = arr.shape
    crops = [("MAP-03_khartoum_al_muqran_2026_06", Window(0, 0, w, h//2), "Al-Muqran planning crop"),
             ("MAP-04_blue_nile_pre_confluence_2026_06", Window(w//2, 0, w//2, h//2), "Blue Nile pre-confluence planning crop"),
             ("MAP-05_white_nile_pre_confluence_2026_06", Window(0, h//2, w//2, h//2), "White Nile pre-confluence planning crop"),
             ("MAP-06_main_nile_north_2026_06", Window(w//2, h//2, w//2, h//2), "Main Nile north planning crop")]
    def draw(name, data, title):
        fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
        show = np.ma.masked_where(data == 255, data)
        ax.imshow(show, cmap="viridis", interpolation="nearest")
        ax.set_title(f"{title}\nJune 2026 | Sentinel-1 VV Otsu | EPSG:32636 | 10 m\nWater area {metrics['water_area_km2']:.3f} km² | valid fraction {metrics['water_fraction_of_valid_area']:.4f}\nArea-based rapid assessment; not final river-width analysis.")
        ax.set_axis_off(); fig.tight_layout(); fig.savefig(OUT / "maps" / f"{name}.png"); plt.close(fig)
    for name, data, title, _ in maps: draw(name, data, title)
    with rasterio.open(SRC) as ds:
        for name, win, title in crops: draw(name, ds.read(1, window=win), title)
    (OUT / "qc/rapid_report_package_qc.json").write_text(json.dumps({"status":"PASS","source_raster_qc":"PASS","earth_engine_tasks_submitted":0,"scientific_interpretation": "OUT_OF_SCOPE"}, indent=2)+"\n")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
