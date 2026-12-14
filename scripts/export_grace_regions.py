#!/usr/bin/env python
"""Export Nile basin + major-subbasin polygons for GRACE regional extraction.

INWO-GRACE-002. Provides the region geometries over which GRACE TWSA is later
aggregated (by GRACE-001/003 -- NOT this script). Per the ratified scientific
policy, GRACE resolves ONLY to basin + major subbasins, NEVER per-reservoir; the
exported features therefore carry an `effective_support` tag so downstream code
and UI can never imply finer (per-reservoir) resolution.

REAL data only -- polygons come from the public HydroSHEDS / HydroBASINS v1
delineation (Lehner & Grill, 2013) accessed via Google Earth Engine:

    WWF/HydroSHEDS/v1/Basins/hybas_2   -> whole Nile basin  (Pfafstetter PFAF_ID = 17)
    WWF/HydroSHEDS/v1/Basins/hybas_4   -> 11 level-4 Pfafstetter units (PFAF 17xx)

The 11 level-4 units are DISSOLVED (real geometry union, no hand-drawing) into the
four recognised major Nile subbasins along the HydroBASINS drainage tree
(NEXT_DOWN topology, verified 2026-07):

    Blue Nile   = {1724}                       (Abay: Lake Tana, GERD)
    Atbara      = {1722}                        (Tekeze/Atbara, eastern tributary)
    White Nile  = {1725,1726,1727,1728,1729}    (Equatorial Lakes, Sudd, Bahr el
                                                 Ghazal, Sobat, White Nile stem)
    Main Nile   = {1710,1721,1723,1730}         (main stem below Khartoum, incl.
                                                 Aswan reach and Nile delta)

Outputs:
    data/gis/nile_basin.geojson       one Polygon/MultiPolygon feature (the basin)
    data/gis/nile_subbasins.geojson   four major-subbasin features

Each feature carries `id`, `name`, and `effective_support` (= "mascon" -- the
GRACE effective spatial support; display resolution is a SEPARATE concept and is
NOT encoded here).

Usage:
    source /home/elgabry/venvs/ai-gpu/bin/activate
    python scripts/export_grace_regions.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GIS_DIR = ROOT / "data" / "gis"

# HydroBASINS source identifiers (real, public delineation).
HYDROBASINS_L2 = "WWF/HydroSHEDS/v1/Basins/hybas_2"
HYDROBASINS_L4 = "WWF/HydroSHEDS/v1/Basins/hybas_4"
NILE_PFAF_L2 = 17  # Pfafstetter id of the whole Nile basin at HydroBASINS level 2

# GRACE effective spatial support tag stamped on EVERY exported region so display
# can never masquerade as physical resolution. GRACE mascons are ~3 deg / a few
# 10^5 km^2 -- coarser than any single reservoir, hence basin/subbasin only.
EFFECTIVE_SUPPORT = "mascon"

# Geometry simplification tolerance (metres). ~2 km is far finer than the GRACE
# mascon footprint these masks aggregate, yet cuts vertices ~15x (area preserved
# to <0.1%), keeping the committed GeoJSON small instead of full HydroBASINS res.
SIMPLIFY_MAX_ERROR_M = 2000

# Aggregation of level-4 Pfafstetter units -> the four recognised major Nile
# subbasins, along the HydroBASINS NEXT_DOWN drainage tree (verified 2026-07).
SUBBASINS = {
    "blue_nile": {
        "name": "Blue Nile (Abay)",
        "pfaf": [1724],
    },
    "atbara": {
        "name": "Atbara (Tekeze)",
        "pfaf": [1722],
    },
    "white_nile": {
        "name": "White Nile (Equatorial Lakes, Sudd, Bahr el Ghazal, Sobat)",
        "pfaf": [1725, 1726, 1727, 1728, 1729],
    },
    "main_nile": {
        "name": "Main Nile (below Khartoum, incl. Aswan reach and delta)",
        "pfaf": [1710, 1721, 1723, 1730],
    },
}


def _init_ee():
    import ee

    try:
        if os.getenv("GEE_PROJECT_ID"):
            ee.Initialize(project=os.getenv("GEE_PROJECT_ID"))
        else:
            ee.Initialize()
    except Exception as exc:  # pragma: no cover - network/auth dependent
        raise SystemExit(f"Earth Engine unavailable: {exc}")
    return ee


def _feature_collection(features: list[dict], name: str) -> dict:
    return {
        "type": "FeatureCollection",
        "name": name,
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}},
        "features": features,
    }


def export_regions() -> None:
    ee = _init_ee()
    GIS_DIR.mkdir(parents=True, exist_ok=True)

    # --- Whole Nile basin (real HydroBASINS level-2 unit, PFAF_ID = 17) ---
    l2 = ee.FeatureCollection(HYDROBASINS_L2)
    nile = ee.Feature(l2.filter(ee.Filter.eq("PFAF_ID", NILE_PFAF_L2)).first())
    # Simplify to ~2 km: far finer than the GRACE mascon footprint (~3 deg) that
    # these masks aggregate, but ~15x fewer vertices (area preserved to <0.1%).
    nile_geom = nile.geometry().simplify(maxError=SIMPLIFY_MAX_ERROR_M).getInfo()

    basin_feature = {
        "type": "Feature",
        "properties": {
            "id": "nile_basin",
            "name": "Nile Basin",
            "effective_support": EFFECTIVE_SUPPORT,
            "source": "HydroSHEDS/HydroBASINS v1 (hybas_2, PFAF_ID=17)",
        },
        "geometry": nile_geom,
    }
    basin_path = GIS_DIR / "nile_basin.geojson"
    basin_path.write_text(
        json.dumps(_feature_collection([basin_feature], "nile_basin"), indent=1)
    )
    print(f"wrote {basin_path}")

    # --- Major subbasins: dissolve level-4 Pfafstetter units per group ---
    l4 = ee.FeatureCollection(HYDROBASINS_L4)
    sub_features = []
    for sub_id, spec in SUBBASINS.items():
        pfafs = [ee.Number(p) for p in spec["pfaf"]]
        group = l4.filter(ee.Filter.inList("PFAF_ID", pfafs))
        n = group.size().getInfo()
        if n != len(spec["pfaf"]):
            raise SystemExit(
                f"{sub_id}: expected {len(spec['pfaf'])} level-4 units, got {n}"
            )
        # Real geometry union of the constituent HydroBASINS polygons.
        geom = group.geometry().dissolve(maxError=1000).simplify(maxError=SIMPLIFY_MAX_ERROR_M).getInfo()
        sub_features.append(
            {
                "type": "Feature",
                "properties": {
                    "id": sub_id,
                    "name": spec["name"],
                    "effective_support": EFFECTIVE_SUPPORT,
                    "hybas_pfaf_l4": spec["pfaf"],
                    "source": "HydroSHEDS/HydroBASINS v1 (hybas_4, dissolved PFAF 17xx)",
                },
                "geometry": geom,
            }
        )
        print(f"  {sub_id}: dissolved {n} level-4 unit(s)")

    subs_path = GIS_DIR / "nile_subbasins.geojson"
    subs_path.write_text(
        json.dumps(_feature_collection(sub_features, "nile_subbasins"), indent=1)
    )
    print(f"wrote {subs_path}")


if __name__ == "__main__":
    export_regions()
