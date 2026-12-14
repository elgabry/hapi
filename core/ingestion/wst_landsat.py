"""Landsat Collection-2 Level-2 Surface Temperature WST provider (INWO-M3-THERMAL-001).

The first concrete ``WSTProvider`` (core/ingestion/wst.py). Ingests OBSERVED
reservoir water-surface temperature from the USGS Landsat Collection-2 Level-2
Surface Temperature product in GEE (LC08 + LC09 band ``ST_B10``; LE07 band
``ST_B6``), over the reservoir WATER SURFACE ONLY.

Per real overpass (one Landsat scene intersecting the reservoir AOI):
  1. mask to VALID WATER: JRC Global Surface Water occurrence >= a threshold
     (permanent-water surface) intersected with the reservoir AOI bbox. (JRC/GSW is
     the same water reference the observatory's area product uses.)
  2. mask to CLEAR pixels: QA_PIXEL cloud / cloud-shadow / dilated-cloud / cirrus
     bits screened (Collection-2 Level-2 QA_PIXEL bit convention).
  3. convert ST DN -> degC with the product scale/offset (0.00341802, 149.0 K).
  4. aggregate the valid-water-clear pixels to mean/median/std + n_valid_pixels +
     valid_water_fraction (valid-water-clear / reservoir-water pixels) +
     cloud_fraction, retaining the acquisition time + day/night overpass.
Scenes with valid_water_fraction below the gate are flagged WST_LOW_COVERAGE (kept,
flagged; excluded from the reservoir-wide monthly summary). NO fabricated WST: a
scene with no valid-water-clear pixel yields NO row.

VERIFIED live in GEE (INWO-M3-THERMAL-001; endpoints read FROM THE COLLECTION at
build time -- see scripts/build_wst.py output, never assumed 'now').

Scientific integrity (binding):
  - source_class = SATELLITE_RETRIEVAL (OBSERVED thermal retrieval), stamped on
    every row. A modelled/interpolated WST is a DIFFERENT source class + packet.
  - Only real overpasses over valid-water-clear pixels produce a row (no infill).
  - Units explicit (degC). Day vs night overpass retained (Landsat is a daytime
    descending mission -> 'day'; the field is retained for a future night sensor).

Only ``endpoint_bounds`` / ``observe_reservoir`` touch ``ee`` (lazily). The DN->degC
conversion + aggregation live in wst.py and are GEE-free + unit-tested.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from core.ingestion.wst import (
    LANDSAT_ST_OFFSET, LANDSAT_ST_SCALE, OVERPASS_DAY, OVERPASS_NIGHT,
    SOURCE_CLASS, WSTObservation, WSTProvider,
    landsat_st_dn_to_celsius, month_exclusive_end, month_key, quality_flag_for,
)

# ---------------------------------------------------------------------------
# Collection identity. LC08+LC09 share band ST_B10; LE07 uses ST_B6.
# ---------------------------------------------------------------------------
DATASET_ID = "landsat_c2_l2_st"
DATASET_VERSION = "C02_T1_L2_ST"
PROVIDER = "USGS/NASA (Landsat C2 L2)"

# Per-mission collection + ST band + a human sensor label.
MISSIONS = (
    ("LANDSAT/LC09/C02/T1_L2", "ST_B10", "LANDSAT_9_TIRS"),
    ("LANDSAT/LC08/C02/T1_L2", "ST_B10", "LANDSAT_8_TIRS"),
    ("LANDSAT/LE07/C02/T1_L2", "ST_B6",  "LANDSAT_7_ETM"),
)

# JRC Global Surface Water: a pixel is reservoir "water" if its long-term
# occurrence >= this percent (permanent/semi-permanent water surface). The same
# JRC/GSW reference the observatory's surface-area product uses.
GSW_OCCURRENCE_MIN = 50.0
GSW_ASSET = "JRC/GSW1_4/GlobalSurfaceWater"

# QA_PIXEL (Collection-2 Level-2) bit positions to screen as NOT clear.
# bit1 dilated cloud, bit2 cirrus, bit3 cloud, bit4 cloud shadow.
QA_BITS_NOT_CLEAR = (1, 2, 3, 4)

# Native scale of the ST band (~30 m for the resampled C2 L2 product).
ST_SCALE_M = 30
SPATIAL_AGG_METHOD = (
    "reduceRegion mean/median(p50)/stdDev over JRC-GSW-occurrence>="
    f"{int(GSW_OCCURRENCE_MIN)}%-water AND QA_PIXEL-clear pixels within the "
    "reservoir AOI; valid_water_fraction = valid-water-clear / GSW-water pixels")

# Landsat is a sun-synchronous DESCENDING (mid-morning, ~10:00-10:30 local)
# mission -> the ST retrieval is a DAYTIME overpass. Retained explicitly (a future
# night-capable sensor would populate OVERPASS_NIGHT).
LANDSAT_OVERPASS = OVERPASS_DAY


def _getinfo_retry(obj, *, attempts: int = 5, base_delay: float = 8.0):
    """getInfo() with backoff on transient GEE rate limits (429/concurrency).

    The GEE ``value:compute`` endpoint returns a transient 429 "Too many concurrent
    aggregations" under load; the observatory build convention is to run GEE steps
    sequentially WITH RETRY. This retries only transient errors (rate limit /
    concurrency / timeout) with exponential backoff; a genuine error re-raises.
    """
    import time
    last = None
    for i in range(attempts):
        try:
            return obj.getInfo()
        except Exception as e:      # noqa: BLE001 -- inspect the message, re-raise non-transient
            msg = str(e).lower()
            transient = ("too many" in msg or "concurrent" in msg
                         or "rate limit" in msg or "429" in msg
                         or "timed out" in msg or "timeout" in msg
                         or "quota" in msg)
            if not transient or i == attempts - 1:
                raise
            last = e
            time.sleep(base_delay * (2 ** i))
    raise last            # pragma: no cover


@dataclass
class LandsatWSTProvider(WSTProvider):
    """Landsat C2 L2 Surface Temperature WST provider over a reservoir AOI (GEE)."""
    dataset_id: str = DATASET_ID
    dataset_version: str = DATASET_VERSION
    provider: str = PROVIDER
    source_class: str = SOURCE_CLASS
    gsw_occurrence_min: float = GSW_OCCURRENCE_MIN
    _ee: object | None = field(default=None, repr=False)

    # -- collection endpoints (VERIFIED from the collections) ----------------
    def endpoint_bounds(self, count: bool = False) -> tuple[str, str, int]:
        """VERIFIED (first_month, last_month, n_images) across all Landsat missions.

        Reads the actual temporal extent FROM THE COLLECTIONS (never 'now'):
        earliest first month across missions, latest last month. The first/last
        ``system:time_start`` are read cheaply via a sort; the full image COUNT is
        expensive on the multi-million-image Landsat archives, so it is OPT-IN
        (``count=True``) and otherwise reported as -1 (unknown, not fabricated). The
        endpoint span itself does not need the count.
        """
        ee = self._init()
        firsts, lasts, n_total = [], [], 0
        counted = False
        for cid, _band, _sensor in MISSIONS:
            col = ee.ImageCollection(cid)
            # cheap min/max of system:time_start over the metadata (reduceColumns) --
            # far cheaper than a full sort over the multi-million-image archive.
            mm = col.reduceColumns(
                ee.Reducer.minMax(), ["system:time_start"]).getInfo()
            f, l = mm.get("min"), mm.get("max")
            if f is None or l is None:        # empty collection -> skip
                continue
            firsts.append(f)
            lasts.append(l)
            if count:
                n_total += int(col.size().getInfo())
                counted = True
        if not firsts:
            return ("", "", 0)
        first = month_key(datetime.fromtimestamp(min(firsts) / 1000.0, tz=timezone.utc))
        last = month_key(datetime.fromtimestamp(max(lasts) / 1000.0, tz=timezone.utc))
        return first, last, (n_total if counted else -1)

    # -- water + cloud masking, per-scene reduction (GEE) --------------------
    def _water_mask(self, ee, aoi):
        """JRC/GSW occurrence>=threshold within the AOI (reservoir water surface)."""
        occ = ee.Image(GSW_ASSET).select("occurrence")
        return occ.gte(self.gsw_occurrence_min).clip(aoi).rename("water")

    def _clear_mask(self, ee, img):
        """QA_PIXEL clear mask: no cloud / dilated-cloud / cirrus / cloud-shadow."""
        qa = img.select("QA_PIXEL")
        clear = ee.Image.constant(1)
        for bit in QA_BITS_NOT_CLEAR:
            clear = clear.And(qa.bitwiseAnd(1 << bit).eq(0))
        return clear.rename("clear")

    def observe_reservoir(self, reservoir_id: str, bbox, start: str, end: str
                          ) -> list[WSTObservation]:
        """Per-overpass reservoir-water WST observations over [start,end] (GEE).

        ``bbox`` is (lon_min, lat_min, lon_max, lat_max). For every Landsat scene
        (all missions) intersecting the AOI in the window, mask to valid-water AND
        clear pixels, convert ST DN->degC, and reduce to mean/median/std +
        counts + valid_water_fraction, retaining acquisition time + day/night.
        Scenes with no valid-water-clear pixel yield NO row (no fabrication).
        """
        ee = self._init()
        aoi = ee.Geometry.Rectangle(list(bbox), proj="EPSG:4326", geodesic=False)
        water = self._water_mask(ee, aoi)
        # denominator: reservoir GSW-water pixel count within the AOI (fixed across
        # scenes so valid_water_fraction is comparable). Counted once.
        n_water = _getinfo_retry(ee.Number(
            water.selfMask().reduceRegion(
                reducer=ee.Reducer.count(), geometry=aoi, scale=ST_SCALE_M,
                maxPixels=int(1e10), bestEffort=True).get("water")))
        n_water = int(n_water or 0)

        obs: list[WSTObservation] = []
        if n_water <= 0:
            return obs

        start_d = f"{start}-01"
        end_d = month_exclusive_end(end)

        for cid, band, sensor in MISSIONS:
            col = (ee.ImageCollection(cid)
                   .filterBounds(aoi)
                   .filterDate(start_d, end_d)
                   .sort("system:time_start"))

            def reduce_scene(img):
                img = ee.Image(img)
                clear = self._clear_mask(ee, img)
                # ST DN -> degC (scale/offset -> Kelvin -> Celsius), masked to
                # valid-water AND clear.
                st_c = (img.select(band).multiply(LANDSAT_ST_SCALE)
                        .add(LANDSAT_ST_OFFSET).subtract(273.15)
                        .updateMask(water).updateMask(clear).rename("wst_c"))
                stats = st_c.reduceRegion(
                    reducer=(ee.Reducer.mean()
                             .combine(ee.Reducer.median(), "", True)
                             .combine(ee.Reducer.stdDev(), "", True)
                             .combine(ee.Reducer.count(), "", True)),
                    geometry=aoi, scale=ST_SCALE_M, maxPixels=int(1e10),
                    bestEffort=True)
                # clear-water pixel count (water AND clear, temp-independent) for
                # the cloud_fraction complement.
                n_clear_water = water.And(clear).selfMask().reduceRegion(
                    reducer=ee.Reducer.count(), geometry=aoi, scale=ST_SCALE_M,
                    maxPixels=int(1e10), bestEffort=True).get("water")
                return ee.Feature(None, {
                    "t": img.get("system:time_start"),
                    "scene_id": img.get("system:index"),
                    "wst_mean_c": stats.get("wst_c_mean"),
                    "wst_median_c": stats.get("wst_c_median"),
                    "wst_std_c": stats.get("wst_c_stdDev"),
                    "n_valid": stats.get("wst_c_count"),
                    "n_clear_water": n_clear_water,
                })

            # SCENE-AT-A-TIME reduction (one aggregation per getInfo) to stay under
            # the GEE per-project concurrency quota ("Too many concurrent
            # aggregations" 429 that a single col.map(reduceRegion).getInfo trips by
            # firing one aggregation per image at once). The image list is fetched
            # once; each scene is reduced individually with backoff-retry. Slower but
            # robust; the per-scene math is identical.
            img_list = col.toList(col.size())
            n_scenes = int(_getinfo_retry(col.size()))
            feats = []
            for i in range(n_scenes):
                feat = _getinfo_retry(reduce_scene(ee.Image(img_list.get(i))))
                feats.append(feat)
            for f in feats:
                p = f["properties"]
                n_valid = int(p.get("n_valid") or 0)
                mean_c = p.get("wst_mean_c")
                if n_valid <= 0 or mean_c is None:
                    continue                     # scene ABSENT over water (no row)
                dt = datetime.fromtimestamp(p["t"] / 1000.0, tz=timezone.utc)
                acq = dt.strftime("%Y-%m-%dT%H:%M:%SZ")
                mo = month_key(dt)
                n_clear_water = int(p.get("n_clear_water") or 0)
                vwf = min(1.0, n_valid / n_water)
                cloud_frac = max(0.0, 1.0 - min(1.0, n_clear_water / n_water))
                flag = quality_flag_for(vwf, self.min_water_fraction)
                std = p.get("wst_std_c")
                obs.append(WSTObservation(
                    reservoir_id=reservoir_id, sensor=sensor,
                    product_id=self.dataset_id, product_version=self.dataset_version,
                    acquisition_time=acq, overpass=LANDSAT_OVERPASS,
                    valid_water_fraction=float(vwf), cloud_fraction=float(cloud_frac),
                    quality_flags=flag, spatial_aggregation_method=SPATIAL_AGG_METHOD,
                    wst_mean_c=float(mean_c),
                    wst_median_c=float(p.get("wst_median_c") if p.get("wst_median_c")
                                       is not None else mean_c),
                    wst_std_c=float(std if std is not None else 0.0),
                    n_valid_pixels=n_valid, provider=self.provider,
                    scene_id=str(p.get("scene_id") or ""),
                    observation_uncertainty_c=None, month=mo))
        obs.sort(key=lambda o: (o.acquisition_time, o.sensor))
        return obs
