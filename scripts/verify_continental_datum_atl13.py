"""Independent EGM2008 datum verification of continental DAHITI lakes via ICESat-2 ATL13.

Read-only. Answers one question per lake: are a continental basin's DAHITI altimetry
levels in the EGM2008 geoid frame (so NO datum correction is warranted), or is there a
real systematic offset? It cross-checks DAHITI against ICESat-2 ATL13 v007 ``ht_ortho``
(EGM2008 mean-tide orthometric heights) -- an independent geoid-frame source.

For each lake: search ATL13 granules intersecting the asset bbox (earthaccess / NASA
Earthdata, ``~/.netrc``), download ADAPTIVELY in chunks until enough QC-passing water
points accumulate (cheap for big lakes -- one chunk gives thousands; best-effort for
small reservoirs, up to a cap), read ``ht_ortho`` gated exactly as the production
ingester (core/ingestion/atl13.py: finite, |ht|<9000, ``stdev_water_surf`` < 0.5 m,
inside bbox), GROUP BY ``atl13refid`` to discover the dominant water body (the lake
dominates its bbox, so no refid need be known in advance), and compare the lake-median
``ht_ortho`` to the DAHITI record. Agreement within ~1 m == DAHITI is geoid-referenced.

Verdicts: ``geoid_verified`` (|diff|<1 m, clean), ``investigate`` (|diff|>=1 m -- a real
offset OR, for a narrow dammed reservoir, an ATL13 refid/mask pool-vs-river mix),
``insufficient_coverage`` (< MIN_POINTS ATL13 water points -- small/absent from mask).

Nothing is written to any database. See docs/reports/continental_datum_atl13_2026-11.md.

Usage:
  python scripts/verify_continental_datum_atl13.py --all            # every continental DAHITI lake
  python scripts/verify_continental_datum_atl13.py --basin congo    # one basin (repeatable)
  python scripts/verify_continental_datum_atl13.py TUMBA BANGWEULU  # explicit assets
  python scripts/verify_continental_datum_atl13.py --all --out results.json
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))                 # run as `python scripts/…` from anywhere

from core.ingestion.atl13 import BEAMS, STDEV_MAX_M

# The continental Hapi basins (NOT the Nile deployment). Each has its own DB +
# registry; DAHITI assimilation stations are enumerated from the DB.
CONTINENTAL = {
    "congo": "config/reservoirs_congo.yaml", "zambezi": "config/reservoirs_zambezi.yaml",
    "volta": "config/reservoirs_volta.yaml", "niger": "config/reservoirs_niger.yaml",
    "senegal": "config/reservoirs_senegal.yaml", "orange": "config/reservoirs_orange.yaml",
    "chad": "config/reservoirs_chad.yaml", "rift": "config/reservoirs_rift.yaml",
    "limpopo": "config/reservoirs_limpopo.yaml",
}
# (db, registry) per deployment. The Nile uses the authoritative observatory DB +
# reservoirs.yaml; each continental basin its own inwo_<basin>.sqlite. --all means
# the continental fleet; pass `--basin nile` for the Nile deployment.
DB_REGISTRY = {"nile": ("data/inwo_observatory.sqlite", "reservoirs.yaml"),
               "rufiji": ("data/inwo_rufiji.sqlite", "config/reservoirs_rufiji.yaml")}
DB_REGISTRY.update({b: (f"data/inwo_{b}.sqlite", regf) for b, regf in CONTINENTAL.items()})
START, END = "2023-06-01", "2026-09-01"
TARGET_POINTS = 120       # stop fetching once the dominant refid has this many points
CHUNK = 4                 # granules per download batch
MAX_GRANULES = 14         # per-lake download cap (bounds cost for small/absent lakes)
MIN_POINTS = 40           # below this -> insufficient_coverage (no verdict forced)

# A few bbox's dominant-by-count ATL13 refid is NOT the lake pool (a neighbouring
# water body outscores it). Pin the correct refid for those, fingerprinted against
# DAHITI (see docs/reports/continental_datum_atl13_2026-11.md).
REFID_OVERRIDE = {"VAALKOP": 2510183160}  # point-count picks 2410016336 @1007 m (wrong body)


def _retry(fn, what: str, tries: int = 5, delay: float = 8):
    """Retry a flaky network call (NASA Earthdata read-timeouts are common)."""
    last = None
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 -- transient network
            last = e
            print(f"    [{what}] attempt {i+1}/{tries} failed: {type(e).__name__}; "
                  f"retry in {delay:.0f}s", flush=True)
            time.sleep(delay)
    raise last


def enumerate_lakes(basins: list[str]) -> list[dict]:
    """Every DAHITI assimilation lake in the given continental basins."""
    out = []
    for basin in basins:
        db_name, regf = DB_REGISTRY[basin]
        db = ROOT / db_name
        if not db.exists():
            continue
        reg = yaml.safe_load((ROOT / regf).read_text())["reservoirs"]
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True); con.row_factory = sqlite3.Row
        try:
            for r in con.execute("SELECT id, reservoir_id FROM insitu_stations "
                                 "WHERE provider='DAHITI' AND fusion_role='assimilation'"):
                aid = r["reservoir_id"]; bb = reg.get(aid, {}).get("bbox")
                if not bb or len(bb) != 4:
                    continue
                m = re.search(r"_(\d+)$", r["id"]); tid = int(m.group(1)) if m else None
                # DAHITI reference = median of THIS DAHITI station's readings over
                # the SAME epoch ATL13 samples (START..END). Filter by station_id,
                # not reservoir_id: a multi-source lake (Nasser/Tana/Victoria fuse
                # C3S/Hydroweb/SWOT too) would otherwise mix frames. Comparing
                # against the all-time average would conflate a reservoir's level
                # change with a datum offset; fall back to all-time only if no
                # reading lands in the ATL13 epoch.
                win = [x[0] for x in con.execute(
                    "SELECT level_m FROM altimetry_readings WHERE station_id=? "
                    "AND date>=? AND date<=?", (r["id"], START, END))]
                if win:
                    dref, dbasis = round(statistics.median(win), 2), "window_median"
                else:
                    av = con.execute("SELECT AVG(level_m) FROM altimetry_readings "
                                     "WHERE station_id=?", (r["id"],)).fetchone()[0]
                    dref, dbasis = (round(av, 2) if av is not None else None), "all_time_avg"
                out.append({"basin": basin, "asset": aid, "tid": tid,
                            "bbox": [float(x) for x in bb],
                            "dahiti_m": dref, "dahiti_basis": dbasis})
        finally:
            con.close()
    return out


def _read_points(h5_path: Path, bbox):
    import h5py
    w, s, e, n = bbox
    hts, refs = [], []
    try:
        with h5py.File(h5_path, "r") as h:
            for beam in BEAMS:
                if beam not in h:
                    continue
                g = h[beam]
                try:
                    lat = g["segment_lat"][:]; lon = g["segment_lon"][:]
                    ht = g["ht_ortho"][:]; std = g["stdev_water_surf"][:]
                    ref = g["atl13refid"][:]
                except KeyError:
                    continue
                ok = (np.isfinite(ht) & (np.abs(ht) < 9000) & np.isfinite(std)
                      & (std >= 0) & (std < STDEV_MAX_M)
                      & (lon >= w) & (lon <= e) & (lat >= s) & (lat <= n))
                if ok.any():
                    hts.append(ht[ok]); refs.append(ref[ok])
    except Exception as ex:
        print(f"      (read error {h5_path.name}: {str(ex)[:50]})")
    if hts:
        return np.concatenate(hts), np.concatenate(refs)
    return np.array([]), np.array([])


def verify(lake: dict, workdir: Path) -> dict:
    import earthaccess
    aid = lake["asset"]; bbox = lake["bbox"]; dahiti = lake["dahiti_m"]
    print(f"\n===== {lake['basin']}/{aid}  bbox={bbox}  DAHITI~{dahiti} m =====", flush=True)
    res = _retry(lambda: earthaccess.search_data(
        short_name="ATL13", version="007",
        bounding_box=tuple(bbox), temporal=(START, END)), f"search {aid}")
    print(f"  granules intersecting bbox: {len(res)}", flush=True)
    rec = {**lake, "n_granules_intersect": len(res)}
    if not res:
        print("  -> insufficient_coverage (no granules)")
        return {**rec, "verdict": "insufficient_coverage", "n_atl13": 0}
    ld = workdir / aid; ld.mkdir(parents=True, exist_ok=True)
    allht, allref = [], []
    used = 0
    for i in range(0, min(len(res), MAX_GRANULES), CHUNK):
        batch = res[i:i + CHUNK]
        files = _retry(lambda: earthaccess.download(batch, str(ld)),
                       f"download {aid}", tries=3, delay=6)
        used += len(batch)
        for f in files:
            if str(f).endswith(".h5"):
                ht, ref = _read_points(Path(f), bbox)
                if ht.size:
                    allht.append(ht); allref.append(ref)
        if allht:
            ref_all = np.concatenate(allref)
            _, counts = np.unique(ref_all, return_counts=True)
            if counts.max() >= TARGET_POINTS:
                break
    if not allht:
        print(f"  -> insufficient_coverage (0 water points, {used} granules read)")
        return {**rec, "verdict": "insufficient_coverage", "n_atl13": 0, "n_granules_used": used}
    ht = np.concatenate(allht); ref = np.concatenate(allref)
    uniq, counts = np.unique(ref, return_counts=True)
    order = np.argsort(counts)[::-1]
    tops = [{"refid": int(uniq[i]), "n": int(counts[i]), "median_m": round(float(np.median(ht[ref == uniq[i]])), 2)}
            for i in order[:4]]
    ov = REFID_OVERRIDE.get(aid)
    dom = ov if (ov is not None and ov in uniq) else uniq[order[0]]
    m = ref == dom
    n = int(m.sum())
    if n < MIN_POINTS:
        print(f"  -> insufficient_coverage (dominant refid only {n} pts)")
        return {**rec, "verdict": "insufficient_coverage", "n_atl13": n,
                "n_granules_used": used, "refids": tops}
    med = round(float(np.median(ht[m])), 2)
    diff = round(med - dahiti, 2) if dahiti is not None else None
    verdict = "geoid_verified" if (diff is not None and abs(diff) < 1.0) else "investigate"
    print(f"  refids: " + "; ".join(f"{t['refid']}(n={t['n']},{t['median_m']}m)" for t in tops))
    print(f"  -> ATL13 {med} vs DAHITI {dahiti} = {diff:+} m  [{verdict}]  (n={n}, {used} granules)", flush=True)
    return {**rec, "verdict": verdict, "atl13_m": med, "diff_m": diff,
            "n_atl13": n, "n_granules_used": used, "refid": int(dom), "refids": tops}


def main() -> None:
    import earthaccess
    ap = argparse.ArgumentParser()
    ap.add_argument("assets", nargs="*", help="explicit asset ids (default: --all)")
    ap.add_argument("--all", action="store_true", help="every continental DAHITI lake")
    ap.add_argument("--basin", action="append", default=[], help="limit to basin(s)")
    ap.add_argument("--out", default=None, help="write results JSON here")
    args = ap.parse_args()

    basins = args.basin or list(CONTINENTAL)
    lakes = enumerate_lakes(basins)
    if args.assets:
        want = {a.upper() for a in args.assets}
        lakes = [l for l in lakes if l["asset"] in want]
    elif not args.all and not args.basin:
        ap.error("pass --all, --basin NAME, or explicit asset ids")
    print(f"verifying {len(lakes)} continental DAHITI lake(s) vs ICESat-2 ATL13 EGM2008\n")

    _retry(lambda: earthaccess.login(strategy="netrc"), "earthdata login", tries=6, delay=10)
    results = []
    with tempfile.TemporaryDirectory(prefix="atl13_verify_") as tmp:
        for lk in lakes:
            try:
                results.append(verify(lk, Path(tmp)))
            except Exception as ex:
                print(f"  ERROR {lk['asset']}: {str(ex)[:100]}")
                results.append({**lk, "verdict": "error", "error": str(ex)[:200]})

    print("\n=== SUMMARY (diff = ATL13 EGM2008 - DAHITI) ===")
    for v in ("geoid_verified", "investigate", "insufficient_coverage", "error"):
        grp = [r for r in results if r.get("verdict") == v]
        if not grp:
            continue
        print(f"\n[{v}]  ({len(grp)})")
        for r in sorted(grp, key=lambda x: x.get("diff_m") if x.get("diff_m") is not None else 999):
            d = r.get("diff_m"); a = r.get("atl13_m")
            extra = f"ATL13 {a} vs DAHITI {r['dahiti_m']} = {d:+} m (n={r.get('n_atl13')})" if d is not None else \
                    f"n_atl13={r.get('n_atl13')}, granules_intersect={r.get('n_granules_intersect')}"
            print(f"  {r['basin']:8s} {r['asset']:18s} {extra}")
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))
        print(f"\nresults -> {args.out}")


if __name__ == "__main__":
    main()
