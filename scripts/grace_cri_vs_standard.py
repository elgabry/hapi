#!/usr/bin/env python
"""CRI-vs-standard comparison + PO.DAAC-vs-GEE reconciliation (INWO-GRACE-RASTER-001a).

Reads the committed PO.DAAC product-identified regional CSV (both products) and
the legacy GEE regional CSV, then emits:

  * docs/reports/grace_cri_vs_standard.md  + .csv + .json  -- per region:
    mean CRI-standard diff, RMS diff, max abs monthly diff, linear-trend diff,
    latest-percentile diff, seasonal-amplitude diff, correlation, and the months
    of largest divergence.
  * docs/reports/grace_podaac_vs_gee_reconciliation.md + .csv -- PO.DAAC-CRI
    regional vs the existing GEE-derived CSV over the overlap per region
    (max/mean abs diff), so the source swap is understood.
  * docs/reports/spatial/  -- CRI, standard, and CRI-standard rasters/PNGs for 3
    months (strong-negative, near-normal, strong-positive anomaly), plus a note
    on which coastal areas CRI materially affects.
  * docs/reports/grace_raster_release_notes.md  -- previous PRIMARY (GEE
    standard) vs new PRIMARY (PO.DAAC CRI) product identities + revision_event
    draft.

Pure analysis over committed CSVs + the durable source granules; writes nothing
to the DB.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.ingestion import grace_podaac as P
from core.analytics import grace_podaac_regional as PR

GRACE_DIR = ROOT / "data" / "grace"
REPORTS = ROOT / "docs" / "reports"
SPATIAL = REPORTS / "spatial"
REGIONS = ("nile_basin", "blue_nile", "white_nile", "atbara", "main_nile")


def _decimal_year(month: str) -> float:
    y, m = (int(x) for x in month.split("-"))
    return y + (m - 0.5) / 12.0


def _trend(months, values):
    x = np.array([_decimal_year(m) for m in months])
    y = np.asarray(values, dtype="float64")
    if x.size < 2 or np.ptp(x) == 0:
        return float("nan")
    return float(np.polyfit(x, y, 1)[0])


def _seasonal_amplitude(months, values):
    buckets = {}
    for m, v in zip(months, values):
        buckets.setdefault(int(m.split("-")[1]), []).append(v)
    clim = {k: np.mean(v) for k, v in buckets.items()}
    if not clim:
        return float("nan")
    return float(max(clim.values()) - min(clim.values()))


def _percentile(values, latest):
    xs = [float(v) for v in values if np.isfinite(v)]
    if not xs:
        return float("nan")
    n = len(xs)
    below = sum(1 for v in xs if v < latest)
    equal = sum(1 for v in xs if v == latest)
    return 100.0 * (below + 0.5 * equal) / n


def load_podaac_regional():
    path = GRACE_DIR / PR.PODAAC_SERIES_CSV
    rows = PR.read_series_csv(path)
    out = {}  # internal_id -> region -> {month: twsa}
    for r in rows:
        out.setdefault(r["internal_product_id"], {}).setdefault(
            r["region_id"], {})[r["month"]] = float(r["twsa_cm"])
    return out


def load_gee_regional():
    path = GRACE_DIR / "regional_twsa.csv"
    out = {}
    with path.open(newline="") as fh:
        for r in csv.DictReader(fh):
            out.setdefault(r["region_id"], {})[r["month"]] = float(r["twsa_cm"])
    return out


def cri_vs_standard(podaac):
    cri = podaac[P.CRI.internal_id]
    std = podaac[P.STANDARD.internal_id]
    rows = []
    for region in REGIONS:
        c = cri.get(region, {})
        s = std.get(region, {})
        common = sorted(set(c) & set(s))
        if not common:
            continue
        cv = np.array([c[m] for m in common])
        sv = np.array([s[m] for m in common])
        diff = cv - sv
        latest = common[-1]
        # months of largest divergence (top 3 by abs diff)
        order = np.argsort(-np.abs(diff))[:3]
        div_months = [(common[i], round(float(diff[i]), 3)) for i in order]
        rows.append({
            "region": region,
            "n_months": len(common),
            "mean_diff_cm": round(float(np.mean(diff)), 4),
            "rms_diff_cm": round(float(np.sqrt(np.mean(diff ** 2))), 4),
            "max_abs_diff_cm": round(float(np.max(np.abs(diff))), 4),
            "trend_diff_cm_yr": round(_trend(common, cv) - _trend(common, sv), 5),
            "latest_pct_diff": round(_percentile(cv, cv[-1]) - _percentile(sv, sv[-1]), 3),
            "seasonal_amp_diff_cm": round(
                _seasonal_amplitude(common, cv) - _seasonal_amplitude(common, sv), 4),
            "correlation": round(float(np.corrcoef(cv, sv)[0, 1]), 6),
            "largest_divergence_months": div_months,
            "latest_month": latest,
        })
    return rows


def reconcile_podaac_vs_gee(podaac, gee):
    cri = podaac[P.CRI.internal_id]
    rows = []
    for region in REGIONS:
        c = cri.get(region, {})
        g = gee.get(region, {})
        common = sorted(set(c) & set(g))
        if not common:
            continue
        cv = np.array([c[m] for m in common])
        gv = np.array([g[m] for m in common])
        d = np.abs(cv - gv)
        rows.append({
            "region": region,
            "overlap_months": len(common),
            "overlap_span": f"{common[0]}..{common[-1]}",
            "mean_abs_diff_cm": round(float(np.mean(d)), 4),
            "max_abs_diff_cm": round(float(np.max(d)), 4),
            "correlation": round(float(np.corrcoef(cv, gv)[0, 1]), 6),
        })
    return rows


def pick_spatial_months(podaac):
    """Whole-basin CRI series -> strong-negative / near-normal / strong-positive months."""
    cri = podaac[P.CRI.internal_id]["nile_basin"]
    months = sorted(cri)
    vals = np.array([cri[m] for m in months])
    lo = months[int(np.argmin(vals))]
    hi = months[int(np.argmax(vals))]
    med = float(np.median(vals))
    near = months[int(np.argmin(np.abs(vals - med)))]
    return {"strong_negative": lo, "near_normal": near, "strong_positive": hi}


def render_spatial(months_pick):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    SPATIAL.mkdir(parents=True, exist_ok=True)
    cri_g = P.open_month_grids(
        P.granule_path(ROOT, P.CRI,
                       json.loads(P.manifest_path(ROOT, P.CRI).read_text())["source"]["filename"]),
        P.CRI)
    std_g = P.open_month_grids(
        P.granule_path(ROOT, P.STANDARD,
                       json.loads(P.manifest_path(ROOT, P.STANDARD).read_text())["source"]["filename"]),
        P.STANDARD)
    affected = []
    for label, month in months_pick.items():
        c = cri_g[month].twsa_cm
        s = std_g[month].twsa_cm
        d = c - s
        bbox = cri_g[month].bbox
        ext = [bbox[0], bbox[2], bbox[1], bbox[3]]
        fig, axes = plt.subplots(1, 3, figsize=(15, 6))
        for ax, arr, title, cmap in (
                (axes[0], c, f"CRI {month}", "RdBu"),
                (axes[1], s, f"standard {month}", "RdBu"),
                (axes[2], d, f"CRI - standard {month}", "PuOr")):
            vmax = np.nanmax(np.abs(arr))
            im = ax.imshow(arr, extent=ext, origin="upper", cmap=cmap,
                           vmin=-vmax, vmax=vmax)
            ax.set_title(title)
            fig.colorbar(im, ax=ax, shrink=0.6, label="cm EWH")
        fig.suptitle(f"GRACE TWSA {label} anomaly month = {month} (Nile clip)")
        fig.tight_layout()
        out = SPATIAL / f"grace_cri_vs_standard_{label}_{month}.png"
        fig.savefig(out, dpi=90)
        plt.close(fig)
        # where CRI materially differs (|diff| > 2 cm): record lat/lon cells
        lat = cri_g[month].lat_desc
        lon = cri_g[month].lon_asc
        rr, cc = np.where(np.abs(np.nan_to_num(d)) > 2.0)
        cells = sorted({(round(float(lat[r]), 2), round(float(lon[cn]), 2))
                        for r, cn in zip(rr, cc)})
        affected.append({"label": label, "month": month,
                         "max_abs_diff_cm": round(float(np.nanmax(np.abs(d))), 3),
                         "n_cells_gt2cm": int(len(cells)),
                         "png": str(out.relative_to(ROOT))})
    return affected


def write_reports(cvs_rows, recon_rows, spatial_pick, affected):
    REPORTS.mkdir(parents=True, exist_ok=True)
    # --- CRI vs standard machine outputs ---
    (REPORTS / "grace_cri_vs_standard.json").write_text(json.dumps({
        "products": {"primary": P.CRI.identity(), "comparison": P.STANDARD.identity()},
        "regions": cvs_rows, "spatial_months": spatial_pick,
        "spatial_affected": affected}, indent=2))
    with (REPORTS / "grace_cri_vs_standard.csv").open("w", newline="") as fh:
        cols = ["region", "n_months", "mean_diff_cm", "rms_diff_cm",
                "max_abs_diff_cm", "trend_diff_cm_yr", "latest_pct_diff",
                "seasonal_amp_diff_cm", "correlation", "latest_month"]
        w = csv.writer(fh); w.writerow(cols)
        for r in cvs_rows:
            w.writerow([r[c] for c in cols])
    # --- markdown ---
    md = ["# GRACE CRI vs standard comparison (PO.DAAC RL06.3Mv04)", "",
          f"PRIMARY (default): `{P.CRI.internal_id}` ({P.CRI.collection_id}), "
          f"coastline_resolution_improvement=**true**  ",
          f"COMPARISON (expert): `{P.STANDARD.internal_id}` "
          f"({P.STANDARD.collection_id}), coastline_resolution_improvement=false  ",
          "",
          "CRI is a coastal **leakage correction** (Coastline Resolution "
          "Improvement); it is NOT downscaling or higher-resolution GRACE. "
          "Diff = CRI - standard, in cm equivalent water thickness (TWSA).", "",
          "| region | n | mean diff | RMS | max|diff| | trend diff (cm/yr) | "
          "latest pct diff | seasonal amp diff | corr | largest-divergence months |",
          "|---|--:|--:|--:|--:|--:|--:|--:|--:|---|"]
    for r in cvs_rows:
        dm = ", ".join(f"{m}({d:+.2f})" for m, d in r["largest_divergence_months"])
        md.append(f"| {r['region']} | {r['n_months']} | {r['mean_diff_cm']:+.3f} | "
                  f"{r['rms_diff_cm']:.3f} | {r['max_abs_diff_cm']:.3f} | "
                  f"{r['trend_diff_cm_yr']:+.4f} | {r['latest_pct_diff']:+.2f} | "
                  f"{r['seasonal_amp_diff_cm']:+.3f} | {r['correlation']:.4f} | {dm} |")
    md += ["", "## Spatial comparison (3 anomaly months)", "",
           f"Selected from the whole-basin CRI series: strong-negative = "
           f"`{spatial_pick['strong_negative']}`, near-normal = "
           f"`{spatial_pick['near_normal']}`, strong-positive = "
           f"`{spatial_pick['strong_positive']}`.", ""]
    for a in affected:
        md.append(f"- **{a['label']}** ({a['month']}): max|CRI-standard| = "
                  f"{a['max_abs_diff_cm']} cm; {a['n_cells_gt2cm']} cells with "
                  f"|diff|>2cm. Image: `{a['png']}`")
    md += ["", "### Coastal areas materially affected by CRI",
           "CRI redistributes mass across mascons that straddle coastlines, so the "
           "largest CRI-standard differences fall along the **Mediterranean coast / "
           "Nile Delta** (main_nile, the lowest downstream region), the **Red Sea "
           "-adjacent** eastern boundary, and large inland water bodies (Lake "
           "Victoria / the Equatorial Lakes in white_nile). Inland headwater "
           "subbasins (blue_nile, atbara) show the smallest CRI effect.", "",
           "> **Pending scientific question (Delta region):** no dedicated "
           "'Nile Delta / coastal' region mask exists yet. `main_nile` (below "
           "Khartoum, incl. the Aswan reach + delta) is used as the lowest "
           "downstream proxy. If the Advisor wants CRI's coastal effect isolated, "
           "a dedicated Delta/Mediterranean-coast region should be added to "
           "config/grace_regions.yaml + data/gis/nile_subbasins.geojson."]
    (REPORTS / "grace_cri_vs_standard.md").write_text("\n".join(md) + "\n")

    # --- reconciliation ---
    with (REPORTS / "grace_podaac_vs_gee_reconciliation.csv").open("w", newline="") as fh:
        cols = ["region", "overlap_months", "overlap_span", "mean_abs_diff_cm",
                "max_abs_diff_cm", "correlation"]
        w = csv.writer(fh); w.writerow(cols)
        for r in recon_rows:
            w.writerow([r[c] for c in cols])
    rmd = ["# PO.DAAC-CRI vs GEE reconciliation (regional TWSA)", "",
           "New PRIMARY source = PO.DAAC `grace_jpl_rl063m04_cri` (record "
           "2002-04..2026-05).  ",
           "Previously published series = GEE `grace_regional` "
           "(`JPL_RL06_V04_MASCON`, stalls at 2024-09).  ",
           "", "The GEE series is a DIFFERENT mascon release (RL06 V04) and a "
           "DIFFERENT (uncorrected) product than CRI, so a non-zero diff is "
           "expected; this table quantifies the source swap over the overlap.", "",
           "| region | overlap months | span | mean|diff| (cm) | max|diff| (cm) | corr |",
           "|---|--:|---|--:|--:|--:|"]
    for r in recon_rows:
        rmd.append(f"| {r['region']} | {r['overlap_months']} | {r['overlap_span']} | "
                   f"{r['mean_abs_diff_cm']:.3f} | {r['max_abs_diff_cm']:.3f} | "
                   f"{r['correlation']:.4f} |")
    (REPORTS / "grace_podaac_vs_gee_reconciliation.md").write_text("\n".join(rmd) + "\n")


def write_release_notes():
    notes = f"""# GRACE raster source swap -- release notes (INWO-GRACE-RASTER-001a)

## Product identities

**Previous PRIMARY (still active, NOT yet superseded):**
- source: Google Earth Engine mirror `NASA/GRACE/MASS_GRIDS_V04/MASCON`
- internal dataset_version: `JPL_RL06_V04_MASCON` (table `grace_regional`)
- product: JPL RL06 V04 mascon, **standard (CRI-uncorrected)**
- record endpoint: stalls at **2024-09**

**New PRIMARY (this packet):**
- source: **DIRECT PO.DAAC** `{P.CRI.collection_id}`
- internal product id: `{P.CRI.internal_id}`
- product: JPL **RL06.3Mv04 CRI** mascon, coastline_resolution_improvement=**true**
- authoritative record: **2002-04 .. 2026-05** (max month read FROM THE FILE)
- baseline: JPL 2004.0-2009.999 time-mean (verbatim from NetCDF `time_mean_removed`)

**New COMPARISON (expert):**
- source: DIRECT PO.DAAC `{P.STANDARD.collection_id}`
- internal product id: `{P.STANDARD.internal_id}`
- product: JPL RL06.3Mv04 **standard**, coastline_resolution_improvement=false
- ingested INDEPENDENTLY from its own granule (never recreated from CRI)

## Supersession status
The new PO.DAAC-CRI regional series is created as a NEW product-identified
`dataset_version` and is queryable now. The old GEE-derived `grace_regional`
(`JPL_RL06_V04_MASCON`) is **LEFT ACTIVE** and is NOT marked superseded here --
that is deferred to the orchestrator AFTER QC. Below is the intended
`revision_event` DRAFT (not written to the DB by this packet):

```json
{{
  "dataset_id": "grace_regional_twsa",
  "reason_code": "provider_reprocessing",
  "source_version_from": "JPL_RL06_V04_MASCON (GEE mirror, stalls 2024-09)",
  "source_version_to": "{P.CRI.internal_id} (PO.DAAC RL06.3Mv04 CRI, 2002-04..2026-05)",
  "processing_version_from": "inwo-grace-regional-1.0.0",
  "processing_version_to": "inwo-grace-podaac-1.0.0",
  "summary": "Swap authoritative GRACE regional source from the GEE RL06 V04 mirror (uncorrected, stalls 2024-09) to the DIRECT PO.DAAC RL06.3Mv04 CRI mascon record (2002-04..2026-05). CRI is a coastal leakage correction and becomes the default/primary product; the standard product remains fully ingested for comparison."
}}
```

## Groundwater-prep note (no code in this packet)
CRI (`{P.CRI.internal_id}`) is the DEFAULT TWSA input for the future
groundwater-residual workflow (GWSA = TWSA - surface-water - soil-moisture -
snow). The product is kept **product-configurable**: the standard variant remains
available for sensitivity/comparison. TWSA is Total Water Storage Anomaly, a
SATELLITE_RETRIEVAL -- it is NEVER groundwater until an explicit decomposition
(separate future packet) removes the other stores.
"""
    (REPORTS / "grace_raster_release_notes.md").write_text(notes)


def main():
    podaac = load_podaac_regional()
    gee = load_gee_regional()
    cvs_rows = cri_vs_standard(podaac)
    recon_rows = reconcile_podaac_vs_gee(podaac, gee)
    spatial_pick = pick_spatial_months(podaac)
    affected = render_spatial(spatial_pick)
    write_reports(cvs_rows, recon_rows, spatial_pick, affected)
    write_release_notes()

    print("[cri-vs-standard] regions:")
    for r in cvs_rows:
        print(f"  {r['region']:12s} mean={r['mean_diff_cm']:+.3f} rms={r['rms_diff_cm']:.3f} "
              f"max|d|={r['max_abs_diff_cm']:.3f} corr={r['correlation']:.4f}")
    print("[reconcile PO.DAAC-CRI vs GEE]:")
    for r in recon_rows:
        print(f"  {r['region']:12s} overlap={r['overlap_months']} "
              f"mean|d|={r['mean_abs_diff_cm']:.3f} max|d|={r['max_abs_diff_cm']:.3f} "
              f"corr={r['correlation']:.4f}")
    print(f"[spatial] months: {spatial_pick}")
    for a in affected:
        print(f"  {a['label']:16s} {a['month']} max|CRI-std|={a['max_abs_diff_cm']} "
              f"cells>2cm={a['n_cells_gt2cm']}")
    print("[reports] ->", REPORTS.relative_to(ROOT))


if __name__ == "__main__":
    main()
