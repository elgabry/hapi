"""FastAPI router: Alarms / Action Center.

Evaluates the latest REAL observed state against operating thresholds from
reservoirs.yaml and returns hydraulic + water-quality alarms. A local-bloom
alert carries the centroid of the observed high-intensity, sediment-screened
Sentinel-2 pixels so the GIS view can highlight the reported area.
"""
from __future__ import annotations

import os
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional

import yaml
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/v1", tags=["alarms"])
DB_PATH = Path(os.getenv("INWO_DB", Path(__file__).resolve().parents[2] / "data" / "inwo_observatory.sqlite"))
YAML_PATH = Path(os.getenv("INWO_RESERVOIRS", str(Path(__file__).resolve().parents[2] / "reservoirs.yaml")))


class AlarmLocation(BaseModel):
    """Satellite-derived local-anomaly map focus (EPSG:4326)."""

    longitude: float
    latitude: float
    label: str = "Satellite local-anomaly focus"
    rank: int = 1
    local_score: Optional[float] = None
    area_km2: Optional[float] = None


class Alarm(BaseModel):
    asset_id: str
    asset_name: str
    category: str          # hydraulic | water_quality
    severity: str          # critical | warning | info | ok
    code: str
    message: str
    value: str
    observed_at: str
    location: Optional[AlarmLocation] = None
    locations: list[AlarmLocation] = Field(default_factory=list)


class AlarmResponse(BaseModel):
    generated_at: str
    counts: dict
    alarms: list[Alarm]


def _conn():
    if not DB_PATH.exists():
        raise HTTPException(503, "observatory DB not built")
    c = sqlite3.connect(DB_PATH); c.row_factory = sqlite3.Row
    return c


def _pct(vals, p):
    """Linear-interpolated percentile of a list (no numpy dependency)."""
    s = sorted(vals)
    if not s:
        return float("nan")
    k = (len(s) - 1) * p / 100.0
    f = int(k)
    if f + 1 >= len(s):
        return s[-1]
    return s[f] + (s[f + 1] - s[f]) * (k - f)


def _evaluate(rid, meta, c):
    out = []
    name = meta.get("display_name", rid)
    h = meta.get("hypsometry") or {}
    cap = h.get("gross_capacity_km3"); fsl = h.get("fsl_m")
    k = c.execute("SELECT * FROM reservoir_kinematics WHERE asset_id=? ORDER BY timestamp DESC LIMIT 1", [rid]).fetchone()
    if k:
        pf, elev, ts = k["percent_filled"], k["fused_elevation_masl"], k["timestamp"][:10]
        def A(cat, sev, code, msg, val): out.append(Alarm(asset_id=rid, asset_name=name, category=cat,
            severity=sev, code=code, message=msg, value=val, observed_at=ts))
        # --- hydraulic (operating levels) ---
        # A waterbody is a dammed RESERVOIR (Full Supply Level, spillway -> "spill"
        # rules) or a NATURAL LAKE/wetland (no dam; high/low *stand* relative to its
        # own observed range -> shoreline-flood / drought, never "spill"). Default is
        # reservoir, so untagged assets keep the operating-level rules.
        wclass = (meta.get("waterbody_class") or "reservoir").strip().lower()
        if wclass in ("natural_lake", "lake", "wetland"):
            hist = [r[0] for r in c.execute(
                "SELECT fused_elevation_masl FROM reservoir_kinematics "
                "WHERE asset_id=? AND fused_elevation_masl IS NOT NULL", [rid])]
            if len(hist) >= 24:
                p5, p95, lo, hi = _pct(hist, 5), _pct(hist, 95), min(hist), max(hist)
                if elev >= hi:
                    A("hydraulic", "warning", "RECORD_HIGH_STAND",
                      "At the highest lake level in the observed record — shoreline-flood risk",
                      f"{elev:.2f} m (record high; p95 {p95:.2f} m)")
                elif elev >= p95:
                    A("hydraulic", "warning", "HIGH_STAND",
                      "High lake stand (top 5% of the observed record) — elevated shoreline-flood risk",
                      f"{elev:.2f} m (≥ p95 {p95:.2f} m)")
                if elev <= p5:
                    A("hydraulic", "warning", "LOW_STAND",
                      "Low lake stand (bottom 5% of the observed record) — drought / low water",
                      f"{elev:.2f} m (≤ p5 {p5:.2f} m)")
        else:
            if fsl and elev >= fsl:
                A("hydraulic", "critical", "ABOVE_FSL", "Water level at/above Full Supply Level — spill / flood-control action",
                  f"{elev:.1f} m ≥ FSL {fsl:.0f} m")
            elif pf >= 98:
                A("hydraulic", "critical", "NEAR_FULL", "At/near full supply — spill risk", f"{pf:.0f}% full")
            elif pf >= 92:
                A("hydraulic", "warning", "HIGH_STAGE", "High stage — approaching full supply", f"{pf:.0f}% full")
            if pf <= 12:
                A("hydraulic", "critical", "NEAR_DEAD", "Approaching dead storage — supply risk", f"{pf:.0f}% full")
            elif pf <= 25:
                A("hydraulic", "warning", "LOW_STAGE", "Low stage", f"{pf:.0f}% full")
        # Rapid observed monthly volume change vs capacity.  Do not display an
        # equivalent m3/s rate: satellite storage differences do not identify a
        # measured release or inflow.
        previous = c.execute(
            "SELECT calculated_volume_km3 FROM reservoir_kinematics "
            "WHERE asset_id=? AND timestamp<? ORDER BY timestamp DESC LIMIT 1",
            [rid, k["timestamp"]],
        ).fetchone()
        if previous and cap:
            dV = k["calculated_volume_km3"] - previous["calculated_volume_km3"]
            if abs(dV) / cap >= 0.10:
                d = "drawdown" if dV < 0 else "filling"
                A("hydraulic", "warning", "RAPID_" + d.upper(),
                  f"Rapid {d} — {abs(dV)/cap*100:.0f}% of capacity in the last month",
                  f"{dV:+.2f} km³ since the previous monthly observation")
        if not out or all(a.category != "hydraulic" for a in out):
            if wclass in ("natural_lake", "lake", "wetland"):
                A("hydraulic", "ok", "NOMINAL", "Within normal lake-level range", f"{elev:.2f} m")
            else:
                A("hydraulic", "ok", "NOMINAL", "Within normal operating band", f"{pf:.0f}% full")

    # --- water quality ---
    wq = c.execute("SELECT date, turbid_frac, bloom_scr_frac, bloom_frac, "
                   "hotspot_area_km2, hotspot_lon, hotspot_lat FROM water_quality "
                   "WHERE reservoir_id=? ORDER BY date DESC LIMIT 1", [rid]).fetchone()
    if wq:
        ts = wq["date"][:10]
        def W(sev, code, msg, val, locations=None):
            locations = locations or []
            out.append(Alarm(asset_id=rid, asset_name=name, category="water_quality",
                       severity=sev, code=code, message=msg, value=val,
                       observed_at=ts, location=locations[0] if locations else None,
                       locations=locations))
        got = False
        if wq["turbid_frac"] is not None and wq["turbid_frac"] >= 0.6:
            W("warning", "HIGH_TURBIDITY", "High turbidity — water largely sediment-laden",
              f"{wq['turbid_frac']*100:.0f}% of surface turbid"); got = True
        if wq["bloom_scr_frac"] is not None and wq["bloom_scr_frac"] >= 0.05:
            W("warning", "CONFIRMED_BLOOM", "Confirmed algal-bloom signal (survives turbidity screen)",
              f"screened bloom {wq['bloom_scr_frac']*100:.0f}%"); got = True
        elif wq["bloom_frac"] is not None and wq["bloom_frac"] >= 0.15:
            W("info", "SEDIMENT_FALSE_POSITIVE", "Raw NDCI bloom is suspended sediment (removed by screen) — no confirmed algae",
              f"raw {wq['bloom_frac']*100:.0f}% → screened {(wq['bloom_scr_frac'] or 0)*100:.0f}%"); got = True
        local_floor = (meta.get("quality") or {}).get("local_hotspot_alert_area_km2")
        local_area = wq["hotspot_area_km2"]
        if local_floor is not None and local_area is not None and local_area >= local_floor:
            locations = []
            try:
                clusters = c.execute(
                    """SELECT hotspot_rank, longitude, latitude, local_score, area_km2
                       FROM water_quality_hotspot WHERE reservoir_id=? AND date=?
                       ORDER BY hotspot_rank""", [rid, wq["date"]]
                ).fetchall()
            except sqlite3.OperationalError:  # deployment has not yet applied schema v3
                clusters = []
            for cluster in clusters:
                locations.append(AlarmLocation(
                    longitude=cluster["longitude"], latitude=cluster["latitude"],
                    rank=cluster["hotspot_rank"], local_score=cluster["local_score"],
                    area_km2=cluster["area_km2"],
                    label=f"Satellite local-anomaly #{cluster['hotspot_rank']}",
                ))
            if not locations and wq["hotspot_lon"] is not None and wq["hotspot_lat"] is not None:
                locations.append(AlarmLocation(longitude=wq["hotspot_lon"], latitude=wq["hotspot_lat"]))
            W("warning", "LOCAL_BLOOM_HOTSPOT",
              "Localized high-intensity bloom signal (sediment-screened)"
              + (f" — {len(locations)} local area{'s' if len(locations) != 1 else ''} highlighted"
                 if locations else " — location pending a refreshed scan"),
              f"{local_area:.3f} km² hotspot (alert floor {local_floor:.1f} km²)", locations)
            got = True
        if not got:
            W("ok", "WQ_NOMINAL", "No turbidity/bloom alarm", "nominal")
    return out


@router.get("/alarms", response_model=AlarmResponse)
def get_alarms():
    cfg = yaml.safe_load(YAML_PATH.read_text())["reservoirs"]
    c = _conn()
    alarms = []
    for rid, meta in cfg.items():
        alarms += _evaluate(rid, meta, c)
    c.close()
    rank = {"critical": 0, "warning": 1, "info": 2, "ok": 3}
    alarms.sort(key=lambda a: (rank[a.severity], a.asset_id))
    counts = {s: sum(1 for a in alarms if a.severity == s) for s in rank}
    return AlarmResponse(generated_at=datetime.utcnow().isoformat() + "Z", counts=counts, alarms=alarms)
