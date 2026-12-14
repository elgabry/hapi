"""GEOGloWS ECMWF Streamflow v2 monthly discharge -- the first MODEL product.

Roadmap P2 (2026-11): clearly-labelled MODEL river discharge (ERA5-forced
rainfall-runoff + routing on the TDX-Hydro network) enabling the one thing the
observatory cannot observe: the inflow/outflow split. The no-synthetic-data
rule bars fabricated OBSERVATIONS, not provenance-labelled model output --
hence the quarantined MODEL table (schema v16 modeled_discharge_monthly,
CHECK source_class='MODEL') and the binding rules in config/datasets.yaml:
never assimilated, never blended into observation tables, `naturalization`
recorded per reach (a regulated upstream reach is context-only).

VERIFIED live (2026-11-10): REST API https://geoglows.ecmwf.int/api/v2
(CC-BY-4.0, no auth) -- ``getriverid?lat&lon`` snaps to the nearest reach;
``retrospectivemonthly/{reach}`` returns the full monthly series 1940-01 ->
the last complete month (metadata carries gen_date/end_date; regenerated
monthly). Reach selection per asset lives in config/geoglows_reaches.yaml,
resolved by DISCHARGE FINGERPRINT (a wrong point snaps to a dry gully at
~0 m3/s -- verified -- so candidates are accepted only when the mean annual
volume matches the known river).

Monthly volume uses the REAL seconds in each month (never a nominal 30 days).
Trailing TRAILING_PRELIMINARY months are preliminary (the ERA5T-forced tail of
the regenerated retrospective); earlier months final, consolidated in place on
re-ingest. Absent months stay absent.
"""
from __future__ import annotations

from calendar import monthrange
from dataclasses import dataclass

import requests

DATASET_ID = "geoglows_v2_monthly"
DATASET_VERSION = "GEOGLOWS_V2_RETRO"
PROVIDER = "GEOGloWS/ECMWF"
SOURCE_CLASS = "MODEL"
API = "https://geoglows.ecmwf.int/api/v2"
TRAILING_PRELIMINARY = 2
TIMEOUT_S = 180


@dataclass
class MonthlyQ:
    month: str              # YYYY-MM
    q_mean_m3s: float
    volume_km3: float
    revision_state: str


def seconds_in_month(month: str) -> int:
    y, m = (int(x) for x in month.split("-"))
    return monthrange(y, m)[1] * 86400


def fetch_retrospective_monthly(reach_id: int,
                                session: requests.Session | None = None) -> dict:
    """Raw retrospectivemonthly JSON for one reach (full 1940+ series)."""
    s = session or requests
    r = s.get(f"{API}/retrospectivemonthly/{reach_id}",
              params={"format": "json"}, timeout=TIMEOUT_S)
    r.raise_for_status()
    return r.json()


def to_monthly_rows(payload: dict, reach_id: int) -> list[MonthlyQ]:
    """Validated MonthlyQ rows from the API payload (pure; unit-tested)."""
    vals = payload.get(str(reach_id)) or []
    dates = payload.get("datetime") or []
    months = [d[:7] for d in dates]
    out: list[MonthlyQ] = []
    for mk, v in zip(months, vals):
        if v is None or v < 0:
            continue                      # absent/invalid stays absent
        out.append(MonthlyQ(
            month=mk, q_mean_m3s=float(v),
            volume_km3=float(v) * seconds_in_month(mk) / 1e9,
            revision_state="final"))
    for row in out[-TRAILING_PRELIMINARY:]:
        row.revision_state = "preliminary"
    return out
