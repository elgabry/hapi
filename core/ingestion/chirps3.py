"""CHIRPS v3.0 daily precipitation ingestion adapter -- the v2->v3 MIGRATION lineage.

CHC states CHIRPS v2.0 production continues only "through 2026", so this is the
designated successor of the PRIMARY precip product (chirps_precip_monthly). It is
a SEPARATE dataset lineage with its own dataset_id/version/CSV: v3 is
systematically WETTER than v2 (CHPclim2 climatology informed by IMERG, ~90
station sources vs ~22, gauge-undercatch correction), so the two series are
NEVER mixed into one record and anomalies must be re-baselined per lineage.
v2 stays the served PRIMARY until the migration validation signs off; the flip
is a deliberate supersession event, not a silent switch.

VERIFIED live in GEE (2026-11-08):
  - collection ``UCSB-CHC/CHIRPS/V3/DAILY_RNL``: 16709 daily images, FIRST month
    1981-01, LAST month 2026-09 (read FROM THE COLLECTION, not the wall-clock
    date), EPSG:4326, native ~0.05deg (~5.5 km), band ``precipitation`` (mm/day).
    License: public domain (CHC waiver, per the GEE catalog page).
  - DAILY_RNL is the authoritative CHIRPS-v3 PENTAD product partitioned into
    daily amounts using ERA5 daily precipitation ("rnl"); the DAILY_SAT variant
    (1998+) partitions with satellite data instead. CHIRPS pentads nest exactly
    within calendar months, so the MONTHLY TOTAL computed here (temporal sum of
    the daily images) equals the official CHIRPS-v3 monthly record -- the
    ERA5-informed partition affects sub-pentad timing only, never month totals.

Everything else -- the precipitation reducer (SUM in time to a mm/month depth,
area-weighted MEAN in space), SATELLITE_RETRIEVAL labelling, honest
month-to-date partials, the trailing-months preliminary flag, no infill -- is
inherited unchanged from the v2 adapter (core/ingestion/chirps.py).
"""
from __future__ import annotations

from dataclasses import dataclass

from core.ingestion.chirps import (  # noqa: F401  (re-exported for consumers/tests)
    NILE_BASIN_BBOX,
    PRECIPITATION,
    PRELIMINARY_TRAILING_MONTHS,
    SOURCE_CLASS,
    VARIABLES,
    ChirpsProvider,
    revision_state_for_month,
)

# ---------------------------------------------------------------------------
# Collection identity (VERIFIED from the collection; see module docstring).
# Distinct lineage from v2: different collection, dataset_id, version, provider
# string (CHC renamed from UCSB-CHG to UCSB-CHC between v2 and v3 in GEE).
# ---------------------------------------------------------------------------
COLLECTION_ID = "UCSB-CHC/CHIRPS/V3/DAILY_RNL"
DATASET_ID = "chirps3_precip_monthly"
DATASET_VERSION = "CHIRPS_DAILY_V3P0_RNL"
PROVIDER = "UCSB-CHC"                 # Climate Hazards Center, UC Santa Barbara


@dataclass
class Chirps3Provider(ChirpsProvider):
    """CHIRPS v3 (DAILY_RNL) -> monthly total over the Nile basin (GEE).

    Identical acquisition/reduction logic to the v2 provider; only the
    collection and the dataset lineage identity differ.
    """
    collection_id: str = COLLECTION_ID
    dataset_id: str = DATASET_ID
    dataset_version: str = DATASET_VERSION
    provider: str = PROVIDER
