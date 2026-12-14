---
title: "HAPI: open satellite water quantity, quality and storage data for 60 waterbodies in 11 African basins"
article_type: Data Descriptor
target_journal: Scientific Data (Nature Portfolio)
status: DRAFT v1.0 (reformatted)
bibliography: references.bib
# Build: pandoc HAPI_scientific_data.md --citeproc --bibliography references.bib --resource-path=.:figures -o HAPI_scidata.docx
---

# HAPI: open satellite water quantity, quality and storage data for 60 waterbodies in 11 African basins

**M. N. Elgabry^1,2,\*^ and co-authors *[author list to be finalised]***

^1^ National Research Institute of Astronomy and Geophysics (NRIAG), Helwan, Cairo, Egypt
^2^ ADMiR — *[expand acronym — to confirm]*

^\*^ Corresponding author: elgabry@nriag.sci.eg

---

## Abstract

HAPI is an open water-observatory dataset covering 60 waterbodies across 11 African
river basins (Nile, Rufiji, Zambezi, Volta, Niger, Senegal, Orange, Lake Chad, Congo,
East African Rift and Limpopo). It provides water quantity (surface area, level and
storage), water-quality proxies, water-surface temperature and basin-scale total water
storage, derived from openly licensed satellite and reanalysis data alone (Sentinel-1,
-2 and -3, Landsat, GRACE/GRACE-FO, ICESat-2, SWOT, DAHITI, the Copernicus Land
Monitoring Service, ERA5-Land and WaPOR). Records are released as plain-text CSV files
and as a reproducible SpatiaLite/SQLite database that rebuilds offline from committed
inputs. Three principles govern the data: no synthetic data, so missing acquisitions
remain explicit gaps; independent cross-sensor validation of every derived product; and
a two-tier design separating computation from a read-only public distribution.
Validation includes a 53-waterbody water-quality cross-check against an external
reference and a 58-target vertical-datum verification against ICESat-2. The dataset
supports reservoir-storage tracking, drought and flood monitoring, and water-quality
screening across data-sparse transboundary basins.

---

## Background & Summary

Many of Africa's largest river basins are shared across national borders — the Nile
among eleven riparian states, the Niger and Volta across West Africa, the Zambezi and
Limpopo across southern Africa, and the endorheic Lake Chad across four countries.
These basins are exposed to intensifying climate hazards, including multi-year drought,
seasonal and flash flooding, and water-quality degradation, while rapid dam
construction continues to alter their hydrology. The observational record required to
monitor and manage these systems is weakest precisely where the stakes are highest:
in-situ gauge networks are sparse and have declined over recent decades, and the
records that exist are frequently not shared openly across borders.

Satellite Earth observation can fill much of the physical data gap. Surface water
area, level, storage change, surface temperature and water-quality indicators are
observable from freely available optical, radar and altimetry missions, and
basin-scale water-mass change is observable from satellite gravimetry. What has been
missing is not the measurements but an openly accessible, reproducible and auditable
synthesis that assembles them into consistent, per-waterbody records for an entire
basin, and that states its limitations explicitly rather than masking them.

Existing global products each cover part of this need — for example, long-term surface
water occurrence^3^, multi-mission altimetry water levels^4^, and reanalysis climate
forcing^16^ — but a user monitoring a specific transboundary basin must still integrate
them, reconcile their datums and resolutions, and decide how to treat gaps. HAPI
performs this integration once, consistently, for 60 waterbodies across 11 basins, and
releases both the derived records and the code that produces them.

Three design decisions distinguish the dataset and are intended to make it trustworthy
for reuse by parties who did not generate it. First, **no synthetic data**: a
reservoir-month without a real observation is dropped rather than infilled, and gaps
are preserved as gaps throughout the records and the user interface. Second,
**independent cross-sensor validation** of every derived product, including a
53-waterbody water-quality proxy cross-check against an external reference and a
58-target vertical-datum verification against an independent altimeter. Third, a
**two-tier architecture** that separates heavy, cloud-dependent computation (which
produces the authoritative database) from a lightweight, computation-free public
distribution (which only serves a read-only snapshot), so that what any user retrieves
is exactly, and only, what the documented pipeline computed.

The dataset is organised by waterbody and by measurement domain. For each waterbody it
reports the products the available sensors can support: a quantified storage trajectory
where a level source exists, an observed-level or area-only record where it does not,
and explicit gaps where neither does. A basin-agnostic engine means the same code
produces all 11 basins, and adding a waterbody is a configuration change rather than a
code change. All derived products are committed as plain-text CSVs and as a SQLite
database that rebuilds from those inputs with no network access, so the full record is
independently reconstructable. The remainder of this Data Descriptor documents the
retrieval methods (Methods), the released files and their organisation (Data Records),
the validation campaign (Technical Validation), and practical guidance for reuse
(Usage Notes).

---

## Methods

### Platform architecture and the two-tier split

HAPI presents 60 waterbodies across 11 basins through a single public portal
(Figure 1), backed by a two-tier production system (Figure 2) with a deliberately
narrow interface — a single read-only database snapshot. **Tier 1**, an on-premises engine,
performs all data acquisition and computation. It uses Google Earth Engine^1^ as the
planetary-scale compute and imagery substrate, together with direct-from-source
ingestion from mission data centres (NASA PO.DAAC for GRACE, the Copernicus Data Space
Ecosystem for Sentinel-3, NASA Earthdata for ICESat-2). It writes an authoritative
SpatiaLite/SQLite database with a version-controlled schema and non-destructive,
versioned migrations. **Tier 2**, the public distribution, serves a read-only snapshot
of that database; it imports neither Earth Engine nor any heavy raster stack, and its
dependency set is a lightweight web framework plus a numerical library, so it can be
hosted on a modest virtual machine. A snapshot tool publishes either a full copy or a
reduced (~30 MB) variant that retains every served table at full fidelity while
emptying only the largest internal ledgers. Because Tier 2 cannot compute anything, the
public record is exactly what the Tier-1 pipeline produced.

The engine is **basin-agnostic**: a deployment selects its basin entirely through
environment configuration (database path, waterbody registry, basin label). Each basin
is described by a single declarative registry (bounding boxes, hypsometry parameters,
altimetry-station mappings, quality thresholds and the flow-routing graph), so adding or
retuning a waterbody is a configuration edit rather than a code change. The continental
portal (Figure 1) reads each basin's database read-only and presents all 11 basins as
one platform.

![](figures/fig1a_portal_landing.png){width=92%}

![](figures/fig1b_basin_detail.png){width=92%}

> **Figure 1.** The HAPI continental portal. (a) The 11-basin landing map with live
> headline statistics — 60 waterbodies, 29 quantified, 30 observed-level. (b) A
> per-waterbody detail view with level history and surface-area record.

![](figures/fig_architecture.png){width=85%}

> **Figure 2.** The HAPI two-tier open architecture: the on-premises Tier-1 engine
> (Earth Engine + direct mission ingestion → retrieval → authoritative database under
> the data-integrity guardrails), a read-only published snapshot, and the GEE-free,
> computation-free Tier-2 public web tier feeding the continental portal.

### Open data sources and FAIR integration

HAPI integrates only openly licensed data (Table 1). Derived products are released as
committed, plain-text CSVs with provenance; calibration artifacts are versioned; and the
authoritative database rebuilds from committed inputs with no network access, so any user
can reconstruct the served state offline. Each ingested product records its source class
(satellite retrieval, reanalysis, derived, or — for the one model product — explicitly
quarantined), its units and its native resolution, so a reanalysis field is never
silently conflated with an observation.

> **Table 1.** Open satellite and reanalysis data sources integrated by HAPI, by domain.

| Domain | Source(s) | Role |
|---|---|---|
| Surface water extent | Sentinel-1 SAR (GRD IW)^2^; JRC Global Surface Water^3^ | Radar water area (cloud-independent); long-term occurrence prior |
| Water level | DAHITI^4^; Hydroweb/Theia^5^; C3S^6^; SWOT LakeSP^7^; ICESat-2 ATL13^8^ | Satellite altimetry (assimilation + validation) |
| Water quality | Sentinel-2 MSI^9^ | In-house red-edge/red-band proxies (NDCI, FAI, turbidity, bloom) |
| Water quality (external) | Copernicus Land Monitoring Service (CLMS) Lake Water Quality 300 m^10^ | Independent validation of in-house proxies |
| Surface temperature | Landsat C2 L2 ST^11^; Sentinel-3 SLSTR^12^; CLMS Lake Surface Water Temperature^10^ | Observed water-surface temperature |
| Water mass | GRACE/GRACE-FO (NASA PO.DAAC JPL mascons^13,14^; COST-G GravIS^15^) | Total water storage anomaly (basin scale) |
| Climate forcing | ERA5-Land (monthly and daily)^16^ | Evaporation forcing; climate context |
| Evaporation (independent) | WaPOR v3 (ETLook methodology)^17^ | Independent evaporation bracket |
| Discharge (model, context only) | GEOGloWS v2^18^ | Seasonality context (quarantined, never assimilated) |

### Per-domain retrieval

**Water quantity (area, level, volume).** Surface water area is detected from both
optical (Sentinel-2 normalised-difference water indices) and radar (Sentinel-1, per-band
edge-buffered Otsu thresholding with decibel fallbacks, constrained by a Global Surface
Water prior and a slope mask to reject radar shadow and radar-dark desert sand); the two
are fused, with a conservative fusion rule preferred for area and level estimation. Water
level is taken from satellite altimetry where a station exists; where it does not, level
is derived from area by hypsometric inversion, mapping detected area to elevation through
a calibrated or DEM-derived `area(elevation)` storage curve and then to volume, with
volume anchored to the design gross capacity. This allows filling trajectories to be
reconstructed for post-impoundment reservoirs that have no overlap with the historical
surface-water record.

**Water quality.** From Sentinel-2, HAPI computes red-edge and red-band proxies — a
chlorophyll index, a floating-algae index, a red-reflectance turbidity proxy and a bloom
indicator — together with a sediment-screened bloom fraction and local bloom hotspots.
These are proxies, not calibrated concentrations, and are labelled as such throughout.

**Surface temperature.** Observed water-surface temperature is ingested from Landsat
Collection-2 Level-2 Surface Temperature, Sentinel-3 SLSTR, and the dedicated CLMS Lake
Surface Water Temperature product, over the water surface only, with cloud- and
low-water-fraction scenes flagged and excluded from reservoir-wide aggregates.

**Evaporation.** An open-water evaporation engineering baseline is computed with the
Penman combination equation in the McMahon et al. form^19^, driven by ERA5-Land forcing
and the dynamic Sentinel-2 water area; every record is flagged for its known
simplifications (heat storage set to zero; air temperature substituted where
water-surface temperature is unavailable). An independent WaPOR v3 estimate is carried
as a bracket, never as a tuning target.

**Water mass.** Total water storage anomaly (TWSA) is ingested directly from the NASA
PO.DAAC JPL RL06.3Mv04 mascon solution^13,14^ (coastline-resolution-improved product as
primary^14^), with an independent COST-G GravIS combination as a cross-check.
TWSA is a basin-scale water-mass signal in centimetres of equivalent water thickness and
is never conflated with reservoir or groundwater storage.

**Kinematics.** From the level/volume series, HAPI derives percent-filled, net storage
change (d*V*/d*t*) and month-resolution propagation lags between connected waterbodies
along the basin flow graph.

### Per-observation resolution

Because monthly compositing discards within-month information that matters for hazards
(bloom onset, flood pulses, heatwaves), HAPI serves, alongside each stable monthly
product, a per-acquisition resolution layer at each sensor's true revisit cadence. These
layers are additive and bound by two invariants: observations are real acquisition
instants and gaps are never interpolated onto a regular grid; and the monthly product
remains the stable record that downstream calibrations and the public default consume.

---

## Data Records

The dataset is deposited at [INSERT ZENODO DOI] and mirrored in the project repository.
It comprises per-waterbody, per-domain CSV files and two snapshots of the integrated
SpatiaLite/SQLite database.

### File organisation

Derived products are released as plain-text CSV files, grouped by measurement domain and
named by waterbody, including:

- **Water quantity** — per-waterbody monthly radar water area (Sentinel-1) and optical
  water area with water-quality indices (Sentinel-2); per-acquisition (per-scene,
  per-pass) companion files at native revisit cadence; and the derived level/volume/
  percent-filled kinematics.
- **Water quality** — per-waterbody monthly Sentinel-2 proxy indices and bloom/hotspot
  metrics, plus the external CLMS dekadal reference products used for validation.
- **Surface temperature** — per-overpass and monthly water-surface temperature from
  Landsat and Sentinel-3, and the dekadal CLMS lake product.
- **Water mass** — regional monthly GRACE/GRACE-FO TWSA (JPL mascon and COST-G).
- **Climate & evaporation** — ERA5-Land monthly and daily forcing, and the monthly
  open-water Penman evaporation baseline.
- **Calibration** — versioned `area(elevation)` hypsometric storage curves per
  waterbody.

Column-level schemas for the principal file families are given below; the full
machine-readable schema, including every per-waterbody file, accompanies the deposit.
Conventions shared across all families: dates follow ISO 8601 (`YYYY-MM-DD` for monthly
products, full UTC timestamps for per-acquisition products); `source_class` labels each
value (`SATELLITE_RETRIEVAL`, `REANALYSIS`, `DERIVED` or the quarantined `MODEL`);
`quality_flags` is a comma- or JSON-list of per-record flags; and an empty cell denotes
a real gap (a dropped acquisition or an unavailable quantity), never a zero. `<ID>` is
the waterbody identifier.

**Surface water area — Sentinel-1 radar, monthly** (`water_area_sar/<ID>_s1_monthly.csv`)

| Column | Type | Units / description |
| --- | --- | --- |
| `date` | str | month start (`YYYY-MM-DD`) |
| `n_scenes` | int | Sentinel-1 scenes in the monthly composite |
| `water_km2` | float | detected open-water area (km²) |
| `vv_threshold_db`, `vh_threshold_db` | float | applied backscatter threshold per polarisation (dB) |
| `vv_threshold_method`, `vh_threshold_method` | str | `otsu` or `fallback` |
| `vv_otsu_quality`, `vh_otsu_quality` | float | histogram bimodality quality (0–1) |

**Surface water area — Sentinel-1 radar, per-pass** (`water_area_sar/<ID>_s1_observations.csv`)

| Column | Type | Units / description |
| --- | --- | --- |
| `scene_id` | str | Sentinel-1 granule identifier |
| `acquisition_time` | str | acquisition instant (UTC) |
| `month` | str | `YYYY-MM` |
| `platform` | str | Sentinel-1A/1B/1C |
| `orbit_pass` | str | `ASCENDING`/`DESCENDING` |
| `relative_orbit` | int | relative orbit number |
| `water_km2` | float | open-water area for the pass (km²) |
| `coverage_fraction` | float | fraction of the water prior covered by the footprint (0–1) |
| `vv_threshold_db`, `vh_threshold_db` | float | applied thresholds (dB) |
| `threshold_source` | str | threshold provenance |
| `quality_flags` | str | e.g. `SAR_PARTIAL_COVERAGE` |

**Water quality and optical area — Sentinel-2, monthly** (`water_quality/<ID>_s2_monthly.csv`)

| Column | Type | Units / description |
| --- | --- | --- |
| `date` | str | month start |
| `n_scenes` | int | Sentinel-2 scenes composited |
| `water_km2` | float | optical open-water area (km²) |
| `ndci_mean`, `ndci_p90` | float | normalised-difference chlorophyll index, mean and 90th percentile (dimensionless) |
| `fai_mean` | float | floating-algae index (dimensionless) |
| `red_mean` | float | mean red-band reflectance; red turbidity proxy (dimensionless) |
| `bloom_km2` | float | raw bloom area (km²) |
| `bloom_frac` | float | bloom fraction of water (0–1) |
| `bloom_scr_frac` | float | sediment-screened bloom fraction (0–1) |
| `turbid_frac` | float | turbid-water fraction (0–1) |
| `max_local_bloom_density` | float | peak local bloom density (0–1) |
| `hotspot_area_km2` | float | area of the leading bloom hotspot (km²) |
| `hotspot_lon`, `hotspot_lat` | float | hotspot centroid (°E, °N) |

The per-scene variant (`water_quality/<ID>_s2_observations.csv`) carries the same
indices per granule, plus `scene_id`, `acquisition_time`, `platform`, `tile`,
`cloudy_scene_pct`, `valid_fraction` and `quality_flags`. Bloom hotspots
(`water_quality/<ID>_s2_hotspots.csv`) list, per month, `hotspot_rank`, `longitude`,
`latitude`, `local_score` and `area_km2`.

**Open-water evaporation — monthly** (`evaporation/penman_open_water_evap_monthly.csv`)

| Column | Type | Units / description |
| --- | --- | --- |
| `reservoir_id`, `month`, `date` | str | waterbody; `YYYY-MM`; month start |
| `evaporation_depth_mm` | float | monthly open-water evaporation depth (mm) |
| `evaporation_volume_m3` | float | evaporation volume (m³) |
| `evaporation_method` | str | method tag (e.g. `PENMAN_OPEN_WATER_NO_HEAT_STORAGE_V1`) |
| `net_radiation_w_m2` | float | net radiation (W m⁻²) |
| `aerodynamic_component_mm`, `energy_component_mm` | float | Penman term split (mm) |
| `heat_storage_flux_w_m2`, `heat_storage_status` | float, str | heat-storage flux (empty) and status (e.g. `unavailable`) |
| `water_surface_temperature_c`, `wst_source`, `wst_valid_fraction` | float, str, float | WST (°C; empty where substituted), its source, valid fraction |
| `water_area_m2` | float | dynamic water area (m²) |
| `atmospheric_source` | str | forcing source (e.g. `era5_land_monthly`) |
| `source_class` | str | `DERIVED` |
| `uncertainty_mm`, `uncertainty_volume_m3` | float | uncertainty (empty where unavailable) |
| `quality_flags` | str | JSON list of flags |
| `time_start`, `time_end` | str | aggregation interval (UTC) |

**Total water storage anomaly — GRACE/GRACE-FO** (`grace/podaac_regional_twsa.csv`; COST-G in `grace/costg_regional_twsa.csv`)

| Column | Type | Units / description |
| --- | --- | --- |
| `internal_product_id`, `collection_id`, `dataset_version` | str | product and collection identifiers |
| `coastline_resolution_improvement` | int | 1 = CRI (primary), 0 = standard |
| `region_id` | str | region (e.g. `nile_basin`) |
| `month` | str | `YYYY-MM` |
| `twsa_cm` | float | total water storage anomaly (cm equivalent water thickness) |
| `uncertainty_cm` | float | 1-σ uncertainty (cm) |
| `coverage` | float | in-region coverage fraction (0–1) |
| `spatial_support` | str | `mascon` |
| `source_class` | str | `SATELLITE_RETRIEVAL` |
| `baseline_period` | str | anomaly baseline (e.g. `2004-01/2009-12`) |
| `product_version`, `processing_version` | str | version tags |

**Water-surface temperature — Landsat, monthly** (`wst/landsat_c2_l2_st_monthly.csv`; Sentinel-3 SLSTR in `wst/s3_slstr_l2_lst_monthly.csv`)

| Column | Type | Units / description |
| --- | --- | --- |
| `reservoir_id`, `product_id`, `product_version` | str | waterbody and product identifiers |
| `month` | str | `YYYY-MM` |
| `n_observations` | int | clear overpasses in the month |
| `wst_mean_of_means_c`, `wst_min_c`, `wst_max_c` | float | water-surface temperature (°C) |
| `coverage` | float | water-fraction coverage (0–1) |
| `source_class`, `provider` | str | `SATELLITE_RETRIEVAL`; data provider |

**External validation — CLMS Lake Water Quality, dekadal** (`water_quality/clms_lwq300_dekadal.csv`; archive in `..._archive_dekadal.csv`)

| Column | Type | Units / description |
| --- | --- | --- |
| `reservoir_id`, `sensor`, `product_version` | str | waterbody; sensor era (e.g. `OLCI_AB_L3`); version |
| `period_start`, `period_end`, `month` | str | dekad interval; `YYYY-MM` |
| `variable` | str | `chla`, `turbidity`, `tsm` or `cyano` (long format) |
| `unit` | str | variable unit (e.g. `mg.m-3`) |
| `value_mean`, `value_median`, `value_std` | float | dekadal statistics |
| `uncertainty_mean` | float | retrieval uncertainty |
| `n_valid_pixels`, `n_lake_pixels` | int | valid and total lake pixels |
| `valid_fraction` | float | valid fraction (0–1) |
| `quality_flags`, `scene_id` | str | flags; source composite id |

The CLMS Lake Surface Water Temperature product (`wst/clms_lswt_dekadal.csv`) follows the
same dekadal layout with `wst_mean_c`, `wst_median_c`, `wst_std_c` and
`observation_uncertainty_c` in °C.

**Hypsometric storage curve** (`calibration/<id>/hypsometry_v1.csv`)

| Column | Type | Units / description |
| --- | --- | --- |
| `level_m` | float | water-surface elevation (m a.s.l.) |
| `area_km2` | float | surface area at that level (km²) |
| `volume_km3` | float | cumulative storage volume (km³) |

**Daily ERA5-Land forcing** (gzip; `climate/daily/<ID>_era5_daily.csv.gz`; long format)

| Column | Type | Units / description |
| --- | --- | --- |
| `region_id`, `region_kind` | str | waterbody; `reservoir` |
| `dataset_id`, `dataset_version` | str | `era5_land_daily`; version |
| `date` | str | `YYYY-MM-DD` |
| `variable`, `value`, `unit` | str, float, str | one of 12 standard forcing variables, its value and unit (e.g. `air_temperature_2m`, °C) |
| `source_class` | str | `REANALYSIS` |
| `coverage` | float | in-region land fraction (ERA5-Land is land-only) |
| `uncertainty` | float | uncertainty (empty where not provided) |
| `revision_state` | str | `final` or `preliminary` (ERA5T trailing window) |
| `provider` | str | `ECMWF` |

### Database snapshots

Two snapshots of the integrated database are provided: a **full** SpatiaLite/SQLite copy
(~2.3 GB) containing all tables, and a **slim** (~30 MB) variant that retains every
dashboard-served table at full fidelity while emptying only the four largest internal
ledgers (schema retained, so no query fails). The schema is version-controlled, and the
full database can be reconstructed from the committed CSV inputs with no network access.

### Coverage

The dataset covers 60 waterbodies across 11 basins (Table 2): 29 are fully quantified
(a storage trajectory), 30 carry an observed level, and one is area-only. Waterbodies
range from the continent's largest lakes to small hydropower reservoirs.

> **Table 2.** Coverage by basin: number of waterbodies and the product status each
> reaches with the available sensors.

| Basin | Waterbodies | Quantified | Observed level | Area only |
| --- | --- | --- | --- | --- |
| Nile | 9 | 8 | 0 | 1 |
| Rufiji | 3 | 2 | 1 | 0 |
| Zambezi | 5 | 2 | 3 | 0 |
| Volta | 2 | 1 | 1 | 0 |
| Niger | 9 | 8 | 1 | 0 |
| Senegal | 1 | 0 | 1 | 0 |
| Orange | 7 | 6 | 1 | 0 |
| Lake Chad | 1 | 0 | 1 | 0 |
| Congo | 9 | 0 | 9 | 0 |
| East African Rift | 12 | 0 | 12 | 0 |
| Limpopo | 2 | 2 | 0 | 0 |
| **Total** | **60** | **29** | **30** | **1** |

### Provenance and gap conventions

Every record carries provenance: a source class (satellite retrieval, reanalysis,
derived or quarantined model), units, and native resolution; calibration curves are
versioned; and each pipeline run writes a provenance sidecar (code version, options).
Missing-value conventions are explicit and uniform: a waterbody-month without a real
observation is omitted rather than infilled; provider outages and documented data gaps
remain gaps; and per-acquisition series are not resampled onto a regular grid. Partial or
low-coverage observations are flagged (and rendered as hollow markers in the interface)
so that a gap is never presented as a measurement.

---

## Technical Validation

### Data-integrity framework

The dataset is governed by the rule that synthetic data creation is forbidden: missing
acquisitions are dropped, not filled, and gaps propagate to every record and figure.
Several real limits of satellite hydrology are encoded as first-class constraints rather
than masked: inflow and outflow are not separable without a gauge, so only net
d*V*/d*t* is reported; propagation lag is a month-resolution storage co-variation, not a
sub-daily hydraulic delay; turbidity is a reflectance proxy, not calibrated suspended
matter; and a wetland's radar open-water area is not its total inundated extent.

### Radar–optical cross-check

Sentinel-1 radar water area provides a cloud-independent cross-check of the Sentinel-2
optical water area. Across the 59 waterbodies with at least six coincident monthly
observations, the two independent estimates agree to a median relative mean-absolute
error of 9.9% and a median relative RMSE of 15.7% of mean area, with negligible
systematic offset (median relative bias +0.5%, i.e. neither sensor consistently reads
higher); 25 of 59 waterbodies agree to within 15% relative RMSE. Agreement is best on
open lakes with well-defined margins (relative RMSE ~3% at Lake Naivasha and Lake
Chamo) and poorest on small or narrow reservoirs and on the Sudd wetland, where the
Sentinel-1 open-water area and the Sentinel-2 optical extent legitimately diverge
(C-band radar images open water only and does not capture vegetated inundation).
Consistent with the dataset's policy, these sensor-specific disagreements are flagged
for investigation rather than averaged away. Per-waterbody statistics are provided with
the deposit.

### Water-quality proxy validation against CLMS

The in-house Sentinel-2 red-band turbidity proxy was validated against the external CLMS
turbidity record across 53 waterbodies (Figure 3, Table 3). Agreement scales directly
with turbidity, as expected on physical grounds: it is strong on turbid, sediment-laden
systems (Spearman ρ up to 0.97 at Kainji and Vanderkloof, 0.96 at Gariep, 0.95 at
Roseires; 15 waterbodies at ρ ≥ 0.8) and falls to near-zero or negative on the clearest
deep great lakes (Edward −0.30, Kivu −0.27), which have little turbidity dynamic range.
The per-waterbody pattern is reported rather than averaged away: the proxy is reliable in
proportion to actual turbidity (overall median ρ = 0.48 across the 53 waterbodies,
interquartile range 0.25–0.83 — a distribution that reflects the turbid/clear split
rather than a single representative value).

![](figures/fig_wq_turbidity_validation.png){width=80%}

> **Figure 3.** Cross-sensor validation of the in-house water-quality proxy — Spearman ρ
> between the Sentinel-2 red-band turbidity proxy and the external CLMS turbidity record
> across 53 waterbodies (Table 3). Agreement scales with turbidity: strong on
> sediment-laden systems (ρ up to 0.97) and near-zero/negative on the clearest deep lakes
> (low turbidity dynamic range).

> **Table 3.** In-house Sentinel-2 turbidity proxy vs. CLMS turbidity, by agreement tier
> (53 waterbodies).

| Agreement tier | Spearman ρ | Waterbodies | Examples |
| --- | --- | --- | --- |
| Strong | ≥ 0.80 | 15 | Kainji 0.97, Vanderkloof 0.97, Gariep 0.96, Roseires 0.95 |
| Moderate | 0.40–0.79 | 18 | Baringo 0.79, Mangbeto 0.72, Vaal 0.71 |
| Weak (clear deep lakes) | < 0.40 | 20 | Edward −0.30, Kivu −0.27, Nzilo −0.26 |

### Vertical-datum verification against ICESat-2

Because all released water levels rest on the vertical datum of the altimetry product,
the datum was verified independently. Using ICESat-2 ATL13 along-track water-surface
heights (EGM2008 orthometric) as an independent reference, all 58 altimetry targets were
cross-checked across the continental (48), Nile (8) and Rufiji (2) deployments (Figure 4,
Table 4). After matching the comparison epoch to remove reservoir level-change artifacts
and adjudicating every residual, no genuine vertical-datum offset was found: the altimetry
levels are EGM2008-geoid-referenced throughout. The 29 geoid-verified targets (|Δ| < 1 m)
agree to a mean bias of +0.20 m, MAE 0.43 m and RMSE 0.51 m; the 39 targets within ±2 m
(MAE 0.73 m, RMSE 0.93 m, median +0.20 m) span the known ~1 m ATL13–DAHITI time-mismatch
scatter. Every larger residual is an explained method artifact — reservoir-drawdown
sampling, a mis-identified neighbouring water body, or a reservoir pool absent from the
along-track lake mask (so the independent sensor measures a different water body, e.g. a
downstream river reach). The full method and per-lake results are provided in the
Supplementary Material.

![](figures/fig_datum_verification.png){width=95%}

> **Figure 4.** Independent ICESat-2 ATL13 (EGM2008) versus DAHITI water level for all 58
> altimetry targets. Points cluster on the 1:1 line (left); 29 targets agree to ≤ 1 m and
> 39 to ≤ 2 m, with mean bias +0.20 m and RMSE 0.51 m over the geoid-verified set (right,
> residual distribution). The few large residuals are explained sampling/mask artifacts,
> not datum errors. Table 4 summarises the per-deployment outcome.

> **Table 4.** Altimetry vertical-datum verification summary by deployment (ICESat-2 ATL13
> vs. DAHITI, window-matched). Zero genuine datum offsets across all 58 targets.

| Deployment | Targets | Geoid-verified (≤ 1 m) | Within scatter / explained artifact | Genuine datum offsets |
| --- | --- | --- | --- | --- |
| Continental (9 basins) | 48 | 24 | 24 | 0 |
| Nile | 8 | 5 | 3 | 0 |
| Rufiji | 2 | 0 | 2 | 0 |
| **Total** | **58** | **29** | **29** | **0** |

---

## Usage Notes

**Accessing the data.** The records can be used in three ways: (i) the plain-text CSV
files and the database snapshots from the deposit [INSERT ZENODO DOI], for offline and
programmatic analysis; (ii) the ~30 MB slim database, for a lightweight local copy that
still serves every per-waterbody record; and (iii) the live public portal
(https://hapi.africa-admir.org), a read-only interface for browsing per-waterbody records
and the continental overview. The full database can be rebuilt from the committed CSV
inputs with no network access, which makes the record independently reproducible and
robust to loss of any single host.

**Interpreting water-quality proxies.** The Sentinel-2 indices are reflectance proxies,
not calibrated concentrations. The turbidity proxy is reliable in direct proportion to
actual turbidity (Figure 3, Table 3): it should be used quantitatively on turbid,
sediment-laden systems and only qualitatively, if at all, on clear deep lakes with low
dynamic range. Bloom indicators on sediment-dominated rivers should be read from the
sediment-screened fraction rather than the raw index.

**Interpreting gaps and flags.** Gaps are real and should be treated as missing, not
zero: a waterbody-month absent from a file means no valid acquisition, not a null
measurement. Partial or low-coverage observations are flagged and should be down-weighted
accordingly. Inflow and outflow are not separable from these data; only net storage
change is provided.

**Example applications.** The dataset supports, among others: reservoir-storage tracking,
for example the reconstructed filling trajectory of the Grand Ethiopian Renaissance Dam
(GERD) from open sensors alone (Figure 5); basin-scale water-mass context from
GRACE/GRACE-FO TWSA, which complements reservoir-level records by distinguishing surface
drawdown from total water-mass change (Figure 6); and multi-decadal surface-area analysis
of climate-stressed lakes, such as the pronounced interannual variability of Lake Chad
between ~220 and ~4,850 km² over 1984–2021 (Figure 7). Per-acquisition layers further
support within-month flood-pulse and bloom-onset analysis that monthly composites cannot
resolve.

![](figures/fig_gerd_quantity.png){width=90%}

> **Figure 5.** Filling trajectory of the Grand Ethiopian Renaissance Dam (GERD)
> reconstructed from open sensors alone: water level (548→640 m a.s.l.) and storage volume
> (3.9→73.3 km³) over 2019–2026, derived by hypsometric inversion.

![](figures/fig_grace_twsa_nile.png){width=90%}

> **Figure 6.** GRACE/GRACE-FO total water storage anomaly for the Nile basin (JPL mascon,
> coastline-resolution-improved), 259 monthly values 2002-04→2026-09, with the uncertainty
> band.

![](figures/fig_chad_area.png){width=90%}

> **Figure 7.** Lake Chad open-water surface area, JRC Global Surface Water, 1984–2021:
> monthly values and the annual mean, a ~37-year open record of a climate-stressed
> endorheic lake.

---

## Code Availability

The HAPI engine and public web application are openly released at [INSERT REPOSITORY URL:
https://github.com/elgabry/INWO]; the version corresponding to this Data Descriptor is
[INSERT RELEASE TAG/DOI — commit 7a8cac1; a citable Zenodo software release to be archived
upon acceptance]. The software is distributed under [INSERT LICENSE] and runs on Python ≥ 3.12 (tested on
3.12.3). The public distribution tier (`requirements-light.txt`) depends only on a
lightweight web stack — FastAPI 0.135, Uvicorn 0.41, Pydantic 2.12, PyYAML 6.0 and NumPy
2.3 — which is the complete dependency set required to serve the data. The full Tier-1
engine (`requirements.txt`) additionally requires the Google Earth Engine Python API
(earthengine-api 1.7, geemap 0.36) and a scientific/geospatial stack: pandas 3.0,
SciPy 1.16, GeoPandas 1.1, Shapely 2.1, GDAL ≥ 3.6 (matched to the host libgdal ABI),
Rasterio 1.5, xarray 2026.7, netCDF4 1.7, h5py 3.15, earthaccess 0.18 and Matplotlib
3.10. The versions listed are those used to produce this release; the two requirements
files specify the tested minimums. All validation procedures are scripted and re-runnable
from the released code.

## Author Contributions

*CRediT (to finalise with the author list).* M. N. Elgabry: conceptualization,
methodology, software, data curation, validation, writing — original draft.
[Co-author initials]: [assign roles — e.g. methodology, software, validation, writing —
review and editing, supervision, funding acquisition]. All authors reviewed and approved
the manuscript.

## Competing Interests

The authors declare no competing interests.

## Acknowledgements

Developed and operated by NRIAG and ADMiR. We acknowledge the open-data providers whose
freely licensed missions and products make HAPI possible: the EU Copernicus programme and
ESA (Sentinel-1, -2 and -3, and the Copernicus Land Monitoring Service), NASA and partners
(Landsat, GRACE/GRACE-FO, ICESat-2, SWOT), DGFI-TUM (DAHITI), Theia/CNES (Hydroweb),
ECMWF/C3S (ERA5-Land), FAO (WaPOR), the EC-JRC (Global Surface Water), and Google Earth
Engine. [INSERT funding sources / grant numbers.]

## References

1. Gorelick, N. et al. Google Earth Engine: planetary-scale geospatial analysis for everyone. *Remote Sens. Environ.* **202**, 18–27 (2017).
2. Torres, R. et al. GMES Sentinel-1 mission. *Remote Sens. Environ.* **120**, 9–24 (2012).
3. Pekel, J.-F., Cottam, A., Gorelick, N. & Belward, A. S. High-resolution mapping of global surface water and its long-term changes. *Nature* **540**, 418–422 (2016).
4. Schwatke, C., Dettmering, D., Bosch, W. & Seitz, F. DAHITI — an innovative approach for estimating water level time series over inland waters using multi-mission satellite altimetry. *Hydrol. Earth Syst. Sci.* **19**, 4345–4364 (2015).
5. Crétaux, J.-F. et al. SOLS: a lake database to monitor in near-real time water level and storage variations from remote sensing data (Hydroweb). *Adv. Space Res.* **47**, 1497–1507 (2011).
6. [COMPLETE REFERENCE: Copernicus Climate Change Service (C3S) inland-water-level / satellite-altimetry product citation.]
7. Biancamaria, S., Lettenmaier, D. P. & Pavelsky, T. M. The SWOT mission and its capabilities for land hydrology. *Surv. Geophys.* **37**, 307–337 (2016).
8. Jasinski, M. F. et al. *ATLAS/ICESat-2 L3A Along Track Inland Surface Water Data, Version 7 (ATL13)*. NASA National Snow and Ice Data Center DAAC https://doi.org/10.5067/ATLAS/ATL13.007 (2023).
9. Drusch, M. et al. Sentinel-2: ESA's optical high-resolution mission for GMES operational services. *Remote Sens. Environ.* **120**, 25–36 (2012).
10. [COMPLETE REFERENCE: Copernicus Land Monitoring Service Lake Water Quality / Lake Surface Water Temperature 300 m product (Calimnos processor) citation.]
11. Wulder, M. A. et al. Current status of Landsat program, science, and applications. *Remote Sens. Environ.* **225**, 127–147 (2019).
12. Donlon, C. et al. The Global Monitoring for Environment and Security (GMES) Sentinel-3 mission. *Remote Sens. Environ.* **120**, 37–57 (2012).
13. Watkins, M. M., Wiese, D. N., Yuan, D.-N., Boening, C. & Landerer, F. W. Improved methods for observing Earth's time variable mass distribution with GRACE using spherical cap mascons. *J. Geophys. Res. Solid Earth* **120**, 2648–2671 (2015).
14. Wiese, D. N., Landerer, F. W. & Watkins, M. M. Quantifying and reducing leakage errors in the JPL RL05M GRACE mascon solution. *Water Resour. Res.* **52**, 7490–7502 (2016).
15. [COMPLETE REFERENCE: COST-G / GravIS RL02 Level-3 terrestrial water storage product citation (e.g. Boergens et al.).]
16. Muñoz-Sabater, J. et al. ERA5-Land: a state-of-the-art global reanalysis dataset for land applications. *Earth Syst. Sci. Data* **13**, 4349–4383 (2021).
17. FAO. *WaPOR database methodology (ETLook model): Version 2 release*. Food and Agriculture Organization of the United Nations https://doi.org/10.4060/ca9894en (2020). [COMPLETE REFERENCE: confirm/augment with the WaPOR v3 release or methodology citation, since v3 data are used.]
18. [COMPLETE REFERENCE: GEOGloWS ECMWF Streamflow Service v2 citation (e.g. Hales et al.).]
19. McMahon, T. A., Peel, M. C., Lowe, L., Srikanthan, R. & McVicar, T. R. Estimating actual, potential, reference crop and pan evaporation using standard meteorological data: a pragmatic synthesis. *Hydrol. Earth Syst. Sci.* **17**, 1331–1363 (2013).
