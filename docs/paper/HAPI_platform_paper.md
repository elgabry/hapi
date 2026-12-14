---
title: "HAPI: An Open-Source, Open-Data Satellite Observatory for Transboundary Water Monitoring and Climate Resilience across African River Basins"
running_title: "HAPI — an open African water observatory"
date: 2026-12
status: DRAFT v0.1
target_venue: "Platform / data descriptor (e.g. Big Earth Data, Environmental Modelling & Software, Earth System Science Data, Geoscientific Model Development)"
bibliography: references.bib
link-citations: true
# Build (citations + figures resolved):
#   pandoc HAPI_platform_paper.md --citeproc --bibliography references.bib \
#     --resource-path=.:figures -o HAPI_manuscript.pdf      (or .docx / .tex)
---

<!--
DRAFT MANUSCRIPT — co-author working copy.
Placeholders are marked [LIKE THIS] and must be filled/verified before submission:
author names/ORCIDs, exact venue, and three reference DOIs flagged "VERIFY" in
references.bib. All scientific claims trace to the committed codebase and the
released validation materials. No numbers in this draft are fabricated; where a
figure is approximate it is written "~" or flagged for verification.
-->

# HAPI: An Open-Source, Open-Data Satellite Observatory for Transboundary Water Monitoring and Climate Resilience across African River Basins

**M. N. Elgabry^1,2,\*^ and co-authors *[author list to be finalised]***

^1^ National Research Institute of Astronomy and Geophysics (NRIAG), Helwan, Cairo, Egypt
^2^ ADMiR — *[expand acronym; e.g. African Disaster Monitoring initiative — to confirm]*

^\*^ Corresponding author: elgabry@nriag.sci.eg

---

## Abstract

Reliable, timely and *trusted* water information is a prerequisite for climate
resilience, yet across much of Africa the river basins most exposed to drought,
flooding and transboundary tension are precisely those where in-situ gauging is
sparse, discontinued, or not openly shared. We present **HAPI** (named for Hapi,
the ancient Egyptian divinity of the annual flood), a continental, open-source
water observatory that monitors water **quantity, quality, surface temperature and
mass change** for **60 waterbodies across 11 African river basins**
— the Nile, Rufiji, Zambezi, Volta, Niger, Senegal, Orange, Lake Chad, Congo, the
East African Rift and Limpopo — using **only openly licensed satellite and
reanalysis data** (Sentinel-1/-2/-3, Landsat, GRACE/GRACE-FO, ICESat-2, SWOT,
DAHITI, Copernicus Land Monitoring Service, ERA5-Land, WaPOR and others). HAPI is
built on three design commitments that together form an explicit *confidence
model*: (i) **no synthetic data** — every value is a real acquisition and a data
gap is shown as a gap, never interpolated or fabricated; (ii) **independent
cross-sensor validation** of every derived product; and (iii) a **fully
reproducible, two-tier open architecture** in which an on-premises engine computes
against Google Earth Engine while a dependency-light public web tier serves a
read-only snapshot with no proprietary dependency. We describe the platform
architecture, the open-data integration layer, the per-domain retrieval methods
(hypsometric water-level inversion, radar/optical water-area fusion, red-edge
water-quality proxies, open-water evaporation, and GRACE total-water-storage
anomalies), and a fleet-wide validation campaign. As one worked example of the
confidence model, an independent ICESat-2 ATL13 cross-check of all 58 satellite
altimetry targets confirms the DAHITI water levels are EGM2008-geoid-referenced
(mean bias +0.20 m, MAE 0.43 m, RMSE 0.51 m over the geoid-verified targets) with
**zero genuine vertical-datum offsets**, every apparent residual being an explained
sampling or masking artifact. We argue that open source plus open data
is not merely a licensing choice but a *resilience strategy*: it makes water
information auditable, shareable across political boundaries, and reproducible by
any downstream user, lowering the trust barrier that has historically limited
cooperative water governance. HAPI is live at **https://hapi.africa-admir.org** and
its code and derived data are openly released.

**Keywords:** open-source; open data; satellite remote sensing; transboundary water;
reservoir monitoring; water quality; GRACE; altimetry; climate resilience; FAIR;
reproducibility; Africa.

---

## 1. Introduction

### 1.1 The confidence gap in African transboundary water

Africa's large river basins are shared: the Nile is divided among eleven riparian
states, the Niger and the Volta cross West Africa, the Zambezi and the Limpopo
link southern-African neighbours, and Lake Chad straddles four countries whose
shoreline has retreated dramatically within living memory. These basins face
intensifying climate hazards — multi-year droughts, flash and seasonal flooding,
and water-quality degradation — at the same time as rapid dam construction is
re-plumbing their hydrology. Yet the hydrological record on which cooperative
management depends is weakest exactly here: in-situ gauge networks are sparse,
have declined for decades, and — critically for *shared* waters — the
observations that do exist are frequently not openly available across borders.
The result is a **confidence gap**: parties to a shared basin may distrust each
other's numbers, and downstream communities and responders lack an independent,
transparent picture of the water they depend on.

Earth observation can close the physical data gap. A reservoir's surface area,
level, storage change, surface temperature and water-quality indicators are all
observable from freely available satellites, and basin-scale water-mass change is
observable from satellite gravimetry. What has been missing is not the pixels but
a **trusted, reproducible, openly accessible synthesis** that turns them into
decision-relevant water information for *every* waterbody in a basin, continuously,
and in a form any stakeholder can inspect and reuse.

### 1.2 Open source and open data as a resilience strategy

We contend that openness is the mechanism by which satellite hydrology becomes
*trustworthy* and therefore useful for cooperation and resilience. If both the
input data and the processing code are open, any party — a downstream ministry, a
riparian neighbour, a researcher, a humanitarian responder — can audit how a number
was produced, reproduce it, and challenge it on the evidence rather than on
authority. Openness also makes the information *shareable by construction*: there
is no licensing barrier to a neighbouring state using the same figures. And it
builds *resilience*: an open, reproducible pipeline survives the loss of any single
institution, and a transparent gap is more trustworthy than an opaque interpolation.

### 1.3 Contribution

HAPI operationalises this argument as a working, continental-scale platform. Our
contributions are:

1. An **open, basin-agnostic water-observatory engine** that derives water
   quantity, quality, surface temperature and mass change for 60 waterbodies in
   11 African basins from open satellite/reanalysis data alone (Section 2–4).
2. A **two-tier open architecture** separating heavy, cloud-compute-dependent
   processing from a dependency-light public web tier that can be hosted anywhere
   with no proprietary dependency and no server-side computation (Section 2).
3. An explicit **data-integrity and confidence framework** — no synthetic data,
   honest gaps, and independent cross-sensor validation — enforced in code and in
   the user interface (Section 5).
4. A **fleet-wide validation campaign**, including an independent ICESat-2 datum
   verification of all satellite-altimetry targets and a cross-basin validation of
   the in-house water-quality proxies against an external reference product
   (Section 5).
5. A **reproducible, openly released** implementation serving a live public
   dashboard, with the derived data and code available for reuse (Section 7).

---

## 2. Platform architecture

### 2.1 Design goals

HAPI is engineered for four properties that follow directly from the openness
argument: **reproducibility** (any run is traceable to committed inputs and code),
**portability** (a new basin is added by configuration, not by new code),
**deployability without proprietary dependencies** (the public tier runs anywhere),
and **honesty** (the system cannot silently fabricate or interpolate).

### 2.2 Two-tier split

The platform is divided into two tiers with a deliberately narrow interface — a
single read-only database snapshot:

- **Tier 1 — the on-premises engine.** This tier performs all data acquisition and
  computation. It uses Google Earth Engine (GEE) [@gorelick2017] as the planetary-scale compute and
  imagery substrate, together with direct-from-source ingestion from mission data
  centres (e.g. NASA PO.DAAC for GRACE, the Copernicus Data Space Ecosystem for
  Sentinel-3, NASA Earthdata for ICESat-2). It writes an authoritative
  SpatiaLite/SQLite observatory database with a version-controlled schema and
  non-destructive, versioned migrations.

- **Tier 2 — the public web tier.** A deliberately *computation-free, Earth-Engine-free*
  application serves a read-only snapshot of the database. It imports no Earth
  Engine and no heavy raster stack; its entire dependency set is a lightweight web
  framework plus a numerical library. This tier can be hosted on a modest virtual
  machine, behind automatic TLS, with the full observatory visualised but nothing
  recomputed server-side. A snapshot tool publishes either a full copy or a slim
  (~30 MB) variant that retains every dashboard-served table at full fidelity while
  emptying only the largest internal ledgers.

This separation is the architectural expression of the confidence model: the public
can see everything the engine produced, but the public tier has no capacity to
produce anything new, so what the public sees is exactly, and only, what the
authoritative pipeline computed and committed.

### 2.3 Basin-agnostic engine and the continental umbrella

The engine is **basin-agnostic**: a deployment selects its basin entirely through
environment configuration (database path, reservoir registry, basin label), and
the reference deployment runs byte-for-byte unchanged. Each basin is described by a
single declarative registry (bounding boxes, hypsometry parameters, altimetry
station mappings, quality thresholds and the flow routing graph); **adding or
retuning a waterbody is a configuration edit, not a code change.** Above the
per-basin deployments sits the **HAPI portal**, a continental umbrella that reads
each basin's database read-only and presents all 11 basins as one platform, with a
map-based landing page and per-waterbody detail views (Figure 1).

### 2.4 Per-observation resolution

Because monthly compositing discards within-month information that matters for
hazards (bloom onset, flood pulses, heatwaves), HAPI serves, alongside each stable
monthly product, a **per-acquisition resolution layer** at each sensor's true
revisit cadence. These layers are additive and bound by two invariants: (i) *honest
gaps* — observations are real acquisition instants and a gap is never interpolated
onto a regular grid; and (ii) *monthly stays the stable product* that downstream
calibrations and the public default consume.

![](figures/fig1a_portal_landing.png){width=92%}

![](figures/fig1b_basin_detail.png){width=92%}

> **Figure 1.** HAPI continental portal. (a) The 11-basin landing map with live
> headline statistics — 60 waterbodies, 29 quantified, 30 observed-level. (b) A
> per-waterbody detail view with level history and surface-area record. Captured
> from the live site, https://hapi.africa-admir.org.

![](figures/fig_architecture.png){width=85%}

> **Figure 2.** HAPI two-tier open architecture: the on-premises Tier-1 engine
> (Earth Engine + direct mission ingestion → retrieval → authoritative database
> under the data-integrity guardrails), a read-only published snapshot, and the
> GEE-free, computation-free Tier-2 public web tier feeding the continental portal.

---

## 3. Open data sources and FAIR integration

HAPI integrates only openly licensed data. Table 1 summarises the sources by domain.

> **Table 1.** Open data sources integrated by HAPI.

| Domain | Source(s) | Role in HAPI |
|---|---|---|
| Surface water extent | Sentinel-1 SAR (GRD IW) [@torres2012]; JRC Global Surface Water [@pekel2016] | Radar water area (cloud-independent); long-term occurrence prior |
| Water level | DAHITI [@schwatke2015]; Hydroweb/Theia [@cretaux2011]; C3S; SWOT LakeSP [@biancamaria2016]; ICESat-2 ATL13 [@atl13] | Satellite altimetry (assimilation + validation) |
| Water quality | Sentinel-2 MSI [@drusch2012] | In-house red-edge/red-band proxies (NDCI, FAI, turbidity, bloom) |
| Water quality (external) | Copernicus Land Monitoring Service (CLMS) Lake Water Quality 300 m [@clms_lwq] | Independent validation of in-house proxies |
| Surface temperature | Landsat C2 L2 ST [@wulder2019]; Sentinel-3 SLSTR [@donlon2012]; CLMS Lake Surface Water Temperature [@clms_lwq] | Observed water-surface temperature |
| Water mass | GRACE/GRACE-FO (NASA PO.DAAC JPL mascons [@watkins2015; @wiese2016]; COST-G GravIS [@costg]) | Total water storage anomaly (basin scale) |
| Climate forcing | ERA5-Land (monthly and daily) [@munozsabater2021] | Evaporation forcing; climate context |
| Evaporation (independent) | WaPOR v3 (ETLook methodology) [@wapor2020] | Independent evaporation bracket |
| Discharge (model, context only) | GEOGloWS v2 [@geoglows] | Seasonality context (quarantined, never assimilated) |

**FAIR by construction.** Derived products are released as committed, plain-text
CSVs with provenance; calibration artifacts are versioned and tracked; and the
authoritative database **rebuilds from committed inputs with no network access**,
so any user can reconstruct the served state offline. Each ingested product records
its source class (satellite retrieval, reanalysis, derived, or — for the one model
product — explicitly quarantined), its units, and its native resolution, so that a
reanalysis field is never silently conflated with an observation.

---

## 4. Retrieval methods by domain

### 4.1 Water quantity (area, level, volume)

Surface water area is detected from both **optical** (Sentinel-2 normalised
difference water indices) and **radar** (Sentinel-1, per-band edge-buffered Otsu
thresholding with decibel fallbacks, constrained by a Global Surface Water prior and
a slope mask to reject radar shadow and radar-dark desert sand). The two are fused;
the conservative fusion rule is preferred for area and level estimation.

Water **level** is obtained from satellite altimetry where a station exists.
Where it does not, HAPI derives level from area via **hypsometric inversion**: a
calibrated or DEM-derived `area(elevation)` storage curve is inverted to map detected
area to elevation, and elevation to volume via the storage curve, with volume
anchored to the design gross capacity. This is the mechanism that lets HAPI report a
filling trajectory for post-impoundment reservoirs that have no altimetry overlap
with the historical surface-water record.

![](figures/fig_gerd_quantity.png){width=90%}

> **Figure 3.** Filling trajectory of the Grand Ethiopian Renaissance Dam (GERD)
> reconstructed from open sensors alone: water level (548→640 m a.s.l.) and storage
> volume (3.9→73.3 km³) over 2019–2026, derived by hypsometric inversion — an
> independent, auditable storage record for every riparian.

### 4.2 Water quality

From Sentinel-2, HAPI computes red-edge and red-band proxies — a chlorophyll index,
a floating-algae index, a red-reflectance turbidity proxy, and a bloom indicator —
together with a sediment-screened bloom fraction and local bloom hotspots. These are
*proxies*, not calibrated concentrations, and are labelled as such throughout
(Section 5.3).

### 4.3 Surface temperature

Observed water-surface temperature is ingested from Landsat Collection-2 Level-2
Surface Temperature, Sentinel-3 SLSTR, and the dedicated CLMS Lake Surface Water
Temperature product, over the water surface only, with cloud- and
low-water-fraction scenes flagged and excluded from reservoir-wide aggregates.

### 4.4 Evaporation

An open-water evaporation **engineering baseline** is computed with the Penman
combination equation in the McMahon et al. (2013) form [@mcmahon2013], driven by ERA5-Land forcing
and the dynamic Sentinel-2 water area. Every row is flagged for its known
simplifications (heat storage forced to zero; air temperature substituted where
water-surface temperature is unavailable). An independent WaPOR v3 estimate is
carried as a *bracket*, never as a tuning target.

### 4.5 Water mass (GRACE)

Total water storage anomaly (TWSA) is ingested directly from the NASA PO.DAAC JPL
RL06.3Mv04 mascon solution [@watkins2015; @wiese2016] (coastline-resolution-improved
product as primary [@wiese2016]), with
an independent COST-G GravIS combination as a cross-check. TWSA is a basin-scale
water-mass signal in centimetres of equivalent water thickness and is never
conflated with reservoir or groundwater storage.

![](figures/fig_grace_twsa_nile.png){width=90%}

> **Figure 4.** GRACE/GRACE-FO total water storage anomaly for the Nile basin,
> JPL mascon (coastline-resolution-improved), 259 months 2002-04→2026-09, with the
> uncertainty band — the basin-scale water-mass context that complements
> per-reservoir storage.

### 4.6 Kinematics

From the level/volume series HAPI derives percent-filled, net storage change
(dV/dt), and month-resolution propagation lags between connected waterbodies along
the basin flow graph.

---

## 5. Validation and the data-integrity confidence framework

### 5.1 No synthetic data; honest gaps

The foundational rule is that **synthetic data creation is forbidden**. A
reservoir-month without a real observation is dropped, not filled; a provider
outage is a gap, not a fabricated row. The user interface enforces the same
honesty: per-acquisition series break the line across missing acquisitions and
draw hollow markers for partial or low-coverage observations, so a gap can never be
mistaken for a measurement.

### 5.2 Structural limits are stated, not hidden

Several real limits of satellite hydrology are encoded as first-class constraints
rather than papered over: inflow and outflow are **not separable** without a gauge,
so only net dV/dt is reported; propagation lag is month-resolution storage
co-variation, not a sub-daily hydraulic delay; turbidity is a reflectance *proxy*,
not calibrated suspended matter; and a wetland's radar open-water area is not its
total inundated extent. Each of these is surfaced in both the data model and the
interface copy.

### 5.3 Independent cross-sensor validation

Every derived product is checked against an independent sensor or reference:

- **Water-quality proxies vs. CLMS (Figure 5, Table 2).** The in-house Sentinel-2
  red-band turbidity proxy was validated against an external Copernicus Land
  Monitoring Service turbidity record across **53 waterbodies**. The agreement
  scales directly with turbidity, exactly as physics predicts: it is strong on
  turbid, sediment-laden systems (Spearman ρ up to 0.97 at Kainji and Vanderkloof,
  0.96 at Gariep, 0.95 at Roseires; 15 waterbodies at ρ ≥ 0.8) and falls to
  near-zero or negative on the clearest deep great lakes (Edward −0.30, Kivu −0.27),
  which have little turbidity dynamic range. This per-waterbody pattern is shown
  honestly in the interface rather than averaged away — the proxy is trustworthy
  *in proportion to* actual turbidity, and the validation says so explicitly.

- **Radar vs. optical water area.** Sentinel-1 water area is a cloud-independent
  cross-check of the Sentinel-2 optical area. Across the 59 waterbodies with ≥6
  coincident months the two independent estimates agree to a median relative RMSE of
  15.7% of mean area with negligible systematic bias (median +0.5%); divergence is
  largest on small/narrow reservoirs and the Sudd wetland (where C-band sees open
  water only). Disagreement is treated as a signal to investigate, not averaged away.

- **Satellite-altimetry datum verification (worked example; Figure 6, Table 3).**
  Because all served water levels ultimately rest on the vertical datum of the
  altimetry product, we verified it independently. Using ICESat-2 ATL13 along-track
  water-surface heights (EGM2008 orthometric) as an independent reference, we
  cross-checked **all 58 satellite-altimetry targets** across the continental (48),
  Nile (8) and Rufiji (2) deployments. After matching the comparison epoch to remove
  reservoir level-change artifacts, and adjudicating every residual, we find **zero
  genuine vertical-datum offsets**: the altimetry levels are EGM2008-geoid-referenced
  throughout. The 29 geoid-verified targets (|Δ| < 1 m) agree to a mean bias of
  **+0.20 m**, **MAE 0.43 m** and **RMSE 0.51 m**; the 39 targets within ±2 m (MAE
  0.73 m, RMSE 0.93 m, median +0.20 m) span the known ~1 m ATL13–DAHITI time-mismatch
  scatter. Every apparent larger residual is an explained method artifact — a
  reservoir-drawdown sampling difference, a mis-identified neighbouring water body, or
  a reservoir pool absent from the along-track lake mask (so the independent sensor
  measures a different water body entirely, e.g. a downstream river reach). Two
  independent satellite altimeters thus agree on the datum frame. The full method and
  the per-lake results table are provided in the Supplementary Material.

This campaign is itself an instance of the confidence model: it is fully scripted,
re-runnable by any user, and its evidence — not an assertion — is what clears each
waterbody.

![](figures/fig_wq_turbidity_validation.png){width=80%}

> **Figure 5.** Cross-sensor validation of the in-house water-quality proxy —
> Spearman ρ between the Sentinel-2 red-band turbidity proxy and the external CLMS
> turbidity record across 53 waterbodies (Table 2). Agreement scales with turbidity:
> strong on sediment-laden systems (ρ up to 0.97) and near-zero/negative on the
> clearest deep lakes (low turbidity dynamic range).

> **Table 2.** In-house Sentinel-2 turbidity proxy vs. CLMS turbidity, by agreement
> tier (53 waterbodies). The proxy is trustworthy in proportion to actual turbidity.

| Agreement tier | Spearman ρ | Waterbodies | Examples |
| --- | --- | --- | --- |
| Strong | ≥ 0.80 | 15 | Kainji 0.97, Vanderkloof 0.97, Gariep 0.96, Roseires 0.95 |
| Moderate | 0.40–0.79 | 18 | Baringo 0.79, Mangbeto 0.72, Vaal 0.71 |
| Weak (clear deep lakes) | < 0.40 | 20 | Edward −0.30, Kivu −0.27, Nzilo −0.26 |

![](figures/fig_datum_verification.png){width=95%}

> **Figure 6.** Independent ICESat-2 ATL13 (EGM2008) vs DAHITI water level for all 58
> altimetry targets. Points cluster on the 1:1 line (left); 29 targets agree to ≤1 m
> and 39 to ≤2 m, with mean bias +0.20 m and RMSE 0.51 m over the geoid-verified set
> (right, residual distribution). The few large residuals are explained sampling/mask
> artifacts, not datum errors. Table 3 summarises the per-deployment outcome —
> targets, geoid-verified, explained artifacts, and genuine offsets (zero).

> **Table 3.** Altimetry vertical-datum verification summary by deployment (ICESat-2
> ATL13 vs. DAHITI, window-matched). Zero genuine datum offsets across all 58 targets.

| Deployment | Targets | Geoid-verified (≤ 1 m) | Within scatter / explained artifact | Genuine datum offsets |
| --- | --- | --- | --- | --- |
| Continental (9 basins) | 48 | 24 | 24 | 0 |
| Nile | 8 | 5 | 3 | 0 |
| Rufiji | 2 | 0 | 2 | 0 |
| **Total** | **58** | **29** | **29** | **0** |

---

## 6. Coverage and continental demonstration

HAPI currently monitors **60 waterbodies across 11 basins** (Table 4): of these,
29 are fully quantified (a storage trajectory), 30 carry an observed level, and one
is area-only — the Nile (Blue, White and Main
Nile, from Lake Victoria and Lake Tana to Lake Nasser), the Rufiji (Great Ruaha
cascade and the Julius Nyerere Reservoir), the Zambezi (Kariba, Cahora Bassa and
the Malawi/Nyasa lakes), the Volta, the Niger (Kainji, Jebba and tributary
reservoirs), the Senegal, the Orange–Vaal system, the endorheic Lake Chad basin,
the Congo (Rift great lakes and the Lualaba chain), the East African Rift lakes,
and the Limpopo. Waterbodies range from the continent's largest lakes to small
hydropower reservoirs, and the platform reports, per waterbody and honestly, exactly
those products the available sensors support — a quantified storage trajectory where
a level source exists, an observed-level or area-only record where it does not, and
explicit gaps where neither does. Section 8 draws out the hazard-relevant cases.

> **Table 4.** Coverage by basin: number of waterbodies and the product status each
> reaches with the available sensors (generated from the live databases).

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
| E. Afr. Rift | 12 | 0 | 12 | 0 |
| Limpopo | 2 | 2 | 0 | 0 |
| **Total** | **60** | **29** | **30** | **1** |

---

## 7. Access, reuse and reproducibility

- **Live platform.** The public dashboard is served at
  **https://hapi.africa-admir.org** over automatic TLS, read-only, with no Earth
  Engine or server-side computation.
- **Open code.** The full engine and web tiers are released under an open licence at
  https://github.com/elgabry/INWO (a citable Zenodo release will be archived upon
  acceptance).
- **Open derived data.** Per-waterbody derived products are committed as plain-text
  CSVs; calibration curves and provenance are versioned; the authoritative database
  rebuilds from these committed inputs **with no network access**.
- **Reproducible operations.** Daily incremental updates poll only the missing
  completed-month tail and retain prior observations and explicit gaps; every run
  records provenance (code version, options). Validation campaigns are scripted and
  re-runnable (e.g. `verify_continental_datum_atl13.py`).
- **Deployability.** A new basin is brought online by configuration plus a one-time
  seed; the public tier is deployable on a modest VM.

---

## 8. Climate-resilience use cases and roadmap

### 8.1 Use cases

- **Transboundary storage transparency.** On the Nile, HAPI reconstructs the filling
  trajectory of the Grand Ethiopian Renaissance Dam (GERD; Figure 3) from open sensors
  alone, giving every riparian the same independent, auditable storage picture —
  directly addressing the confidence gap of Section 1.
- **Drought and water-mass decline.** Basin-scale GRACE TWSA complements
  reservoir-level records to distinguish surface drawdown from total water-mass loss,
  and long surface-area records capture multi-decadal change such as the dramatic
  variability of Lake Chad (Figure 7), whose open-water extent swings between ~220
  and ~4,850 km² across the 1984–2021 Global Surface Water record — a far more
  nuanced picture than a simple monotonic collapse, which is precisely the kind of
  honest, auditable signal an open platform should surface.
- **Flood and seasonal pulse monitoring.** Per-acquisition area and level layers
  resolve within-month flood pulses that monthly products miss.
- **Water-quality early signals.** Sediment-screened bloom and hotspot tracking, with
  honestly stated proxy limits, flag degradation events for closer inspection.
- **No-gauge and withheld-gauge basins.** By deriving quantity from satellites, HAPI
  democratises water information for basins where gauges are absent or where in-situ
  data are not openly shared.

![](figures/fig_chad_area.png){width=90%}

> **Figure 7.** Lake Chad open-water surface area, JRC Global Surface Water,
> 1984–2021: monthly values and the annual mean, a ~37-year open record of a
> climate-stressed endorheic lake.

### 8.2 Roadmap

Priorities include ratifying additional DEM and gravimetry lineages, promoting
validated independent altimetry sources into the fused level where the evidence
supports it, extending the dedicated-lake water-quality and temperature products,
and broadening basin coverage — each as a configuration-level addition under the
same integrity rules.

---

## 9. Conclusions

HAPI demonstrates that a continental, multi-domain water observatory can be built
for Africa's shared basins from open satellite and reanalysis data alone, and that
doing so *openly* — open source, open data, reproducible, with synthetic data
forbidden and gaps shown honestly — is what makes the resulting information
trustworthy enough to share across boundaries and to act on under climate stress.
The confidence does not come from asserting accuracy; it comes from making every
number auditable and independently reproducible, and from validating each product
against an independent sensor — as in the ICESat-2 datum verification that clears
the altimetry frame on evidence. We offer HAPI as both a working platform and a
model for open, cooperative, resilience-oriented water monitoring.

---

## Data availability

Derived per-waterbody products are released as committed CSV files in the project
repository (https://github.com/elgabry/INWO); the authoritative database is
reconstructable from these inputs with no network access. Primary input data are
openly available from their providers (Table 1). The derived-data products will be
archived in a public repository (Zenodo) with a citable DOI upon acceptance.

## Code availability

The HAPI engine and web application are openly released at
https://github.com/elgabry/INWO; the version corresponding to this manuscript is
commit `7a8cac1`. A citable software release (Zenodo DOI) will be archived upon
acceptance.

## Supplementary Material

**S1 — Satellite-altimetry datum verification.** Full method and the complete
per-lake results table for the ICESat-2 ATL13 vs DAHITI cross-check of all 58
targets (Section 5.3, Figure 6, Table 3), including the window-matching and
time-matched procedures and the per-residual adjudication. The verification is fully
scripted and re-runnable from the released code.

## Author contributions

*CRediT (to finalise with the author list).* M. N. Elgabry: conceptualization,
methodology, software, data curation, validation, writing — original draft. [Co-author
initials]: *[assign roles]* — e.g. methodology, software, validation, writing — review
and editing, supervision, funding acquisition. All authors reviewed and approved the
manuscript.

## Competing interests

The authors declare no competing interests.

## Acknowledgements

Developed and operated by NRIAG and ADMiR. We acknowledge the open-data providers
whose freely licensed missions and products make HAPI possible: the EU Copernicus
programme and ESA (Sentinel-1/-2/-3 and the Copernicus Land Monitoring Service),
NASA and partners (Landsat, GRACE/GRACE-FO, ICESat-2, SWOT), DGFI-TUM (DAHITI),
Theia/CNES (Hydroweb), ECMWF/C3S (ERA5-Land), FAO (WaPOR), the EC-JRC (Global
Surface Water), and Google Earth Engine.

## References

<!--
References are managed in `references.bib` (BibTeX) and resolved by Pandoc
citeproc at build time — the list below is produced automatically from the
in-text citation keys. Do NOT hand-maintain a numbered list here.

  pandoc HAPI_platform_paper.md --citeproc --bibliography references.bib \
    --resource-path=.:figures -o HAPI_manuscript.pdf

Three entries still carry a "VERIFY" note in references.bib (the CLMS LWQ/LSWT
product citation, WaPOR v3 edition, GEOGloWS and COST-G/GravIS canonical papers) —
confirm those before submission rather than invent a DOI. Add a HAPI/INWO
self-citation (software DOI via Zenodo) once minted.
-->

::: {#refs}
:::
