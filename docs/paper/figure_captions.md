# HAPI manuscript — figure & table captions

Publication-ready captions for the figures and tables in
`HAPI_platform_paper.md`, numbered in order of first appearance. All items are
generated from real committed data or the live system (provenance in
`figures/FIGURES.md`); none contains synthetic values.

## Figures

**Figure 1.** The HAPI continental portal (https://hapi.africa-admir.org).
**(a)** The 11-basin landing map: each marker is a monitored waterbody, with the
platform's live headline statistics — 60 waterbodies, 29 with a quantified storage
trajectory, 30 with an observed level. **(b)** A per-waterbody detail view showing
the observed water-level history and the Sentinel-1 surface-area record. The public
tier serves these views read-only, with no server-side computation.

**Figure 2.** The HAPI two-tier open architecture. Open satellite and reanalysis
data feed the on-premises Tier-1 engine (Google Earth Engine plus direct mission
ingestion), which performs all retrieval under the data-integrity guardrails (no
synthetic data; honest gaps; independent cross-sensor validation) and writes an
authoritative, version-controlled database. A read-only snapshot (a full copy or a
~30 MB slim variant) is published to the GEE-free, computation-free Tier-2 public
web tier, which serves — but never recomputes — the continental portal.

**Figure 3.** Filling trajectory of the Grand Ethiopian Renaissance Dam (GERD)
reconstructed from open sensors alone. Water level (548 → 640 m a.s.l., left axis)
and storage volume (3.9 → 73.3 km³, right axis) over 2019–2026, derived by
hypsometric inversion of fused radar/optical surface area — an independent,
auditable storage record available to every riparian.

**Figure 4.** GRACE/GRACE-FO total water storage anomaly for the Nile basin (JPL
mascon, coastline-resolution-improved), 259 monthly values from April 2002 to
September 2026, with the 1-σ uncertainty band. This basin-scale water-mass signal
complements the per-reservoir storage records.

**Figure 5.** Cross-sensor validation of the in-house water-quality proxy. Spearman
rank correlation between the Sentinel-2 red-band turbidity proxy and the external
Copernicus Land Monitoring Service turbidity record, per waterbody (53 waterbodies
with ≥ 8 coincident months; Table 2). Agreement scales directly with turbidity:
strong on sediment-laden systems (ρ = 0.97 at Kainji and Vanderkloof, 0.96 at Gariep,
0.95 at Roseires; 15 waterbodies at ρ ≥ 0.8, green) and falling to near-zero or
negative on the clearest deep great lakes (Edward −0.30, Kivu −0.27, red), which have
little turbidity dynamic range. The platform shows this per-waterbody pattern honestly
rather than averaging it away.

**Figure 6.** Independent vertical-datum verification of the satellite altimetry.
ICESat-2 ATL13 along-track water-surface heights (EGM2008 orthometric) versus the
DAHITI water level, window-matched over 2023–2026, for all 58 altimetry targets
(48 continental, 8 Nile, 2 Rufiji; Table 3). *Left:* the 1:1 scatter — points cluster
on the identity line across the full 58–2 222 m range; green points agree to ≤ 1 m,
amber to 1–2 m (within the known ATL13–DAHITI scatter), and the red points are the
explained artifacts (reservoir-drawdown sampling, a mis-identified neighbouring water
body, or a reservoir pool absent from the along-track lake mask so ATL13 measures a
downstream river reach, e.g. GERD, Merowe, Kidatu). *Right:* the residual distribution
— 29 of 58 targets within ± 1 m (mean bias + 0.20 m, MAE 0.43 m, RMSE 0.51 m); 39
within ± 2 m. No residual survives as a genuine datum offset; two independent satellite
altimeters agree on the frame.

**Figure 7.** Lake Chad open-water surface area from the JRC Global Surface Water
record, 1984–2021 (monthly values, blue; annual mean, red). The ~37-year open record
shows pronounced interannual variability between ~220 and ~4 850 km² — a nuanced
picture, not a simple monotonic collapse, which is precisely the kind of honest,
auditable signal an open platform should surface.

## Tables

**Table 1.** Open satellite and reanalysis data sources integrated by HAPI, by
domain, with each source's role in the platform. All sources are openly licensed.

**Table 2.** Per-waterbody Spearman correlation of the Sentinel-2 red-band turbidity
proxy against the CLMS turbidity reference (the data underlying Figure 5).

**Table 3.** Altimetry vertical-datum verification summary by deployment: number of
targets, those geoid-verified to ≤ 1 m (window-matched), those within the ATL13–DAHITI
scatter or explained as artifacts, and genuine datum offsets. Across all 58 targets,
zero genuine offsets.

**Table 4.** Coverage by basin: the number of monitored waterbodies and the product
status each reaches with the available sensors (a quantified storage trajectory, an
observed level, or an area-only record). Generated from the live basin databases:
60 waterbodies across 11 basins — 29 quantified, 30 observed-level, 1 area-only.
