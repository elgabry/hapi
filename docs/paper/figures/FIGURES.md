# HAPI paper — figures & tables (provenance)

All items are generated from **real committed data / live system** by
`scripts/paper/make_figures.py`, `make_architecture_fig.py`, `make_datum_fig.py`
and a Playwright capture of the live site. No values are synthetic. Regenerate:

```bash
python scripts/paper/make_figures.py          # Table 2, Table 4, Figs 4–7
python scripts/paper/make_architecture_fig.py # Fig 2
python scripts/paper/make_datum_fig.py        # Fig 3, Table 3  (needs datum result JSONs)
```

| ID | File | Caption (draft) | Data provenance |
|---|---|---|---|
| **Fig 1a** | `fig1a_portal_landing.png` | HAPI continental portal — 11-basin landing map with live headline statistics (60 waterbodies, 29 quantified, 30 observed-level). | Live site `https://hapi.africa-admir.org` (Playwright, 2× DPR) |
| **Fig 1b** | `fig1b_basin_detail.png` | Per-waterbody detail view (level history + surface-area record). | Live site |
| **Fig 2** | `fig_architecture.png` | HAPI two-tier open architecture: on-premises compute engine, authoritative DB, read-only snapshot, GEE-free public web tier, continental portal. | Schematic (rendered) |
| **Fig 3** | `fig_gerd_quantity.png` | GERD filling trajectory (level + storage volume) reconstructed from open sensors by hypsometric inversion, 2019–2026. | `reservoir_kinematics` (Nile DB) |
| **Fig 4** | `fig_grace_twsa_nile.png` | GRACE/GRACE-FO total water storage anomaly for the Nile basin (JPL mascon, CRI), 2002–2026. | `data/grace/podaac_regional_twsa.csv` |
| **Fig 5** | `fig_wq_turbidity_validation.png` | In-house Sentinel-2 red-band turbidity proxy validated against CLMS turbidity across 53 waterbodies; agreement scales with turbidity (strong on sediment-laden systems, near-zero on clear great lakes). | `data/water_quality/clms_lwq300_archive_dekadal.csv` × `*_s2_monthly.csv` |
| **Fig 6** | `fig_datum_verification.png` | Independent ICESat-2 ATL13 (EGM2008) vs DAHITI water level for all 58 altimetry targets: 1:1 agreement (29/58 within ±1 m; bias +0.20 m, MAE 0.43 m, RMSE 0.51 m); residuals are explained sampling/mask artifacts. | `data/atl13_datum_results.csv` (committed; from `verify_continental_datum_atl13.py` continental + Nile + Rufiji) |
| **Fig 7** | `fig_chad_area.png` | Lake Chad open-water surface area, JRC Global Surface Water, 1984–2021 (monthly + annual mean). | `data/water_area_jrc/CHAD_jrc_monthly.csv` |
| **Table 1** | *(in-text)* | Open data sources integrated by HAPI, by domain. | `config/`, ingestion modules |
| **Table 2** | `table4_wq_turbidity_validation.{csv,md}` | Per-waterbody Spearman ρ of the S2 turbidity proxy vs CLMS (filename keeps `table4_` prefix; renders as manuscript Table 2). | as Fig 5 |
| **Table 3** | `table3_datum_verification.{csv,md}` | Altimetry datum verification summary per deployment: targets, geoid-verified, explained artifacts, genuine offsets (= 0). | datum results |
| **Table 4** | `table2_coverage.{csv,md}` | Coverage by basin: waterbodies and product status (quantified / observed-level / area-only). Filename keeps `table2_` prefix; renders as manuscript Table 4. | 11 basin DBs + registries |

**Key real numbers (this run):** 60 waterbodies / 11 basins; 29 quantified, 30
observed-level, 1 area-only. WQ proxy: 53 waterbodies scored, 15 strong (ρ≥0.8),
top Kainji & Vanderkloof 0.97, Gariep 0.96, Roseires 0.95; clear great lakes
near-zero/negative (Edward −0.30, Kivu −0.27). GERD: 548→640 m, 3.9→73.3 km³.
Lake Chad: 220–4851 km² (1984–2021). GRACE Nile: 259 months (2002-04→2026-09).
Datum: 58 altimetry targets, **0 genuine vertical-datum offsets**.
