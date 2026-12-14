# HAPI — an open satellite water observatory for African river basins

HAPI is an open-source, open-data water observatory covering **60 waterbodies across
11 African river basins** (Nile, Rufiji, Zambezi, Volta, Niger, Senegal, Orange, Lake
Chad, Congo, East African Rift and Limpopo). It derives water **quantity** (surface
area, level and storage), **quality** proxies, **surface temperature** and basin-scale
**total water storage** from openly licensed satellite and reanalysis data alone —
Sentinel-1/-2/-3, Landsat, GRACE/GRACE-FO, ICESat-2, SWOT, DAHITI, the Copernicus Land
Monitoring Service, ERA5-Land and WaPOR.

**Live portal:** https://hapi.africa-admir.org
**Data Descriptor (manuscript):** [`docs/paper/`](docs/paper/HAPI_scientific_data.md)

## Design principles

- **No synthetic data.** Missing acquisitions remain explicit gaps; nothing is
  interpolated or fabricated.
- **Independent cross-sensor validation** of every derived product (e.g. a 53-waterbody
  water-quality cross-check against CLMS, a 58-target ICESat-2 vertical-datum
  verification, and a Sentinel-1 vs Sentinel-2 area cross-check).
- **Two-tier architecture.** An on-premises engine computes against Google Earth Engine
  and writes an authoritative database; a lightweight, GEE-free public tier serves a
  read-only snapshot and recomputes nothing.

## Repository layout

| Path | Contents |
|---|---|
| `core/` | Observatory engine: API routers, analytics, ingestion, database schema |
| `scripts/` | Build, analysis and validation scripts (per-domain products, calibration, validation campaigns) |
| `config/` | Declarative basin/waterbody registries and configuration (no secrets) |
| `calibration/` | Versioned hypsometric storage curves |
| `tests/` | GEE-free regression tests |
| `docs/paper/` | The *Scientific Data* Data Descriptor, figures and references |

## Quick start

```bash
# public, read-only web tier (GEE-free) — serves a published database snapshot
pip install -r requirements-light.txt
INWO_DB=inwo_light.sqlite uvicorn core.api.app_light:app --port 8080

# full engine (requires Google Earth Engine authentication + the geospatial stack)
pip install -r requirements.txt
python -m pytest tests/ -q          # fast, GEE-free regression tests
```

The authoritative database rebuilds from committed inputs with no network access; the
derived observational data are distributed separately (see **Data availability**).

## Data availability

The derived per-waterbody records (CSV) and the database snapshots are archived with a
citable DOI — see `docs/paper/` (DOI to be assigned on publication). This repository
contains the **code**, configuration and manuscript; it does not vendor the full
observational dataset.

## Citation

If you use HAPI, please cite the Data Descriptor (see `CITATION.cff`).

## License

Released under the MIT License (see `LICENSE`). *Note: MIT is a sensible default for
open scientific software; change it here and in the manuscript if your institution
requires a different licence (e.g. Apache-2.0 for code, CC-BY-4.0 for data).*

## Acknowledgements

Developed and operated by NRIAG and ADMiR, on open data from ESA/Copernicus, NASA and
partners, DGFI-TUM (DAHITI), Theia/CNES (Hydroweb), ECMWF/C3S, FAO, the EC-JRC and
Google Earth Engine.
