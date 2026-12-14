#!/usr/bin/env python3
"""Export and verify a complete column dictionary for the analysis SQLite database.

The database is always opened through SQLite's read-only URI.  This utility does
not build, migrate, or modify either the INWO production database or the separate
river-recession analysis database.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sqlite3
import sys
from pathlib import Path


DEFAULT_DATABASE = Path("outputs/river_recession/database/river_recession_analysis.sqlite")
DEFAULT_OUTPUT = Path("outputs/river_recession/metadata/data_dictionary.csv")
DEFAULT_MANIFEST = Path("outputs/river_recession/metadata/data_dictionary_manifest.json")


TABLE_DESCRIPTIONS = {
    "study_run": "Reproducible analysis-run identity and immutable input/configuration fingerprints.",
    "data_source": "Dataset-level provenance, licensing, coverage, units, and ingestion status.",
    "processing_method": "Versioned processing-method identity, parameters, and source-code fingerprint.",
    "river_reach": "Planned or authoritative river-reach records; geometry remains empty while RR-DATA-001 is blocked.",
    "cross_section": "Fixed cross-section definitions after an authoritative centerline exists.",
    "satellite_scene": "Sensor-specific scene inventory and valid-coverage metadata.",
    "water_extent_observation": "Sensor-specific water-extent metrics linked to a scene and processing method.",
    "cross_section_observation": "Per-scene water intersections and width metrics at a fixed cross-section.",
    "reach_water_metric": "Temporally aggregated descriptive water metrics for a reach.",
    "rainfall_basin_daily": "True daily basin rainfall aggregates only; intentionally empty when daily source data are absent.",
    "rainfall_basin_monthly": "Stored monthly basin context kept separate by source product.",
    "hydrology_station": "Station or satellite virtual-station identity and source classification.",
    "hydrology_observation": "Hydrologic values with observation/model and source-class labels retained.",
    "reservoir_context_observation": "Reservoir level, area, storage, filling, or net-storage-change context from INWO.",
    "grace_context_observation": "Regional GRACE/GRACE-FO total-water-storage-anomaly context at native/effective support.",
    "raster_asset": "Raster asset registry with CRS, no-data, lineage, and checksum fields.",
    "vector_asset": "Vector asset registry with layer, CRS, geometry version, lineage, and checksum fields.",
    "figure_asset": "Figure registry linked to source datasets and covered time interval.",
    "quality_flag": "Controlled quality-flag definitions and applicability.",
    "processing_log": "Append-only analysis processing events; not the INWO production ingestion log.",
}


COLUMN_DESCRIPTIONS = {
    "run_id": "Stable identifier for one analysis or ingestion run.",
    "started_at": "Run start timestamp in ISO-8601 form.",
    "status": "Controlled run, processing, or asset state.",
    "config_checksum": "SHA-256 fingerprint of the declarative study configuration.",
    "source_db_sha256": "SHA-256 fingerprint of the read-only INWO source database.",
    "git_commit": "Repository commit recorded when the result was produced.",
    "notes": "Non-interpretive technical notes.",
    "dataset_id": "Stable source-dataset identifier.",
    "provider": "Dataset provider retained from source metadata.",
    "product_name": "Provider product name.",
    "product_version": "Product, release, collection, or source-file version identifier.",
    "source_class": "Controlled class: OBSERVATION, SATELLITE_RETRIEVAL, REANALYSIS, MODEL, ASSIMILATED_MODEL, DERIVED, or hydrography/context equivalent.",
    "spatial_resolution": "Native or effective spatial support stated by the source.",
    "temporal_resolution": "Native/stored temporal support; it does not imply a finer observation interval.",
    "time_start": "Inclusive source or aggregation interval start.",
    "time_end": "Inclusive source or aggregation interval end.",
    "retrieval_date": "Date the local source was obtained or registered.",
    "local_path_or_asset_id": "Traceable local path or provider asset identifier.",
    "checksum": "Content checksum when a local immutable object exists.",
    "variables_used": "Source variables used by this package.",
    "units": "Units stated by the dataset-level manifest.",
    "license": "License or access-terms status.",
    "citation": "Provider citation or authoritative landing page.",
    "quality_notes": "Non-interpretive coverage, quality, or limitation notes.",
    "processing_status": "Current ingestion or processing state.",
    "ingestion_run_id": "Source ingestion/build lineage identifier.",
    "method_id": "Stable processing-method identifier.",
    "method_version": "Version of a processing method.",
    "parameters_json": "Serialized processing parameters.",
    "source_code_path": "Repository path of the implementation.",
    "source_code_checksum": "SHA-256 fingerprint of the implementation at execution.",
    "reach_id": "Stable English identifier of a configured river reach.",
    "name_en": "English display name.",
    "name_ar": "Arabic display name.",
    "geometry_wkt": "Geometry encoded as WKT; null while authoritative geometry is blocked.",
    "geometry_status": "Authority/review state of the stored geometry.",
    "centerline_version": "Version identifier of the authoritative centerline geometry.",
    "source_dataset_id": "Dataset identifier from which the record or scene originates.",
    "quality_flag": "Controlled or source-retained quality state.",
    "cross_section_id": "Stable identifier of a fixed cross-section.",
    "chainage_km": "Distance along the oriented reach centerline from its defined origin.",
    "azimuth": "Cross-section direction clockwise from grid/geodetic north as documented by the method.",
    "creation_method": "Documented cross-section generation method.",
    "length_m": "Full fixed cross-section length.",
    "active_status": "Whether the cross-section is active for production measurements.",
    "scene_id": "Stable provider or package scene identifier.",
    "sensor": "Sensor/platform identity retained separately.",
    "observation_date": "Actual acquisition or observation date/time.",
    "coverage_fraction": "Fraction of requested spatial support covered by the scene.",
    "valid_pixel_fraction": "Fraction of the support valid after official and documented quality masks.",
    "quality_flags": "Delimited quality states retained with the record.",
    "observation_id": "Stable identifier of a derived observation.",
    "mask_type": "Sensor-specific or documented consensus-mask class.",
    "water_surface_area_km2": "Observed water-mask area in an equal-area calculation CRS.",
    "valid_area_fraction": "Fraction of reach/AOI area valid for observation.",
    "uncertainty_or_spread": "Recorded uncertainty or descriptive spread; interpretation depends on metric/method.",
    "processing_method_id": "Versioned processing method used to derive the asset or value.",
    "total_wetted_width_m": "Sum of all water-intersection segment lengths along the fixed section.",
    "main_channel_width_m": "Length of the largest connected water segment along the fixed section.",
    "wetted_segment_count": "Count of spatially separate water segments along the section.",
    "left_bank_position_m": "Position of the first water intersection measured from the section origin.",
    "right_bank_position_m": "Position of the last water intersection measured from the section origin.",
    "wetted_fraction": "Total wetted length divided by full section length.",
    "valid_observation_fraction": "Fraction of the cross-section support valid for observation.",
    "metric_id": "Stable identifier of one reach metric record.",
    "metric_name": "Controlled descriptive reach-metric name.",
    "value": "Numeric value; interpret only with variable/metric and unit columns.",
    "unit": "Unit attached to the individual value.",
    "sensor_coverage": "Sensors and coverage represented in an aggregate metric.",
    "observation_count": "Number of valid source observations in the aggregate.",
    "basin_id": "Stable contributing-basin analysis identifier.",
    "date": "Actual daily or observation date/time.",
    "daily_rainfall_mm": "Basin daily precipitation accumulation from the named product.",
    "valid_grid_fraction": "Fraction of basin grid support valid for aggregation.",
    "month": "Stored calendar month (YYYY-MM); not a daily observation.",
    "variable": "Controlled variable name retained from/assigned to the source series.",
    "monthly_total_mm": "Monthly precipitation total only when source variable and units support it.",
    "anomaly_mm": "Absolute monthly difference from an approved same-month reference.",
    "anomaly_percent": "Relative monthly difference from an approved same-month reference.",
    "historical_percentile": "Rank percentile among comparable periods when sample size is adequate.",
    "station_id": "Stable ground- or virtual-station identifier.",
    "station_name": "Source/display station or virtual-station name.",
    "river": "River name recorded in station metadata.",
    "latitude": "Reference latitude from documented station metadata; null if unavailable in the imported table.",
    "longitude": "Reference longitude from documented station metadata; null if unavailable in the imported table.",
    "provisional_status": "Whether the source record is provisional or final as declared by source metadata.",
    "observation_or_model": "Explicit classification separating observation/retrieval and model products.",
    "reservoir_id": "Stable INWO reservoir identifier.",
    "source": "Provider/source identity attached to the value.",
    "uncertainty": "Source or method uncertainty when available; null is unknown, not zero.",
    "processing_version": "Version of the source or derived processing applied to the value.",
    "region_id": "Stable large-basin/region identifier used for coarse GRACE context.",
    "dataset_version": "GRACE/GRACE-FO product or processing version.",
    "twsa_cm": "Total-water-storage anomaly as centimeters equivalent water height.",
    "uncertainty_cm": "Product uncertainty in centimeters equivalent water height when available.",
    "spatial_support": "Native/effective support; prevents interpretation as a precise point value.",
    "asset_id": "Stable registry identifier for an output or retained source asset.",
    "datetime": "Asset acquisition/valid datetime.",
    "href": "Local path or controlled asset reference.",
    "crs": "Coordinate reference system identifier/WKT.",
    "nodata": "Explicit raster no-data encoding; no-data must not be interpreted as zero.",
    "path": "Package-relative output path.",
    "layer_name": "Vector layer name inside a container such as GeoPackage.",
    "geometry_version": "Version/fingerprint of geometry used by the asset.",
    "figure_id": "Stable figure identifier.",
    "source_dataset_ids": "Delimited source dataset identifiers represented in the figure.",
    "flag_id": "Stable controlled quality-flag identifier.",
    "severity": "Quality-flag severity.",
    "description": "Human-readable non-interpretive definition.",
    "applies_to": "Table, variable, method, or asset class to which the flag applies.",
    "log_id": "Monotonic analysis processing-log key.",
    "timestamp": "Processing-event timestamp in ISO-8601 form.",
    "stage": "Pipeline stage emitting the processing event.",
    "message": "Technical event message without causal interpretation.",
    "source_ref": "Source asset, dataset, or code reference associated with the event.",
}


UNIT_HINTS = {
    "chainage_km": "km",
    "azimuth": "degree",
    "length_m": "m",
    "coverage_fraction": "fraction_0_1",
    "valid_pixel_fraction": "fraction_0_1",
    "water_surface_area_km2": "km2",
    "valid_area_fraction": "fraction_0_1",
    "total_wetted_width_m": "m",
    "main_channel_width_m": "m",
    "wetted_segment_count": "count",
    "left_bank_position_m": "m",
    "right_bank_position_m": "m",
    "wetted_fraction": "fraction_0_1",
    "valid_observation_fraction": "fraction_0_1",
    "observation_count": "count",
    "daily_rainfall_mm": "mm/day",
    "valid_grid_fraction": "fraction_0_1",
    "monthly_total_mm": "mm/month",
    "anomaly_mm": "mm/month",
    "anomaly_percent": "percent",
    "historical_percentile": "percentile_0_100",
    "latitude": "degree_north",
    "longitude": "degree_east",
    "twsa_cm": "cm_equivalent_water_height",
    "uncertainty_cm": "cm_equivalent_water_height",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def connect_read_only(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        raise FileNotFoundError(path)
    uri = path.resolve().as_uri() + "?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    connection.execute("PRAGMA query_only=ON")
    return connection


def dictionary_rows(connection: sqlite3.Connection) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    tables = [
        row[0]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
    ]
    for table in tables:
        row_count = connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
        foreign_keys = {
            fk[3]: (fk[2], fk[4])
            for fk in connection.execute(f'PRAGMA foreign_key_list("{table}")')
        }
        for cid, name, declared_type, not_null, default, pk in connection.execute(
            f'PRAGMA table_info("{table}")'
        ):
            fk_table, fk_column = foreign_keys.get(name, ("", ""))
            description = COLUMN_DESCRIPTIONS.get(
                name, f"Schema field '{name}'; no narrower semantic definition is encoded in SQLite."
            )
            if name == "uncertainty" and table == "reservoir_context_observation":
                unit_hint = "same_or_source_defined_unit"
            elif name == "value" or name == "unit":
                unit_hint = "see_record_unit" if name == "value" else "unit_identifier"
            elif name == "uncertainty_or_spread":
                unit_hint = "same_as_metric_or_method_defined"
            else:
                unit_hint = UNIT_HINTS.get(name, "")
            rows.append(
                {
                    "table_name": table,
                    "table_description": TABLE_DESCRIPTIONS.get(table, "Analysis database table."),
                    "table_row_count": row_count,
                    "production_state": "POPULATED_CONTEXT_ONLY" if row_count else "PLANNED_EMPTY",
                    "column_ordinal": cid + 1,
                    "column_name": name,
                    "declared_type": declared_type or "UNDECLARED",
                    "not_null": bool(not_null),
                    "primary_key_ordinal": pk,
                    "default_value": "" if default is None else default,
                    "foreign_key_table": fk_table,
                    "foreign_key_column": fk_column,
                    "unit_or_domain": unit_hint,
                    "null_semantics": "NOT_ALLOWED" if not_null or pk else "UNKNOWN_OR_NOT_AVAILABLE; NEVER_ZERO_FILLED",
                    "description": description,
                }
            )
    return rows


FIELDS = [
    "table_name",
    "table_description",
    "table_row_count",
    "production_state",
    "column_ordinal",
    "column_name",
    "declared_type",
    "not_null",
    "primary_key_ordinal",
    "default_value",
    "foreign_key_table",
    "foreign_key_column",
    "unit_or_domain",
    "null_semantics",
    "description",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def normalized(rows: list[dict[str, object]]) -> list[dict[str, str]]:
    return [{field: str(row.get(field, "")) for field in FIELDS} for row in rows]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--check", action="store_true", help="Verify an existing dictionary against the read-only database.")
    parser.add_argument("--dry-run", action="store_true", help="Inspect schema and report counts without writing files.")
    args = parser.parse_args()

    with connect_read_only(args.database) as connection:
        rows = dictionary_rows(connection)
    table_count = len({row["table_name"] for row in rows})
    result = {
        "status": "ok",
        "database": str(args.database),
        "database_sha256": sha256(args.database),
        "table_count": table_count,
        "column_count": len(rows),
        "output": str(args.output),
        "database_access": "read_only",
    }

    if args.check:
        if not args.output.is_file():
            raise SystemExit(f"CHECK_FAILED: missing {args.output}")
        current = read_csv(args.output)
        if current != normalized(rows):
            raise SystemExit("CHECK_FAILED: data dictionary does not match the current analysis schema")
        if not args.manifest.is_file():
            raise SystemExit(f"CHECK_FAILED: missing {args.manifest}")
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        if manifest.get("database_sha256") != result["database_sha256"]:
            raise SystemExit("CHECK_FAILED: dictionary manifest database checksum differs")
        print(json.dumps(result, indent=2))
        return 0

    if args.dry_run:
        result["status"] = "dry_run"
        print(json.dumps(result, indent=2))
        return 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, sqlite3.Error, ValueError) as exc:
        print(f"DATA_DICTIONARY_FAILED: {exc}", file=sys.stderr)
        raise SystemExit(2)
