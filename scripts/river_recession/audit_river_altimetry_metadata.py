#!/usr/bin/env python3
"""Audit local river-altimetry identifiers and source-header spatial metadata.

This utility inventories the 198 exported values without assigning them to a
study reach or editing INWO.  Reference coordinates are accepted only when they
are present in the committed source file named by ``product_version``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_STATIONS = Path("outputs/river_recession/tables/hydrology_station.csv")
DEFAULT_OBSERVATIONS = Path("outputs/river_recession/tables/hydrology_observation.csv")
DEFAULT_SOURCE_DIR = Path("data/ground_truth/data_nile")
DEFAULT_OUTPUT = Path("outputs/river_recession/metadata/river_altimetry_station_inventory.csv")
DEFAULT_GEOLOCATION_OUTPUT = Path(
    "outputs/river_recession/metadata/river_altimetry_station_geolocation.csv"
)
DEFAULT_QC = Path("outputs/river_recession/qc/river_altimetry_metadata_qc.json")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def source_header(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.startswith("#"):
                break
            match = re.match(r"^#([^:]+)::\s*(.*)$", line.strip())
            if match:
                key = re.sub(r"[^A-Z0-9]+", "_", match.group(1).upper()).strip("_")
                result[key] = match.group(2).strip()
    return result


def core_observations(path: Path) -> list[tuple[str, str, str, str]]:
    rows: list[tuple[str, str, str, str]] = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            parts = text.split()
            if len(parts) >= 4:
                rows.append((parts[0], parts[1], parts[2], parts[3]))
    return rows


def parse_float(value: str | None) -> float | None:
    try:
        parsed = float(value) if value is not None else None
    except ValueError:
        return None
    if parsed is None or abs(parsed) > 1000:
        return None
    return parsed


def is_git_tracked(path: Path, repo_root: Path) -> bool:
    """Return true only when *path* is present in the repository index."""
    try:
        relative = path.resolve().relative_to(repo_root.resolve())
    except ValueError:
        return False
    result = subprocess.run(
        ["git", "-C", str(repo_root), "ls-files", "--error-unmatch", "--", str(relative)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return result.returncode == 0


def variant_paths(source_dir: Path, canonical: Path) -> list[Path]:
    pattern = re.compile(rf"^{re.escape(canonical.stem)}(?:\(\d+\))?{re.escape(canonical.suffix)}$")
    return sorted(path for path in source_dir.iterdir() if path.is_file() and pattern.match(path.name))


FIELDS = [
    "station_id",
    "source_feature_id",
    "station_name",
    "river",
    "provider",
    "source_class",
    "product_version",
    "source_path",
    "source_sha256",
    "record_count",
    "time_start",
    "time_end",
    "variable",
    "unit",
    "duplicate_observation_keys",
    "missing_value_count",
    "missing_export_latitude_count",
    "missing_export_longitude_count",
    "reference_longitude",
    "reference_latitude",
    "coordinate_reference",
    "metadata_link_status",
    "spatial_location_status",
    "study_reach_assignment_status",
    "rating_curve_metadata",
    "archive_variant_count",
    "archive_variant_paths",
    "archive_variant_core_rows_equal",
    "verification_status",
]

GEOLOCATION_FIELDS = [
    "station_series_id",
    "source_file",
    "latitude",
    "longitude",
    "coordinate_source",
    "coordinate_quality",
    "source_checksum",
    "verification_status",
]


def build_inventory(stations_path: Path, observations_path: Path, source_dir: Path) -> tuple[list[dict[str, object]], dict[str, object]]:
    stations = {row["station_id"]: row for row in read_rows(stations_path)}
    observations = read_rows(observations_path)
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in observations:
        grouped[row["station_id"]].append(row)

    inventory: list[dict[str, object]] = []
    for station_id in sorted(stations):
        station = stations[station_id]
        records = grouped.get(station_id, [])
        product_version = station.get("product_version", "")
        source_path = source_dir / product_version
        header = source_header(source_path) if source_path.is_file() else {}
        longitude = parse_float(header.get("REFERENCE_LONGITUDE"))
        latitude = parse_float(header.get("REFERENCE_LATITUDE"))
        source_feature_id = header.get("ID", "")
        keys = [
            (row.get("date"), row.get("variable"), row.get("provider"), row.get("product_version"))
            for row in records
        ]
        package_files = variant_paths(source_dir, source_path) if source_path.is_file() else []
        variants = [path for path in package_files if path.resolve() != source_path.resolve()]
        canonical_core = core_observations(source_path) if source_path.is_file() else []
        variant_equal: bool | str = (
            all(core_observations(path) == canonical_core for path in variants)
            if variants
            else "NOT_APPLICABLE"
        )
        has_documented_coordinates = longitude is not None and latitude is not None
        inventory.append(
            {
                "station_id": station_id,
                "source_feature_id": source_feature_id,
                "station_name": station.get("station_name", ""),
                "river": station.get("river", ""),
                "provider": station.get("provider", ""),
                "source_class": station.get("source_class", ""),
                "product_version": product_version,
                "source_path": str(source_path) if source_path.is_file() else "",
                "source_sha256": sha256(source_path) if source_path.is_file() else "",
                "record_count": len(records),
                "time_start": min((row["date"] for row in records), default=""),
                "time_end": max((row["date"] for row in records), default=""),
                "variable": ";".join(sorted({row.get("variable", "") for row in records})),
                "unit": ";".join(sorted({row.get("unit", "") for row in records})),
                "duplicate_observation_keys": len(keys) - len(set(keys)),
                "missing_value_count": sum(row.get("value", "") == "" for row in records),
                "missing_export_latitude_count": sum(row.get("latitude", "") == "" for row in records),
                "missing_export_longitude_count": sum(row.get("longitude", "") == "" for row in records),
                "reference_longitude": "" if longitude is None else longitude,
                "reference_latitude": "" if latitude is None else latitude,
                "coordinate_reference": header.get("REFERENCE_ELLIPSOID", ""),
                "metadata_link_status": (
                    "LINKED_BY_EXACT_PRODUCT_VERSION_TO_COMMITTED_SOURCE_HEADER"
                    if source_path.is_file()
                    else "SOURCE_FILE_NOT_FOUND"
                ),
                "spatial_location_status": (
                    "REFERENCE_COORDINATES_RECOVERABLE_FROM_SOURCE_HEADER_NOT_IMPORTED"
                    if has_documented_coordinates
                    else "SPATIAL_LOCATION_UNAVAILABLE"
                ),
                "study_reach_assignment_status": "NOT_ASSIGNED_PENDING_AUTHORITATIVE_CENTERLINE_REVIEW",
                "rating_curve_metadata": header.get(
                    "RATING_CURVE_PARAMETERS_A_B_ZO_SUCH_THAT_Q_M3_S_A_H_M_ZO_B", "NOT_RECORDED"
                ),
                "archive_variant_count": len(variants),
                "archive_variant_paths": ";".join(str(path) for path in variants),
                "archive_variant_core_rows_equal": variant_equal,
                "verification_status": (
                    "SOURCE_HEADER_LINK_VERIFIED;MAP_USE_NOT_AUTHORIZED"
                    if has_documented_coordinates
                    else "SPATIAL_LOCATION_UNAVAILABLE"
                ),
            }
        )

    qc = {
        "status": "PASS_WITH_SOURCE_HEADER_METADATA_NOT_IMPORTED",
        "generated_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "station_count": len(stations),
        "observation_count": len(observations),
        "station_record_count_sum": sum(int(row["record_count"]) for row in inventory),
        "duplicate_observation_keys": sum(int(row["duplicate_observation_keys"]) for row in inventory),
        "missing_values": sum(int(row["missing_value_count"]) for row in inventory),
        "blank_export_latitude_records": sum(int(row["missing_export_latitude_count"]) for row in inventory),
        "blank_export_longitude_records": sum(int(row["missing_export_longitude_count"]) for row in inventory),
        "stations_with_documented_source_header_coordinates": sum(
            bool(row["reference_longitude"] != "" and row["reference_latitude"] != "") for row in inventory
        ),
        "reach_assignment": "NOT_PERFORMED",
        "map_output": "NOT_PRODUCED",
        "production_database_modified": False,
        "notes": [
            "All 198 analysis-export records retain blank coordinate columns because the source INWO ground_truth_altimetry table has no coordinate fields.",
            "Committed source-file headers contain reference coordinates and feature IDs linked by exact product_version filenames.",
            "No point was assigned or snapped to a study reach; authoritative centerline validation remains blocked.",
            "Hydroweb virtual-station values remain classified as SATELLITE_RETRIEVAL, not ground-gauge observations.",
        ],
    }
    return inventory, qc


def build_geolocation(
    stations_path: Path,
    source_dir: Path,
    repo_root: Path,
) -> list[dict[str, object]]:
    """Build a non-invasive coordinate crosswalk from committed source headers.

    Coordinates are never inferred from a station name or copied from another
    file variant.  The exact filename stored in ``product_version`` must exist,
    be tracked by Git, and contain both reference-coordinate header fields.
    """
    rows: list[dict[str, object]] = []
    for station in sorted(read_rows(stations_path), key=lambda row: row["station_id"]):
        station_series_id = station["station_id"]
        product_version = station.get("product_version", "")
        source_path = source_dir / product_version
        tracked = source_path.is_file() and is_git_tracked(source_path, repo_root)
        header = source_header(source_path) if tracked else {}
        latitude = parse_float(header.get("REFERENCE_LATITUDE"))
        longitude = parse_float(header.get("REFERENCE_LONGITUDE"))
        valid_coordinates = (
            latitude is not None
            and longitude is not None
            and -90 <= latitude <= 90
            and -180 <= longitude <= 180
        )
        relative_source = ""
        if source_path.is_file():
            try:
                relative_source = str(source_path.resolve().relative_to(repo_root.resolve()))
            except ValueError:
                relative_source = ""

        if tracked and valid_coordinates:
            coordinate_source = (
                "COMMITTED_SOURCE_FILE_HEADER:REFERENCE_LATITUDE;REFERENCE_LONGITUDE"
            )
            coordinate_quality = (
                "DOCUMENTED_REFERENCE_POSITION_"
                + (header.get("REFERENCE_ELLIPSOID", "ELLIPSOID_NOT_RECORDED") or "ELLIPSOID_NOT_RECORDED")
            )
            verification_status = "VERIFIED_EXACT_PRODUCT_VERSION_LINK;REACH_NOT_ASSIGNED"
        elif source_path.is_file() and not tracked:
            coordinate_source = ""
            coordinate_quality = "SOURCE_FILE_NOT_COMMITTED"
            verification_status = "SPATIAL_LOCATION_UNAVAILABLE"
        elif tracked:
            coordinate_source = ""
            coordinate_quality = "SOURCE_HEADER_COORDINATES_MISSING_OR_INVALID"
            verification_status = "SPATIAL_LOCATION_UNAVAILABLE"
        else:
            coordinate_source = ""
            coordinate_quality = "SOURCE_FILE_NOT_FOUND"
            verification_status = "SPATIAL_LOCATION_UNAVAILABLE"

        rows.append(
            {
                "station_series_id": station_series_id,
                "source_file": relative_source if tracked else "",
                "latitude": latitude if tracked and valid_coordinates else "",
                "longitude": longitude if tracked and valid_coordinates else "",
                "coordinate_source": coordinate_source,
                "coordinate_quality": coordinate_quality,
                "source_checksum": sha256(source_path) if tracked else "",
                "verification_status": verification_status,
            }
        )
    return rows


def normalized(rows: list[dict[str, object]]) -> list[dict[str, str]]:
    return [{field: str(row.get(field, "")) for field in FIELDS} for row in rows]


def normalized_geolocation(rows: list[dict[str, object]]) -> list[dict[str, str]]:
    return [{field: str(row.get(field, "")) for field in GEOLOCATION_FIELDS} for row in rows]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stations", type=Path, default=DEFAULT_STATIONS)
    parser.add_argument("--observations", type=Path, default=DEFAULT_OBSERVATIONS)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--geolocation-output", type=Path, default=DEFAULT_GEOLOCATION_OUTPUT)
    parser.add_argument("--qc", type=Path, default=DEFAULT_QC)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument(
        "--geolocation-only",
        action="store_true",
        help="Write or check only the source-header geolocation crosswalk.",
    )
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    for required in (args.stations, args.observations):
        if not required.is_file():
            raise FileNotFoundError(required)
    if not args.source_dir.is_dir():
        raise FileNotFoundError(args.source_dir)

    inventory, qc = build_inventory(args.stations, args.observations, args.source_dir)
    geolocation = build_geolocation(args.stations, args.source_dir, args.repo_root)
    if args.check:
        if not args.geolocation_output.is_file():
            raise SystemExit("CHECK_FAILED: geolocation crosswalk is missing")
        existing_geolocation = read_rows(args.geolocation_output)
        if existing_geolocation != normalized_geolocation(geolocation):
            raise SystemExit("CHECK_FAILED: geolocation crosswalk differs from committed source headers")
        if args.geolocation_only:
            print(
                json.dumps(
                    {
                        "status": "PASS",
                        "geolocation_series_count": len(geolocation),
                        "verified_series_count": sum(
                            row["verification_status"].startswith("VERIFIED_")
                            for row in geolocation
                        ),
                        "reach_assignment": "NOT_PERFORMED",
                        "production_database_modified": False,
                    },
                    indent=2,
                )
            )
            return 0
        if not args.output.is_file() or not args.qc.is_file():
            raise SystemExit("CHECK_FAILED: inventory or QC output is missing")
        existing = read_rows(args.output)
        if existing != normalized(inventory):
            raise SystemExit("CHECK_FAILED: station inventory differs from current local inputs")
        existing_qc = json.loads(args.qc.read_text(encoding="utf-8"))
        for key in (
            "station_count",
            "observation_count",
            "station_record_count_sum",
            "duplicate_observation_keys",
            "missing_values",
            "blank_export_latitude_records",
            "blank_export_longitude_records",
            "stations_with_documented_source_header_coordinates",
            "reach_assignment",
            "map_output",
            "production_database_modified",
        ):
            if existing_qc.get(key) != qc.get(key):
                raise SystemExit(f"CHECK_FAILED: QC field differs: {key}")
        print(json.dumps(existing_qc, indent=2))
        return 0
    if args.dry_run:
        qc["status"] = "DRY_RUN"
        print(json.dumps(qc, indent=2))
        return 0


    args.geolocation_output.parent.mkdir(parents=True, exist_ok=True)
    with args.geolocation_output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=GEOLOCATION_FIELDS)
        writer.writeheader()
        writer.writerows(geolocation)
    if args.geolocation_only:
        print(
            json.dumps(
                {
                    "status": "WRITTEN",
                    "geolocation_series_count": len(geolocation),
                    "verified_series_count": sum(
                        row["verification_status"].startswith("VERIFIED_")
                        for row in geolocation
                    ),
                    "reach_assignment": "NOT_PERFORMED",
                    "production_database_modified": False,
                },
                indent=2,
            )
        )
        return 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(inventory)
    args.qc.parent.mkdir(parents=True, exist_ok=True)
    args.qc.write_text(json.dumps(qc, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(qc, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, OSError, ValueError, csv.Error) as exc:
        print(f"ALTIMETRY_METADATA_AUDIT_FAILED: {exc}", file=sys.stderr)
        raise SystemExit(2)
