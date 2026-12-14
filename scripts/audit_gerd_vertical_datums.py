#!/usr/bin/env python3
"""Produce a formal, fail-closed GERD vertical-datum audit package."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import h5py

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.analytics.reservoir_governance import audit_vertical_datum, load_datum_registry  # noqa: E402
from core.ingestion.reservoir_altimetry_collectors import sha256_file  # noqa: E402

DEFAULT_REGISTRY = ROOT / "config/reservoir_vertical_datums.yaml"
DEFAULT_OUTPUT = ROOT / "outputs/basin_kinematics_v2/gerd/vertical_datum_audit.json"
DEFAULT_PROVIDER_REQUEST = ROOT / "outputs/basin_kinematics_v2/gerd/dahiti_provider_datum_request.md"


def write_provider_request(path: Path = DEFAULT_PROVIDER_REQUEST) -> Path:
    request = """# DAHITI provider-information request: target 27208

Please confirm for DAHITI target **27208 — Grand Ethiopian Renaissance Dam, Reservoir**:

- water-level product and reference-processing/software version;
- exact vertical reference and height type (ellipsoidal, orthometric, or provider-specific);
- reference ellipsoid, geoid model/version, and tide system;
- applied mission-specific orbit, atmospheric, tide, and geophysical corrections;
- harmonization method across CryoSat-2, ICESat-2, Sentinel-3B, SWOT, and any other contributors;
- whether mission/track/pass lineage is available per observation;
- uncertainty definition for the harmonized series; and
- scientific interpretation of the reported metre unit.

INWO will keep these observations as `REFERENCE_PENDING_DATUM_VALIDATION` until this metadata and a
versioned GERD target-datum transformation have been scientifically approved.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(request, encoding="utf-8")
    return path


def _decode(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def build_audit(registry_path: Path) -> dict:
    registry = load_datum_registry(registry_path)
    dahiti_csv = ROOT / "data/altimetry/dahiti_gerd_27208.csv"
    atl13_paths = sorted((ROOT / "data/altimetry/icesat2_raw").glob("*.h5"))
    atl13_sample = atl13_paths[-1] if atl13_paths else None
    atl13_metadata = None
    if atl13_sample:
        with h5py.File(atl13_sample, "r") as source:
            height_attrs = {}
            ellipsoidal_attrs = {}
            for beam in ("gt1l", "gt1r", "gt2l", "gt2r", "gt3l", "gt3r"):
                if beam in source and "ht_ortho" in source[beam]:
                    height_attrs = {
                        key: _decode(source[beam]["ht_ortho"].attrs.get(key))
                        for key in ("description", "long_name", "units", "source")
                    }
                    if "ht_water_surf" in source[beam]:
                        ellipsoidal_attrs = {
                            key: _decode(source[beam]["ht_water_surf"].attrs.get(key))
                            for key in ("description", "long_name", "units", "source")
                        }
                    break
            atl13_metadata = {
                "sample_path": str(atl13_sample.resolve()),
                "sample_sha256": sha256_file(atl13_sample),
                "granule_count": len(atl13_paths),
                "product_doi": _decode(source.attrs.get("identifier_product_doi")),
                "short_name": _decode(source.attrs.get("short_name")),
                "time_coverage_start": _decode(source.attrs.get("time_coverage_start")),
                "time_coverage_end": _decode(source.attrs.get("time_coverage_end")),
                "ht_ortho": height_attrs,
                "ht_water_surf": ellipsoidal_attrs,
            }
    raw_directory = ROOT / "outputs/basin_kinematics_v2/gerd/provider_metadata/dahiti_27208"
    provider_metadata = []
    for path in sorted(raw_directory.glob("*.json")):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        provider_metadata.append({"path": str(path.resolve()), "sha256": sha256_file(path), "value": value})
    metadata_text = json.dumps(provider_metadata, sort_keys=True).lower()
    datum_terms = [term for term in ("datum", "geoid", "ellipsoid", "orthometric") if term in metadata_text]
    source_audits = {
        key: asdict(audit_vertical_datum(registry, reservoir_id="GERD", source_datum_key=key))
        for key in (
            "dahiti_27208",
            "atl13_v007_ht_ortho",
            "atl13_v007_ht_water_surf",
            "swot_lakesp_d_wse",
        )
    }
    return {
        "audit_version": "gerd-vertical-datum-audit-v1",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "reservoir_id": "GERD",
        "status": "REFERENCE_PENDING_DATUM_VALIDATION",
        "target_datum": registry["target_datums"]["GERD"],
        "source_audits": source_audits,
        "dahiti": {
            "target_id": 27208,
            "local_path": str(dahiti_csv.resolve()),
            "local_sha256": sha256_file(dahiti_csv) if dahiti_csv.exists() else None,
            "provider_datum_metadata_present_in_csv": False,
            "captured_provider_metadata_files": len(provider_metadata),
            "datum_terms_found": datum_terms,
            "metadata_establishes_exact_vertical_reference": False,
            "decision": "NOT_ELIGIBLE_FOR_VERIFICATION",
            "format_audit": {
                "api_target_metadata_json": "CAPTURED" if provider_metadata else "REAL_HOST_COLLECTION_REQUIRED",
                "api_water_level_json": "CAPTURED" if provider_metadata else "REAL_HOST_COLLECTION_REQUIRED",
                "local_csv": "INSPECTED_NO_EXACT_DATUM_METADATA",
                "ascii_header": "NOT_AVAILABLE_IN_LOCAL_OR_CAPTURED_PROVIDER_OUTPUT",
                "netcdf_attributes": "NOT_AVAILABLE_IN_LOCAL_OR_CAPTURED_PROVIDER_OUTPUT",
                "provider_documentation": "EXACT_TARGET_DATUM_NOT_ESTABLISHED",
            },
        },
        "atl13": atl13_metadata,
        "swot": {
            "collection": "SWOT_L2_HR_LakeSP_D",
            "collection_concept_id": "C3233944983-POCLOUD",
            "local_feature_files": len(list((ROOT / "data/altimetry/swot_lakesp_d").glob("**/*.shp"))),
            "decision": "COLLECTOR_DEVELOPMENT_SHADOW_ONLY",
        },
        "required_decisions": [
            "Approve the GERD production target vertical datum and realization.",
            "Obtain DAHITI target 27208 provider datum/tide-system metadata.",
            "Approve a versioned DAHITI-to-GERD transformation with uncertainty.",
            "Approve EGM2008 mean-tide ATL13 ht_ortho compatibility or transformation.",
            "Approve SWOT LakeSP_D WGS84-ellipsoid compatibility or transformation.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = build_audit(args.registry)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".partial")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    write_provider_request()
    print(json.dumps({**report, "output_path": str(args.output.resolve())}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
