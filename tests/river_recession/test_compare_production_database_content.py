from __future__ import annotations

import csv
import json
from pathlib import Path

from scripts.river_recession import compare_production_database_content as content_diff


def _by_id(rows):
    return {row["comparison_id"]: row for row in rows}


def test_logical_hash_is_order_independent_and_uses_only_selected_fields():
    left = [
        {"id": 2, "value": 4.5, "created_at": "first"},
        {"id": 1, "value": None, "created_at": "first"},
    ]
    right = [
        {"id": 1, "value": None, "created_at": "changed"},
        {"id": 2, "value": 4.5, "created_at": "changed"},
    ]

    assert content_diff.logical_hash(left, ("id", "value")) == content_diff.logical_hash(
        right, ("id", "value")
    )
    right[1]["value"] = 4.6
    assert content_diff.logical_hash(left, ("id", "value")) != content_diff.logical_hash(
        right, ("id", "value")
    )


def test_live_database_connection_is_query_only_without_immutable_flag():
    with content_diff.read_only_connection(content_diff.CURRENT_DB) as connection:
        assert connection.execute("PRAGMA query_only").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM climate_monthly").fetchone()[0] == 22_590


def test_repository_content_diff_documents_schema_update_and_core_matches():
    before = content_diff.sha256(content_diff.CURRENT_DB)
    rows = content_diff.build_report()
    after = content_diff.sha256(content_diff.CURRENT_DB)
    indexed = _by_id(rows)

    assert before == after
    assert len(rows) == 44
    assert indexed["DB-PHYSICAL-APPROVED-BASELINE"]["classification"] == (
        "PHYSICAL_DATABASE_CHECKSUM_CHANGED"
    )
    assert indexed["DB-SCHEMA-VERSION"]["classification"] == "LEGITIMATE_SCHEMA_UPDATE"

    table_rows = [row for row in rows if row["comparison_id"].startswith("DB-TABLE-")]
    assert len(table_rows) == len(content_diff.TABLES)
    assert all(row["current_row_count"] == row["baseline_row_count"] for row in table_rows)
    assert all(row["current_duplicate_count"] == row["baseline_duplicate_count"] for row in table_rows)
    assert all(row["current_logical_sha256"] == row["baseline_logical_sha256"] for row in table_rows)

    altimetry = indexed["DB-TABLE-altimetry_readings"]
    assert altimetry["current_units"] == "m"
    assert altimetry["current_source_classes"] == "SATELLITE_RETRIEVAL"
    assert "nasser_alti_hydroweb_lnasser" in altimetry["current_product_versions"]
    assert indexed["DB-TABLE-dataset_lineage"]["latest_ingestion_run_id"]

    water = indexed["DB-TABLE-water_quality"]
    assert water["comparison_status"] == "MATCH_WITH_SCHEMA_DIFFERENCE"
    assert water["classification"] == "LEGITIMATE_SCHEMA_UPDATE_COMMON_LOGICAL_CONTENT_MATCH"
    assert water["schema_added_fields"] == "hotspot_lat|hotspot_lon"
    water_nulls = json.loads(water["current_null_counts_json"])
    assert water_nulls["hotspot_lon"] == 448
    assert water_nulls["hotspot_lat"] == 448
    assert '"reservoir_id":"NASSER_NUBIA"' in water["evidence"]
    assert '"reservoir_id":"TANA"' in water["evidence"]
    assert water["evidence"].count('"date":"2026-06-01"') == 2

    for comparison_id in (
        "EXTRACT-RAINFALL", "EXTRACT-GRACE", "EXTRACT-RESERVOIR",
        "EXTRACT-HYDROLOGY-STATIONS", "EXTRACT-HYDROLOGY-OBSERVATIONS",
        "EXTRACT-DATA-SOURCE-MANIFEST", "SOURCE-CLIMATE-ROUNDTRIP",
        "SOURCE-GRACE-ROUNDTRIP",
    ):
        assert indexed[comparison_id]["comparison_status"] == "MATCH"

    water_checksum = indexed["CHECKSUM-WATER-QUALITY"]
    assert water_checksum["comparison_status"] == "DIFFERENCE_DETECTED"
    assert water_checksum["classification"].startswith("LEGITIMATE_SCHEMA_UPDATE_")
    evidence = json.loads(water_checksum["evidence"])
    assert evidence["matched"] == 3
    assert evidence["changed"] == 2
    assert evidence["unresolved"] == 0

    assert indexed["HYDROLOGY-MEASURED-DISCHARGE"]["current_row_count"] == 0
    assert indexed["LIMITATION-EXACT-APPROVED-BASELINE"]["comparison_status"] == (
        "CANNOT_COMPARE"
    )


def test_atomic_csv_has_declared_columns_and_no_implicit_fields(tmp_path: Path):
    rows = [content_diff.blank_row(
        comparison_id="TEST", domain="test", comparison_status="MATCH"
    )]
    output = tmp_path / "diff.csv"
    content_diff.write_csv_atomic(output, rows)

    with output.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        assert tuple(reader.fieldnames or ()) == content_diff.FIELDS
        written = list(reader)
    assert len(written) == 1
    assert written[0]["comparison_id"] == "TEST"
    assert not (tmp_path / ".diff.csv.tmp").exists()
