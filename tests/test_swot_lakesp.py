"""SWOT LakeSP ingestion adapter -- GEE/network-free unit tests.

Covers the QC gate (quality/partial/dark-water/fill rejection with per-reason
counts), the governed-record mapping (EGM2008 WSE only; unvalidated fields
never ingested), and the config/registry integrity of the resolved PLD ids.
"""
from pathlib import Path

import yaml

from core.ingestion import swot_lakesp as SW

ROOT = Path(__file__).resolve().parent.parent

HEADER = ("lake_id,time_str,wse,wse_u,area_total,quality_f,"
          "dark_frac,partial_f,xovr_cal_q,collection_shortname")


def _csv(*rows):
    return "\n".join([HEADER, *rows])


def test_qc_gate_keeps_good_and_suspect_counts_rejects():
    text = _csv(
        "1230198772,2026-01-05T10:00:00Z,629.41,0.08,320.5,0,0.05,0,0,SWOT_L2_HR_LakeSP_D",   # good
        "1230198772,2026-01-15T10:00:00Z,-999999999999.0,,,0,0.0,0,0,SWOT_L2_HR_LakeSP_D",     # fill wse
        "1230198772,2026-01-26T10:00:00Z,629.10,0.07,318.0,2,0.05,0,0,SWOT_L2_HR_LakeSP_D",    # degraded quality
        "1230198772,2026-01-28T10:00:00Z,629.05,0.07,318.0,-999,0.05,0,0,SWOT_L2_HR_LakeSP_D", # fill quality
        "1230198772,2026-02-05T10:00:00Z,629.00,0.07,200.0,1,0.05,1,0,SWOT_L2_HR_LakeSP_D",    # suspect+partial: KEPT
        "1230198772,2026-02-15T10:00:00Z,628.90,0.07,315.0,0,0.80,0,0,SWOT_L2_HR_LakeSP_D",    # dark water
        "1230198772,no_data,628.80,0.07,315.0,0,0.05,0,0,SWOT_L2_HR_LakeSP_D",                 # bad time
    )
    kept, rejects = SW.parse_passes(text)
    assert len(kept) == 2
    assert kept[0].wse_m == 629.41 and kept[0].wse_u_m == 0.08
    # a partial suspect pass is a valid WSE on a connected pool; flags RECORDED
    assert kept[1].partial_f == 1 and kept[1].quality_f == 1
    assert rejects == {"fill_or_implausible_wse": 1, "bad_quality_f": 2,
                       "dark_water": 1, "bad_time": 1}


def test_invalid_uncertainty_stays_null_never_fabricated():
    text = _csv("123,2026-01-05T10:00:00Z,629.41,-1.0,320.5,0,0.05,0,0,X")
    kept, _ = SW.parse_passes(text)
    assert kept[0].wse_u_m is None


def test_empty_response_yields_no_rows():
    kept, rejects = SW.parse_passes("")
    assert kept == [] and all(v == 0 for v in rejects.values())


def test_to_records_governed_mapping():
    text = _csv("1230198772,2026-01-05 10:00:00,629.41,0.08,320.5,0,0.05,0,0,SWOT_L2_HR_LakeSP_D")
    kept, _ = SW.parse_passes(text)
    [rec] = SW.to_records("GERD", "gerd_alti_swot_1230198772", kept)
    assert rec.reservoir_id == "GERD"
    assert rec.station_id == "gerd_alti_swot_1230198772"
    assert rec.observation_date == "2026-01-05T10:00:00"
    assert rec.level_m == 629.41 and rec.uncertainty_m == 0.08
    assert rec.provider == "SWOT"
    assert rec.provider_version == "SWOT_L2_HR_LakeSP_D"
    assert rec.provider_record_id.startswith("1230198772@")


def test_unvalidated_storage_fields_are_not_requested():
    # The Version D release note marks the in-product storage-change fields
    # UNVALIDATED; the adapter must not even request them from Hydrocron.
    assert "storage" not in SW.FIELDS


def test_swot_lakes_config_covers_both_registries():
    cfg = yaml.safe_load((ROOT / "config" / "swot_lakes.yaml").read_text())["lakes"]
    for reg in ("reservoirs.yaml", "config/reservoirs_rufiji.yaml"):
        for asset in yaml.safe_load((ROOT / reg).read_text())["reservoirs"]:
            assert asset in cfg, f"{asset} missing from config/swot_lakes.yaml"
            entry = cfg[asset]
            # either a resolved 10-digit PLD id or an explicit documented absence
            if entry.get("lake_id"):
                assert str(entry["lake_id"]).isdigit()
                assert entry.get("pld_name") is not None or entry.get("notes")
            else:
                assert entry.get("notes"), f"{asset}: absence must be documented"
