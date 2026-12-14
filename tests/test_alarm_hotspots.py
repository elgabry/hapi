"""Alarm behavior for observed, map-linked local bloom hotspots."""
import sqlite3

from core.api.alarms import _evaluate


def _database_with_latest_hotspot():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("""CREATE TABLE reservoir_kinematics(
        asset_id TEXT, percent_filled REAL, net_flow_cms REAL,
        fused_elevation_masl REAL, calculated_volume_km3 REAL, timestamp TEXT)""")
    conn.execute("""CREATE TABLE water_quality(
        reservoir_id TEXT, date TEXT, turbid_frac REAL, bloom_scr_frac REAL,
        bloom_frac REAL, hotspot_area_km2 REAL, hotspot_lon REAL, hotspot_lat REAL)""")
    conn.execute("""CREATE TABLE water_quality_hotspot(
        reservoir_id TEXT, date TEXT, hotspot_rank INTEGER, longitude REAL,
        latitude REAL, local_score REAL, area_km2 REAL)""")
    conn.execute("""INSERT INTO water_quality VALUES(
        'TANA', '2026-06-01', 0.0, 0.0035, 0.0068, 6.172, 37.214, 11.921)""")
    conn.executemany("""INSERT INTO water_quality_hotspot VALUES(?,?,?,?,?,?,?)""", [
        ('TANA', '2026-06-01', 1, 37.214, 11.921, 0.112, 2.4),
        ('TANA', '2026-06-01', 2, 37.384, 11.804, 0.099, 1.7),
    ])
    return conn


def test_local_hotspot_alarm_is_latest_and_map_linked():
    conn = _database_with_latest_hotspot()
    alarms = _evaluate("TANA", {
        "display_name": "Lake Tana",
        "quality": {"local_hotspot_alert_area_km2": 1.0},
    }, conn)
    conn.close()

    local = next(alarm for alarm in alarms if alarm.code == "LOCAL_BLOOM_HOTSPOT")
    assert local.observed_at == "2026-06-01"
    assert local.severity == "warning"
    assert local.location is not None
    assert local.location.label == "Satellite local-anomaly #1"
    assert local.location.longitude == 37.214
    assert local.location.latitude == 11.921
    assert [(item.rank, item.longitude, item.latitude) for item in local.locations] == [
        (1, 37.214, 11.921), (2, 37.384, 11.804),
    ]
    assert "2 local areas highlighted" in local.message
    assert "6.172 km²" in local.value


def test_small_hotspot_does_not_raise_local_bloom_alarm():
    conn = _database_with_latest_hotspot()
    conn.execute("UPDATE water_quality SET hotspot_area_km2=0.999")
    alarms = _evaluate("TANA", {
        "display_name": "Lake Tana",
        "quality": {"local_hotspot_alert_area_km2": 1.0},
    }, conn)
    conn.close()

    assert all(alarm.code != "LOCAL_BLOOM_HOTSPOT" for alarm in alarms)


def test_rapid_storage_alarm_reports_observed_volume_not_equivalent_flow():
    conn = _database_with_latest_hotspot()
    conn.executemany("""INSERT INTO reservoir_kinematics VALUES(?,?,?,?,?,?)""", [
        ("GERD", 70.0, -578.7, 620.0, 55.0, "2026-05-01T00:00:00"),
        ("GERD", 68.0, -578.7, 619.0, 53.5, "2026-06-01T00:00:00"),
    ])
    alarms = _evaluate("GERD", {
        "display_name": "GERD",
        "hypsometry": {"gross_capacity_km3": 10.0, "fsl_m": 640.0},
    }, conn)
    conn.close()

    rapid = next(alarm for alarm in alarms if alarm.code == "RAPID_DRAWDOWN")
    assert rapid.value == "-1.50 km³ since the previous monthly observation"
    assert "m³/s" not in rapid.value
