"""Milestone-0 provenance/lineage foundation (INWO-FOUND-001).

GEE-free, fast. Covers:
  - the 6 new tables exist after a build,
  - source_class / revision_state CHECK constraints REJECT invalid values,
  - sha256() returns a full 64-hex digest (not the old 16),
  - config loaders parse source_class.yaml / datasets.yaml and reject an unknown
    source_class,
  - lineage is populated from REAL products (registry + lineage non-empty, every
    lineage.source_class is in the enum), and estimated_inflow/outflow stay NULL.

Real data only. DB-backed tests SKIP (never fail) when the observatory DB has
not been built. The IntegrityError tests use an isolated in-memory DB built from
the tracked schema DDL -- a labelled test fixture, NEVER the production DB path.
"""
import importlib.util
import sqlite3
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "data" / "inwo_observatory.sqlite"
SCHEMA = ROOT / "core" / "db" / "schema.sql"


def _db_ready():
    """True only if the observatory DB exists AND carries the M0 lineage schema.

    A *stale* pre-M0 DB (exists but has no dataset_lineage table, or old
    truncated checksums) must SKIP these assertions, not false-fail -- the same
    skip-never-fail intent as skip-on-absent stated in the module docstring.
    Rebuild with `python scripts/build_observatory_db.py` to run them.
    """
    if not DB.exists():
        return False
    try:
        con = sqlite3.connect(DB)
        try:
            return con.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' "
                "AND name='dataset_lineage'").fetchone() is not None
        finally:
            con.close()
    except sqlite3.Error:
        return False


DB_READY = _db_ready()

NEW_TABLES = ["dataset_registry", "ingestion_run", "dataset_lineage",
              "revision_event", "data_gap", "raster_asset"]
SOURCE_CLASSES = {"OBSERVATION", "SATELLITE_RETRIEVAL", "REANALYSIS",
                  "MODEL", "ASSIMILATED_MODEL", "DERIVED"}


def _load_build_module():
    spec = importlib.util.spec_from_file_location(
        "build_observatory_db", ROOT / "scripts" / "build_observatory_db.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ---- sha256 helper --------------------------------------------------------

def test_sha256_returns_full_digest(tmp_path):
    m = _load_build_module()
    f = tmp_path / "x.txt"
    f.write_bytes(b"hello inwo")
    digest = m.sha256(f)
    assert digest is not None
    assert len(digest) == 64, f"expected full 64-hex sha256, got {len(digest)}"
    assert all(ch in "0123456789abcdef" for ch in digest)
    # deterministic & matches hashlib full digest
    import hashlib
    assert digest == hashlib.sha256(b"hello inwo").hexdigest()


def test_sha256_missing_file_is_none(tmp_path):
    m = _load_build_module()
    assert m.sha256(tmp_path / "nope.txt") is None


# ---- config loaders -------------------------------------------------------

def test_source_class_loader_parses_six_values():
    m = _load_build_module()
    names = m.load_source_classes()
    assert set(names) == SOURCE_CLASSES


def test_datasets_loader_parses_and_all_classes_valid():
    m = _load_build_module()
    datasets = m.load_datasets()
    assert datasets, "datasets.yaml seeded empty"
    for did, d in datasets.items():
        assert d["source_class"] in SOURCE_CLASSES, did
    # integrity: groundwater (GWSA) stays UNregistered until its milestone.
    # grace_twsa IS registered (INWO-GRACE-001) as an anomaly SATELLITE_RETRIEVAL
    # -- but it must NEVER be labelled groundwater.
    assert not any(k.startswith("gwsa") for k in datasets)
    if "grace_twsa" in datasets:
        g = datasets["grace_twsa"]
        assert g["source_class"] == "SATELLITE_RETRIEVAL"   # never groundwater
        assert g["is_anomaly"] == 1 and g.get("requires_baseline") == 1
        assert "groundwater" not in (g.get("variable", "") + g.get("title", "")).lower()
    # ERA5-Land IS now registered (INWO-M2-ERA5-001) -- as REANALYSIS, NEVER an
    # observation (Rule 11). If present it must carry the REANALYSIS class.
    if "era5_land_monthly" in datasets:
        e = datasets["era5_land_monthly"]
        assert e["source_class"] == "REANALYSIS"            # never OBSERVATION
        assert e["provider"] == "ECMWF"


def test_datasets_loader_rejects_unknown_source_class(tmp_path):
    m = _load_build_module()
    bad = tmp_path / "datasets_bad.yaml"
    bad.write_text(
        "datasets:\n"
        "  bogus_ds:\n"
        "    title: x\n    provider: p\n    variable: v\n    unit: u\n"
        "    source_class: NOT_A_CLASS\n"
        "    native_support: point\n    temporal_res: monthly\n"
        "    storage_kind: tabular\n")
    with pytest.raises(ValueError):
        m.load_datasets(bad)


def test_source_class_loader_rejects_unknown(tmp_path):
    m = _load_build_module()
    bad = tmp_path / "sc_bad.yaml"
    bad.write_text("source_class:\n  MADE_UP:\n    description: nope\n")
    with pytest.raises(ValueError):
        m.load_source_classes(bad)


# ---- CHECK constraints (isolated in-memory FIXTURE DB, never production) ---

def _fixture_db_from_schema():
    """Build an isolated in-memory DB from the tracked schema DDL.

    LABELLED TEST FIXTURE: constructed purely to exercise the CHECK
    constraints; it is in-memory and NEVER touches data/inwo_observatory.sqlite
    or any ingest path.
    """
    ddl = SCHEMA.read_text()
    conn = sqlite3.connect(":memory:")
    # Load only the lineage/registry/run tables we need; skip SpatiaLite geometry
    # manifest comments. executescript tolerates the full file's CREATE TABLEs.
    stmts = [s.strip() for s in ddl.split(";") if s.strip().upper().startswith("CREATE TABLE")]
    for s in stmts:
        conn.execute(s + ";")
    return conn


def _insert_lineage(conn, source_class="DERIVED", revision_state="final"):
    conn.execute(
        "INSERT INTO ingestion_run(run_id,dataset_id,dataset_version,processing_version,"
        "param_hash,status,git_commit) VALUES('r','d','v','pv','ph','completed','g')")
    conn.execute(
        "INSERT INTO dataset_lineage(dataset_id,dataset_version,provider,variable,unit,"
        "time_start,time_end,spatial_support,source_class,processing_method,"
        "processing_version,coverage,revision_state,ingestion_run_id,checksum,git_commit) "
        "VALUES('d','v','p','var','u','a','b','point',?,'m','pv',1.0,?,'r','c','g')",
        (source_class, revision_state))


def test_check_rejects_bad_source_class():
    conn = _fixture_db_from_schema()
    with pytest.raises(sqlite3.IntegrityError):
        _insert_lineage(conn, source_class="BOGUS_CLASS")


def test_check_rejects_bad_revision_state():
    conn = _fixture_db_from_schema()
    with pytest.raises(sqlite3.IntegrityError):
        _insert_lineage(conn, revision_state="NOT_A_STATE")


def test_check_accepts_valid_enum_values():
    conn = _fixture_db_from_schema()
    _insert_lineage(conn, source_class="SATELLITE_RETRIEVAL", revision_state="preliminary")
    n = conn.execute("SELECT COUNT(*) FROM dataset_lineage").fetchone()[0]
    assert n == 1


# ---- built-DB assertions (skip if DB absent) ------------------------------

@pytest.mark.skipif(not DB_READY, reason="observatory DB not built with M0 lineage schema")
def test_new_tables_exist():
    conn = sqlite3.connect(DB)
    have = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    for t in NEW_TABLES:
        assert t in have, f"missing table {t}"


@pytest.mark.skipif(not DB_READY, reason="observatory DB not built with M0 lineage schema")
def test_registry_and_lineage_populated_from_real_products():
    conn = sqlite3.connect(DB)
    assert conn.execute("SELECT COUNT(*) FROM dataset_registry").fetchone()[0] > 0
    assert conn.execute("SELECT COUNT(*) FROM dataset_lineage").fetchone()[0] > 0
    # every lineage source_class is in the controlled vocabulary
    bad = conn.execute(
        "SELECT COUNT(*) FROM dataset_lineage WHERE source_class NOT IN "
        "('OBSERVATION','SATELLITE_RETRIEVAL','REANALYSIS','MODEL','ASSIMILATED_MODEL','DERIVED')"
    ).fetchone()[0]
    assert bad == 0
    # each lineage row references a real registered dataset and a real run
    orphan = conn.execute(
        "SELECT COUNT(*) FROM dataset_lineage l "
        "LEFT JOIN dataset_registry r ON l.dataset_id=r.dataset_id "
        "WHERE r.dataset_id IS NULL").fetchone()[0]
    assert orphan == 0, "lineage row without a registered dataset"


@pytest.mark.skipif(not DB_READY, reason="observatory DB not built with M0 lineage schema")
def test_scientific_classification_integrity():
    conn = sqlite3.connect(DB)
    reg = dict(conn.execute("SELECT dataset_id, source_class FROM dataset_registry"))
    # hypsometry (curve inversion / residual) MUST be DERIVED, never an observation
    assert reg["hypsometry_curve"] == "DERIVED"
    # radar altimetry + JRC area + Sentinel-2 are SATELLITE_RETRIEVAL
    assert reg["altimetry_water_level"] == "SATELLITE_RETRIEVAL"
    assert reg["jrc_surface_area"] == "SATELLITE_RETRIEVAL"
    assert reg["water_quality_s2"] == "SATELLITE_RETRIEVAL"


@pytest.mark.skipif(not DB_READY, reason="observatory DB not built with M0 lineage schema")
def test_inflow_outflow_remain_null():
    conn = sqlite3.connect(DB)
    for col in ("estimated_inflow_cms", "estimated_outflow_cms"):
        n = conn.execute(
            f"SELECT COUNT(*) FROM reservoir_kinematics WHERE {col} IS NOT NULL"
        ).fetchone()[0]
        assert n == 0, f"{col} must never carry a fabricated flow split"


@pytest.mark.skipif(not DB_READY, reason="observatory DB not built with M0 lineage schema")
def test_provenance_checksums_are_full_digests():
    conn = sqlite3.connect(DB)
    lens = {len(r[0]) for r in conn.execute(
        "SELECT checksum FROM provenance WHERE checksum IS NOT NULL")}
    assert lens == {64}, f"expected full 64-hex checksums, got lengths {lens}"


@pytest.mark.skipif(not DB_READY, reason="observatory DB not built with M0 lineage schema")
def test_kinematics_populated_by_full_build():
    """build_observatory_db.py must auto-derive reservoir_kinematics, so a full rebuild
    yields a complete DB (Water Quantity / Basin Kinematics tabs work). Guards the
    recurring 'empty tab after rebuild' regression."""
    conn = sqlite3.connect(DB)
    n = conn.execute("SELECT COUNT(*) FROM reservoir_kinematics").fetchone()[0]
    assert n > 0, "reservoir_kinematics empty -- build_observatory_db must run build_kinematics"
