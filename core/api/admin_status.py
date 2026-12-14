"""Private operations-status dashboard (admin-only, never visitor-visible).

Serves ``/admin`` (HTML) + ``/api/v1/admin/status`` (JSON): per-source data
freshness with staleness verdicts, the nightly ``daily_update_run`` ledger with
failing datasets, DB-snapshot age, targeted foreign-key integrity, and active
alarm count. DB-only (no GEE, no computation), so it mounts in both the full
app and the public light app.

Access control -- deliberately SEPARATE from the visitor gate:
  * requires HTTP Basic auth against ``HAPI_ADMIN_PASSWORD`` (any username;
    realm "Hapi admin"); the visitor ``HAPI_LIGHT_PASSWORD`` does NOT open it;
  * FAILS CLOSED: if ``HAPI_ADMIN_PASSWORD`` is unset the endpoints return 503
    (disabled) rather than opening up;
  * nothing links here from any public tab -- the page exists only for the
    operator who knows the URL and the admin password.
"""
from __future__ import annotations

import base64
import hmac
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse

router = APIRouter(tags=["admin"])
ROOT = Path(__file__).resolve().parents[2]
DB_PATH = Path(os.getenv("INWO_DB", ROOT / "data" / "inwo_observatory.sqlite"))

# Per-source freshness probes. ``expected_max_age_days`` is the honest "this is
# fine" bound (provider latency + monthly compositing + our polling cadence);
# older than that -> STALE. ``None`` = no verdict (product frozen upstream or a
# deliberately bounded ingest), shown as informational only.
SOURCE_PROBES: tuple[dict, ...] = (
    {"id": "altimetry", "label": "Altimetry (DAHITI/Hydroweb)",
     "query": "SELECT MAX(date) FROM altimetry_readings", "expected": 45},
    {"id": "kinematics", "label": "Reservoir kinematics",
     "query": "SELECT MAX(timestamp) FROM reservoir_kinematics", "expected": 75},
    {"id": "water_quality", "label": "Water quality (Sentinel-2)",
     "query": "SELECT MAX(date) FROM water_quality", "expected": 75},
    {"id": "water_area_sar", "label": "SAR water area (Sentinel-1)",
     "query": "SELECT MAX(date) FROM water_area_sar", "expected": 75},
    {"id": "era5", "label": "ERA5-Land climate",
     "query": "SELECT MAX(month) FROM climate_monthly WHERE dataset_id='era5_land_monthly'",
     "expected": 75},
    {"id": "chirps", "label": "CHIRPS rainfall",
     "query": "SELECT MAX(month) FROM climate_monthly WHERE dataset_id='chirps_precip_monthly'",
     "expected": 75},
    {"id": "imerg_late", "label": "IMERG Late rainfall",
     "query": "SELECT MAX(month) FROM climate_monthly WHERE dataset_id='imerg_late_precip_monthly'",
     "expected": 75},
    {"id": "imerg", "label": "IMERG Final rainfall (frozen upstream)",
     "query": "SELECT MAX(month) FROM climate_monthly WHERE dataset_id='imerg_precip_monthly'",
     "expected": None},
    {"id": "grace", "label": "GRACE TWSA (regional)",
     "query": "SELECT MAX(month) FROM grace_regional", "expected": 150},
    {"id": "wst_landsat", "label": "WST Landsat (per-overpass)",
     "query": "SELECT MAX(acquisition_time) FROM wst_observation "
              "WHERE product_id='landsat_c2_l2_st'", "expected": 30},
    {"id": "wst_s3", "label": "WST Sentinel-3 SLSTR (bounded ingest)",
     "query": "SELECT MAX(acquisition_time) FROM wst_observation "
              "WHERE product_id='s3_slstr_l2_lst'", "expected": None},
)

# Targeted (fast) FK integrity checks; the orchestrator's nightly whole-DB
# check remains authoritative -- these catch the orphaned-ledger class quickly.
FK_CHECK_TABLES = ("altimetry_observation_version", "reservoir_kinematics",
                   "climate_monthly", "wst_observation")

NIGHTLY_OVERDUE_HOURS = 36


def _require_admin(request: Request) -> None:
    password = os.getenv("HAPI_ADMIN_PASSWORD", "").strip()
    if not password:
        # Fail CLOSED: an unconfigured admin dashboard is disabled, never open.
        raise HTTPException(503, "admin dashboard disabled: HAPI_ADMIN_PASSWORD not set")
    header = request.headers.get("authorization", "")
    supplied = ""
    if header.startswith("Basic "):
        try:
            _user, _, supplied = base64.b64decode(header[6:]).decode(
                "utf-8", "replace").partition(":")
        except Exception:
            supplied = ""
    if not hmac.compare_digest(supplied, password):
        raise HTTPException(
            401, "admin authentication required",
            headers={"WWW-Authenticate": 'Basic realm="Hapi admin"'})


def _conn() -> sqlite3.Connection:
    if not DB_PATH.exists():
        raise HTTPException(503, "observatory database is not available")
    connection = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def _table_exists(connection: sqlite3.Connection, name: str) -> bool:
    return connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone() is not None


def _age_days(value: str, now: datetime) -> float | None:
    """Days since an observation stamp ('YYYY-MM', 'YYYY-MM-DD' or ISO instant)."""
    text = str(value)
    try:
        if len(text) == 7:                       # 'YYYY-MM' -> month start
            stamp = datetime(int(text[:4]), int(text[5:7]), 1, tzinfo=timezone.utc)
        else:
            stamp = datetime.fromisoformat(text[:19].replace("Z", "")).replace(
                tzinfo=timezone.utc)
    except ValueError:
        return None
    return round((now - stamp).total_seconds() / 86400.0, 1)


def _sources(connection: sqlite3.Connection, now: datetime) -> list[dict]:
    rows = []
    for probe in SOURCE_PROBES:
        try:
            value = connection.execute(probe["query"]).fetchone()[0]
        except sqlite3.OperationalError:
            rows.append({"id": probe["id"], "label": probe["label"], "latest": None,
                         "age_days": None, "expected_max_age_days": probe["expected"],
                         "status": "ABSENT"})
            continue
        age = _age_days(value, now) if value else None
        if value is None:
            status = "NO_DATA"
        elif probe["expected"] is None or age is None:
            status = "INFO"
        else:
            status = "STALE" if age > probe["expected"] else "OK"
        rows.append({"id": probe["id"], "label": probe["label"],
                     "latest": str(value)[:19] if value else None, "age_days": age,
                     "expected_max_age_days": probe["expected"], "status": status})
    return rows


def _nightly(connection: sqlite3.Connection, now: datetime) -> dict:
    if not _table_exists(connection, "daily_update_run"):
        return {"available": False, "last_runs": [], "overdue": None,
                "failing_datasets": []}
    runs = [dict(row) for row in connection.execute(
        "SELECT daily_run_id,started_at,completed_at,status,records_inserted,"
        "records_revised,failures FROM daily_update_run "
        "ORDER BY started_at DESC LIMIT 7")]
    overdue = None
    if runs:
        age_h = _age_days(runs[0]["started_at"], now)
        overdue = age_h is not None and age_h * 24.0 > NIGHTLY_OVERDUE_HOURS
    failing: list[dict] = []
    if runs and _table_exists(connection, "dataset_update_run"):
        failing = [
            {"dataset_id": row["dataset_id"], "status": row["status"],
             "error": (row["error"] or "")[:200]}
            for row in connection.execute(
                "SELECT dataset_id,status,error FROM dataset_update_run "
                "WHERE daily_run_id=? AND status IN ('FAILED','VALIDATION_FAILED') "
                "ORDER BY dataset_id", (runs[0]["daily_run_id"],))
        ]
    return {"available": True, "last_runs": runs, "overdue": overdue,
            "failing_datasets": failing}


def _integrity(connection: sqlite3.Connection) -> dict:
    """Targeted FK checks, aware of the slim tier's DELIBERATE emptying.

    ``publish_light_db.py --slim`` empties whole parent tables (ingestion_run,
    source_record, ...) while keeping the schema -- child rows referencing an
    ENTIRELY EMPTY parent are the intended slim shape, not corruption, and must
    not raise a false DEGRADED on the public tier. A violation counts only when
    the parent table still has rows (a genuinely dangling reference, e.g. the
    2026-08..11 orphaned-ledger incident)."""
    violations: dict[str, int] = {}
    slim_emptied: list[str] = []
    empty_parent_cache: dict[str, bool] = {}
    for table in FK_CHECK_TABLES:
        if not _table_exists(connection, table):
            continue
        try:
            found = connection.execute(
                f"PRAGMA foreign_key_check({table})").fetchall()  # noqa: S608
        except sqlite3.OperationalError:
            continue
        real = 0
        for row in found:                        # (table, rowid, parent, fkid)
            parent = row[2]
            if parent not in empty_parent_cache:
                empty_parent_cache[parent] = connection.execute(
                    f"SELECT 1 FROM {parent} LIMIT 1").fetchone() is None  # noqa: S608
            if empty_parent_cache[parent]:
                if parent not in slim_emptied:
                    slim_emptied.append(parent)
                continue
            real += 1
        if real:
            violations[table] = real
    return {"checked_tables": list(FK_CHECK_TABLES),
            "foreign_key_violations": violations,
            "parents_emptied_by_slim": sorted(slim_emptied)}


def _alarms(connection: sqlite3.Connection) -> dict:
    if not _table_exists(connection, "alarm_event"):
        return {"available": False, "active": None}
    columns = {row[1] for row in connection.execute("PRAGMA table_info(alarm_event)")}
    if not {"event_key", "state"} <= columns:
        return {"available": False, "active": None}
    order = "event_id" if "event_id" in columns else "rowid"
    active = connection.execute(
        f"""SELECT COUNT(*) FROM (
              SELECT event_key, state FROM alarm_event
              WHERE {order} IN (SELECT MAX({order}) FROM alarm_event GROUP BY event_key)
            ) WHERE state != 'CLEARED'"""  # noqa: S608 - column name from fixed set
    ).fetchone()[0]
    return {"available": True, "active": active}


@router.get("/api/v1/admin/status", dependencies=[Depends(_require_admin)])
def admin_status():
    """Operator view: freshness, nightly ledger, snapshot age, integrity, alarms."""
    now = datetime.now(timezone.utc)
    stat = DB_PATH.stat() if DB_PATH.exists() else None
    connection = _conn()
    try:
        sources = _sources(connection, now)
        nightly = _nightly(connection, now)
        integrity = _integrity(connection)
        alarms = _alarms(connection)
        schema_version = connection.execute("PRAGMA user_version").fetchone()[0]
        if not schema_version and _table_exists(connection, "schema_migrations"):
            # The slim snapshot carries user_version=0; the kept migrations
            # ledger still states the real schema version.
            schema_version = connection.execute(
                "SELECT COALESCE(MAX(version),0) FROM schema_migrations"
            ).fetchone()[0]
    finally:
        connection.close()
    stale = [s["id"] for s in sources if s["status"] == "STALE"]
    last_status = (nightly["last_runs"][0]["status"]
                   if nightly.get("last_runs") else None)
    degraded = bool(stale) or bool(nightly.get("overdue")) or bool(
        nightly.get("failing_datasets")) or bool(
        integrity["foreign_key_violations"]) or last_status in (
        "FAILED", "PARTIAL_FAILURE")
    return {
        "generated_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "overall": "DEGRADED" if degraded else "OK",
        "stale_sources": stale,
        "db": {
            "path": DB_PATH.name,
            "size_mb": round(stat.st_size / 1e6, 1) if stat else None,
            "snapshot_mtime": datetime.fromtimestamp(
                stat.st_mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            if stat else None,
            "snapshot_age_hours": round((now.timestamp() - stat.st_mtime) / 3600.0, 1)
            if stat else None,
            "schema_version": schema_version,
        },
        "sources": sources,
        "nightly": nightly,
        "integrity": integrity,
        "alarms": alarms,
    }


_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="robots" content="noindex,nofollow">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hapi · ops status</title><style>
:root{--bg:#0b1117;--panel:#111a23;--line:#1f2d3a;--fg:#d7e2ec;--muted:#7f93a5;
--ok:#34d399;--warn:#f5a623;--bad:#ef4444;--info:#60a5fa}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font:13px/1.45 ui-monospace,Menlo,Consolas,monospace;padding:18px}
h1{font-size:16px;margin:0 0 2px}.sub{color:var(--muted);font-size:11px;margin-bottom:14px}
#banner{padding:9px 12px;border-radius:6px;border:1px solid var(--line);margin-bottom:14px;font-weight:600}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:9px;margin-bottom:16px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:9px 11px}
.card .k{font-size:10px;letter-spacing:.8px;text-transform:uppercase;color:var(--muted)}
.card .v{font-size:14px;margin:3px 0 1px}.card .u{font-size:11px;color:var(--muted)}
.ok{color:var(--ok)}.stale{color:var(--bad)}.info{color:var(--info)}.warn{color:var(--warn)}
table{width:100%;border-collapse:collapse;background:var(--panel);border:1px solid var(--line);
border-radius:6px;overflow:hidden;font-size:12px;margin-bottom:14px}
th,td{text-align:left;padding:6px 9px;border-bottom:1px solid var(--line)}
th{font-size:10px;letter-spacing:.8px;text-transform:uppercase;color:var(--muted)}
h2{font-size:12px;letter-spacing:.8px;text-transform:uppercase;color:var(--muted);margin:16px 0 8px}
#err{color:var(--bad)}</style></head><body>
<h1>Hapi — operations status</h1>
<div class="sub">admin-only · auto-refreshes every 60 s · dates are observation/run times (UTC)</div>
<div id="banner">loading…</div><div id="err"></div>
<h2>Database snapshot</h2><div class="grid" id="dbgrid"></div>
<h2>Source freshness</h2><div class="grid" id="sources"></div>
<h2>Nightly update runs</h2><div id="nightly"></div>
<h2>Integrity & alarms</h2><div class="grid" id="misc"></div>
<script>
function el(c,s){return '<span class="'+c+'">'+s+'</span>'}
function card(k,v,u,cls){return '<div class="card"><div class="k">'+k+'</div>'+
 '<div class="v '+(cls||'')+'">'+v+'</div><div class="u">'+(u||'')+'</div></div>'}
async function load(){
 try{
  const r=await fetch('/api/v1/admin/status',{cache:'no-store'});
  if(!r.ok)throw new Error('HTTP '+r.status);
  const d=await r.json();document.getElementById('err').textContent='';
  const B=document.getElementById('banner');
  B.textContent=(d.overall==='OK'?'● ALL SYSTEMS OK':'● DEGRADED — '+
    [].concat(d.stale_sources.length?['stale: '+d.stale_sources.join(', ')]:[],
      d.nightly.overdue?['nightly overdue']:[],
      d.nightly.failing_datasets.length?['failing: '+d.nightly.failing_datasets.map(f=>f.dataset_id).join(', ')]:[],
      Object.keys(d.integrity.foreign_key_violations).length?['FK violations']:[]).join(' · '))
    +'  ·  '+d.generated_at;
  B.style.borderColor=d.overall==='OK'?'#164a44':'#5a2a10';
  B.style.color=d.overall==='OK'?'var(--ok)':'var(--warn)';
  document.getElementById('dbgrid').innerHTML=
    card('snapshot',d.db.snapshot_mtime||'—','age '+(d.db.snapshot_age_hours??'—')+' h',
         (d.db.snapshot_age_hours??99)>30?'warn':'ok')+
    card('size',(d.db.size_mb??'—')+' MB',d.db.path)+
    card('schema','v'+d.db.schema_version,'PRAGMA user_version');
  document.getElementById('sources').innerHTML=d.sources.map(s=>{
    const cls=s.status==='OK'?'ok':s.status==='STALE'?'stale':'info';
    return card(s.label,(s.latest||'—')+' '+el(cls,'['+s.status+']'),
      s.age_days!=null?('age '+s.age_days+' d'+(s.expected_max_age_days?' / max '+s.expected_max_age_days:'')):'');
  }).join('');
  const runs=d.nightly.last_runs.map(x=>'<tr><td>'+x.daily_run_id+'</td><td>'+(x.started_at||'')+
    '</td><td>'+el(x.status==='SUCCESS'?'ok':(x.status||'').startsWith('SUCCESS')?'warn':'stale',x.status)+
    '</td><td>'+x.records_inserted+'/'+x.records_revised+'</td><td>'+x.failures+'</td></tr>').join('');
  const fails=d.nightly.failing_datasets.map(f=>'<tr><td colspan=2>'+f.dataset_id+'</td>'+
    '<td>'+el('stale',f.status)+'</td><td colspan=2>'+(f.error||'')+'</td></tr>').join('');
  document.getElementById('nightly').innerHTML='<table><tr><th>run</th><th>started</th>'+
    '<th>status</th><th>ins/rev</th><th>fail</th></tr>'+runs+fails+'</table>'+
    (d.nightly.overdue?'<div class="stale">⚠ nightly run OVERDUE (&gt;36 h)</div>':'');
  const fk=Object.entries(d.integrity.foreign_key_violations);
  document.getElementById('misc').innerHTML=
    card('FK integrity',fk.length?fk.map(([t,n])=>t+': '+n).join(' · '):'clean',
         'checked: '+d.integrity.checked_tables.join(', '),fk.length?'stale':'ok')+
    card('active alarms',d.alarms.available?d.alarms.active:'—','latest state per event key',
         d.alarms.active>0?'warn':'ok');
 }catch(e){document.getElementById('err').textContent='status fetch failed: '+e.message;}
}
load();setInterval(load,60000);
</script></body></html>"""


@router.get("/admin", dependencies=[Depends(_require_admin)], include_in_schema=False)
def admin_page() -> HTMLResponse:
    """The operator dashboard page (served only past the admin gate)."""
    return HTMLResponse(_PAGE, headers={"Cache-Control": "no-store"})
