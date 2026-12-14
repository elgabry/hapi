"""FastAPI router: basin hydro-kinematic DAG (nodes + flow links).

Serves the CURRENT observed network state for the animated UI. Reads REAL rows
from reservoir_kinematics / asset_propagation_lag (populated by
scripts/build_kinematics.py) and topology from reservoirs.yaml. No fabricated
values: inflow/outflow are null (underdetermined without gauge flow), and each
link's `flow_velocity_confidence` is the real cross-correlation r; `lag_hours`
is month-resolution storage co-variation, NOT the sub-daily hydraulic delay
(the physical prior lives in `nominal_lag_hours`).
"""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Optional

import yaml
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/v1", tags=["kinematics"])

DB_PATH = Path(os.getenv("INWO_DB", Path(__file__).resolve().parents[2] / "data" / "inwo_observatory.sqlite"))
YAML_PATH = Path(os.getenv("INWO_RESERVOIRS", str(Path(__file__).resolve().parents[2] / "reservoirs.yaml")))


class ReservoirNode(BaseModel):
    asset_id: str
    name: str
    timestamp: str
    elevation_masl: float
    percent_filled: float
    volume_km3: float
    monthly_storage_change_km3: Optional[float] = Field(
        None, description="observed volume difference from the previous monthly record"
    )
    net_flow_cms: Optional[float] = None
    inflow_cms: Optional[float] = Field(None, description="null: not separable without a gauge")
    outflow_cms: Optional[float] = Field(None, description="null: not separable without a gauge")
    provenance: str


class FlowLink(BaseModel):
    source_asset_id: str
    target_asset_id: str
    distance_km: Optional[float] = None
    nominal_lag_hours: Optional[float] = None
    current_lag_hours: float
    lag_resolution: str = Field(..., description="e.g. 'month' -- not sub-daily hydraulic delay")
    flow_velocity_confidence: float


class ObservationNode(BaseModel):
    """Registry asset without kinematics yet: real observations, no storage claim."""

    asset_id: str
    name: str
    river: Optional[str] = None
    latest_level_m: Optional[float] = Field(
        None, description="latest satellite-altimetry level (provider frame); null = no altimetry yet"
    )
    latest_observation: Optional[str] = None
    n_observations: int = 0
    status_note: str


class InfluenceLink(BaseModel):
    """Topology edge with NO computed lag: unrouted influence or pending kinematics."""

    source_asset_id: str
    target_asset_id: str
    modeled_route: bool = Field(
        ..., description="true: yaml-modeled route whose kinematics are pending; false: deliberately unrouted influence"
    )
    note: Optional[str] = None


class AssetDisplay(BaseModel):
    """Registry-driven DAG layout: the UI renders whatever basin is active."""

    asset_id: str
    label: str
    river: Optional[str] = None
    slot: int
    display: str = Field(..., description="'ladder' (on the masl axis) or 'source_card' (off-axis)")
    fsl_m: Optional[float] = None
    dead_m: Optional[float] = Field(
        None, description="display floor: yaml dead_m, else fitted-curve minimum, else observed level minimum"
    )
    gross_capacity_km3: Optional[float] = None


class BasinKinematicsResponse(BaseModel):
    timestamp: str
    nodes: list[ReservoirNode]
    links: list[FlowLink]
    observation_nodes: list[ObservationNode] = []
    influence_links: list[InfluenceLink] = []
    assets: list[AssetDisplay] = []


def _conn():
    if not DB_PATH.exists():
        raise HTTPException(503, f"observatory DB not built ({DB_PATH.name}); run build_observatory_db.py + build_kinematics.py")
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    return c


@router.get("/basin-flow", response_model=BasinKinematicsResponse)
def get_basin_flow_network():
    """Animation-ready serialization of the current interconnected hydraulic state."""
    cfg = yaml.safe_load(YAML_PATH.read_text())["reservoirs"]
    c = _conn()

    nodes, latest_ts = [], ""
    for row in c.execute(
        "SELECT k.*, (SELECT p.calculated_volume_km3 FROM reservoir_kinematics p "
        "              WHERE p.asset_id=k.asset_id AND p.timestamp<k.timestamp "
        "              ORDER BY p.timestamp DESC LIMIT 1) AS previous_volume_km3 "
        "FROM reservoir_kinematics k JOIN "
        "(SELECT asset_id, MAX(timestamp) mt FROM reservoir_kinematics GROUP BY asset_id) x "
        "ON k.asset_id=x.asset_id AND k.timestamp=x.mt"):
        previous_volume = row["previous_volume_km3"]
        storage_change = (row["calculated_volume_km3"] - previous_volume
                          if previous_volume is not None else None)
        nodes.append(ReservoirNode(
            asset_id=row["asset_id"], name=cfg.get(row["asset_id"], {}).get("display_name", row["asset_id"]),
            timestamp=row["timestamp"], elevation_masl=row["fused_elevation_masl"],
            percent_filled=row["percent_filled"], volume_km3=row["calculated_volume_km3"],
            monthly_storage_change_km3=(round(storage_change, 4)
                                        if storage_change is not None else None),
            net_flow_cms=row["net_flow_cms"], inflow_cms=row["estimated_inflow_cms"],
            outflow_cms=row["estimated_outflow_cms"], provenance=row["elevation_provenance"]))
        latest_ts = max(latest_ts, row["timestamp"])

    links = []
    for row in c.execute(
        "SELECT l.* FROM asset_propagation_lag l JOIN "
        "(SELECT upstream_asset_id u, downstream_asset_id d, MAX(calculated_at) mt "
        " FROM asset_propagation_lag GROUP BY u, d) x "
        "ON l.upstream_asset_id=x.u AND l.downstream_asset_id=x.d AND l.calculated_at=x.mt"):
        rt = (cfg.get(row["upstream_asset_id"], {}).get("routing") or {})
        links.append(FlowLink(
            source_asset_id=row["upstream_asset_id"], target_asset_id=row["downstream_asset_id"],
            distance_km=rt.get("river_distance_km"), nominal_lag_hours=rt.get("nominal_lag_hours"),
            current_lag_hours=row["lag_hours"], lag_resolution=row["step_unit"] or "unknown",
            flow_velocity_confidence=row["correlation_coefficient"]))
    # Registry assets without kinematics: show them honestly as observation-only
    # nodes (real altimetry level where one exists, no storage/percent claim).
    kinematic_ids = {node.asset_id for node in nodes}
    observation_nodes = []
    for rid, rc in cfg.items():
        if rid in kinematic_ids:
            continue
        # Only assimilation-role stations may speak for the waterbody's level
        # (context-role river VSs, e.g. Julius Nyerere's 23969, must not).
        row = c.execute(
            "SELECT a.level_m + COALESCE(s.datum_offset_m, 0.0) AS level_m, a.date, "
            "(SELECT COUNT(*) FROM altimetry_readings r "
            " JOIN insitu_stations t ON t.id=r.station_id "
            " WHERE r.reservoir_id=? AND t.fusion_role='assimilation') AS n "
            "FROM altimetry_readings a JOIN insitu_stations s ON s.id=a.station_id "
            "WHERE a.reservoir_id=? AND s.fusion_role='assimilation' "
            "ORDER BY a.date DESC LIMIT 1",
            (rid, rid),
        ).fetchone()
        has_curve = bool((rc.get("hypsometry") or {}).get("curve_version"))
        if row is None:
            note = "no altimetry station bound yet"
        elif not has_curve:
            note = "no fitted storage curve yet — observed level only"
        else:
            note = "kinematics pending — run scripts/build_kinematics.py"
        observation_nodes.append(ObservationNode(
            asset_id=rid, name=rc.get("display_name", rid), river=rc.get("river"),
            latest_level_m=(round(row["level_m"], 2) if row else None),
            latest_observation=(str(row["date"]) if row else None),
            n_observations=(int(row["n"]) if row else 0), status_note=note))

    # Topology without a computed lag: deliberately unrouted influences
    # (weir/Sudd-mediated sources) plus yaml-modeled routes whose kinematics
    # are still pending calibration.
    computed = {(link.source_asset_id, link.target_asset_id) for link in links}
    influence_links = []
    for rid, rc in cfg.items():
        rt = rc.get("routing") or {}
        downstream = rt.get("downstream_asset_id")
        if not downstream or downstream not in cfg:
            continue
        if rt.get("modeled_downstream") and (rid, downstream) not in computed:
            influence_links.append(InfluenceLink(
                source_asset_id=rid, target_asset_id=downstream, modeled_route=True,
                note="modeled route — lag pending kinematics calibration"))
        elif not rt.get("modeled_downstream"):
            influence_links.append(InfluenceLink(
                source_asset_id=rid, target_asset_id=downstream, modeled_route=False,
                note="unrouted influence (regulated/wetland-mediated); no clean routed edge"))
    # Registry-driven layout so the UI renders ANY active basin: slot/labels
    # come from yaml (dag_slot/dag_label/dag_display); display floors fall back
    # from yaml dead_m to the fitted curve's minimum to the observed level
    # minimum -- always real values, never invented bands.
    assets = []
    for index, (rid, rc) in enumerate(cfg.items()):
        h = rc.get("hypsometry") or {}
        dead = h.get("dead_m")
        if dead is None and h.get("curve_version"):
            row = c.execute(
                "SELECT MIN(level_m) FROM hypsometry_curve WHERE reservoir_id=? AND version=?",
                (rid, h["curve_version"])).fetchone()
            dead = row[0] if row and row[0] is not None else None
        if dead is None:
            row = c.execute(
                "SELECT MIN(level_m) FROM altimetry_readings WHERE reservoir_id=?",
                (rid,)).fetchone()
            dead = row[0] if row and row[0] is not None else None
        assets.append(AssetDisplay(
            asset_id=rid,
            label=str(rc.get("dag_label") or rc.get("display_name") or rid),
            river=rc.get("river"),
            slot=int(rc.get("dag_slot", index)),
            display=str(rc.get("dag_display") or "ladder"),
            fsl_m=h.get("fsl_m"),
            dead_m=(round(float(dead), 2) if dead is not None else None),
            gross_capacity_km3=h.get("gross_capacity_km3")))
    c.close()
    if not nodes and not observation_nodes:
        raise HTTPException(503, "no kinematics rows; run scripts/build_kinematics.py")
    return BasinKinematicsResponse(
        timestamp=latest_ts, nodes=nodes, links=links,
        observation_nodes=observation_nodes, influence_links=influence_links,
        assets=assets)
