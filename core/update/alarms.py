"""Incremental persistent alarm transitions with stable event identities."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from typing import Iterable

import yaml

from core.api.alarms import _evaluate
from core.update.store import utc_now


def _payload(alarm) -> dict:
    if hasattr(alarm, "model_dump"):
        return alarm.model_dump(mode="json")
    return alarm.dict()


def _hash(value: dict) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def update_alarm_events(
    conn: sqlite3.Connection,
    *,
    reservoirs_path,
    reservoir_ids: Iterable[str],
    daily_run_id: str,
) -> dict:
    """Re-evaluate only affected assets; never duplicate unchanged active alarms."""
    config = yaml.safe_load(reservoirs_path.read_text(encoding="utf-8"))["reservoirs"]
    transitions: list[dict] = []
    for reservoir_id in sorted(set(reservoir_ids)):
        if reservoir_id not in config:
            continue
        evaluated = [
            alarm
            for alarm in _evaluate(reservoir_id, config[reservoir_id], conn)
            if alarm.severity != "ok"
        ]
        current_keys: set[str] = set()
        for alarm in evaluated:
            payload = _payload(alarm)
            event_key = f"{alarm.asset_id}:{alarm.category}:{alarm.code}"
            current_keys.add(event_key)
            identity = _hash(payload)
            previous = conn.execute(
                """SELECT * FROM alarm_event
                   WHERE event_key=? AND state IN ('NEW','ACTIVE','UPDATED','ACKNOWLEDGED')
                   ORDER BY alarm_event_id DESC LIMIT 1""",
                (event_key,),
            ).fetchone()
            if previous and previous["input_hash"] == identity:
                if previous["state"] in {"NEW", "UPDATED"}:
                    conn.execute(
                        "UPDATE alarm_event SET state='ACTIVE' WHERE alarm_event_id=?",
                        (previous["alarm_event_id"],),
                    )
                continue
            state = "UPDATED" if previous else "NEW"
            now = utc_now()
            conn.execute(
                """INSERT INTO alarm_event(
                       event_key,asset_id,category,code,severity,state,observed_at,
                       input_hash,first_seen_at,last_transition_at,daily_run_id,
                       details_json)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    event_key,
                    alarm.asset_id,
                    alarm.category,
                    alarm.code,
                    alarm.severity,
                    state,
                    alarm.observed_at,
                    identity,
                    previous["first_seen_at"] if previous else now,
                    now,
                    daily_run_id,
                    json.dumps(payload, sort_keys=True, default=str),
                ),
            )
            transitions.append({"event_key": event_key, "state": state})

        active = conn.execute(
            """SELECT * FROM alarm_event
               WHERE asset_id=? AND state IN ('NEW','ACTIVE','UPDATED','ACKNOWLEDGED')
               ORDER BY alarm_event_id""",
            (reservoir_id,),
        ).fetchall()
        for previous in active:
            if previous["event_key"] in current_keys:
                continue
            now = utc_now()
            clear_hash = hashlib.sha256(
                f"clear:{previous['alarm_event_id']}:{daily_run_id}".encode("utf-8")
            ).hexdigest()
            conn.execute(
                """INSERT INTO alarm_event(
                       event_key,asset_id,category,code,severity,state,observed_at,
                       input_hash,first_seen_at,last_transition_at,cleared_at,
                       daily_run_id,details_json)
                   VALUES(?,?,?,?,?,'CLEARED',?,?,?,?,?,?,?)""",
                (
                    previous["event_key"],
                    previous["asset_id"],
                    previous["category"],
                    previous["code"],
                    previous["severity"],
                    previous["observed_at"],
                    clear_hash,
                    previous["first_seen_at"],
                    now,
                    now,
                    daily_run_id,
                    previous["details_json"],
                ),
            )
            conn.execute(
                "UPDATE alarm_event SET state='CLEARED',cleared_at=? "
                "WHERE alarm_event_id=?",
                (now, previous["alarm_event_id"]),
            )
            transitions.append({"event_key": previous["event_key"], "state": "CLEARED"})
    return {"transition_count": len(transitions), "transitions": transitions}
