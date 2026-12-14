"""Active-basin resolution: one INWO codebase, many basin deployments.

A deployment selects its basin entirely through the environment:

  INWO_DB          observatory SQLite   (default: data/inwo_observatory.sqlite)
  INWO_RESERVOIRS  reservoir registry   (default: reservoirs.yaml)
  INWO_BASIN_LABEL display label        (default: "Nile")

The Nile deployment runs with no environment set and behaves exactly as
before. A second basin (e.g. INWO-Rufiji) points these at its own registry
and database; asset ids never collide because each registry names its own.
Station lists shared across basins (catalog, update_registry) are filtered
by the ACTIVE registry's asset ids at use time.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def db_path() -> Path:
    return Path(os.getenv("INWO_DB", str(ROOT / "data" / "inwo_observatory.sqlite")))


def reservoirs_path(root: Path | None = None) -> Path:
    """Registry path: INWO_RESERVOIRS wins; else <root>/reservoirs.yaml.

    ``root`` lets orchestrator/adapter contexts (and their tests) keep their
    own working tree; module ROOT is only the last-resort default.
    """
    return Path(os.getenv("INWO_RESERVOIRS", str((root or ROOT) / "reservoirs.yaml")))


def basin_label() -> str:
    return os.getenv("INWO_BASIN_LABEL", "Nile")
