#!/usr/bin/env python3
"""Run one bounded, verified Lake Manzala scheduler cycle."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.update.manzala_scheduler import SchedulerPaths, run_scheduler_cycle  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-path", type=Path, required=True)
    args = parser.parse_args()
    return run_scheduler_cycle(SchedulerPaths.production(log_path=args.log_path.resolve()))


if __name__ == "__main__":
    raise SystemExit(main())
