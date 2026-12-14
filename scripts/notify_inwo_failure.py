#!/usr/bin/env python3
"""Emit one INWO failure event through the configured notification backend."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.update.notifications import FailureNotification, notify_failure  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--severity", required=True)
    parser.add_argument("--daily-run-id")
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--status", required=True)
    parser.add_argument("--error", required=True)
    parser.add_argument("--log-path", required=True)
    parser.add_argument("--next-action", required=True)
    args = parser.parse_args()
    notify_failure(FailureNotification(
        severity=args.severity,
        daily_run_id=args.daily_run_id,
        dataset_id=args.dataset_id,
        status=args.status,
        error=args.error,
        log_path=args.log_path,
        next_action=args.next_action,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
