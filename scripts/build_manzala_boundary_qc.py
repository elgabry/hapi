#!/usr/bin/env python3
"""Prepare the non-approving human visual-QC package for the generated Manzala boundary."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.analytics.lakes.boundary_qc import build_human_review_package  # noqa: E402
from core.analytics.lakes.boundary_qc_exports import export_boundary_qc_references  # noqa: E402
from core.integrations.google_drive import DriveIntegrationError, sanitized_error_status  # noqa: E402
from core.lakes.config import load_lakes  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-reference-rasters", action="store_true")
    parser.add_argument(
        "--export-destination",
        choices=("drive", "cloud_storage", "earth_engine_asset"),
        default="drive",
    )
    parser.add_argument("--drive-folder")
    parser.add_argument("--auto-download", action="store_true")
    parser.add_argument("--drive-token", type=Path)
    parser.add_argument("--drive-client-secret", type=Path)
    parser.add_argument("--drive-folder-id")
    parser.add_argument("--download-directory", type=Path)
    parser.add_argument("--drive-poll-interval", type=float, default=15)
    parser.add_argument("--drive-appearance-timeout", type=float, default=600)
    parser.add_argument("--redownload", action="store_true")
    parser.add_argument("--download-only", action="store_true")
    return parser


def main() -> int:
    args = _parser().parse_args()
    lake = next(item for item in load_lakes() if item.lake_id == "manzala")
    try:
        export_report = None
        if args.export_reference_rasters:
            if args.export_destination != "drive":
                raise ValueError("automatic QC reference download currently requires export destination drive")
            if args.download_only and not args.auto_download:
                raise ValueError("--download-only requires --auto-download")
            if args.redownload and not args.auto_download:
                raise ValueError("--redownload requires --auto-download")
            export_report = export_boundary_qc_references(
                lake,
                drive_folder=args.drive_folder,
                auto_download=args.auto_download,
                drive_token=args.drive_token,
                drive_folder_id=args.drive_folder_id,
                download_directory=args.download_directory,
                poll_interval_seconds=args.drive_poll_interval,
                appearance_timeout_seconds=args.drive_appearance_timeout,
                redownload=args.redownload,
                download_only=args.download_only,
            )
            if not args.auto_download:
                print(json.dumps(export_report, indent=2))
                return 0
        reference_directory = (
            Path(export_report["download_directory"])
            if export_report and export_report.get("download_directory")
            else args.download_directory
        )
        report = build_human_review_package(lake, reference_directory=reference_directory)
    except Exception as exc:
        failure = (
            sanitized_error_status(exc)
            if isinstance(exc, DriveIntegrationError)
            else {"status": "BOUNDARY_QC_FAILED", "error": str(exc)}
        )
        print(json.dumps(failure, indent=2))
        return 2
    print(
        json.dumps(
            {
                "status": report["status"],
                "geometry": report["artifacts"]["geometry"],
                "missing_reference_rasters": report["missing_reference_rasters"],
                "figure_count": len(report["figures"]),
                "human_review_index": report["human_review_index"],
                "qgis_review": report["qgis_review"],
                "reference_exports": export_report,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
