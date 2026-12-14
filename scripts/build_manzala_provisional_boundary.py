#!/usr/bin/env python
"""Generate or validate the versioned Manzala provisional monitoring boundary."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.analytics.lakes.boundary import (  # noqa: E402
    materialize_boundary,
    record_visual_qc,
    validate_materialized_boundary,
)
from core.analytics.lakes.boundary_staged import boundary_run_paths  # noqa: E402
from core.integrations.google_drive import (  # noqa: E402
    DriveIntegrationError,
    sanitized_error_status,
)
from core.lakes.config import load_lakes  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="validate outputs without changing files")
    mode.add_argument("--generate", action="store_true", help="derive outputs from Earth Engine")
    mode.add_argument("--resume", action="store_true", help="resume a submitted export or local handoff")
    mode.add_argument("--record-visual-qc", type=Path, metavar="JSON", help="record a reviewed QC file")
    parser.add_argument(
        "--stage",
        choices=("all", "composites", "fused-raster", "drive-download", "download", "vectorize", "qc"),
        default="all",
        help="run one restartable generation stage (default: all)",
    )
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="use the configured short pilot period and isolated outputs",
    )
    parser.add_argument(
        "--export-destination",
        choices=("drive", "cloud_storage", "earth_engine_asset"),
        help="override the configured explicit export destination",
    )
    parser.add_argument("--drive-folder", help="override the configured Google Drive folder")
    parser.add_argument("--input-raster", type=Path, help="absolute path to a completed exported GeoTIFF")
    parser.add_argument("--auto-download", action="store_true", help="download a completed Drive export automatically")
    parser.add_argument("--drive-token", type=Path, help="Drive OAuth token; defaults to INWO_DRIVE_TOKEN")
    parser.add_argument(
        "--drive-client-secret",
        type=Path,
        help="Drive OAuth client JSON; defaults to INWO_DRIVE_CLIENT_SECRET",
    )
    parser.add_argument("--drive-folder-id", help="stable Google Drive folder ID")
    parser.add_argument("--download-directory", type=Path, help="local directory for raw Drive exports")
    parser.add_argument("--drive-poll-interval", type=float, help="Drive visibility polling interval in seconds")
    parser.add_argument("--drive-appearance-timeout", type=float, help="Drive visibility timeout in seconds")
    parser.add_argument("--redownload", action="store_true", help="redownload and supersede a valid local file")
    parser.add_argument("--download-only", action="store_true", help="resume only through validated Drive download")
    return parser


def main() -> int:
    args = _parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    generation_options = (
        args.stage != "all",
        args.pilot,
        args.export_destination,
        args.drive_folder,
        args.input_raster,
        args.auto_download,
        args.drive_token,
        args.drive_client_secret,
        args.drive_folder_id,
        args.download_directory,
        args.drive_poll_interval,
        args.drive_appearance_timeout,
        args.redownload,
        args.download_only,
    )
    if not (args.generate or args.resume) and any(generation_options):
        raise SystemExit("generation-stage and export options require --generate or --resume")
    if args.input_raster and not args.resume:
        raise SystemExit("--input-raster requires --resume")
    if args.download_only and not args.resume:
        raise SystemExit("--download-only requires --resume")
    if args.download_only and not args.auto_download:
        raise SystemExit("--download-only requires --auto-download")
    if args.redownload and not args.auto_download:
        raise SystemExit("--redownload requires --auto-download")
    lake = next(item for item in load_lakes() if item.lake_id == "manzala")
    try:
        if args.check:
            report = validate_materialized_boundary(lake)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0 if report["status"] == "READY" else 4
        if args.record_visual_qc:
            document = json.loads(args.record_visual_qc.read_text(encoding="utf-8"))
            record_visual_qc(lake, document)
            report = validate_materialized_boundary(lake)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0 if report["status"] == "READY" else 4
        pilot = args.pilot
        if args.resume and not args.pilot:
            pilot_manifest = boundary_run_paths(lake, pilot=True).manifest
            full_manifest = boundary_run_paths(lake, pilot=False).manifest
            if pilot_manifest.exists():
                pilot_document = json.loads(pilot_manifest.read_text(encoding="utf-8"))
                pilot_status = pilot_document.get("stages", {}).get("fused-raster", {}).get("status")
                pilot = pilot_status in {
                    "RUNNING",
                    "EXPORT_SUBMITTED",
                    "EXPORT_RUNNING",
                    "AWAITING_LOCAL_FILE",
                }
            if not pilot and not full_manifest.exists() and pilot_manifest.exists():
                pilot = True
        report = materialize_boundary(
            lake,
            stage=args.stage,
            pilot=pilot,
            resume=args.resume,
            export_destination=args.export_destination,
            drive_folder=args.drive_folder,
            input_raster=args.input_raster,
            auto_download=args.auto_download,
            drive_token=args.drive_token,
            drive_client_secret=args.drive_client_secret,
            drive_folder_id=args.drive_folder_id,
            download_directory=args.download_directory,
            drive_poll_interval=args.drive_poll_interval,
            drive_appearance_timeout=args.drive_appearance_timeout,
            redownload=args.redownload,
            download_only=args.download_only,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        failure = (
            sanitized_error_status(exc)
            if isinstance(exc, DriveIntegrationError)
            else {"status": "FAILED", "error": str(exc)}
        )
        print(json.dumps(failure, ensure_ascii=False, indent=2))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
