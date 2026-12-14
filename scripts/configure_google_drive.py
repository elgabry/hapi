#!/usr/bin/env python3
"""Authorize and verify INWO read-only Google Drive export access."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.integrations.google_drive import (  # noqa: E402
    DRIVE_READONLY_SCOPE,
    DriveReauthenticationRequired,
    authorize_drive,
    credential_paths_from_environment,
    find_folder_by_name,
    get_drive_client,
    load_drive_credentials,
    sanitized_error_status,
    verify_drive_access,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--client-secret", type=Path, help="OAuth client JSON; defaults to INWO_DRIVE_CLIENT_SECRET")
    parser.add_argument("--token", type=Path, help="token JSON; defaults to INWO_DRIVE_TOKEN")
    parser.add_argument("--folder", help="Drive folder to verify")
    parser.add_argument("--folder-id", help="stable Drive folder ID")
    parser.add_argument("--shared-drive-id", help="optional Shared Drive ID")
    parser.add_argument("--verify", action="store_true", help="verify existing credentials and folder access")
    return parser


def main() -> int:
    args = _parser().parse_args()
    token, client_secret = credential_paths_from_environment(
        token_path=args.token,
        client_secret_path=args.client_secret,
    )
    try:
        try:
            credentials = load_drive_credentials(token)
            authorization = "EXISTING_TOKEN"
        except DriveReauthenticationRequired:
            credentials = authorize_drive(client_secret, token)
            authorization = "LOCAL_BROWSER_OAUTH"
        service = get_drive_client(token_path=token, credentials=credentials)
        access = verify_drive_access(service)
        folder = None
        if args.folder or args.folder_id:
            folder = find_folder_by_name(
                service,
                args.folder or "",
                folder_id=args.folder_id,
                shared_drive_id=args.shared_drive_id,
            )
        report = {
            "status": "DRIVE_CONFIGURATION_VERIFIED",
            "authorization": authorization,
            "scope": DRIVE_READONLY_SCOPE,
            "token_path": str(token),
            "client_secret_path": str(client_secret),
            "access": access,
            "folder": {"id": folder.get("id"), "name": folder.get("name")} if folder else None,
            "shared_drive_id": args.shared_drive_id,
        }
        print(json.dumps(report, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps(sanitized_error_status(exc), indent=2))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
