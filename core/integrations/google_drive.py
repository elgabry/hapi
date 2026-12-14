"""Read-only Google Drive handoff for Earth Engine batch exports.

The adapter deliberately owns no Earth Engine behavior. It locates immutable
export outputs, downloads them atomically, and returns provenance suitable for
the calling workflow's manifest. OAuth tokens and client secrets are never
placed in manifests or log messages.
"""
from __future__ import annotations

import hashlib
import os
import re
import stat
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DRIVE_READONLY_SCOPE = "https://www.googleapis.com/auth/drive.readonly"
DRIVE_FOLDER_MIME_TYPE = "application/vnd.google-apps.folder"
FILE_FIELDS = (
    "id,name,mimeType,size,md5Checksum,sha256Checksum,createdTime,modifiedTime,"
    "capabilities(canDownload),parents,trashed"
)


class DriveIntegrationError(RuntimeError):
    """Base class carrying a stable machine-readable failure status."""

    status = "DRIVE_DOWNLOAD_FAILED"

    def __init__(self, message: str):
        super().__init__(f"{self.status}: {message}")


class DriveAuthenticationFailed(DriveIntegrationError):
    status = "DRIVE_AUTHENTICATION_FAILED"


class DriveReauthenticationRequired(DriveIntegrationError):
    status = "DRIVE_REAUTHENTICATION_REQUIRED"


class DriveFolderNotFound(DriveIntegrationError):
    status = "DRIVE_FOLDER_NOT_FOUND"


class DriveFolderAmbiguous(DriveIntegrationError):
    status = "DRIVE_FOLDER_AMBIGUOUS"


class DriveFileNotVisibleTimeout(DriveIntegrationError):
    status = "DRIVE_FILE_NOT_VISIBLE_TIMEOUT"


class DriveFileAmbiguous(DriveIntegrationError):
    status = "DRIVE_FILE_AMBIGUOUS"


class DriveFileNotDownloadable(DriveIntegrationError):
    status = "DRIVE_FILE_NOT_DOWNLOADABLE"


class DriveDownloadFailed(DriveIntegrationError):
    status = "DRIVE_DOWNLOAD_FAILED"


class DriveChecksumMismatch(DriveIntegrationError):
    status = "DRIVE_CHECKSUM_MISMATCH"


class DriveLocalValidationFailed(DriveIntegrationError):
    status = "DRIVE_LOCAL_VALIDATION_FAILED"


@dataclass(frozen=True)
class DriveFile:
    file_id: str
    name: str
    mime_type: str
    size: int
    md5_checksum: str | None
    sha256_checksum: str | None
    created_time: str | None
    modified_time: str | None
    can_download: bool
    parents: tuple[str, ...]

    @classmethod
    def from_api(cls, document: dict[str, Any]) -> DriveFile:
        size_value = document.get("size")
        return cls(
            file_id=str(document.get("id") or ""),
            name=str(document.get("name") or ""),
            mime_type=str(document.get("mimeType") or ""),
            size=int(size_value or 0),
            md5_checksum=document.get("md5Checksum"),
            sha256_checksum=document.get("sha256Checksum"),
            created_time=document.get("createdTime"),
            modified_time=document.get("modifiedTime"),
            can_download=bool((document.get("capabilities") or {}).get("canDownload", True)),
            parents=tuple(str(value) for value in document.get("parents") or ()),
        )

    def manifest_record(self) -> dict[str, Any]:
        return asdict(self)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _file_hash(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _private_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise DriveAuthenticationFailed(f"{label} does not exist")
    if stat.S_IMODE(path.stat().st_mode) & 0o077:
        raise DriveAuthenticationFailed(f"{label} permissions must be 0600 or more restrictive")


def _write_token(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path.parent, 0o700)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(payload, encoding="utf-8")
    os.chmod(temporary, 0o600)
    temporary.replace(path)
    os.chmod(path, 0o600)


def load_drive_credentials(token_path: Path, *, request_factory: Callable[[], Any] | None = None) -> Any:
    """Load and, when possible, non-interactively refresh a read-only token."""
    token_path = token_path.expanduser()
    if not token_path.exists():
        raise DriveReauthenticationRequired("Google Drive token is missing; run configure_google_drive.py")
    _private_file(token_path, "Google Drive token")
    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials

        credentials = Credentials.from_authorized_user_file(str(token_path), [DRIVE_READONLY_SCOPE])
        if not credentials.has_scopes([DRIVE_READONLY_SCOPE]):
            raise DriveReauthenticationRequired("Google Drive token lacks the required read-only scope")
        if credentials.expired:
            if not credentials.refresh_token:
                raise DriveReauthenticationRequired("Google Drive token has no refresh token")
            try:
                credentials.refresh(request_factory() if request_factory else Request())
            except Exception as exc:
                raise DriveReauthenticationRequired(
                    "Google Drive token refresh failed; run configure_google_drive.py again"
                ) from exc
            _write_token(token_path, credentials.to_json())
        if not credentials.valid:
            raise DriveReauthenticationRequired("Google Drive token is invalid")
        return credentials
    except DriveIntegrationError:
        raise
    except Exception as exc:
        raise DriveAuthenticationFailed(f"unable to load or refresh Google Drive credentials: {exc}") from exc


def authorize_drive(client_secret_path: Path, token_path: Path) -> Any:
    """Run the one-time local OAuth flow and persist a restrictive token file."""
    client_secret_path = client_secret_path.expanduser()
    token_path = token_path.expanduser()
    _private_file(client_secret_path, "Google Drive OAuth client configuration")
    try:
        from google_auth_oauthlib.flow import InstalledAppFlow

        flow = InstalledAppFlow.from_client_secrets_file(str(client_secret_path), [DRIVE_READONLY_SCOPE])
        credentials = flow.run_local_server(open_browser=True, access_type="offline", prompt="consent", port=0)
        if not credentials.has_scopes([DRIVE_READONLY_SCOPE]):
            raise DriveAuthenticationFailed("authorization did not grant the Drive read-only scope")
        _write_token(token_path, credentials.to_json())
        return credentials
    except DriveIntegrationError:
        raise
    except Exception as exc:
        raise DriveAuthenticationFailed(f"Google Drive OAuth authorization failed: {exc}") from exc


def get_drive_client(
    *,
    token_path: Path,
    credentials: Any | None = None,
    request_factory: Callable[[], Any] | None = None,
    build_factory: Callable[..., Any] | None = None,
) -> Any:
    """Build a Drive API v3 client without discovery caching."""
    credentials = credentials or load_drive_credentials(token_path, request_factory=request_factory)
    try:
        if build_factory is None:
            from googleapiclient.discovery import build

            build_factory = build
        return build_factory("drive", "v3", credentials=credentials, cache_discovery=False)
    except Exception as exc:
        raise DriveAuthenticationFailed(f"unable to initialize Google Drive API client: {exc}") from exc


def _escape_query(value: str) -> str:
    return value.replace("\\", "\\\\").replace("'", "\\'")


def _list_options(shared_drive_id: str | None) -> dict[str, Any]:
    if not shared_drive_id:
        return {"spaces": "drive"}
    return {
        "corpora": "drive",
        "driveId": shared_drive_id,
        "includeItemsFromAllDrives": True,
        "supportsAllDrives": True,
    }


def _list_files(service: Any, *, query: str, shared_drive_id: str | None = None) -> list[dict[str, Any]]:
    documents: list[dict[str, Any]] = []
    page_token = None
    while True:
        response = (
            service.files()
            .list(
                q=query,
                fields=f"nextPageToken,files({FILE_FIELDS})",
                pageSize=1000,
                pageToken=page_token,
                **_list_options(shared_drive_id),
            )
            .execute()
        )
        documents.extend(response.get("files") or ())
        page_token = response.get("nextPageToken")
        if not page_token:
            return documents


def find_folder_by_name(
    service: Any,
    folder_name: str,
    *,
    folder_id: str | None = None,
    shared_drive_id: str | None = None,
) -> dict[str, Any]:
    """Resolve exactly one folder, preferring a configured stable ID."""
    if folder_id:
        try:
            document = (
                service.files()
                .get(fileId=folder_id, fields=FILE_FIELDS, supportsAllDrives=bool(shared_drive_id))
                .execute()
            )
        except Exception as exc:
            raise DriveFolderNotFound("configured Google Drive folder ID is unavailable") from exc
        if document.get("mimeType") != DRIVE_FOLDER_MIME_TYPE or document.get("trashed"):
            raise DriveFolderNotFound("configured Google Drive folder ID is not an active folder")
        if folder_name and document.get("name") != folder_name:
            raise DriveFolderNotFound("configured Google Drive folder ID does not match the configured name")
        return document
    escaped = _escape_query(folder_name)
    query = f"name = '{escaped}' and mimeType = '{DRIVE_FOLDER_MIME_TYPE}' and trashed = false"
    matches = _list_files(service, query=query, shared_drive_id=shared_drive_id)
    if not matches:
        raise DriveFolderNotFound(f"Google Drive folder {folder_name!r} was not found")
    if len(matches) != 1:
        raise DriveFolderAmbiguous(f"Google Drive folder name {folder_name!r} matched {len(matches)} folders")
    return matches[0]


def _parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _after_task(file: DriveFile, task_started_at: str | None) -> bool:
    started = _parse_time(task_started_at)
    if started is None:
        return True
    observed = [_parse_time(file.created_time), _parse_time(file.modified_time)]
    return any(value is not None and value >= started for value in observed)


def find_file_in_folder(
    service: Any,
    folder_id: str,
    *,
    expected_filename: str | None = None,
    expected_filename_prefix: str | None = None,
    task_started_at: str | None = None,
    expected_size: int | None = None,
    shared_drive_id: str | None = None,
) -> list[DriveFile]:
    """Locate one exact export or a complete deterministic set of shards."""
    if not expected_filename and not expected_filename_prefix:
        raise ValueError("expected_filename or expected_filename_prefix is required")
    prefix = expected_filename_prefix or Path(str(expected_filename)).stem
    name_clause = (
        f"name = '{_escape_query(str(expected_filename))}'"
        if expected_filename and not expected_filename_prefix
        else f"name contains '{_escape_query(prefix)}'"
    )
    query = f"{name_clause} and '{_escape_query(folder_id)}' in parents and trashed = false"
    candidates = [
        DriveFile.from_api(item)
        for item in _list_files(service, query=query, shared_drive_id=shared_drive_id)
    ]
    candidates = [item for item in candidates if _after_task(item, task_started_at)]
    if expected_filename_prefix:
        pattern = re.compile(rf"^{re.escape(prefix)}(?:-\d+-\d+)?\.tif$", re.IGNORECASE)
        candidates = [item for item in candidates if pattern.fullmatch(item.name)]
        exact = [item for item in candidates if item.name == expected_filename]
        shards = [item for item in candidates if item.name != expected_filename]
        if exact and shards:
            raise DriveFileAmbiguous("both an exact export and sharded exports match the expected prefix")
    else:
        candidates = [item for item in candidates if item.name == expected_filename]
    if expected_size is not None and len(candidates) > 1:
        candidates = [item for item in candidates if item.size == expected_size]
    if not candidates:
        return []
    names = [item.name for item in candidates]
    if len(names) != len(set(names)):
        raise DriveFileAmbiguous("multiple Drive files with the same expected name remain after filtering")
    if not expected_filename_prefix and len(candidates) != 1:
        raise DriveFileAmbiguous(f"expected one Drive file but found {len(candidates)}")
    return sorted(candidates, key=lambda item: (item.name, item.file_id))


def _stable_signature(files: Iterable[DriveFile]) -> tuple[tuple[Any, ...], ...]:
    return tuple(
        (item.file_id, item.name, item.size, item.md5_checksum, item.sha256_checksum, item.modified_time)
        for item in files
    )


def wait_for_drive_file(
    service: Any,
    folder_id: str,
    *,
    expected_filename: str | None = None,
    expected_filename_prefix: str | None = None,
    task_started_at: str | None = None,
    expected_size: int | None = None,
    shared_drive_id: str | None = None,
    timeout_seconds: float = 600,
    poll_interval_seconds: float = 15,
    clock: Callable[[], float] = time.monotonic,
    sleeper: Callable[[float], None] = time.sleep,
    on_status: Callable[[str, list[DriveFile]], None] | None = None,
) -> list[DriveFile]:
    """Wait until nonempty downloadable metadata is stable on two polls."""
    started = clock()
    previous_signature: tuple[tuple[Any, ...], ...] | None = None
    while True:
        files = find_file_in_folder(
            service,
            folder_id,
            expected_filename=expected_filename,
            expected_filename_prefix=expected_filename_prefix,
            task_started_at=task_started_at,
            expected_size=expected_size,
            shared_drive_id=shared_drive_id,
        )
        if on_status:
            on_status("DRIVE_FILE_FOUND" if files else "AWAITING_DRIVE_FILE", files)
        if files:
            if any(not item.can_download for item in files):
                raise DriveFileNotDownloadable("one or more matching Drive files cannot be downloaded")
            if any(item.size <= 0 for item in files):
                previous_signature = None
            else:
                signature = _stable_signature(files)
                if signature == previous_signature:
                    return files
                previous_signature = signature
        if clock() - started >= timeout_seconds:
            raise DriveFileNotVisibleTimeout(
                f"Drive export did not become stable within {timeout_seconds:g} seconds"
            )
        sleeper(poll_interval_seconds)


def verify_downloaded_file(
    path: Path,
    drive_file: DriveFile | None = None,
    *,
    validator: Callable[[Path], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Verify provider metadata, content shape, and an optional domain contract."""
    if not path.is_file() or path.stat().st_size <= 0:
        raise DriveLocalValidationFailed("downloaded file is missing or empty")
    if drive_file and drive_file.size and path.stat().st_size != drive_file.size:
        raise DriveLocalValidationFailed(
            f"downloaded size {path.stat().st_size} does not match Drive size {drive_file.size}"
        )
    local_md5 = _file_hash(path, "md5")
    if drive_file and drive_file.md5_checksum and local_md5.lower() != drive_file.md5_checksum.lower():
        raise DriveChecksumMismatch("downloaded MD5 does not match Google Drive metadata")
    local_sha256 = _file_hash(path, "sha256")
    if drive_file and drive_file.sha256_checksum and local_sha256.lower() != drive_file.sha256_checksum.lower():
        raise DriveChecksumMismatch("downloaded SHA-256 does not match Google Drive metadata")
    if path.name.lower().endswith((".tif", ".tiff", ".tif.partial", ".tiff.partial")):
        with path.open("rb") as stream:
            magic = stream.read(4)
        if magic not in {b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"}:
            raise DriveLocalValidationFailed("downloaded .tif is not a TIFF binary")
    try:
        domain_validation = validator(path) if validator else None
    except DriveIntegrationError:
        raise
    except Exception as exc:
        raise DriveLocalValidationFailed(f"downloaded file failed domain validation: {exc}") from exc
    return {
        "bytes": path.stat().st_size,
        "local_md5": local_md5,
        "local_sha256": local_sha256,
        "domain_validation": domain_validation,
        "validation_status": "VALIDATED",
    }


def download_drive_file(
    service: Any,
    drive_file: DriveFile,
    destination: Path,
    *,
    chunk_size: int = 8 * 1024 * 1024,
    chunk_retries: int = 3,
    validator: Callable[[Path], dict[str, Any]] | None = None,
    downloader_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Download one stored binary file to ``.partial`` then rename atomically.

    ``MediaIoBaseDownload`` retries only when ``num_retries`` is passed to
    ``next_chunk``.  Keep those retries bounded here so transient socket/HTTP
    failures do not force a completed Earth Engine export to be submitted
    again.  Validation and checksum failures remain fail-closed.
    """
    if chunk_retries < 0:
        raise ValueError("chunk_retries must be non-negative")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise DriveDownloadFailed(f"destination already exists: {destination}")
    partial = destination.with_suffix(destination.suffix + ".partial")
    partial.unlink(missing_ok=True)
    started_at = _utc_now()
    try:
        if downloader_factory is None:
            from googleapiclient.http import MediaIoBaseDownload

            downloader_factory = MediaIoBaseDownload
        request = service.files().get_media(fileId=drive_file.file_id, supportsAllDrives=True)
        with partial.open("wb") as stream:
            downloader = downloader_factory(stream, request, chunksize=chunk_size)
            done = False
            while not done:
                _, done = downloader.next_chunk(num_retries=chunk_retries)
        validation = verify_downloaded_file(partial, drive_file, validator=validator)
        partial.replace(destination)
    except DriveIntegrationError:
        partial.unlink(missing_ok=True)
        raise
    except Exception as exc:
        partial.unlink(missing_ok=True)
        raise DriveDownloadFailed(f"Google Drive media download failed: {exc}") from exc
    return {
        "status": "VALIDATED",
        "drive_file": drive_file.manifest_record(),
        "local_path": str(destination),
        "download_started_at": started_at,
        "download_completed_at": _utc_now(),
        **validation,
    }


def _mosaic_shards(
    shard_paths: list[Path],
    destination: Path,
    validator: Callable[[Path], dict[str, Any]],
) -> dict[str, Any]:
    import rasterio
    from rasterio.merge import merge

    datasets = [rasterio.open(path) for path in shard_paths]
    partial = destination.with_suffix(destination.suffix + ".partial")
    partial.unlink(missing_ok=True)
    try:
        first = datasets[0]
        identity = (first.crs, first.res, first.count, first.dtypes, first.nodata, first.descriptions)
        if any(
            (item.crs, item.res, item.count, item.dtypes, item.nodata, item.descriptions) != identity
            for item in datasets[1:]
        ):
            raise DriveLocalValidationFailed("Drive export shards have incompatible grids or bands")
        merge(datasets, dst_path=partial, nodata=first.nodata, dst_kwds={"compress": "DEFLATE"})
        with rasterio.open(partial, "r+") as target:
            for index, description in enumerate(first.descriptions, 1):
                target.set_band_description(index, description)
        validation = verify_downloaded_file(partial, validator=validator)
        partial.replace(destination)
        return validation
    except DriveIntegrationError:
        partial.unlink(missing_ok=True)
        raise
    except Exception as exc:
        partial.unlink(missing_ok=True)
        raise DriveLocalValidationFailed(f"unable to mosaic Drive export shards: {exc}") from exc
    finally:
        for dataset in datasets:
            dataset.close()


def download_drive_export(
    service: Any,
    drive_files: list[DriveFile],
    destination: Path,
    *,
    validator: Callable[[Path], dict[str, Any]],
    previous: dict[str, Any] | None = None,
    redownload: bool = False,
    chunk_size: int = 8 * 1024 * 1024,
    chunk_retries: int = 3,
    downloader_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Download a single export or shards with identity-aware idempotency."""
    if not drive_files:
        raise DriveFileNotVisibleTimeout("no Drive export files were supplied for download")
    current_identity = [
        {"file_id": item.file_id, "name": item.name, "size": item.size, "md5_checksum": item.md5_checksum}
        for item in drive_files
    ]
    previous = previous or {}
    if destination.exists() and not redownload and previous.get("drive_files") == current_identity:
        try:
            validation = verify_downloaded_file(destination, validator=validator)
            if previous.get("local_sha256") and validation["local_sha256"] != previous["local_sha256"]:
                raise DriveChecksumMismatch("existing local file differs from the recorded validated download")
            return {
                "status": "SKIPPED_EXISTING_VALID",
                "drive_files": current_identity,
                "local_path": str(destination),
                **validation,
            }
        except (DriveChecksumMismatch, DriveLocalValidationFailed):
            pass

    destination.parent.mkdir(parents=True, exist_ok=True)
    candidate = destination.with_name(f".{destination.name}.candidate")
    candidate.unlink(missing_ok=True)
    shard_directory = destination.parent / f".{destination.stem}.shards"
    downloaded: list[dict[str, Any]] = []
    try:
        if len(drive_files) == 1:
            downloaded.append(
                download_drive_file(
                    service,
                    drive_files[0],
                    candidate,
                    chunk_size=chunk_size,
                    chunk_retries=chunk_retries,
                    validator=validator,
                    downloader_factory=downloader_factory,
                )
            )
            validation = verify_downloaded_file(candidate, validator=validator)
        else:
            shard_directory.mkdir(parents=True, exist_ok=True)
            shard_paths = []
            for item in drive_files:
                shard_path = shard_directory / item.name
                reused = False
                if shard_path.exists() and not redownload:
                    try:
                        validation = verify_downloaded_file(shard_path, item)
                        downloaded.append(
                            {
                                "status": "SKIPPED_EXISTING_VALID",
                                "drive_file": item.manifest_record(),
                                "local_path": str(shard_path),
                                **validation,
                            }
                        )
                        reused = True
                    except (DriveChecksumMismatch, DriveLocalValidationFailed):
                        shard_path.unlink(missing_ok=True)
                if not reused:
                    shard_path.unlink(missing_ok=True)
                    downloaded.append(
                        download_drive_file(
                            service,
                            item,
                            shard_path,
                            chunk_size=chunk_size,
                            chunk_retries=chunk_retries,
                            downloader_factory=downloader_factory,
                        )
                    )
                shard_paths.append(shard_path)
            validation = _mosaic_shards(shard_paths, candidate, validator)
        archive = None
        if destination.exists():
            old_sha = _file_hash(destination, "sha256")[:12]
            archive = destination.with_name(f"{destination.name}.superseded-{old_sha}")
            if archive.exists():
                raise DriveDownloadFailed(f"superseded download archive already exists: {archive}")
            destination.replace(archive)
        try:
            candidate.replace(destination)
        except Exception:
            if archive and archive.exists() and not destination.exists():
                archive.replace(destination)
            raise
        return {
            "status": "VALIDATED",
            "drive_files": current_identity,
            "drive_file_records": [item.manifest_record() for item in drive_files],
            "downloaded_files": downloaded,
            "local_path": str(destination),
            "local_sha256": validation["local_sha256"],
            "validation_status": "VALIDATED",
            "superseded_local_path": str(archive) if archive else None,
            "download_completed_at": _utc_now(),
        }
    finally:
        candidate.unlink(missing_ok=True)


def verify_drive_access(service: Any) -> dict[str, Any]:
    """Perform a minimal read-only API request without exposing user identity."""
    response = service.about().get(fields="storageQuota(limit,usage)").execute()
    return {"status": "DRIVE_ACCESS_VERIFIED", "storage_quota_available": "storageQuota" in response}


def sanitized_error_status(exc: Exception) -> dict[str, str]:
    """Return only stable status and safe message text for CLI output."""
    status = exc.status if isinstance(exc, DriveIntegrationError) else "DRIVE_DOWNLOAD_FAILED"
    message = str(exc)
    message = re.sub(
        r"(?i)(access_token|refresh_token|client_secret)\s*[:=]\s*[\"']?[^,\s\"']+",
        r"\1=[REDACTED]",
        message,
    )
    message = re.sub(r"(?i)(authorization\s*:\s*)?bearer\s+[A-Za-z0-9._~+/-]+", "[REDACTED]", message)
    return {"status": status, "error": message}


def credential_paths_from_environment(
    *, token_path: str | Path | None = None, client_secret_path: str | Path | None = None
) -> tuple[Path, Path]:
    token = Path(
        str(token_path or os.getenv("INWO_DRIVE_TOKEN") or "~/.config/inwo/google_drive_token.json")
    ).expanduser()
    secret = Path(
        str(
            client_secret_path
            or os.getenv("INWO_DRIVE_CLIENT_SECRET")
            or "~/.config/inwo/google_drive_client_secret.json"
        )
    ).expanduser()
    return token, secret
