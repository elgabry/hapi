from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from core.integrations.google_drive import (
    DRIVE_FOLDER_MIME_TYPE,
    DRIVE_READONLY_SCOPE,
    DriveChecksumMismatch,
    DriveFile,
    DriveFileAmbiguous,
    DriveFileNotVisibleTimeout,
    DriveFolderAmbiguous,
    DriveReauthenticationRequired,
    download_drive_export,
    download_drive_file,
    find_file_in_folder,
    find_folder_by_name,
    get_drive_client,
    load_drive_credentials,
    sanitized_error_status,
    verify_downloaded_file,
    wait_for_drive_file,
)


def _file_document(
    name: str = "export.tif",
    *,
    file_id: str = "file-1",
    size: int = 100,
    md5: str | None = None,
    parent: str = "folder-1",
    created: str = "2026-08-05T12:00:00Z",
) -> dict:
    return {
        "id": file_id,
        "name": name,
        "mimeType": "image/tiff",
        "size": str(size),
        "md5Checksum": md5,
        "createdTime": created,
        "modifiedTime": created,
        "capabilities": {"canDownload": True},
        "parents": [parent],
        "trashed": False,
    }


class _Request:
    def __init__(self, value):
        self.value = value

    def execute(self):
        return self.value


class _Files:
    def __init__(self, responses=None, media=None, gets=None):
        self.responses = list(responses or [])
        self.media = media or {}
        self.gets = gets or {}
        self.list_calls = []
        self.media_calls = []

    def list(self, **kwargs):
        self.list_calls.append(kwargs)
        value = self.responses.pop(0) if self.responses else {"files": []}
        return _Request(value)

    def get(self, **kwargs):
        return _Request(self.gets[kwargs["fileId"]])

    def get_media(self, **kwargs):
        self.media_calls.append(kwargs)
        return self.media[kwargs["fileId"]]


class _Service:
    def __init__(self, files):
        self.resource = files

    def files(self):
        return self.resource


class _ChunkDownloader:
    chunks = 0

    def __init__(self, stream, request, chunksize):
        self.stream = stream
        self.payload = request
        self.chunk_size = max(1, min(chunksize, max(1, len(request) // 2)))
        self.offset = 0

    def next_chunk(self, num_retries=0):
        type(self).chunks += 1
        type(self).last_num_retries = num_retries
        end = min(len(self.payload), self.offset + self.chunk_size)
        self.stream.write(self.payload[self.offset : end])
        self.offset = end
        return SimpleNamespace(progress=lambda: self.offset / len(self.payload)), self.offset == len(self.payload)


def _raster(path: Path, *, x_origin: float = 383160, width: int = 4) -> Path:
    candidate = np.zeros((4, width), dtype="float32")
    candidate[1:3, 1:] = 1
    uncertainty = candidate.copy()
    vote = np.where(candidate == 1, 0.75, 0).astype("float32")
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=width,
        height=4,
        count=3,
        dtype="float32",
        crs="EPSG:32636",
        transform=from_origin(x_origin, 3476370, 30, 30),
        nodata=-9999,
    ) as dataset:
        dataset.write(candidate, 1)
        dataset.write(uncertainty, 2)
        dataset.write(vote, 3)
        dataset.set_band_description(1, "candidate")
        dataset.set_band_description(2, "boundary_uncertainty")
        dataset.set_band_description(3, "source_vote_fraction")
    return path


def _raster_validator(path: Path) -> dict:
    with rasterio.open(path) as dataset:
        assert dataset.crs.to_string() == "EPSG:32636"
        assert dataset.count == 3
        assert dataset.descriptions == ("candidate", "boundary_uncertainty", "source_vote_fraction")
        assert dataset.read(1).max() == 1
        return {"width": dataset.width, "height": dataset.height}


def test_missing_token_requires_reauthentication(tmp_path):
    with pytest.raises(DriveReauthenticationRequired, match="token is missing"):
        load_drive_credentials(tmp_path / "missing.json")


def test_oauth_token_loading_uses_readonly_scope_and_private_file(tmp_path, monkeypatch):
    from google.oauth2.credentials import Credentials

    token = tmp_path / "token.json"
    token.write_text("{}", encoding="utf-8")
    token.chmod(0o600)
    fake = SimpleNamespace(valid=True, expired=False, has_scopes=lambda scopes: scopes == [DRIVE_READONLY_SCOPE])
    seen = {}

    def load(path, scopes):
        seen.update(path=path, scopes=scopes)
        return fake

    monkeypatch.setattr(Credentials, "from_authorized_user_file", load)
    assert load_drive_credentials(token) is fake
    assert seen == {"path": str(token), "scopes": [DRIVE_READONLY_SCOPE]}


def test_expired_token_refreshes_noninteractively_and_is_rewritten_privately(tmp_path, monkeypatch):
    from google.oauth2.credentials import Credentials

    token = tmp_path / "token.json"
    token.write_text("{}", encoding="utf-8")
    token.chmod(0o600)

    class Credential:
        expired = True
        valid = True
        refresh_token = "present"

        @staticmethod
        def has_scopes(scopes):
            return scopes == [DRIVE_READONLY_SCOPE]

        def refresh(self, request):
            self.expired = False

        @staticmethod
        def to_json():
            return '{"scope":"drive.readonly"}'

    credential = Credential()
    monkeypatch.setattr(Credentials, "from_authorized_user_file", lambda *_: credential)
    assert load_drive_credentials(token, request_factory=object) is credential
    assert json.loads(token.read_text(encoding="utf-8"))["scope"] == "drive.readonly"
    assert token.stat().st_mode & 0o077 == 0


def test_irrecoverable_token_refresh_requires_reauthentication(tmp_path, monkeypatch):
    from google.oauth2.credentials import Credentials

    token = tmp_path / "token.json"
    token.write_text("{}", encoding="utf-8")
    token.chmod(0o600)

    def fail_refresh(_request):
        raise RuntimeError("sensitive provider response")

    fake = SimpleNamespace(
        valid=False,
        expired=True,
        refresh_token="present",
        has_scopes=lambda scopes: scopes == [DRIVE_READONLY_SCOPE],
        refresh=fail_refresh,
    )
    monkeypatch.setattr(Credentials, "from_authorized_user_file", lambda *_args, **_kwargs: fake)

    with pytest.raises(DriveReauthenticationRequired, match="token refresh failed") as error:
        load_drive_credentials(token, request_factory=lambda: object())
    assert "sensitive provider response" not in str(error.value)


def test_drive_client_uses_v3_without_discovery_cache(tmp_path):
    captured = {}
    credentials = object()

    def build(*args, **kwargs):
        captured.update(args=args, kwargs=kwargs)
        return "service"

    assert get_drive_client(token_path=tmp_path / "unused", credentials=credentials, build_factory=build) == "service"
    assert captured["args"] == ("drive", "v3")
    assert captured["kwargs"] == {"credentials": credentials, "cache_discovery": False}


def test_folder_search_and_duplicate_detection():
    folder = {"id": "folder-1", "name": "INWO_Manzala", "mimeType": DRIVE_FOLDER_MIME_TYPE}
    files = _Files(responses=[{"files": [folder]}])
    assert find_folder_by_name(_Service(files), "INWO_Manzala")["id"] == "folder-1"
    assert "mimeType" in files.list_calls[0]["q"]
    duplicate = _Files(responses=[{"files": [folder, {**folder, "id": "folder-2"}]}])
    with pytest.raises(DriveFolderAmbiguous):
        find_folder_by_name(_Service(duplicate), "INWO_Manzala")


def test_configured_folder_id_is_verified_without_global_name_search():
    folder = {
        "id": "folder-1",
        "name": "INWO_Manzala",
        "mimeType": DRIVE_FOLDER_MIME_TYPE,
        "trashed": False,
    }
    files = _Files(gets={"folder-1": folder})
    found = find_folder_by_name(_Service(files), "INWO_Manzala", folder_id="folder-1")
    assert found["id"] == "folder-1"
    assert files.list_calls == []


def test_exact_file_search_is_scoped_by_folder_and_task_time():
    old = _file_document(created="2026-08-05T10:00:00Z", file_id="old")
    current = _file_document(created="2026-08-05T12:00:00Z", file_id="current")
    files = _Files(responses=[{"files": [old, current]}])
    found = find_file_in_folder(
        _Service(files),
        "folder-1",
        expected_filename="export.tif",
        task_started_at="2026-08-05T11:00:00Z",
    )
    assert [item.file_id for item in found] == ["current"]
    assert "'folder-1' in parents" in files.list_calls[0]["q"]


def test_duplicate_exact_file_after_task_is_ambiguous():
    documents = [_file_document(file_id="one"), _file_document(file_id="two")]
    with pytest.raises(DriveFileAmbiguous):
        find_file_in_folder(
            _Service(_Files(responses=[{"files": documents}])),
            "folder-1",
            expected_filename="export.tif",
        )


def test_delayed_file_appearance_requires_two_stable_polls():
    document = _file_document()
    files = _Files(responses=[{"files": []}, {"files": [document]}, {"files": [document]}])
    elapsed = [0.0]
    statuses = []

    def clock():
        return elapsed[0]

    def sleep(seconds):
        elapsed[0] += seconds

    found = wait_for_drive_file(
        _Service(files),
        "folder-1",
        expected_filename="export.tif",
        timeout_seconds=10,
        poll_interval_seconds=1,
        clock=clock,
        sleeper=sleep,
        on_status=lambda status, items: statuses.append((status, len(items))),
    )
    assert [item.file_id for item in found] == ["file-1"]
    assert statuses == [("AWAITING_DRIVE_FILE", 0), ("DRIVE_FILE_FOUND", 1), ("DRIVE_FILE_FOUND", 1)]


def test_file_visibility_timeout_is_explicit():
    elapsed = [0.0]
    with pytest.raises(DriveFileNotVisibleTimeout):
        wait_for_drive_file(
            _Service(_Files(responses=[{"files": []}] * 3)),
            "folder-1",
            expected_filename="export.tif",
            timeout_seconds=2,
            poll_interval_seconds=1,
            clock=lambda: elapsed[0],
            sleeper=lambda seconds: elapsed.__setitem__(0, elapsed[0] + seconds),
        )


def test_download_is_chunked_checksum_verified_and_atomically_renamed(tmp_path):
    source = _raster(tmp_path / "source.tif")
    payload = source.read_bytes()
    metadata = DriveFile.from_api(
        _file_document(size=len(payload), md5=hashlib.md5(payload).hexdigest(), file_id="raster")
    )
    files = _Files(media={"raster": payload})
    destination = tmp_path / "downloaded.tif"
    _ChunkDownloader.chunks = 0
    result = download_drive_file(
        _Service(files),
        metadata,
        destination,
        chunk_size=257,
        validator=_raster_validator,
        downloader_factory=_ChunkDownloader,
    )
    assert result["status"] == "VALIDATED"
    assert result["local_sha256"] == hashlib.sha256(payload).hexdigest()
    assert destination.exists()
    assert not destination.with_suffix(".tif.partial").exists()
    assert _ChunkDownloader.chunks > 1


def test_download_passes_bounded_retries_to_each_google_chunk(tmp_path):
    source = _raster(tmp_path / "source.tif")
    payload = source.read_bytes()
    metadata = DriveFile.from_api(
        _file_document(size=len(payload), md5=hashlib.md5(payload).hexdigest(), file_id="raster")
    )
    destination = tmp_path / "downloaded.tif"
    _ChunkDownloader.last_num_retries = None
    download_drive_file(
        _Service(_Files(media={"raster": payload})),
        metadata,
        destination,
        chunk_retries=5,
        validator=_raster_validator,
        downloader_factory=_ChunkDownloader,
    )
    assert _ChunkDownloader.last_num_retries == 5


def test_checksum_mismatch_removes_partial_file(tmp_path):
    source = _raster(tmp_path / "source.tif")
    payload = source.read_bytes()
    metadata = DriveFile.from_api(_file_document(size=len(payload), md5="0" * 32))
    destination = tmp_path / "downloaded.tif"
    with pytest.raises(DriveChecksumMismatch):
        download_drive_file(
            _Service(_Files(media={"file-1": payload})),
            metadata,
            destination,
            downloader_factory=_ChunkDownloader,
        )
    assert not destination.exists()
    assert not destination.with_suffix(".tif.partial").exists()


def test_raster_validation_rejects_non_tiff_response(tmp_path):
    path = tmp_path / "response.tif"
    path.write_text("<html>not a raster</html>", encoding="utf-8")
    with pytest.raises(Exception, match="not a TIFF"):
        verify_downloaded_file(path)


def test_existing_valid_file_is_skipped_when_drive_identity_is_unchanged(tmp_path):
    destination = _raster(tmp_path / "existing.tif")
    payload = destination.read_bytes()
    item = DriveFile.from_api(
        _file_document(size=len(payload), md5=hashlib.md5(payload).hexdigest(), file_id="same")
    )
    identity = [{"file_id": "same", "name": "export.tif", "size": len(payload), "md5_checksum": item.md5_checksum}]
    result = download_drive_export(
        _Service(_Files()),
        [item],
        destination,
        validator=_raster_validator,
        previous={"drive_files": identity, "local_sha256": hashlib.sha256(payload).hexdigest()},
    )
    assert result["status"] == "SKIPPED_EXISTING_VALID"


def test_changed_drive_file_is_downloaded_and_previous_local_file_is_superseded(tmp_path):
    destination = _raster(tmp_path / "export.tif")
    old_sha = hashlib.sha256(destination.read_bytes()).hexdigest()
    source = _raster(tmp_path / "new-source.tif", width=5)
    payload = source.read_bytes()
    item = DriveFile.from_api(
        _file_document(size=len(payload), md5=hashlib.md5(payload).hexdigest(), file_id="new")
    )
    result = download_drive_export(
        _Service(_Files(media={"new": payload})),
        [item],
        destination,
        validator=_raster_validator,
        previous={"drive_files": [{"file_id": "old"}]},
        downloader_factory=_ChunkDownloader,
    )
    assert result["status"] == "VALIDATED"
    assert result["superseded_local_path"].endswith(old_sha[:12])
    assert Path(result["superseded_local_path"]).exists()
    assert _raster_validator(destination)["width"] == 5


def test_invalid_existing_file_is_redownloaded_even_when_drive_identity_is_unchanged(tmp_path):
    destination = tmp_path / "export.tif"
    destination.write_bytes(b"not a raster")
    source = _raster(tmp_path / "provider.tif")
    payload = source.read_bytes()
    item = DriveFile.from_api(
        _file_document(size=len(payload), md5=hashlib.md5(payload).hexdigest(), file_id="same")
    )
    identity = [{"file_id": "same", "name": "export.tif", "size": len(payload), "md5_checksum": item.md5_checksum}]
    result = download_drive_export(
        _Service(_Files(media={"same": payload})),
        [item],
        destination,
        validator=_raster_validator,
        previous={"drive_files": identity, "local_sha256": "invalid"},
        downloader_factory=_ChunkDownloader,
    )
    assert result["status"] == "VALIDATED"
    assert _raster_validator(destination)["width"] == 4


def test_multiple_export_shards_are_all_downloaded_and_mosaicked(tmp_path):
    left = _raster(tmp_path / "left.tif", x_origin=383160, width=2)
    right = _raster(tmp_path / "right.tif", x_origin=383220, width=2)
    payloads = {"left": left.read_bytes(), "right": right.read_bytes()}
    items = [
        DriveFile.from_api(
            _file_document(
                name=f"export-{index:010d}-0000000000.tif",
                file_id=file_id,
                size=len(payloads[file_id]),
                md5=hashlib.md5(payloads[file_id]).hexdigest(),
            )
        )
        for index, file_id in enumerate(("left", "right"))
    ]
    destination = tmp_path / "mosaic.tif"
    result = download_drive_export(
        _Service(_Files(media=payloads)),
        items,
        destination,
        validator=_raster_validator,
        downloader_factory=_ChunkDownloader,
    )
    assert result["status"] == "VALIDATED"
    assert len(result["drive_file_records"]) == 2
    assert _raster_validator(destination)["width"] == 4


def test_valid_completed_shard_is_reused_after_later_shard_failure(tmp_path):
    left = _raster(tmp_path / "left.tif", x_origin=383160, width=2)
    right = _raster(tmp_path / "right.tif", x_origin=383220, width=2)
    payloads = {"left": left.read_bytes(), "right": right.read_bytes()}
    items = [
        DriveFile.from_api(
            _file_document(
                name=f"export-{index:010d}-0000000000.tif",
                file_id=file_id,
                size=len(payloads[file_id]),
                md5=hashlib.md5(payloads[file_id]).hexdigest(),
            )
        )
        for index, file_id in enumerate(("left", "right"))
    ]
    destination = tmp_path / "mosaic.tif"
    shard_directory = destination.parent / f".{destination.stem}.shards"
    shard_directory.mkdir()
    existing = shard_directory / items[0].name
    existing.write_bytes(payloads["left"])
    files = _Files(media={"right": payloads["right"]})
    result = download_drive_export(
        _Service(files),
        items,
        destination,
        validator=_raster_validator,
        downloader_factory=_ChunkDownloader,
    )
    assert result["downloaded_files"][0]["status"] == "SKIPPED_EXISTING_VALID"
    assert [call["fileId"] for call in files.media_calls] == ["right"]


def test_prefix_search_returns_all_shards_deterministically():
    documents = [
        _file_document(name="export-0000000001-0000000000.tif", file_id="b"),
        _file_document(name="export-0000000000-0000000000.tif", file_id="a"),
    ]
    found = find_file_in_folder(
        _Service(_Files(responses=[{"files": documents}])),
        "folder-1",
        expected_filename="export.tif",
        expected_filename_prefix="export",
    )
    assert [item.file_id for item in found] == ["a", "b"]


def test_my_drive_and_shared_drive_list_options_are_explicit():
    my_files = _Files(responses=[{"files": []}])
    find_file_in_folder(_Service(my_files), "folder-1", expected_filename="missing.tif")
    assert my_files.list_calls[0]["spaces"] == "drive"
    assert "driveId" not in my_files.list_calls[0]

    shared_files = _Files(responses=[{"files": []}])
    find_file_in_folder(
        _Service(shared_files),
        "folder-1",
        expected_filename="missing.tif",
        shared_drive_id="shared-1",
    )
    call = shared_files.list_calls[0]
    assert call["corpora"] == "drive"
    assert call["driveId"] == "shared-1"
    assert call["includeItemsFromAllDrives"] is True
    assert call["supportsAllDrives"] is True


def test_error_reporting_redacts_credentials():
    report = sanitized_error_status(
        RuntimeError("access_token=abc refresh_token='def' client_secret: ghi Authorization: Bearer token.value")
    )
    assert "abc" not in report["error"]
    assert "def" not in report["error"]
    assert "ghi" not in report["error"]
    assert "token.value" not in report["error"]


@pytest.mark.skipif(os.getenv("INWO_RUN_LIVE_DRIVE_TESTS") != "1", reason="live Google Drive test is opt-in")
def test_live_drive_folder_and_optional_small_file(tmp_path):
    token = Path(os.environ["INWO_DRIVE_TOKEN"]).expanduser()
    folder_name = os.getenv("INWO_DRIVE_TEST_FOLDER", "INWO_Manzala")
    service = get_drive_client(token_path=token)
    folder = find_folder_by_name(service, folder_name, folder_id=os.getenv("INWO_DRIVE_TEST_FOLDER_ID"))
    assert folder["id"]
    filename = os.getenv("INWO_DRIVE_TEST_FILENAME")
    if filename:
        files = wait_for_drive_file(
            service,
            folder["id"],
            expected_filename=filename,
            timeout_seconds=30,
            poll_interval_seconds=2,
        )
        result = download_drive_file(service, files[0], tmp_path / filename)
        assert result["status"] == "VALIDATED"
