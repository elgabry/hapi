#!/usr/bin/env python
"""Build verified source archives for a versioned GitHub release.

The repository intentionally is not a pip-installable package.  Its release
distribution is therefore a pair of source archives made with ``git archive``:
one ``.tar.gz`` and one ``.zip``.  Only tracked files at the selected treeish
are included, so local databases, credentials, logs, and worktrees cannot leak
into a release artifact.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"
VERSION_FILE = ROOT / "VERSION"
SEMVER = re.compile(r"^\d+\.\d+\.\d+$")


def _run(*args: str) -> bytes:
    result = subprocess.run(args, cwd=ROOT, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE)
    if result.returncode:
        detail = result.stderr.decode(errors="replace").strip()
        raise RuntimeError(f"{' '.join(args)} failed: {detail}")
    return result.stdout


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--version", help="release version without the v prefix")
    ap.add_argument("--treeish", help="Git commit or tag to archive (default: v<version>)")
    args = ap.parse_args()

    version = args.version or VERSION_FILE.read_text().strip()
    if not SEMVER.fullmatch(version):
        raise SystemExit(f"invalid semantic version: {version!r}")
    if VERSION_FILE.read_text().strip() != version:
        raise SystemExit("--version must match the tracked VERSION file")
    treeish = args.treeish or f"v{version}"
    _run("git", "rev-parse", "--verify", f"{treeish}^{{commit}}")

    DIST.mkdir(exist_ok=True)
    stem = f"inwo-{version}"
    prefix = f"{stem}/"
    artifacts = []
    for fmt, suffix in (("tar.gz", ".tar.gz"), ("zip", ".zip")):
        path = DIST / f"{stem}{suffix}"
        archive = _run("git", "archive", f"--format={fmt}", f"--prefix={prefix}", treeish)
        path.write_bytes(archive)
        artifacts.append(path)

    checksum_path = DIST / f"{stem}-SHA256SUMS.txt"
    checksum_path.write_text(
        "".join(f"{_sha256(path)}  {path.name}\n" for path in artifacts))
    print(f"treeish: {treeish}")
    for path in [*artifacts, checksum_path]:
        print(f"built: {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
