#!/usr/bin/env python3
"""Create a portable INWO virtual environment and install declared dependencies.

Run this with a stock Python 3.10+ interpreter on Linux, macOS, or Windows.
It creates ``.venv`` by default and does not download data or alter databases.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import venv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REQUIREMENTS = ROOT / "requirements.txt"


def _venv_python(venv_dir: Path) -> Path:
    return venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venv", default=str(ROOT / ".venv"), help="virtual-environment directory")
    parser.add_argument("--skip-dependencies", action="store_true", help="create the environment without pip installs")
    parser.add_argument("--initialize-db", action="store_true", help="create an empty, current-schema observatory DB")
    args = parser.parse_args()

    if sys.version_info < (3, 10):
        print("INWO requires Python 3.10 or newer.", file=sys.stderr)
        return 2
    venv_dir = Path(args.venv)
    python = _venv_python(venv_dir)
    if not python.exists():
        print(f"creating virtual environment: {venv_dir}")
        venv.EnvBuilder(with_pip=True, clear=False).create(venv_dir)
    if not args.skip_dependencies:
        subprocess.run([str(python), "-m", "pip", "install", "--upgrade", "pip"], check=True)
        subprocess.run([str(python), "-m", "pip", "install", "-r", str(REQUIREMENTS)], check=True)
    if args.initialize_db:
        subprocess.run([str(python), str(ROOT / "scripts" / "migrate_observatory_db.py")], check=True)

    activation = f"{venv_dir}\\Scripts\\activate" if os.name == "nt" else f"source {venv_dir}/bin/activate"
    print("INWO environment is ready.")
    print(f"activate: {activation}")
    print("verify/migrate a transferred DB: python scripts/migrate_observatory_db.py --check")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
