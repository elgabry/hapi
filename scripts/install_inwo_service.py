#!/usr/bin/env python3
"""Install or remove the always-on local INWO systemd service (Linux only).

Install after ``scripts/bootstrap_inwo.py`` and database migration:

    sudo .venv/bin/python scripts/install_inwo_service.py --alias INWO

The installer writes a managed systemd unit, starts it now and at boot, and
adds a local-only ``/etc/hosts`` alias.  With the default port 80, open
``http://inwo/`` directly in a browser on the same machine.
"""
from __future__ import annotations

import argparse
import grp
import os
import pwd
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "deploy" / "systemd" / "inwo-web.service.template"
UNIT_PATH = Path("/etc/systemd/system/inwo-web.service")
HOSTS_PATH = Path("/etc/hosts")
MARKER = "# Managed by INWO local service installer"


def _run(*args: str) -> None:
    subprocess.run(args, check=True)


def _validate_alias(alias: str) -> str:
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9-]{0,62}", alias):
        raise ValueError("--alias must be a single DNS label, such as INWO")
    return alias.lower()


def _service_account(user: str | None) -> tuple[str, str]:
    name = user or os.environ.get("SUDO_USER")
    if not name:
        raise ValueError("run via sudo from the INWO owner account, or pass --user")
    record = pwd.getpwnam(name)
    return record.pw_name, grp.getgrgid(record.pw_gid).gr_name


def _default_venv(home: Path) -> Path:
    local = home / ".venv"
    if local.exists():
        return local
    return Path(sys.executable).resolve().parent.parent


def render_unit(*, home: Path, venv: Path, database: Path, user: str,
                group: str, bind: str, port: int) -> str:
    python = venv / "bin" / "python"
    if not python.is_file():
        raise ValueError(f"Python executable not found: {python}")
    values = {
        "@INWO_HOME@": str(home),
        "@INWO_PYTHON@": str(python),
        "@INWO_DB@": str(database),
        "@INWO_USER@": user,
        "@INWO_GROUP@": group,
        "@INWO_BIND@": bind,
        "@INWO_PORT@": str(port),
    }
    unit = TEMPLATE.read_text(encoding="utf-8")
    for key, value in values.items():
        if any(char in value for char in "\n\r"):
            raise ValueError(f"unsafe value for {key}")
        unit = unit.replace(key, value)
    return unit


def _managed_hosts_line(alias: str) -> str:
    return f"127.0.0.1 {alias} {alias.upper()} {MARKER}"


def _hosts_has_conflict(hosts: str, alias: str) -> bool:
    for line in hosts.splitlines():
        fields = line.split("#", 1)[0].split()
        if len(fields) > 1 and alias in {name.lower() for name in fields[1:]}:
            if MARKER not in line:
                return True
    return False


def _write_hosts_alias(alias: str) -> None:
    hosts = HOSTS_PATH.read_text(encoding="utf-8")
    if _hosts_has_conflict(hosts, alias):
        raise ValueError(f"/etc/hosts already defines {alias!r}; refusing to overwrite it")
    line = _managed_hosts_line(alias)
    if line not in hosts:
        HOSTS_PATH.write_text(hosts.rstrip() + "\n" + line + "\n", encoding="utf-8")


def _remove_hosts_alias(alias: str) -> None:
    hosts = HOSTS_PATH.read_text(encoding="utf-8")
    line = _managed_hosts_line(alias)
    kept = [item for item in hosts.splitlines() if item != line]
    HOSTS_PATH.write_text("\n".join(kept).rstrip() + "\n", encoding="utf-8")


def install(args: argparse.Namespace) -> None:
    home = Path(args.home).resolve()
    if not (home / "core" / "api" / "app.py").is_file():
        raise ValueError(f"--home is not an INWO checkout: {home}")
    venv = Path(args.venv).resolve() if args.venv else _default_venv(home)
    database = Path(args.database).resolve() if args.database else home / "data" / "inwo_observatory.sqlite"
    alias = _validate_alias(args.alias)
    user, group = _service_account(args.user)
    if not (1 <= args.port <= 65535):
        raise ValueError("--port must be between 1 and 65535")
    unit = render_unit(
        home=home, venv=venv, database=database, user=user, group=group,
        bind=args.bind, port=args.port,
    )

    if args.dry_run:
        print(f"would write: {UNIT_PATH}")
        print(unit, end="")
        print(f"would add: {_managed_hosts_line(alias)}")
        print(f"would enable: inwo-web.service → http://{alias}/")
        return

    if UNIT_PATH.exists() and MARKER not in UNIT_PATH.read_text(encoding="utf-8"):
        raise ValueError(f"{UNIT_PATH} is not an INWO-managed unit; refusing to replace it")
    _write_hosts_alias(alias)
    UNIT_PATH.write_text(unit, encoding="utf-8")
    _run("systemctl", "daemon-reload")
    _run("systemctl", "enable", "--now", "inwo-web.service")
    _run("systemctl", "is-active", "--quiet", "inwo-web.service")
    print(f"INWO is active at http://{alias}/ (local machine only)")


def uninstall(args: argparse.Namespace) -> None:
    alias = _validate_alias(args.alias)
    if args.dry_run:
        print("would disable and remove: inwo-web.service")
        print(f"would remove: {_managed_hosts_line(alias)}")
        return
    if UNIT_PATH.exists():
        content = UNIT_PATH.read_text(encoding="utf-8")
        if MARKER not in content:
            raise ValueError(f"{UNIT_PATH} is not an INWO-managed unit; refusing to remove it")
        _run("systemctl", "disable", "--now", "inwo-web.service")
        UNIT_PATH.unlink()
        _run("systemctl", "daemon-reload")
    _remove_hosts_alias(alias)
    print("INWO local service removed")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", default=str(ROOT), help="INWO checkout path")
    parser.add_argument("--venv", help="virtual-environment directory (default: <home>/.venv)")
    parser.add_argument("--database", help="observatory database path")
    parser.add_argument("--user", help="unprivileged account that owns and runs INWO")
    parser.add_argument("--alias", default="INWO", help="local hostname (default: INWO)")
    parser.add_argument("--bind", default="127.0.0.1", help="loopback bind address")
    parser.add_argument("--port", type=int, default=80, help="local HTTP port (default: 80)")
    parser.add_argument("--uninstall", action="store_true", help="remove the managed unit and hosts alias")
    parser.add_argument("--dry-run", action="store_true", help="show changes without writing system files")
    args = parser.parse_args()

    if sys.platform != "linux" or not shutil.which("systemctl"):
        parser.error("this installer requires Linux with systemd")
    if os.geteuid() != 0:
        parser.error("run with sudo so the installer can write /etc/systemd and /etc/hosts")
    try:
        if args.uninstall:
            uninstall(args)
        else:
            install(args)
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
