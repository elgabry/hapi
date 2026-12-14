#!/usr/bin/env python
"""Capture screenshots of the Hapi light dashboard tabs for the intro video.

Starts app_light as a subprocess (full local DB), captures each tab at 1600x900
with Playwright (selecting the first reservoir/region so charts are populated),
then tears the server down.
"""
from __future__ import annotations
import os, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHOTS = ROOT / "media" / "video" / "shots"
SHOTS.mkdir(parents=True, exist_ok=True)
BASE = "http://127.0.0.1:8099"

env = dict(os.environ, INWO_DB="data/inwo_observatory.sqlite")
srv = subprocess.Popen(
    ["uvicorn", "core.api.app_light:app", "--host", "127.0.0.1", "--port", "8099"],
    cwd=str(ROOT), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(60):
        try:
            urllib.request.urlopen(BASE + "/api/v1/deployment", timeout=2)
            break
        except Exception:
            time.sleep(0.5)
    else:
        sys.exit("server did not come up")

    from playwright.sync_api import sync_playwright
    # (name, path, click-selector-to-populate-charts or None)
    TABS = [
        ("1_kinematics", "/", None),
        ("2_quantity", "/quantity.html", "#regsel button, .sel button, [data-asset], .asset"),
        ("3_quality", "/quality.html", "#regsel button, .sel button, [data-asset], .asset"),
        ("4_alarms", "/alarms.html", None),
        ("5_climate", "/climate.html", "#regsel button, .sel button"),
        ("6_storage", "/basin_storage.html", None),
    ]
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 1600, "height": 900})
        for name, path, sel in TABS:
            pg.goto(BASE + path, wait_until="networkidle", timeout=45000)
            pg.wait_for_timeout(1500)
            if sel:
                try:
                    el = pg.query_selector(sel)
                    if el:
                        el.click()
                        pg.wait_for_timeout(2500)
                except Exception as e:
                    print(f"  {name}: no click ({e})")
            pg.wait_for_timeout(800)
            pg.screenshot(path=str(SHOTS / f"{name}.png"))
            print("shot:", name)
        b.close()
finally:
    srv.terminate()
    try:
        srv.wait(timeout=5)
    except Exception:
        srv.kill()
print("shots ->", SHOTS)
