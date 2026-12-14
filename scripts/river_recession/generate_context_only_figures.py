#!/usr/bin/env python3
"""Generate non-interpretive context figures from existing local INWO CSVs.

The script reads the Phase 0--1 CSV exports and writes only to
``outputs/river_recession/figures/context_only``.  It does not query external
services, alter the source CSVs, fill temporal gaps, or perform river-recession
spatial analysis.
"""
from __future__ import annotations

import argparse
import calendar
import csv
import hashlib
import json
import os
import struct
import sys
from collections import defaultdict
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Iterable, Sequence


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "river_recession" / "figures" / "context_only"
TABLES = ROOT / "outputs" / "river_recession" / "tables"
METADATA = ROOT / "outputs" / "river_recession" / "metadata"
NOTICE = "Context dataset only — river-recession spatial analysis not yet performed."
SCRIPT_VERSION = "1.0.1"

# Matplotlib otherwise tries the user's read-only configuration directory in
# the managed execution environment.  This cache contains no study output.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/inwo-river-recession-matplotlib")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


INPUTS = {
    "rainfall": TABLES / "rainfall_basin_monthly.csv",
    "grace": TABLES / "grace_context_observation.csv",
    "reservoir": TABLES / "reservoir_context_observation.csv",
    "hydrology": TABLES / "hydrology_observation.csv",
    "stations": TABLES / "hydrology_station.csv",
    "coverage": TABLES / "coverage_matrix.csv",
    "altimetry_inventory": METADATA / "river_altimetry_station_inventory.csv",
}

REQUIRED_FIELDS = {
    "rainfall": {"basin_id", "month", "dataset_id", "value", "unit", "monthly_total_mm"},
    "grace": {"basin_id", "month", "dataset_version", "twsa_cm", "uncertainty_cm"},
    "reservoir": {"reservoir_id", "observation_date", "variable", "value", "unit", "source"},
    "hydrology": {"station_id", "station_name", "date", "variable", "value", "unit", "source_class"},
    "stations": {"station_id", "station_name", "latitude", "longitude", "provider", "quality_flag"},
    "coverage": {"dataset_id", "sensor_or_product", "candidate_start", "local_record_count", "coverage_status"},
    "altimetry_inventory": {"station_id", "metadata_link_status", "spatial_location_status", "study_reach_assignment_status"},
}

BASIN_LABELS = {
    "atbara_upstream_basin": "Atbara upstream basin",
    "blue_nile_upstream_basin": "Blue Nile upstream basin",
    "main_nile_local_contributing_area": "Main Nile local contributing area",
    "white_nile_upstream_basin": "White Nile upstream basin",
}

DATASET_LABELS = {
    "chirps_precip_monthly": "CHIRPS v2.0",
    "imerg_precip_monthly": "GPM IMERG",
    "era5_land_monthly": "ERA5-Land",
}

DATASET_COLORS = {
    "chirps_precip_monthly": "#2878B5",
    "imerg_precip_monthly": "#E07A1F",
    "era5_land_monthly": "#319455",
}

RESERVOIR_LABELS = {
    "GERD": "GERD",
    "ROSEIRES": "Roseires",
    "MEROWE": "Merowe",
    "NASSER_NUBIA": "Nasser/Nubia",
}

FIGURE_SPECS = [
    ("CTX-RAIN-01", "context_rainfall_chirps_monthly_by_basin.png"),
    ("CTX-RAIN-02", "context_rainfall_imerg_monthly_by_basin.png"),
    ("CTX-RAIN-03", "context_rainfall_era5_land_monthly_by_basin.png"),
    ("CTX-RAIN-04", "context_rainfall_three_product_comparison.png"),
    ("CTX-GRACE-01", "context_grace_twsa_by_basin.png"),
    ("CTX-RES-01", "context_reservoir_net_storage_change.png"),
    ("CTX-RES-02", "context_reservoir_surface_area.png"),
    ("CTX-RES-03", "context_reservoir_levels.png"),
    ("CTX-ALT-01", "context_river_satellite_altimetry.png"),
    ("CTX-AVAIL-01", "context_data_availability_matrix.png"),
]

MANIFEST_FIELDS = [
    "figure_id",
    "file_path",
    "title",
    "source_dataset_ids",
    "variables",
    "units",
    "time_start",
    "time_end",
    "record_count",
    "status",
    "quality_or_location_status",
    "processing_note",
    "notice",
    "input_files",
    "input_sha256",
    "script",
    "script_version",
    "generated_at",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(name: str) -> list[dict[str, str]]:
    path = INPUTS[name]
    if not path.is_file():
        raise FileNotFoundError(f"Missing required local input: {path.relative_to(ROOT)}")
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        fields = set(reader.fieldnames or [])
        missing = REQUIRED_FIELDS[name] - fields
        if missing:
            raise ValueError(
                f"{path.relative_to(ROOT)} is missing required fields: {', '.join(sorted(missing))}"
            )
        return list(reader)


def parse_observation_date(raw: str) -> date | None:
    value = (raw or "").strip()
    if not value:
        return None
    try:
        if len(value) == 4:
            return date(int(value), 1, 1)
        if len(value) == 7:
            return date.fromisoformat(value + "-01")
        return date.fromisoformat(value[:10])
    except (ValueError, TypeError):
        return None


def parse_cli_date(raw: str) -> date:
    try:
        return date.fromisoformat(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("date must use YYYY-MM-DD") from exc


def as_float(raw: str) -> float | None:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def filter_rows(
    rows: Iterable[dict[str, str]],
    date_field: str,
    from_date: date | None,
    to_date: date | None,
) -> list[dict[str, str]]:
    result: list[dict[str, str]] = []
    for row in rows:
        observed = parse_observation_date(row.get(date_field, ""))
        if observed is None:
            continue
        if from_date is not None and observed < from_date:
            continue
        if to_date is not None and observed > to_date:
            continue
        result.append(row)
    return result


def date_extent(rows: Iterable[dict[str, str]], date_field: str) -> tuple[str, str]:
    values = [
        observed
        for row in rows
        if (observed := parse_observation_date(row.get(date_field, ""))) is not None
    ]
    if not values:
        return "", ""
    return min(values).isoformat(), max(values).isoformat()


def period_text(rows: Iterable[dict[str, str]], date_field: str) -> str:
    first, last = date_extent(rows, date_field)
    return f"{first} to {last}" if first else "no records in selected period"


def setup_time_axis(axis: Any) -> None:
    locator = mdates.AutoDateLocator(minticks=4, maxticks=9)
    axis.xaxis.set_major_locator(locator)
    axis.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    axis.grid(True, color="#d6d6d6", linewidth=0.6, alpha=0.75)
    axis.tick_params(axis="both", labelsize=8)


def add_no_records(axis: Any) -> None:
    axis.text(
        0.5,
        0.5,
        "No records in selected period",
        transform=axis.transAxes,
        ha="center",
        va="center",
        color="#666666",
        fontsize=10,
    )


def finish_figure(
    figure: Any,
    path: Path,
    title: str,
    sources: str,
    units: str,
    period: str,
) -> None:
    figure.suptitle(title, fontsize=15, y=0.985)
    figure.text(
        0.5,
        0.041,
        f"Sources: {sources} | Units: {units} | Period: {period}",
        ha="center",
        va="center",
        fontsize=7.5,
        color="#3d3d3d",
    )
    figure.text(
        0.5,
        0.016,
        NOTICE,
        ha="center",
        va="center",
        fontsize=9.5,
        color="#8B1A1A",
        weight="bold",
    )
    figure.tight_layout(rect=(0.035, 0.075, 0.995, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        path,
        dpi=200,
        facecolor="white",
        metadata={
            "Title": title,
            "Description": NOTICE,
            "Software": f"generate_context_only_figures.py {SCRIPT_VERSION}",
        },
    )
    plt.close(figure)


def manifest_row(
    figure_id: str,
    filename: str,
    title: str,
    sources: Sequence[str],
    variables: Sequence[str],
    units: Sequence[str],
    time_start: str,
    time_end: str,
    record_count: int,
    quality_status: str,
    processing_note: str,
    input_names: Sequence[str],
    hashes: dict[str, str],
    generated_at: str,
) -> dict[str, str | int]:
    files = [str(INPUTS[name].relative_to(ROOT)) for name in input_names]
    checksums = [f"{INPUTS[name].name}:{hashes[name]}" for name in input_names]
    return {
        "figure_id": figure_id,
        "file_path": str((OUT / filename).relative_to(ROOT)),
        "title": title,
        "source_dataset_ids": ";".join(sorted(set(sources))),
        "variables": ";".join(variables),
        "units": ";".join(units),
        "time_start": time_start,
        "time_end": time_end,
        "record_count": record_count,
        "status": "CONTEXT_ONLY",
        "quality_or_location_status": quality_status,
        "processing_note": processing_note,
        "notice": NOTICE,
        "input_files": ";".join(files),
        "input_sha256": ";".join(checksums),
        "script": "scripts/river_recession/generate_context_only_figures.py",
        "script_version": SCRIPT_VERSION,
        "generated_at": generated_at,
    }


def plot_rainfall_product(
    rows: list[dict[str, str]],
    dataset_id: str,
    figure_id: str,
    filename: str,
    hashes: dict[str, str],
    generated_at: str,
) -> dict[str, str | int]:
    selected = [row for row in rows if row["dataset_id"] == dataset_id]
    figure, axes = plt.subplots(2, 2, figsize=(13.5, 9), sharex=True)
    unit = "mm/day" if dataset_id == "era5_land_monthly" else "mm/month"
    for axis, basin_id in zip(axes.flat, BASIN_LABELS):
        basin_rows = sorted(
            (row for row in selected if row["basin_id"] == basin_id),
            key=lambda row: row["month"],
        )
        points = [
            (parse_observation_date(row["month"]), as_float(row["value"]))
            for row in basin_rows
        ]
        points = [(x, y) for x, y in points if x is not None and y is not None]
        if points:
            axis.plot(
                [x for x, _ in points],
                [y for _, y in points],
                color=DATASET_COLORS[dataset_id],
                linewidth=1.0,
            )
        else:
            add_no_records(axis)
        axis.set_title(BASIN_LABELS[basin_id], fontsize=10)
        axis.set_ylabel(unit)
        setup_time_axis(axis)
    title = f"Monthly precipitation context by basin — {DATASET_LABELS[dataset_id]}"
    finish_figure(
        figure,
        OUT / filename,
        title,
        DATASET_LABELS[dataset_id],
        unit,
        period_text(selected, "month"),
    )
    first, last = date_extent(selected, "month")
    return manifest_row(
        figure_id,
        filename,
        title,
        [dataset_id],
        ["precipitation"],
        [unit],
        first,
        last,
        len(selected),
        "SOURCE_UNITS_RETAINED;NO_GAP_FILL",
        "Stored monthly regional series plotted without temporal interpolation.",
        ["rainfall"],
        hashes,
        generated_at,
    )


def rainfall_monthly_accumulation(row: dict[str, str]) -> float | None:
    value = as_float(row.get("monthly_total_mm", ""))
    if value is not None:
        return value
    if row.get("dataset_id") != "era5_land_monthly" or row.get("unit") != "mm/day":
        return None
    daily_rate = as_float(row.get("value", ""))
    observed = parse_observation_date(row.get("month", ""))
    if daily_rate is None or observed is None:
        return None
    return daily_rate * calendar.monthrange(observed.year, observed.month)[1]


def plot_rainfall_comparison(
    rows: list[dict[str, str]], hashes: dict[str, str], generated_at: str
) -> dict[str, str | int]:
    figure, axes = plt.subplots(2, 2, figsize=(13.5, 9), sharex=True)
    for axis, basin_id in zip(axes.flat, BASIN_LABELS):
        plotted = False
        for dataset_id in DATASET_LABELS:
            points = []
            for row in rows:
                if row["basin_id"] != basin_id or row["dataset_id"] != dataset_id:
                    continue
                observed = parse_observation_date(row["month"])
                value = rainfall_monthly_accumulation(row)
                if observed is not None and value is not None:
                    points.append((observed, value))
            points.sort()
            if points:
                plotted = True
                axis.plot(
                    [x for x, _ in points],
                    [y for _, y in points],
                    color=DATASET_COLORS[dataset_id],
                    linewidth=0.9,
                    alpha=0.9,
                    label=DATASET_LABELS[dataset_id],
                )
        if not plotted:
            add_no_records(axis)
        axis.set_title(BASIN_LABELS[basin_id], fontsize=10)
        axis.set_ylabel("mm/month")
        setup_time_axis(axis)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        figure.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.952), fontsize=9)
    title = "Monthly precipitation context — three-product comparison"
    finish_figure(
        figure,
        OUT / "context_rainfall_three_product_comparison.png",
        title,
        "CHIRPS v2.0; GPM IMERG; ERA5-Land",
        "mm/month (ERA5-Land: stored mm/day × calendar days)",
        period_text(rows, "month"),
    )
    first, last = date_extent(rows, "month")
    return manifest_row(
        "CTX-RAIN-04",
        "context_rainfall_three_product_comparison.png",
        title,
        list(DATASET_LABELS),
        ["monthly precipitation accumulation"],
        ["mm/month"],
        first,
        last,
        len(rows),
        "PRODUCTS_RETAINED_SEPARATELY;NO_PRODUCT_PREFERENCE;NO_GAP_FILL",
        "CHIRPS and IMERG stored monthly totals retained; ERA5-Land stored monthly mean rate (mm/day) multiplied by calendar-day count for unit alignment.",
        ["rainfall"],
        hashes,
        generated_at,
    )


def plot_grace(
    rows: list[dict[str, str]], hashes: dict[str, str], generated_at: str
) -> dict[str, str | int]:
    figure, axes = plt.subplots(2, 2, figsize=(13.5, 9), sharex=True)
    versions = sorted({row["dataset_version"] for row in rows})
    colors = plt.get_cmap("tab10")
    for axis, basin_id in zip(axes.flat, BASIN_LABELS):
        plotted = False
        for index, version in enumerate(versions):
            points = []
            for row in rows:
                if row["basin_id"] != basin_id or row["dataset_version"] != version:
                    continue
                observed = parse_observation_date(row["month"])
                value = as_float(row["twsa_cm"])
                if observed is not None and value is not None:
                    points.append((observed, value))
            points.sort()
            if points:
                plotted = True
                axis.plot(
                    [x for x, _ in points],
                    [y for _, y in points],
                    linewidth=0.9,
                    color=colors(index % 10),
                    label=version,
                )
        if not plotted:
            add_no_records(axis)
        axis.axhline(0, color="#777777", linewidth=0.6)
        axis.set_title(BASIN_LABELS[basin_id], fontsize=10)
        axis.set_ylabel("TWSA (cm EWH)")
        setup_time_axis(axis)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        figure.legend(handles, labels, loc="upper center", ncol=min(3, len(handles)), bbox_to_anchor=(0.5, 0.952), fontsize=8)
    title = "GRACE regional total-water-storage anomaly context by basin"
    finish_figure(
        figure,
        OUT / "context_grace_twsa_by_basin.png",
        title,
        "; ".join(versions) or "GRACE (no selected records)",
        "cm equivalent water height",
        period_text(rows, "month"),
    )
    first, last = date_extent(rows, "month")
    return manifest_row(
        "CTX-GRACE-01",
        "context_grace_twsa_by_basin.png",
        title,
        versions or ["grace_regional_twsa"],
        ["twsa_cm"],
        ["cm equivalent water height"],
        first,
        last,
        len(rows),
        "BASIN_SCALE_MASCON_SUPPORT;NO_GAP_FILL",
        "Regional GRACE series plotted at recorded basin/mascon support; no point-scale inference.",
        ["grace"],
        hashes,
        generated_at,
    )


def plot_reservoir_variable(
    rows: list[dict[str, str]],
    variable: str,
    figure_id: str,
    filename: str,
    title: str,
    y_label: str,
    hashes: dict[str, str],
    generated_at: str,
) -> dict[str, str | int]:
    selected = [row for row in rows if row["variable"] == variable]
    figure, axes = plt.subplots(2, 2, figsize=(13.5, 9), sharex=False)
    for axis, reservoir_id in zip(axes.flat, RESERVOIR_LABELS):
        reservoir_rows = [row for row in selected if row["reservoir_id"] == reservoir_id]
        sources = sorted({row["source"] for row in reservoir_rows})
        plotted = False
        for index, source in enumerate(sources):
            points = []
            for row in reservoir_rows:
                if row["source"] != source:
                    continue
                observed = parse_observation_date(row["observation_date"])
                value = as_float(row["value"])
                if observed is not None and value is not None:
                    points.append((observed, value))
            points.sort()
            if points:
                plotted = True
                axis.plot(
                    [x for x, _ in points],
                    [y for _, y in points],
                    linewidth=0.95,
                    color=plt.get_cmap("tab10")(index % 10),
                    label=source,
                )
        if not plotted:
            add_no_records(axis)
        if len(sources) > 1:
            axis.legend(fontsize=7, loc="best")
        axis.set_title(RESERVOIR_LABELS[reservoir_id], fontsize=10)
        axis.set_ylabel(y_label)
        setup_time_axis(axis)
    source_names = sorted({row["source"] for row in selected})
    unit_names = sorted({row["unit"] for row in selected})
    finish_figure(
        figure,
        OUT / filename,
        title,
        "; ".join(source_names) or "no selected records",
        "; ".join(unit_names) or y_label,
        period_text(selected, "observation_date"),
    )
    first, last = date_extent(selected, "observation_date")
    quality = "NET_STORAGE_CHANGE_NOT_INFLOW_OR_OUTFLOW;NO_GAP_FILL" if variable == "net_storage_change" else "SOURCE_SERIES_RETAINED;NO_GAP_FILL"
    return manifest_row(
        figure_id,
        filename,
        title,
        source_names or ["INWO reservoir context"],
        [variable],
        unit_names or [y_label],
        first,
        last,
        len(selected),
        quality,
        "Source-specific reservoir observations plotted without temporal interpolation.",
        ["reservoir"],
        hashes,
        generated_at,
    )


def plot_reservoir_levels(
    rows: list[dict[str, str]], hashes: dict[str, str], generated_at: str
) -> dict[str, str | int]:
    level_variables = {"water_level_m", "fused_elevation_masl"}
    selected = [row for row in rows if row["variable"] in level_variables]
    figure, axes = plt.subplots(2, 2, figsize=(13.5, 9), sharex=False)
    for axis, reservoir_id in zip(axes.flat, RESERVOIR_LABELS):
        reservoir_rows = [row for row in selected if row["reservoir_id"] == reservoir_id]
        groups = sorted({(row["variable"], row["source"]) for row in reservoir_rows})
        plotted = False
        for index, (variable, source) in enumerate(groups):
            points = []
            for row in reservoir_rows:
                if row["variable"] != variable or row["source"] != source:
                    continue
                observed = parse_observation_date(row["observation_date"])
                value = as_float(row["value"])
                if observed is not None and value is not None:
                    points.append((observed, value))
            points.sort()
            if points:
                plotted = True
                label = f"{variable} — {source}"
                axis.plot(
                    [x for x, _ in points],
                    [y for _, y in points],
                    linewidth=0.9,
                    color=plt.get_cmap("tab10")(index % 10),
                    label=label,
                )
        if not plotted:
            add_no_records(axis)
        if groups:
            axis.legend(fontsize=6.5, loc="best")
        axis.set_title(RESERVOIR_LABELS[reservoir_id], fontsize=10)
        axis.set_ylabel("Elevation / level (m)")
        setup_time_axis(axis)
    title = "Available reservoir water-level and fused-elevation context"
    source_names = sorted({row["source"] for row in selected})
    finish_figure(
        figure,
        OUT / "context_reservoir_levels.png",
        title,
        "; ".join(source_names) or "no selected records",
        "m",
        period_text(selected, "observation_date"),
    )
    first, last = date_extent(selected, "observation_date")
    return manifest_row(
        "CTX-RES-03",
        "context_reservoir_levels.png",
        title,
        source_names or ["INWO reservoir context"],
        ["water_level_m", "fused_elevation_masl"],
        ["m"],
        first,
        last,
        len(selected),
        "SATELLITE_AND_FUSED_SERIES_LABELLED_SEPARATELY;NO_GAP_FILL",
        "Source and variable identity retained for each plotted series.",
        ["reservoir"],
        hashes,
        generated_at,
    )


def plot_river_altimetry(
    rows: list[dict[str, str]],
    station_rows: list[dict[str, str]],
    inventory_rows: list[dict[str, str]],
    hashes: dict[str, str],
    generated_at: str,
) -> dict[str, str | int]:
    station_names = {
        row["station_id"]: row.get("station_name", row["station_id"]) for row in station_rows
    }
    station_ids = sorted({row["station_id"] for row in rows})
    figure, axes = plt.subplots(2, 2, figsize=(13.5, 9), sharex=False)
    for axis, station_id in zip(axes.flat, station_ids):
        points = []
        for row in rows:
            if row["station_id"] != station_id:
                continue
            observed = parse_observation_date(row["date"])
            value = as_float(row["value"])
            if observed is not None and value is not None:
                points.append((observed, value))
        points.sort()
        if points:
            axis.plot(
                [x for x, _ in points],
                [y for _, y in points],
                linewidth=1.0,
                marker="o",
                markersize=2.2,
                color="#5A4FA3",
            )
        else:
            add_no_records(axis)
        axis.set_title(station_names.get(station_id, station_id), fontsize=9)
        axis.set_ylabel("Satellite-retrieved water level (m)")
        setup_time_axis(axis)
    for axis in axes.flat[len(station_ids) :]:
        axis.set_visible(False)
    linked_headers = bool(inventory_rows) and all(
        row.get("metadata_link_status")
        == "LINKED_BY_EXACT_PRODUCT_VERSION_TO_COMMITTED_SOURCE_HEADER"
        for row in inventory_rows
    )
    title = "Available river satellite-altimetry series — no study-reach assignment"
    providers = sorted({row.get("provider", "") for row in rows if row.get("provider")})
    finish_figure(
        figure,
        OUT / "context_river_satellite_altimetry.png",
        title,
        "; ".join(providers) or "Hydroweb",
        "m",
        period_text(rows, "date"),
    )
    first, last = date_extent(rows, "date")
    return manifest_row(
        "CTX-ALT-01",
        "context_river_satellite_altimetry.png",
        title,
        providers or ["Hydroweb"],
        ["satellite-retrieved water level"],
        ["m"],
        first,
        last,
        len(rows),
        (
            "REFERENCE_COORDINATES_AVAILABLE_IN_SOURCE_HEADERS;"
            "NOT_ASSIGNED_TO_STUDY_REACH;SATELLITE_RETRIEVAL;NO_GAP_FILL"
            if linked_headers
            else "SPATIAL_LOCATION_UNAVAILABLE;SATELLITE_RETRIEVAL;NO_GAP_FILL"
        ),
        "Time series retained by source station identifier; source-header coordinate links are audited separately, with no study-reach assignment, map output, or ground-gauge classification.",
        ["hydrology", "stations", "altimetry_inventory"],
        hashes,
        generated_at,
    )


def month_index(start: date, end: date) -> list[date]:
    result: list[date] = []
    year, month = start.year, start.month
    final = date(end.year, end.month, 1)
    current = date(year, month, 1)
    while current <= final:
        result.append(current)
        if month == 12:
            year, month = year + 1, 1
        else:
            month += 1
        current = date(year, month, 1)
    return result


def availability_fraction(
    rows: list[dict[str, str]],
    date_field: str,
    group_field: str,
    expected_groups: int,
    months: list[date],
) -> np.ndarray:
    values = np.full(len(months), np.nan, dtype=float)
    dated = [
        (observed.replace(day=1), row[group_field])
        for row in rows
        if (observed := parse_observation_date(row.get(date_field, ""))) is not None
    ]
    if not dated:
        return values
    first, last = min(item[0] for item in dated), max(item[0] for item in dated)
    groups_by_month: dict[date, set[str]] = defaultdict(set)
    for observed, group in dated:
        groups_by_month[observed].add(group)
    for index, month in enumerate(months):
        if first <= month <= last:
            values[index] = min(1.0, len(groups_by_month.get(month, set())) / expected_groups)
    return values


def plot_availability(
    datasets: dict[str, list[dict[str, str]]],
    from_date: date | None,
    to_date: date | None,
    hashes: dict[str, str],
    generated_at: str,
) -> dict[str, str | int]:
    actual_dates: list[date] = []
    for name, field in (("rainfall", "month"), ("grace", "month"), ("reservoir", "observation_date"), ("hydrology", "date")):
        actual_dates.extend(
            observed
            for row in datasets[name]
            if (observed := parse_observation_date(row.get(field, ""))) is not None
        )
    candidate_dates = [
        observed
        for row in datasets["coverage"]
        if (observed := parse_observation_date(row.get("candidate_start", ""))) is not None
    ]
    if not actual_dates and (from_date is None or to_date is None):
        raise ValueError("Cannot determine availability-matrix period from empty local inputs")
    start = from_date or min(actual_dates + candidate_dates)
    end = to_date or max(actual_dates)
    months = month_index(start, end)

    labels: list[str] = []
    matrix_rows: list[np.ndarray] = []
    rainfall = datasets["rainfall"]
    for dataset_id in DATASET_LABELS:
        selected = [row for row in rainfall if row["dataset_id"] == dataset_id]
        labels.append(f"Rainfall: {DATASET_LABELS[dataset_id]}")
        matrix_rows.append(availability_fraction(selected, "month", "basin_id", 4, months))
    grace = datasets["grace"]
    for version in sorted({row["dataset_version"] for row in grace}):
        selected = [row for row in grace if row["dataset_version"] == version]
        labels.append(f"GRACE: {version}")
        matrix_rows.append(availability_fraction(selected, "month", "basin_id", 4, months))
    reservoir = datasets["reservoir"]
    for variable in (
        "water_level_m",
        "fused_elevation_masl",
        "surface_area",
        "storage_volume",
        "percent_filled",
        "net_storage_change",
    ):
        selected = [row for row in reservoir if row["variable"] == variable]
        labels.append(f"Reservoir: {variable}")
        matrix_rows.append(
            availability_fraction(selected, "observation_date", "reservoir_id", 4, months)
        )
    hydrology = datasets["hydrology"]
    station_count = max(1, len({row["station_id"] for row in hydrology}))
    labels.append("River satellite altimetry")
    matrix_rows.append(availability_fraction(hydrology, "date", "station_id", station_count, months))

    scene_products = {"Landsat", "Sentinel-1", "Sentinel-2", "JRC GSW"}
    for row in datasets["coverage"]:
        product = row.get("sensor_or_product", "")
        if product not in scene_products:
            continue
        candidate = parse_observation_date(row.get("candidate_start", ""))
        values = np.full(len(months), np.nan, dtype=float)
        if candidate is not None:
            candidate = candidate.replace(day=1)
            for index, month in enumerate(months):
                if month >= candidate:
                    values[index] = 0.0
        labels.append(f"Local scenes: {product}")
        matrix_rows.append(values)

    matrix = np.vstack(matrix_rows)
    figure_height = max(8.5, 0.43 * len(labels) + 3.2)
    figure, axis = plt.subplots(figsize=(14.5, figure_height))
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#d9d9d9")
    image = axis.imshow(matrix, aspect="auto", interpolation="nearest", vmin=0, vmax=1, cmap=cmap)
    axis.set_yticks(np.arange(len(labels)))
    axis.set_yticklabels(labels, fontsize=7.5)
    tick_count = min(10, len(months))
    tick_indices = np.unique(np.linspace(0, len(months) - 1, tick_count, dtype=int))
    axis.set_xticks(tick_indices)
    axis.set_xticklabels([months[index].strftime("%Y-%m") for index in tick_indices], rotation=35, ha="right", fontsize=8)
    axis.set_xlabel("Month")
    axis.set_ylabel("Local context series / local scene holdings")
    colorbar = figure.colorbar(image, ax=axis, fraction=0.025, pad=0.02)
    colorbar.set_label("Fraction of expected basin/reservoir/station groups represented")
    axis.text(
        0.0,
        1.012,
        "0 = no record held locally for that month; grey = outside recorded or candidate support",
        transform=axis.transAxes,
        fontsize=8,
        color="#444444",
    )
    title = "Monthly availability of local context records and planned satellite holdings"
    finish_figure(
        figure,
        OUT / "context_data_availability_matrix.png",
        title,
        "local Phase 0–1 CSV exports",
        "availability fraction (0–1)",
        f"{months[0].isoformat()} to {months[-1].isoformat()}",
    )
    record_count = sum(len(datasets[name]) for name in ("rainfall", "grace", "reservoir", "hydrology", "coverage"))
    return manifest_row(
        "CTX-AVAIL-01",
        "context_data_availability_matrix.png",
        title,
        ["local Phase 0–1 CSV exports"],
        ["monthly local record availability"],
        ["fraction"],
        months[0].isoformat(),
        months[-1].isoformat(),
        record_count,
        "NO_GAP_FILL;ZERO_MEANS_NOT_PRESENT_LOCALLY;GREY_MEANS_OUTSIDE_SUPPORT",
        "Monthly cells count distinct expected groups; planned satellite rows represent local holdings only, not catalog availability.",
        ["rainfall", "grace", "reservoir", "hydrology", "coverage"],
        hashes,
        generated_at,
    )


def write_manifest(rows: list[dict[str, Any]]) -> None:
    path = OUT / "figures_manifest.csv"
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=MANIFEST_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def png_dimensions(path: Path) -> tuple[int, int]:
    with path.open("rb") as source:
        header = source.read(24)
    if len(header) != 24 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        raise ValueError(f"Not a valid PNG: {path}")
    return struct.unpack(">II", header[16:24])


def check_outputs(before_hashes: dict[str, str]) -> dict[str, Any]:
    failures: list[str] = []
    manifest_path = OUT / "figures_manifest.csv"
    if not manifest_path.is_file():
        failures.append("figures_manifest.csv is missing")
        rows: list[dict[str, str]] = []
    else:
        with manifest_path.open(encoding="utf-8", newline="") as source:
            rows = list(csv.DictReader(source))
    if len(rows) != len(FIGURE_SPECS):
        failures.append(f"manifest row count is {len(rows)}; expected {len(FIGURE_SPECS)}")
    manifest_ids = {row.get("figure_id", "") for row in rows}
    if manifest_ids != {figure_id for figure_id, _ in FIGURE_SPECS}:
        failures.append("manifest figure_id set does not match expected figure set")
    for row in rows:
        if row.get("status") != "CONTEXT_ONLY":
            failures.append(f"{row.get('figure_id')}: status is not CONTEXT_ONLY")
        if row.get("notice") != NOTICE:
            failures.append(f"{row.get('figure_id')}: required notice is absent from manifest")
        for field in ("source_dataset_ids", "units", "time_start", "time_end", "input_sha256"):
            if not row.get(field):
                failures.append(f"{row.get('figure_id')}: manifest field {field} is blank")
    for figure_id, filename in FIGURE_SPECS:
        path = OUT / filename
        if not path.is_file() or path.stat().st_size < 10_000:
            failures.append(f"{figure_id}: PNG missing or unexpectedly small")
            continue
        try:
            width, height = png_dimensions(path)
        except ValueError as exc:
            failures.append(str(exc))
            continue
        if width < 2000 or height < 1400:
            failures.append(f"{figure_id}: PNG dimensions {width}x{height} below print threshold")
        if NOTICE.encode("utf-8") not in path.read_bytes():
            failures.append(f"{figure_id}: required notice is absent from PNG metadata")
    after_hashes = {name: sha256(path) for name, path in INPUTS.items()}
    changed = [name for name in INPUTS if before_hashes[name] != after_hashes[name]]
    if changed:
        failures.append("baseline input checksum changed: " + ", ".join(changed))
    result = {
        "status": "ok" if not failures else "failed",
        "figure_count": len(rows),
        "output_directory": str(OUT.relative_to(ROOT)),
        "baseline_inputs_unchanged": not changed,
        "failures": failures,
    }
    if failures:
        raise RuntimeError(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def load_and_filter(
    from_date: date | None, to_date: date | None
) -> dict[str, list[dict[str, str]]]:
    datasets = {name: read_csv(name) for name in INPUTS}
    datasets["rainfall"] = filter_rows(datasets["rainfall"], "month", from_date, to_date)
    datasets["grace"] = filter_rows(datasets["grace"], "month", from_date, to_date)
    datasets["reservoir"] = filter_rows(
        datasets["reservoir"], "observation_date", from_date, to_date
    )
    datasets["hydrology"] = filter_rows(datasets["hydrology"], "date", from_date, to_date)
    return datasets


def dry_run_result(
    datasets: dict[str, list[dict[str, str]]],
    from_date: date | None,
    to_date: date | None,
) -> dict[str, Any]:
    return {
        "status": "dry_run",
        "external_access_attempted": False,
        "output_directory": str(OUT.relative_to(ROOT)),
        "planned_figures": [filename for _, filename in FIGURE_SPECS],
        "planned_manifest": str((OUT / "figures_manifest.csv").relative_to(ROOT)),
        "date_filter": {
            "from": from_date.isoformat() if from_date else None,
            "to": to_date.isoformat() if to_date else None,
        },
        "selected_row_counts": {name: len(rows) for name, rows in datasets.items()},
        "notice": NOTICE,
    }


def generate(
    datasets: dict[str, list[dict[str, str]]],
    hashes: dict[str, str],
    from_date: date | None,
    to_date: date | None,
) -> list[dict[str, Any]]:
    generated_at = datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    rainfall = datasets["rainfall"]
    rows: list[dict[str, Any]] = []
    rows.append(
        plot_rainfall_product(
            rainfall,
            "chirps_precip_monthly",
            "CTX-RAIN-01",
            "context_rainfall_chirps_monthly_by_basin.png",
            hashes,
            generated_at,
        )
    )
    rows.append(
        plot_rainfall_product(
            rainfall,
            "imerg_precip_monthly",
            "CTX-RAIN-02",
            "context_rainfall_imerg_monthly_by_basin.png",
            hashes,
            generated_at,
        )
    )
    rows.append(
        plot_rainfall_product(
            rainfall,
            "era5_land_monthly",
            "CTX-RAIN-03",
            "context_rainfall_era5_land_monthly_by_basin.png",
            hashes,
            generated_at,
        )
    )
    rows.append(plot_rainfall_comparison(rainfall, hashes, generated_at))
    rows.append(plot_grace(datasets["grace"], hashes, generated_at))
    rows.append(
        plot_reservoir_variable(
            datasets["reservoir"],
            "net_storage_change",
            "CTX-RES-01",
            "context_reservoir_net_storage_change.png",
            "Reservoir net storage change context",
            "Net storage change (km³)",
            hashes,
            generated_at,
        )
    )
    rows.append(
        plot_reservoir_variable(
            datasets["reservoir"],
            "surface_area",
            "CTX-RES-02",
            "context_reservoir_surface_area.png",
            "Reservoir surface-area context",
            "Surface area (km²)",
            hashes,
            generated_at,
        )
    )
    rows.append(plot_reservoir_levels(datasets["reservoir"], hashes, generated_at))
    rows.append(
        plot_river_altimetry(
            datasets["hydrology"], datasets["stations"], datasets["altimetry_inventory"], hashes, generated_at
        )
    )
    rows.append(
        plot_availability(
            datasets,
            from_date,
            to_date,
            hashes,
            generated_at,
        )
    )
    write_manifest(rows)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate CONTEXT_ONLY figures from existing local Phase 0–1 CSV exports."
    )
    parser.add_argument("--check", action="store_true", help="Generate figures and run post-generation integrity checks.")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs and print the planned work without writing outputs.")
    parser.add_argument("--from-date", type=parse_cli_date, help="Inclusive filter start in YYYY-MM-DD format.")
    parser.add_argument("--to-date", type=parse_cli_date, help="Inclusive filter end in YYYY-MM-DD format.")
    parser.add_argument(
        "--reach-id",
        help="Recognized for CLI consistency but not applicable to basin/reservoir context figures.",
    )
    args = parser.parse_args()
    if args.reach_id:
        parser.error(
            "--reach-id is not applicable to context-only basin/reservoir figures; no authoritative reach geometry exists."
        )
    if args.from_date and args.to_date and args.from_date > args.to_date:
        parser.error("--from-date must be on or before --to-date")
    before_hashes = {name: sha256(path) for name, path in INPUTS.items()}
    datasets = load_and_filter(args.from_date, args.to_date)
    if args.dry_run:
        print(json.dumps(dry_run_result(datasets, args.from_date, args.to_date), ensure_ascii=False, indent=2))
        return 0

    rows = generate(datasets, before_hashes, args.from_date, args.to_date)
    result: dict[str, Any] = {
        "status": "generated",
        "figure_count": len(rows),
        "output_directory": str(OUT.relative_to(ROOT)),
        "manifest": str((OUT / "figures_manifest.csv").relative_to(ROOT)),
    }
    if args.check:
        result = check_outputs(before_hashes)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
