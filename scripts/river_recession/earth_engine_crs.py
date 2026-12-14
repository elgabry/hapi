#!/usr/bin/env python3
"""Offline CRS contract for bounded Earth Engine operations.

This module deliberately has no Earth Engine dependency.  It validates only
plain Python EPSG identifiers before they can cross an Earth Engine API
serialization boundary.
"""

from __future__ import annotations

import re
from typing import Any


_EPSG_PATTERN = re.compile(r"^EPSG:\d{4,6}$")
_LINE_BREAK_PATTERN = re.compile(r"[\r\n\v\f\x85\u2028\u2029]")


def canonicalize_earth_engine_crs(value: Any) -> str:
    """Return a validated built-in ``str`` EPSG identifier.

    No fallback CRS is substituted.  Earth Engine computed objects, mappings,
    WKT, URNs, and malformed values fail locally before initialization or a
    server request.
    """
    if not isinstance(value, str):
        raise TypeError(
            f"CRS must be a Python string, received {type(value).__name__}"
        )
    if _LINE_BREAK_PATTERN.search(value):
        raise ValueError("Unsupported or malformed CRS: line break prohibited")

    crs = str(value.strip().upper())
    if not _EPSG_PATTERN.fullmatch(crs):
        raise ValueError(f"Unsupported or malformed CRS: {crs!r}")
    return crs


__all__ = ["canonicalize_earth_engine_crs"]
