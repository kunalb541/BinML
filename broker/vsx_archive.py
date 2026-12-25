"""Positive VSX cross-matches from a dated VizieR mirror.

An older catalog cannot establish that a target is absent from live VSX.
The caller owns rate limiting, caching and retry scheduling.
"""
from __future__ import annotations

import asyncio
from datetime import date
import math
import re

import httpx

from .catalogs import record_failure
from .db import angular_sep_deg

_URL = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
_IDIA_URL = "https://vizier.idia.ac.za/viz-bin/asu-tsv"
_COLUMNS = ["OID", "Name", "RAJ2000", "DEJ2000", "Type", "Period", "l_Period", "u_Period"]
_VERSION = re.compile(r"^#Title\s*:\s*Variable Star indeX,\s*Version\s+(\d{4}-\d\d-\d\d)\b", re.I)
_ERROR = re.compile(r"\berrors?\b|overflow|truncat|incomplete|failed|failure", re.I)
_MAX_ROWS = 3000
_MAX_BYTES = 2 * 1024 * 1024
_TIMEOUT = 12.0
_RADIUS_ARCSEC = 5.0 + 1e-9  # tolerate floating-point roundoff at the boundary


def _valid_point(ra: float, dec: float) -> bool:
    return 0 <= ra <= 360 and -90 <= dec <= 90


def _parse_tile(text: str) -> dict | None:
    if not text.endswith("\n") or "<votable" in text.lower():
        return None
    version = None
    rows = []
    header_lines = 0
    for line in text.splitlines():
        if line.startswith("#"):
            if line.lower().startswith(("#info", "#error", "#warning")) and _ERROR.search(line):
                return None
            match = _VERSION.match(line)
            if match:
                version = date.fromisoformat(match[1]).isoformat()
            continue
        if not line.strip():
            continue
        fields = [v.strip() for v in line.split("\t")]
        if len(fields) != len(_COLUMNS):
            return None
        if header_lines < 3:
            if header_lines == 0 and fields != _COLUMNS:
                return None
            if header_lines == 1 and (fields[2], fields[3], fields[5]) != ("deg", "deg", "d"):
                return None
            if header_lines == 2 and any(not re.fullmatch("-+", v) for v in fields):
                return None
            header_lines += 1
            continue
        if len(rows) >= _MAX_ROWS:
            return None  # the extra requested row signals overflow
        oid, name, ra, dec, kind, period, limit, uncertain = fields
        ra, dec = float(ra), float(dec)
        if not oid.isdecimal() or not name or not _valid_point(ra, dec):
            return None
        days = float(period) if period else None
        if days is not None and (not math.isfinite(days) or days < 0):
            return None
        # A flagged value may be a bound or uncertain, not a measured period.
        rows.append([oid, name, ra, dec, kind or None, None if limit or uncertain else days or None])
    if not version or header_lines != 3:
        return None
    return {"version": version, "rows": rows}


async def fetch_tile(client: httpx.AsyncClient, ra: float, dec: float, *, idia=False) -> dict | None:
    """Read one complete, bounded 1.5-degree cone in decimal J2000 coordinates."""
    async def read():
        params = {
            "-source": "B/vsx/vsx", "-c": f"{ra:.7f} {dec:+.7f}", "-c.rs": "5400",
            "-out": ",".join(_COLUMNS), "-out.max": str(_MAX_ROWS + 1),
        }
        url = _IDIA_URL if idia else _URL
        async with client.stream("GET", url, params=params, timeout=_TIMEOUT, follow_redirects=False) as r:
            if r.status_code != 200 or "content-range" in r.headers:
                record_failure(response=r if r.status_code != 200 else None)
                return None
            body = bytearray()
            async for chunk in r.aiter_bytes():
                if len(body) + len(chunk) > _MAX_BYTES:
                    return None
                body.extend(chunk)
            tile = _parse_tile(body.decode(r.charset_encoding or "utf-8"))
            if tile:
                tile["mirror"] = url
            return tile

    try:
        if _valid_point(ra, dec):
            return await asyncio.wait_for(read(), timeout=_TIMEOUT)
    except (asyncio.TimeoutError, httpx.HTTPError, ValueError, LookupError, TypeError, OverflowError) as exc:
        record_failure(exc)
    return None


def match_tile(tile: dict | None, ra: float, dec: float) -> dict | None:
    """Return only the closest verified counterpart in the direct VSX search cone."""
    try:
        if not tile or not _valid_point(ra, dec):
            return None
        nearest, best, count = None, math.inf, 0
        for row in tile["rows"]:
            if not _valid_point(row[2], row[3]):
                return None
            if abs(row[3] - dec) > _RADIUS_ARCSEC / 3600:
                continue
            sep = angular_sep_deg(ra, dec, row[2], row[3]) * 3600
            if sep <= _RADIUS_ARCSEC:
                count += 1
                if sep < best:
                    nearest, best = row, sep
        if nearest is None:
            return None
        oid, name, _, _, kind, days = nearest
        return {
            "catalog": "VSX", "matched": True, "status": "ok", "provider": "VizieR VSX",
            "archive_version": tile["version"], "count": count,
            "match_name": name, "otype": kind, "period_days": days, "sep_arcsec": round(best, 3),
            "raw": {"oid": oid, "max_mag": None, "min_mag": None, "n_within_radius": count,
                    "mirror": tile.get("mirror", _IDIA_URL)},
        }
    except (ValueError, LookupError, TypeError, OverflowError):
        return None
