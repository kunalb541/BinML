"""Harvard SIMBAD jobs and bounded synchronous queries on known TAP mirrors."""
from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Optional, Sequence

import httpx

from .catalogs import SIMBAD_TAP_URLS, _check_status, record_failure
from .db import angular_sep_deg

_BASE = "https://simbad.cfa.harvard.edu/simbad/sim-tap/async"
# A persisted name can select a service but can never supply a request URL.
SYNC_MIRRORS = {"Harvard": SIMBAD_TAP_URLS[0], "IDIA": SIMBAD_TAP_URLS[1], "CDS": SIMBAD_TAP_URLS[2]}
# Stay below a 4 KiB query URL while allowing a backlog to shrink during
# full 20-object scoring cycles.
SYNC_LIMIT = 26
_SYNC_TIMEOUT = 12.0
# Harvard's HTTPS service can advertise its job using the HTTP alias. Only
# extract a path-safe identifier. All requests go back to the fixed HTTPS URL.
_ID = re.compile(r"[A-Za-z0-9_-]{1,255}")
_LOCATION = re.compile(
    r"(?:https?://simbad\.harvard\.edu|https://simbad\.cfa\.harvard\.edu)"
    r"/simbad/sim-tap/async/(" + _ID.pattern + r")"
)
_LIMIT = 500
_TIMEOUT = 6.0
_COORDS = Sequence[tuple[float, float]]


def _point(ra, dec):
    if isinstance(ra, bool) or isinstance(dec, bool):
        raise ValueError("Invalid sky position")
    ra, dec = float(ra), float(dec)
    if not (0 <= ra <= 360 and -90 <= dec <= 90):
        raise ValueError("Invalid sky position")
    return ra % 360, dec


def _targets(coords):
    if not 1 <= len(coords) <= 80:
        raise ValueError("Expected 1–80 SIMBAD positions")
    return [_point(*pair) for pair in coords]


async def _request(client, method, url, **kwargs):
    # The HTTPX INFO logger normally includes every job path in the worker log.
    def hide_job(record):
        return _BASE + "/" not in record.getMessage()

    logger = logging.getLogger("httpx")
    logger.addFilter(hide_job)
    try:
        return await asyncio.wait_for(
            client.request(method, url, follow_redirects=False, timeout=_TIMEOUT, **kwargs),
            timeout=_TIMEOUT,
        )
    except (httpx.HTTPError, httpx.InvalidURL, asyncio.TimeoutError) as exc:
        record_failure(exc)
        return None
    finally:
        logger.removeFilter(hide_job)


def _params(targets):
    cones = [
        f"1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.12f}, {dec:.12f}, 0.001388888889))"
        for ra, dec in targets
    ]
    query = f"SELECT TOP {_LIMIT+1} main_id,otype,ra,dec FROM basic WHERE " + " OR ".join(cones)
    return {
        "REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json",
        "QUERY": query, "MAXREC": str(_LIMIT + 1),
    }


async def submit_simbad(client: httpx.AsyncClient, coords: _COORDS) -> Optional[str]:
    """Submit one query and return only the validated ID from a 303 response."""
    try:
        targets = _targets(coords)
    except (ValueError, TypeError, OverflowError):
        return None
    response = await _request(client, "POST", _BASE, data=dict(_params(targets), PHASE="RUN"))
    if response is None:
        return None
    if response.status_code != 303:
        record_failure(response=response)
        return None
    match = _LOCATION.fullmatch(response.headers.get("Location", ""))
    if not match:
        record_failure()
    return match.group(1) if match else None


def _matches(payload, targets, mirror=_BASE, provider="SIMBAD Harvard"):
    _check_status(payload)
    rows = payload["data"]
    if not isinstance(rows, list) or len(rows) > _LIMIT:
        raise ValueError("Incomplete SIMBAD TAP reply")
    if "metadata" in payload:
        if [c["name"].lower() for c in payload["metadata"]] != ["main_id", "otype", "ra", "dec"]:
            raise ValueError("Unexpected SIMBAD projection")

    groups = [[] for _ in targets]
    seen = set()
    for row in rows:
        if not isinstance(row, list) or len(row) != 4:
            raise ValueError("Malformed SIMBAD row")
        name, otype, ra, dec = row
        if not isinstance(name, str) or not name.strip() or name.strip() in seen:
            raise ValueError("Missing or duplicate SIMBAD identifier")
        if otype is not None and not isinstance(otype, str):
            raise ValueError("Invalid SIMBAD object type")
        seen.add(name.strip())
        ra, dec = _point(ra, dec)
        distances = [angular_sep_deg(*pos, ra, dec) * 3600 for pos in targets]
        if min(distances) > 5.0 + 1e-7:
            raise ValueError("SIMBAD object outside requested sky regions")
        for group, sep in zip(groups, distances):
            if sep <= 5.0 + 1e-9:
                group.append((sep, name.strip(), (otype or "").strip() or None, ra, dec))

    output = []
    for group in groups:
        match = dict(catalog="SIMBAD", provider=provider, status="ok",
                     matched=bool(group), raw={"mirror": mirror})
        if group:
            sep, name, otype, ra, dec = min(group)
            match.update(match_name=name, otype=otype, sep_arcsec=round(sep, 3))
            match["raw"].update(ra=ra, dec=dec, n_within_radius=min(5, len(group)))
        else:
            match["raw"]["count"] = 0
        output.append(match)
    return output


async def query_simbad_sync(client: httpx.AsyncClient, coords: _COORDS, *, mirror="Harvard") -> list[dict]:
    """One small TAP query instead of a new async job, after the scheduler's pause."""
    async def read(targets):
        endpoint = SYNC_MIRRORS[mirror]
        async with client.stream("GET", endpoint, params=_params(targets), timeout=_SYNC_TIMEOUT,
                                 follow_redirects=False) as resp:
            if resp.status_code != 200:
                record_failure(response=resp)
                return []
            if "content-range" in resp.headers:
                raise ValueError("Partial SIMBAD reply")
            body = bytearray()
            async for chunk in resp.aiter_bytes():
                if len(body) + len(chunk) > 1024 * 1024:
                    raise ValueError("Oversized SIMBAD reply")
                body.extend(chunk)
            payload = json.loads(body)
            if not isinstance(payload, dict) or not payload.get("metadata"):
                raise ValueError("Missing SIMBAD projection")
            return _matches(payload, targets, endpoint, "SIMBAD " + mirror)

    try:
        if len(coords) > SYNC_LIMIT:
            raise ValueError("Too many synchronous targets")
        return await asyncio.wait_for(read(_targets(coords)), timeout=_SYNC_TIMEOUT)
    except (httpx.HTTPError, httpx.InvalidURL, asyncio.TimeoutError, TypeError, ValueError,
            KeyError, AttributeError, OverflowError) as exc:
        record_failure(exc)
        return []


async def poll_simbad(client: httpx.AsyncClient, job_id: str, coords: _COORDS) -> tuple[str, list[dict]]:
    """Poll once. The caller owns job expiration, persistence and cleanup."""
    if not isinstance(job_id, str) or not _ID.fullmatch(job_id):
        return "failed", []
    try:
        targets = _targets(coords)
        for path in ("phase", "results/result"):
            reply = await _request(client, "GET", f"{_BASE}/{job_id}/{path}")
            if reply is None:
                return "pending", []
            if reply.status_code != 200:
                record_failure(response=reply)
                if reply.status_code in (408, 429) or reply.status_code >= 500:
                    return "pending", []
                return "failed", []
            if "content-range" in reply.headers:
                raise ValueError("Partial SIMBAD reply")
            if path == "phase":
                phase = reply.text.strip().upper()
                if phase in {"PENDING", "QUEUED", "EXECUTING", "SUSPENDED"}:
                    return "pending", []
                if phase != "COMPLETED":
                    record_failure(reason="job_error" if phase in ("ABORTED", "ERROR") else "invalid_response")
                    return "failed", []
            else:
                return "completed", _matches(reply.json(), targets)
    except (TypeError, ValueError, KeyError, AttributeError, OverflowError):
        record_failure()
        return "failed", []


async def delete_simbad(client: httpx.AsyncClient, job_id: str) -> None:
    """Best-effort cleanup. Never follow the service's redirect after deletion."""
    if isinstance(job_id, str) and _ID.fullmatch(job_id):
        await _request(client, "DELETE", f"{_BASE}/{job_id}")
