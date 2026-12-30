"""Separate, resumable ESA DR4 cone queries for Rubin second opinions.

The DR3 lookup used in the primary score is unchanged. Only the ingestor holds the
temporary job address. A restart drops it and the archive expires abandoned jobs.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from typing import Optional

import httpx

from .db import angular_sep_deg
from .gaia_async import _ASYNC_URL, _JOB
from .gaia_batch import _point

COLUMNS = ("source_id", "ra", "dec", "parallax", "parallax_error", "pmra", "pmra_error", "pmdec", "pmdec_error",
           "phot_g_mean_mag", "bp_rp", "classprob_dsc_combmod_quasar", "classprob_dsc_combmod_galaxy",
           "ruwe", "phot_g_n_obs", "phot_g_mean_flux_over_error", "phot_variable_best_class")
RADIUS = 1.5  # arcseconds searched. The scoring rule uses 0.7 arcseconds.
LIMIT = 500
MAX_AGE = 300.0
MAX_REPLY_BYTES = 1_048_576


class Unavailable(RuntimeError):
    """Retry the entire lookup. This never means a successful empty cone."""


def _query(targets):
    cones = " OR ".join(f"1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.12f}, {dec:.12f}, {RADIUS / 3600:.12f}))"
                        for ra, dec in targets)
    # The extra row detects truncation even if TAP omits its overflow flag.
    return f"SELECT TOP {LIMIT + 1} {', '.join(COLUMNS)} FROM gaiadr4.gaia_source WHERE {cones}"


def _nearest(payload, targets) -> list[Optional[dict]]:
    """Validate every row before allowing even one target to count as unmatched."""
    if (not isinstance(payload, dict) or not isinstance(payload.get("data"), list)
            or len(payload["data"]) > LIMIT or payload.get("overflow") or payload.get("error") or payload.get("errors")
            or any(str(payload.get(k, "OK")).upper() != "OK" for k in ("status", "QUERY_STATUS", "query_status"))
            or not isinstance(payload.get("metadata"), list)
            or tuple(c["name"].lower() for c in payload["metadata"]) != COLUMNS):
        raise ValueError("Incomplete DR4 result")
    best = [None] * len(targets)
    seen = set()
    for row in payload["data"]:
        if not isinstance(row, list) or len(row) != len(COLUMNS):
            raise ValueError("Invalid DR4 row")
        sid = str(row[0])
        if not sid.isascii() or not sid.isdecimal() or not 0 < int(sid) < 2**63 or int(sid) in seen:
            raise ValueError("Invalid or duplicate DR4 source ID")
        seen.add(int(sid))
        pos = _point(row[1], row[2])
        if any(v is not None and (isinstance(v, bool) or not math.isfinite(float(v))) for v in row[3:-1]):
            raise ValueError("Invalid DR4 measurement")
        if row[-1] is not None and not isinstance(row[-1], str):
            raise ValueError("Invalid DR4 variability type")
        source = {**dict(zip(COLUMNS, row)), "source_id": sid}
        for key in ("parallax_error", "pmra_error", "pmdec_error"):
            if source[key] is not None and float(source[key]) <= 0:
                raise ValueError("Invalid DR4 uncertainty")
        for key in ("classprob_dsc_combmod_quasar", "classprob_dsc_combmod_galaxy"):
            if source[key] is not None and not 0 <= float(source[key]) <= 1:
                raise ValueError("Invalid DR4 probability")
        distances = [angular_sep_deg(*target, *pos) * 3600 for target in targets]
        if min(distances) > RADIUS + 1e-7:
            raise ValueError("Unexpected DR4 position")
        for i, sep in enumerate(distances):
            prior = best[i]
            if sep <= RADIUS + 1e-7 and (prior is None or (sep, int(sid)) < (prior["sep"], int(prior["source_id"]))):
                best[i] = {**source, "sep": sep}
    return best


class GaiaLookup:
    """Submit once, then check the phase at most once per idle pass. The caller bounds each pass."""

    def __init__(self, coords):
        if not 1 <= len(coords) <= 100:
            raise ValueError("Ask for 1 to 100 positions")
        self.targets = [_point(*pair) for pair in coords]
        self._url = None
        self._expires = time.monotonic() + MAX_AGE
        self._next = 0.0

    async def _request(self, client, method, url, **kwargs):
        delay = self._next - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)
        self._next = time.monotonic() + 1
        # HTTPX logs request addresses at INFO, including the private job identifier.
        logger = logging.getLogger("httpx")
        def hide_job(record):
            return _ASYNC_URL + "/" not in record.getMessage()
        logger.addFilter(hide_job)
        try:
            async with client.stream(method, url, follow_redirects=False, **kwargs) as reply:
                body = bytearray()
                async for chunk in reply.aiter_bytes():
                    if len(body) + len(chunk) > MAX_REPLY_BYTES:
                        raise Unavailable("Oversized DR4 reply")
                    body.extend(chunk)
                return reply.status_code, reply.headers.get("Location", ""), body
        finally:
            logger.removeFilter(hide_job)

    async def advance(self, client: httpx.AsyncClient) -> Optional[list[Optional[dict]]]:
        """None while pending. A completed list contains None at each position with no match."""
        if time.monotonic() >= self._expires:
            raise Unavailable("DR4 job expired")
        try:
            if self._url is None:
                status, location, _ = await self._request(client, "POST", _ASYNC_URL, data={
                    "REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "PHASE": "RUN",
                    "MAXREC": str(LIMIT + 1), "QUERY": _query(self.targets)})
                if status != 303 or not _JOB.fullmatch(location):
                    raise Unavailable("DR4 job refused")
                self._url = location
                return None
            status, _, phase = await self._request(client, "GET", self._url + "/phase")
            state = phase.decode().strip().upper()
            if status != 200:
                raise Unavailable("Missing DR4 job status")
            if state in ("PENDING", "QUEUED", "EXECUTING"):
                return None
            if state != "COMPLETED":
                raise Unavailable("DR4 job failed")
            status, _, response = await self._request(client, "GET", self._url + "/results/result")
            if status != 200:
                raise Unavailable("Missing DR4 result")
            return _nearest(json.loads(response), self.targets)
        except (httpx.HTTPError, httpx.InvalidURL, TypeError, ValueError, KeyError, AttributeError, OverflowError):
            raise Unavailable("Invalid DR4 reply") from None

    async def close(self, client: httpx.AsyncClient):
        """Cleanup failures do not invalidate a complete result."""
        if self._url:
            url, self._url = self._url, None
            try:
                await self._request(client, "DELETE", url, timeout=1.0)
            except (httpx.HTTPError, Unavailable):
                pass
