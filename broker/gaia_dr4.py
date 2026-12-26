"""Nearest Gaia DR4 source for the second opinion, asked as one temporary ESA job.

The DR3 lookup of the live models (gaia_batch.py, gaia_async.py) is separate and unchanged.
"""
from __future__ import annotations

import logging
import time
from typing import Optional, Sequence

import httpx

from .db import angular_sep_deg
from .gaia_async import _ASYNC_URL, _JOB
from .gaia_batch import _point

COLUMNS = ("source_id", "ra", "dec", "parallax", "parallax_error", "pmra", "pmra_error", "pmdec", "pmdec_error",
           "phot_g_mean_mag", "bp_rp", "classprob_dsc_combmod_quasar", "classprob_dsc_combmod_galaxy")
RADIUS = 1.5  # arcsec, as in the evaluation. The check uses a source only within 0.7
LIMIT = 500   # rows of a complete reply
POLL = 3.0


class Unavailable(RuntimeError):
    """No complete answer. Ask again later. This never means "no source there"."""


def _query(targets) -> str:
    cones = " OR ".join(f"1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.12f}, {dec:.12f}, {RADIUS / 3600:.12f}))"
                        for ra, dec in targets)
    # One row more than LIMIT shows that a reply was cut off.
    return f"SELECT TOP {LIMIT + 1} {', '.join(COLUMNS)} FROM gaiadr4.gaia_source WHERE {cones}"


def _nearest(payload, targets) -> list[Optional[dict]]:
    """The archive's own values plus `sep`. None: DR4 has no source within RADIUS."""
    rows = payload["data"]
    if tuple(c["name"].lower() for c in payload["metadata"]) != COLUMNS or len(rows) > LIMIT:
        raise ValueError("Cut off or unexpected Gaia reply")
    best: list[Optional[dict]] = [None] * len(targets)
    for row in rows:
        if len(row) != len(COLUMNS):
            raise ValueError("Unexpected Gaia row")
        source = {**dict(zip(COLUMNS, row)), "source_id": str(row[0])}
        for i, target in enumerate(targets):
            sep = angular_sep_deg(*target, *_point(source["ra"], source["dec"])) * 3600
            if sep <= RADIUS and (best[i] is None or sep < best[i]["sep"]):
                best[i] = {**source, "sep": sep}
    return best


def nearest_dr4(client: httpx.Client, coords: Sequence[tuple[float, float]], timeout_s: float,
                wait=time.sleep) -> list[Optional[dict]]:
    """One answer per position, in order. Raises Unavailable unless the whole reply is complete."""
    if not 1 <= len(coords) <= 100:
        raise ValueError("Ask for 1 to 100 positions")
    targets = [_point(*pair) for pair in coords]
    deadline, job = time.monotonic() + timeout_s, None
    # HTTPX logs request addresses, and these hold the private job name.
    logger, private = logging.getLogger("httpx"), lambda record: _ASYNC_URL + "/" not in record.getMessage()
    logger.addFilter(private)
    try:
        r = client.post(_ASYNC_URL, follow_redirects=False, data={
            "REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "PHASE": "RUN", "MAXREC": str(LIMIT + 1), "QUERY": _query(targets)})
        if r.status_code != 303 or not _JOB.fullmatch(r.headers.get("Location", "")):
            raise Unavailable(f"job refused ({r.status_code})")
        job, phase = r.headers["Location"], ""
        while phase != "COMPLETED":
            if time.monotonic() + POLL > deadline:
                raise Unavailable("job did not finish in time")
            wait(POLL)
            r = client.get(job + "/phase", follow_redirects=False)
            phase = r.text.strip().upper()
            if r.status_code != 200 or phase not in ("PENDING", "QUEUED", "EXECUTING", "COMPLETED"):
                raise Unavailable("job failed")
        r = client.get(job + "/results/result", follow_redirects=False)
        if r.status_code != 200:
            raise Unavailable(f"result answered {r.status_code}")
        return _nearest(r.json(), targets)
    except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError) as exc:
        raise Unavailable(f"no complete reply ({type(exc).__name__})") from exc
    finally:
        if job:
            try:
                client.delete(job, follow_redirects=False)
            except httpx.HTTPError:
                pass  # the archive removes old jobs itself
        logger.removeFilter(private)
