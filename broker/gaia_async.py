"""Submit a bounded group of Gaia DR3 cones as one temporary ESA TAP job."""
from __future__ import annotations

import asyncio
import logging
import math
import re
from typing import Sequence

import httpx

from .catalogs import GAIA_TAP_URL
from .gaia_batch import _LIMIT, _matches, _point, _query

_ASYNC_URL = GAIA_TAP_URL.rsplit("/", 1)[0] + "/async"
_JOB = re.compile(re.escape(_ASYNC_URL) + r"/[A-Za-z0-9_-]{1,255}")
_INITIAL_DELAY = 2.0
_POLL_INTERVAL = 4.0


async def query_gaia_async(client: httpx.AsyncClient, coords: Sequence[tuple[float, float]],
                           timeout_s: float = 26.0) -> list[dict]:
    """Return results in target order. No caller-supplied URL can be polled or deleted."""
    if not 1 <= len(coords) <= 40:
        raise ValueError("Gaia job must contain 1–40 coordinates")
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("A finite positive Gaia timeout is required")
    targets = [_point(*pair) for pair in coords]
    cleanup_budget = min(2.0, timeout_s / 5)
    job = None
    retried = False

    async def get(url):
        # A dropped idle connection is safe to retry once for a read only.
        nonlocal retried
        try:
            return await client.get(url, timeout=timeout_s, follow_redirects=False)
        except httpx.RemoteProtocolError:
            if retried:
                raise
            retried = True
            return await client.get(url, timeout=timeout_s, follow_redirects=False)

    def failed(reason):
        return [{"catalog": "GAIA_DR3", "matched": False, "status": "error",
                 "raw": {"reason": reason, "error": "Gaia lookup incomplete"}} for _ in targets]

    async def run():
        nonlocal job
        response = await client.post(
            _ASYNC_URL, timeout=timeout_s, follow_redirects=False,
            data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "PHASE": "RUN",
                  "MAXREC": str(_LIMIT + 1), "QUERY": _query(targets)},
        )
        if response.status_code != 303:
            response.raise_for_status()
            return failed("invalid_response")
        location = response.headers.get("Location", "")
        if not _JOB.fullmatch(location):
            return failed("invalid_response")
        job = location
        delay = _INITIAL_DELAY
        while True:
            await asyncio.sleep(delay)
            response = await get(job + "/phase")
            response.raise_for_status()
            if response.status_code != 200:
                return failed("invalid_response")
            phase = response.text.strip().upper()
            if phase == "COMPLETED":
                break
            if phase in {"ERROR", "ABORTED"}:
                return failed("unavailable")
            if phase not in {"PENDING", "QUEUED", "EXECUTING"}:
                return failed("invalid_response")
            delay = _POLL_INTERVAL

        response = await get(job + "/results/result")
        response.raise_for_status()
        if response.status_code != 200:
            return failed("invalid_response")
        return [dict(result, provider="ESA Gaia DR3") for result in _matches(response.json(), targets)]

    # HTTPX logs request URLs at INFO, including the private job identifier.
    def hide_job(record):
        return _ASYNC_URL + "/" not in record.getMessage()

    logger = logging.getLogger("httpx")
    logger.addFilter(hide_job)
    try:
        return await asyncio.wait_for(run(), timeout=timeout_s - cleanup_budget)
    except (asyncio.TimeoutError, httpx.TimeoutException):
        return failed("timeout")
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        if code in (429, 503):
            return failed("overloaded")
        if code in (408, 504):
            return failed("timeout")
        return failed("unavailable" if code >= 400 else "invalid_response")
    except httpx.HTTPError:
        return failed("unavailable")
    except (httpx.InvalidURL, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        return failed("invalid_response")
    finally:
        try:
            if job is not None:
                await asyncio.wait_for(
                    client.delete(job, timeout=cleanup_budget, follow_redirects=False),
                    timeout=cleanup_budget,
                )
        except (asyncio.TimeoutError, httpx.HTTPError, httpx.InvalidURL):
            # A cleanup failure cannot invalidate a completed, verified response.
            pass
        finally:
            logger.removeFilter(hide_job)
