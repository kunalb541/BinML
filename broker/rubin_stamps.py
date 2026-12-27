"""Resolve Rubin stamps by verified object and detection, never just the channel."""
from __future__ import annotations

import asyncio
import math
import re
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future
import weakref
from dataclasses import dataclass
from typing import Optional

import httpx

from .ingest.fink_lsst import FINK_LSST_API_BASE


def _gateway_failure(response):
    return response.status_code in (502, 503, 504) and "retry-after" not in response.headers


def stamp_request(client, url, *, retry_budget=None, **kwargs):
    """Retry only read-only Fink source/cutout POSTs, once after a gateway failure."""
    response = client.post(url, **kwargs)
    if _gateway_failure(response) and (retry_budget is None or retry_budget.acquire(blocking=False)):
        time.sleep(0.75)
        response = client.post(url, **kwargs)
    return response


async def stamp_request_async(client, url, **kwargs):
    response = await client.post(url, **kwargs)
    if _gateway_failure(response):
        await asyncio.sleep(0.75)
        response = await client.post(url, **kwargs)
    return response


@dataclass(frozen=True)
class Detection:
    source: str
    band: str
    mjd: float
    flux: Optional[float]


def _detections(oid: str, rows) -> dict[str, Detection]:
    """Reject lossy float IDs, cross-object results, and ambiguous metadata."""
    result = {}
    conflicts = set()
    if not isinstance(rows, list):
        raise ValueError("Malformed Rubin source list")
    for row in rows:
        if not isinstance(row, dict) or str(row.get("r:diaObjectId")) != oid:
            continue
        sid = str(row.get("r:diaSourceId"))
        band = str(row.get("r:band"))
        if not re.fullmatch(r"[1-9][0-9]{0,29}", sid) or not re.fullmatch("[ugrizy]", band):
            continue
        try:
            mjd = float(row["r:midpointMjdTai"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(mjd) and mjd > 0:
            try:
                flux = float(row["r:psfFlux"])
            except (KeyError, TypeError, ValueError, OverflowError):
                flux = None
            point = Detection(sid, band, mjd, flux if flux and math.isfinite(flux) else None)
            if sid in result and point != result[sid]:
                conflicts.add(sid)
            result[sid] = point
    for sid in conflicts:
        result.pop(sid)
    return result


class RubinStamps:
    """Small per-router cache. Coalesce the source lookup for all three panels."""

    def __init__(self):
        self._lock = threading.Lock()
        self._lookups = [threading.Lock() for _ in range(32)]
        self._sources = OrderedDict()
        self._images = OrderedDict()
        self._inflight = {}
        self._client = None

    def _post(self, path, **params):
        # A single thread-safe pool reuses the source lookup's TLS connection.
        # Create it only when this router actually needs upstream cutouts.
        with self._lock:
            if self._client is None:
                self._client = httpx.Client(limits=httpx.Limits(
                    max_connections=12, max_keepalive_connections=6, keepalive_expiry=30))
                weakref.finalize(self, self._client.close)
        r = stamp_request(self._client, f"{FINK_LSST_API_BASE}/api/v1/{path}", json=params,
                          timeout=10.0, follow_redirects=True)
        if r.status_code != 404:
            r.raise_for_status()
        return r

    def _index(self, oid):
        # The bounded lock pool avoids a permanent per-object lock registry.
        with self._lookups[hash(oid) % len(self._lookups)]:
            with self._lock:
                hit = self._sources.get(oid)
                if hit and time.monotonic() - hit[0] < 120:
                    self._sources.move_to_end(oid)
                    return hit[1], hit[2]
            resp = self._post("sources", diaObjectId=oid,
                              columns="r:diaObjectId,r:diaSourceId,r:midpointMjdTai,r:band,r:psfFlux")
            points = _detections(oid, resp.json()) if resp.status_code == 200 else {}
            latest = max(points.values(), key=lambda p: (p.mjd, int(p.source)), default=None)
            if len(points) <= 16000:
                with self._lock:
                    self._sources[oid] = (time.monotonic(), points, latest)
                    self._sources.move_to_end(oid)
                    while (len(self._sources) > 64 or
                           sum(len(v[1]) for v in self._sources.values()) > 16000):
                        self._sources.popitem(last=False)
            return points, latest

    def recover_ids(self, oid, curve):
        """Older stored curves lack detection IDs. Accept only a unique match in
        band and time (six MJD decimals), with the same signed flux to rounding.
        """
        missing = [i for i, sid in enumerate(curve["dia_source_id"])
                   if not sid and not curve["is_upper_limit"][i] and curve["mag"][i] is not None]
        if not missing or not oid.isdigit():
            return
        points, _ = self._index(oid)
        by_time = {}
        for point in points.values():
            key = (point.band, round(point.mjd, 6))
            by_time[key] = point if key not in by_time else None
        for i in missing:
            point = by_time.get((curve["band"][i], round(curve["mjd"][i], 6)))
            if point is None or point.flux is None:
                continue
            if ((point.flux < 0) == curve["is_negative"][i] and
                    abs(31.4 - 2.5 * math.log10(abs(point.flux)) - curve["mag"][i]) < 0.001):
                curve["dia_source_id"][i] = point.source

    def _cached(self, key):
        with self._lock:
            hit = self._images.get(key)
            if hit and time.monotonic() - hit[0] < 3600:
                self._images.move_to_end(key)
                return hit[1], hit[2]
        return None

    def get(self, oid: str, sid: Optional[str], kind: str):
        # An exact, already verified PNG stays available even if the provider
        # goes down after the short object-index TTL. Never reuse it for latest.
        if sid:
            hit = self._cached((oid, sid, kind))
            if hit:
                return hit
        points, latest = self._index(oid)
        point = points.get(sid) if sid else latest
        if point is None:
            return None
        key = (oid, point.source, kind)
        # Keep different panels parallel. Only overlapping requests for the
        # same verified detection and kind share a download, including retries.
        with self._lock:
            hit = self._images.get(key)
            if hit and hit[1] == point and time.monotonic() - hit[0] < 3600:
                self._images.move_to_end(key)
                return hit[1], hit[2]
            pending = self._inflight.get((key, point))
            if pending is None:
                task = self._inflight[(key, point)] = Future()
        if pending is not None:
            return pending.result()
        try:
            result = self._download(key, point, kind)
            task.set_result(result)
            return result
        except BaseException as exc:
            task.set_exception(exc)
            raise
        finally:
            with self._lock:
                self._inflight.pop((key, point), None)

    def _download(self, key, point, kind):
        resp = self._post("cutouts", diaSourceId=point.source, kind=kind.capitalize(),
                          **{"output-format": "PNG"})
        image = resp.content
        if (resp.status_code != 200 or not image.startswith(b"\x89PNG\r\n\x1a\n")
                or len(image) > 524288):
            return None
        with self._lock:
            self._images[key] = (time.monotonic(), point, image)
            self._images.move_to_end(key)
            while len(self._images) > 96:
                self._images.popitem(last=False)
        return point, image
