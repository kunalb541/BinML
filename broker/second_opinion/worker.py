"""Optional second opinions in the ingestion daemon's spare time.

One small batch and at most one private Gaia job can be in flight. The archive
does the slow job between cycles. No background threads or primary score writes.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import time

import httpx

from ..gaia_dr4 import GaiaLookup, Unavailable
from ..ingest.antares_lsst import _exact_rubin_id
from ..ingest.fink_lsst import FINK_LSST_API_BASE, MAX_FINK_RESPONSE_BYTES, _fink_object_id
from . import VERSION
from .score import GAIA_COLUMNS, GAIA_TYPE, MAY_BE_ABSENT, SOURCE_COLUMNS, PhysicsStage
from .stage import LIVE

LOG = logging.getLogger(__name__)
BATCH = 8
FLAGS = ("glint_trail", "pixelFlags_offimage")
COLUMNS = ",".join("r:" + c for c in ("diaObjectId", "diaSourceId", *SOURCE_COLUMNS, *FLAGS))
OPTIONAL_NUMBERS = set(SOURCE_COLUMNS) - {"midpointMjdTai", "psfFlux", "psfFluxErr", "band", "isDipole"}
REQUIRED = {"r:" + c for c in (*SOURCE_COLUMNS, *FLAGS) if c not in MAY_BE_ABSENT}


def _flag(v):
    text = str(v).strip().lower()
    if text not in ("true", "false", "0", "1", "0.0", "1.0"):
        raise ValueError("Invalid Fink flag")
    return text in ("true", "1", "1.0")


def _saved_gaia(text):
    """A saved match, or None when an older version saved it without the columns that are needed now."""
    match = json.loads(text) if text is not None else {}
    return text if match is None or {*GAIA_COLUMNS, GAIA_TYPE} <= set(match) else None


async def _fink(client, oids):
    payload = {"diaObjectId": ",".join(oids), "columns": COLUMNS}
    # Eight long histories can take over seven seconds. The overall idle deadline
    # still cancels the request first when the time left in this cycle is short.
    async with client.stream("POST", FINK_LSST_API_BASE + "/api/v1/sources", json=payload, timeout=10.0,
                             follow_redirects=False) as response:
        if response.status_code != 200:
            raise Unavailable("Fink request failed")
        body = bytearray()
        async for chunk in response.aiter_bytes():
            if len(body) + len(chunk) > MAX_FINK_RESPONSE_BYTES:
                raise Unavailable("Fink response too large")
            body.extend(chunk)
    points = json.loads(body)
    if not isinstance(points, list):
        raise ValueError("Missing Fink result list")
    grouped = {}
    for point in points:
        oid = _fink_object_id(point) if isinstance(point, dict) else None
        if oid not in oids:
            raise ValueError("Unexpected Rubin object")
        grouped.setdefault(oid, []).append(point)
    return grouped


def _judge(stage, row, points):
    # Missing objects are not evidence of too few usable detections.
    if not points:
        raise ValueError("Fink did not return this object")
    good, seen = [], set()
    newest = 0.0
    for point in points:
        sid = _exact_rubin_id(point.get("r:diaSourceId"))
        if not sid or sid in seen or not REQUIRED.issubset(point):
            raise ValueError("Incomplete or duplicate detection")
        seen.add(sid)
        epoch = point["r:midpointMjdTai"]
        if isinstance(epoch, bool) or not math.isfinite(float(epoch)) or float(epoch) <= 0:
            raise ValueError("Invalid Fink date")
        newest = max(newest, float(epoch))
        if any(_flag(point["r:" + flag]) for flag in FLAGS):
            continue
        # The model ignores invalid measurements. Reject malformed replies so
        # they cannot turn a failed fetch into a permanent sparse result.
        for key in ("psfFlux", "psfFluxErr"):
            v = point["r:" + key]
            if isinstance(v, bool) or not math.isfinite(float(v)):
                raise ValueError("Invalid photometry")
        for key in OPTIONAL_NUMBERS:
            v = point.get("r:" + key)
            if v is not None and (isinstance(v, bool) or not math.isfinite(float(v))):
                raise ValueError("Invalid Fink measurement")
        _flag(point["r:isDipole"])
        if (float(point["r:psfFluxErr"]) <= 0
                or point["r:band"] not in ("u", "g", "r", "i", "z", "y")):
            raise ValueError("Invalid epoch, uncertainty or filter")
        good.append(point)
    # Fink and the stored class need not have the same last visit. Keep the
    # entire usable input and expose its last date independently.
    last = max((float(p["r:midpointMjdTai"]) for p in good), default=None)
    if len(good) <= 3:
        if newest < row["epoch"] - 1e-4:
            # The provider may still be missing a visit that would enable a score.
            raise ValueError("Incomplete Fink history")
        return dict(state="not_possible", model=VERSION, reason="insufficient_detections", latest_mjd=last)
    result = stage.score(json.loads(row["live"]), good, json.loads(row["gaia"]), (row["ra"], row["dec"]))
    if result is None:
        raise ValueError("The stage could not score the supplied class")
    json.dumps(result, allow_nan=False)
    return dict(result, state="ready", latest_mjd=last)


class SecondOpinionWorker:
    def __init__(self, store, *, stage=None, transport=None):
        self.store = store
        self.stage = stage if stage is not None else PhysicsStage.load()
        self.transport = transport
        self._job = None
        self._rows = []
        self._next = 0.0
        self._streak = 0

    async def _inputs(self, client, stop):
        if self._job:
            matches = await self._job.advance(client)
            if matches is None:
                return None
            for row, match in zip((r for r in self._rows if r["gaia"] is None), matches):
                # JSON null means a successful empty cone. SQL NULL means unknown.
                row["gaia"] = json.dumps(match, allow_nan=False)
            await self._job.close(client)
            self._job = None
        if not stop.is_set():
            return await _fink(client, [r["oid"] for r in self._rows])

    async def _fetch(self, stop, timeout):
        async with httpx.AsyncClient(timeout=4.0, transport=self.transport) as client:
            try:
                return await asyncio.wait_for(self._inputs(client, stop), timeout)
            except (Unavailable, asyncio.TimeoutError, httpx.HTTPError, TypeError, ValueError, OverflowError):
                if self._job:
                    try:
                        await asyncio.wait_for(self._job.close(client), 1.2)
                    except asyncio.TimeoutError:
                        pass
                    self._job = None
                raise Unavailable("Incomplete second opinion inputs") from None

    def run(self, stop, budget_s):
        """One idle pass. Leave room for cleanup, SQLite writes and the next poll."""
        started = time.monotonic()
        if stop.is_set() or started < self._next or not math.isfinite(budget_s) or budget_s < 5:
            return
        deadline = started + min(15.0, budget_s)
        if not self._rows:
            rows = self.store.pending_second_opinions(limit=BATCH, now=int(time.time()))
            self._rows = [dict(r, gaia=_saved_gaia(r["gaia"])) for r in rows if r["model_stage"] == "v9.1" and r["n_valid_obs"] > 3
                          and r["top_class"] in LIVE and _exact_rubin_id(r["oid"]) == r["oid"]]
            if not self._rows:
                return
            coords = [(r["ra"], r["dec"]) for r in self._rows if r["gaia"] is None]
            if coords:
                self._job = GaiaLookup(coords)
        timeout = deadline - time.monotonic() - 2
        if timeout <= 0 or stop.is_set():
            return
        try:
            grouped = asyncio.run(self._fetch(stop, timeout))
        except Unavailable:
            self._streak = min(7, self._streak + 1)
            self._next = time.monotonic() + min(3600, 60 * 2 ** (self._streak - 1))
            LOG.warning("Second opinion input unavailable. Retrying later.")
            grouped = {}
        else:
            self._next = time.monotonic() + 1
            if grouped is None:
                return  # Job submitted or still running. No Fink request yet.
            self._streak = 0

        rows, self._rows = self._rows, []
        counts = dict(ready=0, not_possible=0, waiting=0, stale=0)
        for row in rows:
            if stop.is_set() or time.monotonic() >= deadline - 0.5:
                break
            try:
                answer = _judge(self.stage, row, grouped.get(row["oid"]))
            except (KeyError, TypeError, ValueError, OverflowError):
                answer = None
            failures = row["failures"] + 1 if answer is None else 0
            due = int(time.time()) + min(86400, 300 * 2 ** min(9, failures - 1)) if failures else 0
            saved = self.store.save_second_opinion(row, answer, gaia=row["gaia"], due=due, failures=failures)
            counts["stale" if not saved else answer["state"] if answer else "waiting"] += 1
        return counts

    def close(self):
        if self._job:
            async def cleanup():
                async with httpx.AsyncClient(transport=self.transport) as client:
                    await self._job.close(client)
            async def bounded():
                await asyncio.wait_for(cleanup(), 2.2)
            try:
                asyncio.run(bounded())
            except asyncio.TimeoutError:
                pass
            self._job = None
