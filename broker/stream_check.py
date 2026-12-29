"""Does the site hold every Rubin object? Checks one finished night at a time.

A night is checked once both scans have passed it. The objects that ANTARES lists for the night are
counted in pieces and compared with the stored objects of the same piece. A piece that lacks objects
is handed back to the scan, at most twice, and the night is counted again. Counts need one small
request for up to 9,999 objects. Fink's own totals for the night are kept next to them, so that a
loss at ANTARES would show as well.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
import logging
import time

import httpx

from .db import utc_now_iso
from .ingest.antares_lsst import ANTARES_V2_API_BASE, _build_antares_es_query
from .ingest.fink_lsst import FINK_LSST_API_BASE
from .lsst_coverage import RECENT_KEY

LOG = logging.getLogger(__name__)
STATE = "rubin_stream_check_v1"
FIRST_NIGHT = 60980
CAP = 10_000  # ANTARES counts no further than this.
MAX_REREADS = 2
SECONDS = 45.0  # Longest part of one sync cycle spent on counting. The rest follows in the next one.
PAUSE = 1800
_ZERO = datetime(1858, 11, 17, tzinfo=timezone.utc)


def _date(night):
    return (_ZERO + timedelta(days=night)).strftime("%Y-%m-%d")


def _listed(client, piece):
    lo, hi, ra = piece
    query = _build_antares_es_query("rubin_all", mjd_lo=lo, mjd_hi=hi, ra=ra)
    # The site stores objects outside the Solar System only.
    query["query"]["bool"]["must"].append({"exists": {"field": "properties.survey.lsst.dia_object_id"}})
    reply = client.get(ANTARES_V2_API_BASE + "/loci",
                       params=dict(elasticsearch_query=json.dumps(query), offset=0, limit=1))
    reply.raise_for_status()
    count = reply.json()["meta"]["count"]
    if type(count) is not int or count < 0:
        raise ValueError("Malformed ANTARES count")
    return count


def _stored(store, piece):
    lo, hi, ra = piece
    west, east = ra or (0., 360.)
    # The outer edge stays open, as in the ANTARES query.
    return store._exec_read(lambda c: c.execute(
        "SELECT count(*) FROM lsst_alerts WHERE latest_mjd>=? AND latest_mjd<? AND ra_deg>=? AND ra_deg<?",
        (lo, hi, west, east if east < 360 else 361.)).fetchone())[0]


def _divide(piece):
    lo, hi, ra = piece
    mid = (lo + hi) / 2
    if not ra and hi - lo >= 1e-7 and lo < mid < hi:
        return [[lo, mid, None], [mid, hi, None]]
    west, east = ra or (0., 360.)
    if east - west < 1e-6:
        raise ValueError("Too many Rubin objects at one position")
    mid = (west + east) / 2
    return [[lo, hi, [west, mid]], [lo, hi, [mid, east]]]


def _fink_totals(client, night):
    """Fink's own number of objects and alerts. Optional."""
    try:
        reply = client.post(FINK_LSST_API_BASE + "/api/v1/statistics",
                            json={"date": _date(night).replace("-", ""), "output-format": "json"})
        reply.raise_for_status()
        row = reply.json()[0]
        return dict(fink_objects=int(row["f:objects"]), fink_alerts=int(row["f:alerts"]))
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError):
        return {}


def _next_night(nights, through, swept):
    """The newest unchecked night between the two scans, at least half a day after its end."""
    last = min(int(through), int(time.time() / 86400 + 40587 - .5)) - 1
    for night in range(last, max(FIRST_NIGHT, int(-(-swept // 1))) - 1, -1):
        if str(night) not in nights:
            return night
    return None


def next_gap(store):
    """The next piece that the scan must read again, as (mjd_lo, mjd_hi), or None."""
    state = store.get_state(STATE, {})
    if not state.get("gaps"):
        return None
    gap = state["gaps"].pop(0)
    store.set_state(STATE, state)
    return gap


def _count(store, job, client, pool):
    """Compare the next pieces of a night. A failed request leaves the job as it was."""
    pieces = job["todo"][:24]
    counts = list(pool.map(lambda piece: _listed(client, piece), pieces))
    more = [part for piece, listed in zip(pieces, counts) if listed >= CAP for part in _divide(piece)]
    job["todo"] = job["todo"][24:] + more
    for piece, listed in zip(pieces, counts):
        if listed >= CAP:
            continue
        stored = _stored(store, piece)
        missing = max(0, listed - stored)
        for key, value in (("listed", listed), ("stored", stored), ("missing", missing)):
            job["record"][key] += value
        # A few objects always wait for a second attempt in the recovery queue.
        if missing > max(5, listed // 200):
            job["gaps"].append(piece[:2])


def _finish(state, job, totals):
    record = dict(job["record"], checked_utc=utc_now_iso(), **totals)
    gaps = []
    for lo, hi in sorted(job["gaps"]):
        if gaps and lo <= gaps[-1][1]:
            gaps[-1][1] = max(hi, gaps[-1][1])
        else:
            gaps.append([lo, hi])
    if gaps and record["rereads"] < MAX_REREADS:
        record["rereads"] += 1
        state.update(gaps=gaps, again=job["night"])
    else:
        state["due"] = int(time.time()) + PAUSE
    state["nights"][str(job["night"])] = record
    state["job"] = None
    return record


def check_stream(store, stop, *, history=None):
    """Continue the current night or start the next one. Returns a finished night's record."""
    state = store.get_state(STATE, {})
    nights = state.setdefault("nights", {})
    recent = store.get_state(RECENT_KEY, {})
    # Count only while no interval is being read.
    if (stop.is_set() or time.time() < state.get("due", 0) or recent.get("cursor") or state.get("gaps")
            or not recent.get("through_mjd")):
        return None
    job = state.get("job")
    if not job:
        night, rereads = state.pop("again", None), 0
        if night is not None:
            rereads = nights[str(night)]["rereads"]
        else:
            history = history or {}
            swept = FIRST_NIGHT if history.get("done") else history.get("mjd_hi", recent["through_mjd"])
            night = _next_night(nights, recent["through_mjd"], swept)
        if night is None:
            return None
        job = dict(night=night, todo=[[night + n / 12, night + (n + 1) / 12, None] for n in range(12)], gaps=[],
                   record=dict(listed=0, stored=0, missing=0, rereads=rereads))
    until = time.monotonic() + SECONDS
    record = None
    try:
        with httpx.Client(timeout=20.0, follow_redirects=True) as client, ThreadPoolExecutor(3) as pool:
            while job["todo"] and not stop.is_set() and time.monotonic() < until:
                _count(store, job, client, pool)
            if not job["todo"]:
                record = _finish(state, job, _fink_totals(client, job["night"]))
            else:
                state["job"] = job
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        # The counted pieces are kept. Leave the service alone for ten minutes.
        LOG.warning("Rubin stream check deferred (%s)", type(exc).__name__)
        state.update(job=job, due=int(time.time()) + 600)
    store.set_state(STATE, state)
    if record:
        LOG.info("Rubin night %s: %s", _date(job["night"]), record)
    return record


def stream_summary(store):
    """Public numbers: the last seven checked nights and the totals."""
    state = store.get_state(STATE, {})
    nights = {night: r for night, r in state.get("nights", {}).items() if r["listed"]}

    def public(night):
        record = nights[night]
        share = 1 - record["missing"] / record["listed"]
        return dict(record, night=_date(int(night)), complete=int(share * 10000) / 10000)

    order = sorted(nights, key=int, reverse=True)
    listed, missing = (sum(r[key] for r in nights.values()) for key in ("listed", "missing"))
    return dict(nights_checked=len(nights), listed=listed, missing=missing,
                rereading=bool(state.get("gaps") or state.get("again")), nights=[public(n) for n in order[:7]])
