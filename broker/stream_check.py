"""Does the site hold every Rubin object? Checks one finished night at a time.

A night is checked once both scans have passed it. The Rubin ID of every object that ANTARES lists
for the night is looked up in the store. Equal numbers prove nothing: another object can take the
place of a lost one. An ID counts once a night, in however many records it stands. Lost objects go to
the recovery queue, or back to the scan if there are many, at most twice, and the night is checked
again. Fink's own totals for the night are kept next to the result, so that a loss at ANTARES would
show as well.
"""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
import logging
import time
import zlib

import httpx

from .db import utc_now_iso
from .ingest.antares_lsst import (
    ANTARES_V2_API_BASE, _build_antares_es_query, _exact_rubin_id, _safe_json_obj, _valid_float,
)
from .ingest.fink_lsst import FINK_LSST_API_BASE
from .lsst_coverage import RECENT_KEY
from .lsst_recovery import enqueue

LOG = logging.getLogger(__name__)
STATE = "rubin_stream_check_v1"
SEEN = "rubin_stream_check_seen_v1"
FIRST_NIGHT = 60980
CAP = 10_000  # ANTARES counts no further than this.
ROWS = 1000  # Objects in one request, about 3 MB.
QUEUE = 200  # Up to this many lost objects are fetched one by one.
MAX_REREADS = 2
SECONDS = 45.0  # Longest part of one sync cycle spent on this. The rest follows in the next one.
PAUSE = 1800
_ZERO = datetime(1858, 11, 17, tzinfo=timezone.utc)


def _date(night):
    return (_ZERO + timedelta(days=night)).strftime("%Y-%m-%d")


def _ask(client, piece, offset, limit, ids):
    """One page of a piece in the order of the ANTARES IDs, and the size of the whole piece."""
    lo, hi, ra = piece
    query = _build_antares_es_query("rubin_all", mjd_lo=lo, mjd_hi=hi, ra=ra)
    query["query"]["bool"]["must"].append({"exists": {"field": "properties.survey.lsst." + ids}})
    reply = client.get(ANTARES_V2_API_BASE + "/loci", params=dict(
        elasticsearch_query=json.dumps(query), sort="locus_id", offset=offset, limit=limit))
    reply.raise_for_status()
    packet = _safe_json_obj(reply)
    count, rows = (packet.get("meta") or {}).get("count"), packet.get("data")
    if (packet.get("error") or packet.get("errors") or type(count) is not int or not isinstance(rows, list)
            or len(rows) != min(limit, max(0, count - offset))):
        raise ValueError("Incomplete ANTARES page")
    return count, [_identity(row, ids) for row in rows]


def _identity(row, key):
    """(ANTARES ID, Rubin IDs, newest time, unreadable values) of one row. One bad value does not hide the others."""
    def part(value, *path):
        for key in path:
            value = value.get(key) if isinstance(value, dict) else None
        return value

    loc = part(row, "locus") or row
    lid, listed = part(loc, "locus_id") or part(loc, "id"), part(loc, "properties", "survey", "lsst", key)
    lid = lid if isinstance(lid, str) else None
    ids = [_exact_rubin_id(oid) for oid in (listed if isinstance(listed, list) else [listed])]
    newest = _valid_float(part(loc, "properties", "newest_alert_observation_time"), 40000., 90000.)
    bad = ids.count(None) + (not ids) + (lid is None) + (newest is None)
    return lid, [oid for oid in dict.fromkeys(ids) if oid], newest or 0., bad


def _listed(client, piece, ids="dia_object_id", cap=CAP):
    """All objects of one piece. None if there are too many, or if some moved while they were read.
    Solar System objects have IDs of their own."""
    count, _ = _ask(client, piece, 0, 1, ids)
    if count >= cap:
        return None
    rows = []
    for offset in range(0, count, ROWS):
        size, page = _ask(client, piece, offset, ROWS, ids)
        if size != count:
            return None
        rows += page
    named = [lid for lid, *_ in rows if lid]
    return rows if len(set(named)) == len(named) else None


def _compare(store, rows, seen):
    """Look up every listed Rubin ID. Returns the counts and the ANTARES IDs that need another reading.

    `seen` holds the IDs counted before in this night. An ID can stand in several rows and counts once."""
    keys = sorted({key for lid, ids, _, _ in rows for key in (lid, *ids) if key})

    def look(con):
        return {row[0]: row[1] or 0. for n in range(0, len(keys), 500) for row in con.execute(
            "SELECT dia_object_id, latest_mjd FROM lsst_alerts WHERE dia_object_id IN (%s)"
            % ",".join("?" * len(keys[n:n + 500])), keys[n:n + 500])}

    saved, again = store._exec_read(look), []
    counts = dict(listed=0, stored=0, missing=0, older=0, unreadable=0)
    for lid, ids, newest, bad in rows:
        # An object without a Rubin ID in its alerts is stored under its ANTARES ID.
        times = [saved.get(oid, saved.get(lid) if len(ids) == 1 and not bad else None) for oid in ids]
        new = [time for oid, time in zip(ids, times) if oid not in seen]
        seen.update(ids)
        counts["listed"] += len(new)
        counts["missing"] += new.count(None)
        counts["stored"] += len(new) - new.count(None)
        counts["unreadable"] += bad
        # Counted in rows: a row with several objects has the newest time of one of them.
        old = bool(ids) and None not in times and max(times) < newest - 1e-4
        counts["older"] += old
        if lid and (None in times or old or bad):
            again.append(lid)
    return counts, again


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


def _check(store, job, seen, client, pool):
    """Compare the next pieces of a night. A failed request leaves the job as it was."""
    pieces = job["todo"][:3]
    found = list(pool.map(lambda piece: _listed(client, piece), pieces))
    more = [part for piece, rows in zip(pieces, found) if rows is None for part in _divide(piece)]
    job["todo"] = job["todo"][3:] + more
    for piece, rows in zip(pieces, found):
        if rows is None:
            continue
        counts, again = _compare(store, rows, seen)
        for key, value in counts.items():
            job["record"][key] += value
        if again or counts["unreadable"]:
            job["gaps"].append(piece[:2])
            job["again"] = (job["again"] + again)[:QUEUE + 1]


def _seen(store):
    """The Rubin IDs that the unfinished night has counted so far."""
    packed = store.get_state(SEEN)
    return set(zlib.decompress(base64.b64decode(packed)).decode().split()) if packed else set()


def _keep(store, state, seen):
    """Save the counts together with the IDs behind them. The IDs of a finished night are not needed any more.
    They have a key of their own, because every visit of the status page reads the counts."""
    packed = base64.b64encode(zlib.compress("\n".join(sorted(seen)).encode())).decode() if state.get("job") else None
    store._exec_write(lambda con: con.executemany(
        "INSERT INTO lsst_state(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        [(STATE, json.dumps(state)), (SEEN, json.dumps(packed))]))


def _finish(store, state, job, totals):
    record = dict(job["record"], checked_utc=utc_now_iso(), **totals)
    now = int(time.time())
    state["due"] = now + PAUSE
    if job["gaps"] and record["rereads"] < MAX_REREADS:
        record["rereads"] += 1
        state["again"] = job["night"]
        if job["again"] and len(job["again"]) <= QUEUE:
            store._exec_write(lambda con: enqueue(con, job["again"], now))
            state["due"] += 30 * len(job["again"])  # The worker needs about half a minute for each.
        else:
            gaps = []
            for lo, hi in sorted(job["gaps"]):
                if gaps and lo <= gaps[-1][1] + .01:
                    gaps[-1][1] = max(hi, gaps[-1][1])
                else:
                    gaps.append([lo, hi])
            state.update(gaps=gaps, due=0)
    state["nights"][str(job["night"])] = record
    state["job"] = None
    return record


def check_stream(store, stop, *, history=None):
    """Continue the current night or start the next one. Returns a finished night's record."""
    state = store.get_state(STATE, {})
    nights = state.setdefault("nights", {})
    recent = store.get_state(RECENT_KEY, {})
    # Compare only while no interval is being read.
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
        job = dict(night=night, todo=[[night + n / 12, night + (n + 1) / 12, None] for n in range(12)], gaps=[], again=[],
                   record=dict(listed=0, stored=0, missing=0, older=0, unreadable=0, rereads=rereads))
    until = time.monotonic() + SECONDS
    record, seen = None, _seen(store) if state.get("job") else set()
    try:
        with httpx.Client(timeout=20.0, follow_redirects=True) as client, ThreadPoolExecutor(3) as pool:
            while job["todo"] and not stop.is_set():
                _check(store, job, seen, client, pool)
                if time.monotonic() >= until:  # Asked last, so that every cycle gets further.
                    break
            if not job["todo"]:
                record = _finish(store, state, job, _fink_totals(client, job["night"]))
            else:
                state["job"] = job
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        # The compared pieces are kept. Leave the service alone for ten minutes.
        LOG.warning("Rubin stream check deferred (%s)", type(exc).__name__)
        state.update(job=job, due=int(time.time()) + 600)
    _keep(store, state, seen)
    if record:
        LOG.info("Rubin night %s: %s", _date(job["night"]), record)
    return record


def stream_summary(store):
    """Public numbers: the last seven checked nights and the totals. No object IDs."""
    state = store.get_state(STATE, {})
    nights = {night: r for night, r in state.get("nights", {}).items() if r["listed"] or r.get("unreadable")}
    order = sorted(nights, key=int, reverse=True)
    job = state.get("job")
    return dict(nights_checked=len(nights),
                **{key: sum(r.get(key, 0) for r in nights.values())
                   for key in ("listed", "stored", "missing", "older", "unreadable")},
                checking=_date(job["night"]) if job else None,
                rereading=bool(state.get("gaps") or state.get("again")),
                nights=[dict(nights[night], night=_date(int(night))) for night in order[:7]])
