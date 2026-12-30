"""Does the site hold every Rubin object? Checks one finished night at a time.

A night is checked once both scans have passed it and nothing in it is still unread. The Rubin ID of
every object that ANTARES lists for the night is looked up in the store. Equal numbers prove nothing:
another object can take the place of a lost one. An ID counts once a night, in however many records it
stands. Lost objects go to the recovery queue, or back to the scan if there are many, at most twice, and
the night is checked again. Other nights do not wait for that. Alerts can reach ANTARES late, so a night is looked at once more three days
after its end, and at growing distances while something is missing. Fink's own totals for the night are
kept next to the result, so that a loss at ANTARES would show as well.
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
    ANTARES_V2_API_BASE, AntaresWait, _build_antares_es_query, _exact_rubin_id, _safe_json_obj, _valid_float, note_rate_limit,
)
from .ingest.fink_lsst import FINK_LSST_API_BASE
from .lsst_coverage import RECENT_KEY, unread
from .lsst_recovery import _VALID_ID, enqueue

LOG = logging.getLogger(__name__)
STATE = "rubin_stream_check_v1"
SEEN = "rubin_stream_check_seen_v1"
FIRST_NIGHT = 60970  # The oldest Rubin object in ANTARES is from MJD 60973 (looked up on 30 December 2026).
ROWS = 1000  # Records in one request, about 3 MB.
QUEUE = 200  # Up to this many ANTARES records are fetched one by one. A record can hold several objects.
MAX_REREADS = 2
SECONDS = 45.0  # No new request starts later than this in one sync cycle. The rest follows in the next one.
GRACE = 15.0  # Requests that are under way may take this much longer.
PAUSE = 1800
LATE = 3 * 86400
_ZERO = datetime(1858, 11, 17, tzinfo=timezone.utc)


def _date(night):
    return (_ZERO + timedelta(days=night)).strftime("%Y-%m-%d")


class _Timed(httpx.SyncByteStream):
    """An answer that ends when the time is over. The timeouts of httpx apply to every single read."""

    def __init__(self, stream, until):
        self.stream, self.until = stream, until

    def __iter__(self):
        for part in self.stream:
            if time.monotonic() >= self.until:
                raise httpx.ReadTimeout("The time of this step is over")
            yield part

    def close(self):
        self.stream.close()


def within(until, longest=20.0, store=None):
    """A client that starts no request after `until` and stops reading an answer that is still arriving then.

    Connecting, sending and waiting each have the remaining time as their own limit, so one request can end later."""
    def start(request):
        left = min(longest, until - time.monotonic())
        if left <= 0:
            raise httpx.ReadTimeout("The time of this step is over", request=request)
        request.extensions = dict(request.extensions, timeout=httpx.Timeout(left).as_dict())

    def answer(response):
        response.stream = _Timed(response.stream, until)

    limit = note_rate_limit(store) if store is not None else {"request": [], "response": []}
    return httpx.Client(follow_redirects=True, event_hooks={
        "request": [*limit["request"], start], "response": [answer, *limit["response"]]})


def _ask(client, piece, limit, ids):
    """The first records of a piece, and the size of the whole piece. ANTARES counts to 10,000."""
    lo, hi, ra = piece[:3]
    query = _build_antares_es_query("rubin_all", mjd_lo=lo, mjd_hi=hi, ra=ra)
    query["query"]["bool"]["must"].append({"exists": {"field": "properties.survey.lsst." + ids}})
    reply = client.get(ANTARES_V2_API_BASE + "/loci", params=dict(
        elasticsearch_query=json.dumps(query), sort="locus_id", offset=0, limit=limit))
    reply.raise_for_status()
    packet = _safe_json_obj(reply)
    count, rows = (packet.get("meta") or {}).get("count"), packet.get("data")
    if (packet.get("error") or packet.get("errors") or type(count) is not int or not isinstance(rows, list)
            or len(rows) != min(limit, count)):
        raise ValueError("Incomplete ANTARES page")
    return count, [_identity(row, ids) for row in rows]


def _identity(row, ids):
    """(ANTARES ID, Rubin IDs, newest time, whether that alert is from Rubin, unreadable values) of one row.
    One bad value does not hide the others."""
    def part(value, *path):
        for key in path:
            value = value.get(key) if isinstance(value, dict) else None
        return value

    loc = part(row, "locus") or row
    lid, listed = part(loc, "locus_id") or part(loc, "id"), part(loc, "properties", "survey", "lsst", ids)
    lid = lid if isinstance(lid, str) and _VALID_ID.fullmatch(lid) else None
    found = [_exact_rubin_id(oid) for oid in (listed if isinstance(listed, list) else [listed])]
    newest = _valid_float(part(loc, "properties", "newest_alert_observation_time"), 40000., 90000.)
    bad = found.count(None) + (not found) + (lid is None) + (newest is None)
    alert = part(loc, "properties", "newest_alert_id")
    rubin = not isinstance(alert, str) or alert.startswith("lsst:")
    return lid, [oid for oid in dict.fromkeys(found) if oid], newest or 0., rubin, bad


def _listed(client, piece, ids="dia_object_id"):
    """All records of one piece, or None if they need more than one page. Between two pages a record could move."""
    count, rows = _ask(client, piece, 1, ids)
    if count <= 1:
        return rows
    if count > ROWS:
        return None
    count, rows = _ask(client, piece, ROWS, ids)
    return rows if count <= ROWS else None


def read_pieces(client, pool, todo, end=None, ids="dia_object_id"):
    """Read the first three pieces of a night. Returns (piece, records) of each one that was read, what is left
    to do, and the error that ends the step: a pause that ANTARES asked for, or the last error if none could be read.

    A piece that fails three times is read in halves, so one bad record cannot hold up the night. If it cannot be
    halved any more, its records are None. A request that had less than its full time, because the step was over at
    `end`, has not failed. The first requests of a step have no `end`: they had enough time. A piece that a pause
    put off has not failed either."""
    def read(piece):
        try:
            return _listed(client, piece, ids)
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            return exc

    pieces = [[*piece, 0][:4] for piece in todo[:3]]
    found = list(pool.map(read, pieces))
    over = end is not None and time.monotonic() >= end
    done, first, last, error = [], [], [], None
    for (lo, hi, ra, failures), records in zip(pieces, found):
        piece = [lo, hi, ra, failures]
        if isinstance(records, Exception):
            if over or isinstance(records, AntaresWait):
                first.append(piece)
                continue
            error = records
            if failures < 2:
                last.append([lo, hi, ra, failures + 1])
                continue
        elif records is not None:
            done.append((piece, records))
            continue
        try:
            last += [[*half, failures] for half in _divide(piece)]
        except ValueError:
            done.append((piece, None))
    answered = any(not isinstance(records, Exception) for records in found)
    pause = next((records for records in found if isinstance(records, AntaresWait)), None)
    return done, first + todo[3:] + last, pause or (None if answered or over else error)


def _compare(store, rows, seen):
    """Look up every listed Rubin ID. Returns the counts and the ANTARES IDs that need another reading.

    `seen` holds the IDs counted before in this night. An ID can stand in several rows and counts once."""
    keys = sorted({key for lid, ids, *_ in rows for key in (lid, *ids) if key})

    def look(con):
        return {row[0]: row[1] or 0. for n in range(0, len(keys), 500) for row in con.execute(
            "SELECT dia_object_id, latest_mjd FROM lsst_alerts WHERE dia_object_id IN (%s)"
            % ",".join("?" * len(keys[n:n + 500])), keys[n:n + 500])}

    saved, again = store._exec_read(look), []
    counts = dict(listed=0, stored=0, missing=0, older=0, unreadable=0)
    for lid, ids, newest, rubin, bad in rows:
        # An object without a Rubin ID in its alerts is stored under its ANTARES ID.
        times = [saved.get(oid, saved.get(lid) if len(ids) == 1 and not bad else None) for oid in ids]
        new = [time for oid, time in zip(ids, times) if oid not in seen]
        seen.update(ids)
        counts["listed"] += len(new)
        counts["missing"] += new.count(None)
        counts["stored"] += len(new) - new.count(None)
        counts["unreadable"] += bad
        # Counted in rows: a row with several objects has the newest time of one of them. The time of
        # another survey's alert says nothing about Rubin's.
        old = rubin and bool(ids) and None not in times and max(times) < newest - 1e-4
        counts["older"] += old
        if lid and (None in times or old or bad):
            again.append(lid)
    return counts, again


def _divide(piece):
    lo, hi, ra = piece[:3]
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


def _holds(night, parts):
    """Whether one of these intervals touches the night."""
    return any(lo < night + 1 and hi > night for lo, hi in parts)


def _next_night(nights, through, swept, parts=(), unasked=None):
    """A night whose lost objects were read again, or else the newest night between the two scans that is unchecked or
    due again, at least half a day after its end. A night that holds an unread part has to wait, and so does one whose
    objects the recovery queue has not asked for since. `unasked` is the oldest due time in the queue: every attempt
    moves an entry to a later time or removes it. For inherited jobs, `queued` includes pre-existing backoff."""
    now = time.time()
    repaired = [int(night) for night, record in nights.items()
                if record.get("again", now + 1) <= now and not _holds(int(night), parts)
                and (unasked is None or record.get("queued", 0) < unasked)]
    if repaired:
        return max(repaired)
    last = min(int(through), int(now / 86400 + 40587 - .5)) - 1
    for night in range(last, max(FIRST_NIGHT, int(-(-swept // 1))) - 1, -1):
        record = nights.get(str(night))
        due = record is None or "again" not in record and 0 < (record.get("look") or 0) <= now
        if due and not _holds(night, parts):
            return night
    return None


def _check(store, job, seen, client, pool, end):
    """Compare the next pieces of a night. Returns the error that ends the step, if any."""
    done, todo, error = read_pieces(client, pool, job["todo"], end)
    for piece, rows in done:
        if rows is None:
            counts, again = dict(unreadable=1), []
        else:
            counts, again = _compare(store, rows, seen)
        for key, value in counts.items():
            job["record"][key] += value
        if again or counts["unreadable"]:
            job["gaps"].append(piece[:2])
            job["again"] = (job["again"] + again)[:QUEUE + 1]
    job["todo"] = todo
    return error


def _seen(store):
    """The Rubin IDs that the unfinished night has counted so far."""
    packed = store.get_state(SEEN)
    return set(zlib.decompress(base64.b64decode(packed)).decode().split()) if packed else set()


def _save(store, rows):
    """All in one transaction. No crash can come between them."""
    rows = [(key, json.dumps(value)) for key, value in rows.items()]
    store._exec_write(lambda con: con.executemany(
        "INSERT INTO lsst_state(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", rows))


def _take_over(store, state, recent):
    """2.48.0 kept the parts to read again, and the one night they belong to, in the state of this check. Move them to
    the scan and to the night's record. A night with such a part is always compared again after it."""
    nights, old, night = state["nights"], state.pop("gaps", None) or [], state.pop("again", None)
    job = state.get("job")
    # 2.48.0 removed 'again' when a reread started. Its partial counts may
    # predate a retry. Restart that comparison and discard its seen IDs too.
    restart = job and "since_utc" not in job and job["record"]["rereads"] > 0
    if restart:
        night = job["night"]
        state["job"] = None
    changed = bool(old) or night is not None
    if night is not None and str(night) in nights:
        cutoff = int(time.time())
        if not old:
            # The old queue retained backoff but no mapping from IDs to this
            # night. Wait for existing due times to clear, without waking
            # unrelated retries or moving this cutoff on subsequent starts.
            latest = store._exec_read(lambda con: con.execute("SELECT max(due) FROM lsst_locus_retry").fetchone()[0])
            cutoff = max(cutoff, latest or 0)
        nights[str(night)].update(again=state.get("due", 0), queued=cutoff)
    recent["gaps"] = [dict(mjd_lo=lo, mjd_hi=hi, night=int(lo) if night is None else night)
                      for lo, hi in old] + recent.get("gaps", [])
    for gap in recent["gaps"]:
        record = nights.get(str(gap.get("night")))
        if record is not None and "again" not in record:
            record["again"], changed = 0, True
    if restart:
        _keep(store, state, set(), recent)
    elif changed:
        _save(store, {STATE: state, RECENT_KEY: recent})


def _keep(store, state, seen, recent=None):
    """Save the counts together with the IDs behind them. The IDs of a finished night are not needed any more.
    They have a key of their own, because every visit of the status page reads the counts. `recent` is the state of
    the scan if it got parts to read again."""
    packed = base64.b64encode(zlib.compress("\n".join(sorted(seen)).encode())).decode() if state.get("job") else None
    _save(store, {STATE: state, SEEN: packed, **({} if recent is None else {RECENT_KEY: recent})})


def _finish(store, state, job, totals):
    """Returns the night's record and the parts of it that the scan must read again."""
    now, night = int(time.time()), job["night"]
    record = dict(job["record"], checked_utc=utc_now_iso(), **totals)
    incomplete = bool(record["missing"] or record["unreadable"])
    age = now - (night + 1 - 40587) * 86400
    record["look"] = now + (LATE - age if age < LATE else min(age, 10 * LATE)) if incomplete or age < LATE else None
    state["due"] = now + PAUSE
    repairs = []
    # Stored objects with a newer alert are read again once. After that the newest alert carries an artifact flag.
    if job["gaps"] and record["rereads"] < (MAX_REREADS if incomplete else 1):
        record["rereads"] += 1
        record["again"] = now  # From this time on the night is compared again, once nothing in it is unread.
        if job["again"] and len(job["again"]) <= QUEUE:
            def ask(con):
                enqueue(con, job["again"], now)
                con.executemany("UPDATE lsst_locus_retry SET due=? WHERE locus_id=? AND due>?",
                                [(now, lid, now) for lid in job["again"]])  # Those that were there before, too.
            store._exec_write(ask)
            record.update(again=now + PAUSE, queued=now)
        else:
            for lo, hi in sorted(job["gaps"]):
                if repairs and lo <= repairs[-1]["mjd_hi"] + .01:
                    repairs[-1]["mjd_hi"] = max(hi, repairs[-1]["mjd_hi"])
                else:
                    repairs.append(dict(mjd_lo=lo, mjd_hi=hi, night=night))
    state["nights"][str(night)] = record
    state["job"] = None
    return record, repairs


def check_stream(store, stop, *, history=None):
    """Continue the current night or start the next one. Returns a finished night's record."""
    state = store.get_state(STATE, {})
    nights = state.setdefault("nights", {})
    recent = store.get_state(RECENT_KEY, {})
    if stop.is_set() or not recent.get("through_mjd"):
        return None
    _take_over(store, state, recent)
    if time.time() < state.get("due", 0):
        return None
    job = state.get("job")
    if job and _holds(job["night"], unread(dict(recent, cursor=None))):
        # 2.48.0 does not know the scan's list and had begun this night after a rollback. Compare it when it is read.
        if job["record"]["rereads"] and str(job["night"]) in nights:
            nights[str(job["night"])]["again"] = 0
        job = state["job"] = None
        _keep(store, state, set())
    if not job:
        history = history or {}
        swept = FIRST_NIGHT if history.get("done") else history.get("mjd_hi", recent["through_mjd"])
        unasked = store._exec_read(lambda con: con.execute(
            "SELECT min(due) FROM lsst_locus_retry").fetchone()[0])
        night = _next_night(nights, recent["through_mjd"], swept, unread(recent), unasked)
        if night is None:
            return None
        before = nights.get(str(night), {})
        rereads = before["rereads"] if "again" in before else 0
        job = dict(night=night, since_utc=utc_now_iso(), gaps=[], again=[],
                   todo=[[night + n / 12, night + (n + 1) / 12, None] for n in range(12)],
                   record=dict(listed=0, stored=0, missing=0, older=0, unreadable=0, rereads=rereads))
    until = time.monotonic() + SECONDS
    record, repairs, seen, end, error = None, [], _seen(store) if state.get("job") else set(), None, None
    with within(until + GRACE, store=store) as client, ThreadPoolExecutor(3) as pool:
        while job["todo"] and not error and not stop.is_set():
            error, end = _check(store, job, seen, client, pool, end), until + GRACE
            if time.monotonic() >= until:  # Asked last, so that every cycle gets further.
                break
    if not job["todo"]:
        with within(time.monotonic() + GRACE, store=store) as client:
            record, repairs = _finish(store, state, job, _fink_totals(client, job["night"]))
    else:
        state["job"] = job
        if error:
            LOG.warning("Rubin stream check deferred (%s)", type(error).__name__)
            state["due"] = int(time.time()) + 600  # Leave the service alone.
    # The scan reads the repairs in its turns for gaps, also while new alerts arrive.
    _keep(store, state, seen, dict(recent, gaps=repairs + recent.get("gaps", [])) if repairs else None)
    if record:
        LOG.info("Rubin night %s: %s", _date(job["night"]), record)
    return record


def stream_summary(store):
    """Public numbers: the last seven checked nights and the totals. No object IDs."""
    state = store.get_state(STATE, {})
    nights = {night: r for night, r in state.get("nights", {}).items()
              if r["listed"] or r.get("unreadable") or r.get("fink_objects")}
    order = sorted(nights, key=int, reverse=True)
    job = state.get("job")
    waiting = {night for night, r in nights.items() if "again" in r} | {str(state.get("again"))}
    return dict(nights_checked=len(nights),
                **{key: sum(r.get(key, 0) for r in nights.values())
                   for key in ("listed", "stored", "missing", "older", "unreadable")},
                checking=_date(job["night"]) if job else None,
                checking_since_utc=job.get("since_utc") if job else None,
                failing=sum(piece[3] > 0 for piece in job["todo"] if len(piece) > 3) if job else 0,
                rereading=waiting != {"None"},
                # Still missing after the night's lost objects were read again.
                confirmed_missing=sum(r["missing"] for night, r in nights.items() if r.get("rereads")
                                      and night not in waiting and not (job and night == str(job["night"]))),
                nights=[dict({key: value for key, value in nights[night].items() if key not in ("look", "again", "queued")},
                             night=_date(int(night)))
                        for night in order[:7]])
