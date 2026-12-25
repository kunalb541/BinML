"""Screen stored Rubin i-band histories and restore missing detection IDs.

Only the scheduled worker contacts ANTARES. Neither the model nor the alert
upsert path participates in these metadata-only repairs.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import re
import time
import zlib

import httpx

from .db import utc_now_iso

SUMMARY = "rubin_history_audit"
_PAUSE = "rubin_history_after"
_FIELDS = """a.dia_object_id, a.source_broker, a.fink_tag, a.fink_main_label,
             a.n_forced_sources, a.n_dia_sources, a.lc_blob"""
_STATES = ("verified", "recovered", "pending", "deferred", "review", "unsupported")
_LOCUS = re.compile(r"ANTARES:(ANT[A-Za-z0-9_-]{1,61})")


def init_history(con):
    con.execute("""CREATE TABLE IF NOT EXISTS lsst_history (
                   oid TEXT PRIMARY KEY, state TEXT NOT NULL,
                   due INTEGER NOT NULL, attempts INTEGER NOT NULL DEFAULT 0)""")
    con.execute("""CREATE INDEX IF NOT EXISTS idx_history_due ON lsst_history(due)
                   WHERE state IN ('pending','deferred')""")
    # Even a same-epoch replacement can have different source associations.
    con.execute("""CREATE TRIGGER IF NOT EXISTS invalidate_rubin_history
        AFTER UPDATE OF lc_blob, source_broker, fink_tag, fink_main_label, first_mjd, latest_mjd,
                        n_forced_sources, n_dia_sources ON lsst_alerts
        WHEN NEW.lc_blob IS NOT OLD.lc_blob OR NEW.source_broker IS NOT OLD.source_broker
          OR NEW.fink_tag IS NOT OLD.fink_tag OR NEW.fink_main_label IS NOT OLD.fink_main_label
          OR NEW.n_forced_sources IS NOT OLD.n_forced_sources OR NEW.n_dia_sources IS NOT OLD.n_dia_sources
          OR NEW.first_mjd IS NOT OLD.first_mjd OR NEW.latest_mjd IS NOT OLD.latest_mjd
        BEGIN DELETE FROM lsst_history WHERE oid=OLD.dia_object_id; END""")
    con.execute("""CREATE TRIGGER IF NOT EXISTS remove_rubin_history AFTER DELETE ON lsst_alerts
        BEGIN DELETE FROM lsst_history WHERE oid=OLD.dia_object_id; END""")


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _identifier(value):
    return type(value) in (str, int) and re.fullmatch(r"[1-9][0-9]{0,29}", str(value))


def _screen(row, phot):
    """Count distinct valid detection times. Never count forced points as detections."""
    if not isinstance(phot, dict):
        return "outside"
    cols = [phot.get(k) for k in ("mjd", "band", "detected", "flux_fluxcal", "flux_err_fluxcal")]
    if not all(isinstance(c, list) and len(c) == len(cols[0]) for c in cols):
        return "outside"
    epochs = set()
    detections = []
    invalid = False
    for i, (t, band, det, flux, error) in enumerate(zip(*cols)):
        if det is False:
            continue
        if (det is not True or not _number(t) or not 40000 <= t <= 90000
                or not _number(flux) or not _number(error) or error <= 0
                or band not in ("u", "g", "r", "i", "z", "y")):
            invalid = True
            continue
        detections.append(i)
        if band == "i":
            epochs.add(t)
    if len(epochs) < 10 or max(epochs) - min(epochs) < 30:
        return "outside"
    oid = row["dia_object_id"]
    if invalid or not _identifier(oid):
        return "review"
    complete = True
    for key in ("point_dia_object_id", "dia_source_id"):
        ids = phot.get(key)
        if ids is None:
            complete = False
            continue
        if not isinstance(ids, list) or len(ids) != len(cols[0]):
            return "review"
        seen = set()
        for i in detections:
            value = ids[i]
            if value is None:
                complete = False
            elif (not _identifier(value) or (key == "point_dia_object_id" and str(value) != oid)
                  or (key == "dia_source_id" and str(value) in seen)):
                return "review"
            else:
                seen.add(str(value))
    if complete:
        return "verified"
    if (row["source_broker"] not in ("", "antares") or row["n_forced_sources"]
            or len(detections) != len(cols[0]) or not (row["fink_tag"] or "").startswith("antares:")
            or not _LOCUS.fullmatch(row["fink_main_label"] or "")):
        return "unsupported"
    if row["n_dia_sources"] != len(detections):
        return "review"
    return "pending"


def screen_batch(store, limit=500):
    """Classify one bounded page outside the write lock, then compare and insert."""
    from .lsst_db import _decompress_json

    rows = store._exec_read(lambda c: c.execute(f"""SELECT {_FIELDS}
        FROM (SELECT dia_object_id FROM lsst_alerts s WHERE NOT EXISTS (
                SELECT 1 FROM lsst_history h WHERE h.oid=s.dia_object_id)
              ORDER BY dia_object_id LIMIT ?) todo
        JOIN lsst_alerts a ON a.dia_object_id=todo.dia_object_id""", (limit,)).fetchall())
    if not rows:
        return 0
    pending = []
    for row in rows:
        try:
            state = _screen(row, _decompress_json(row["lc_blob"]))
        except (ValueError, TypeError, OverflowError, RecursionError, zlib.error):
            state = "outside"
        pending.append((state, int(time.time()), *row))
    store._exec_write(lambda c: c.executemany("""
        INSERT OR IGNORE INTO lsst_history(oid,state,due)
        SELECT a.dia_object_id,?,? FROM lsst_alerts a
        WHERE a.dia_object_id=? AND a.source_broker IS ? AND a.fink_tag IS ?
          AND a.fink_main_label IS ? AND a.n_forced_sources=? AND a.n_dia_sources=?
          AND a.lc_blob IS ?""", pending))
    return len(rows)


def summarize(store):
    counts = dict(store._exec_read(lambda c: c.execute(
        "SELECT state,count(*) FROM lsst_history GROUP BY state").fetchall()))
    result = {key: counts.get(key, 0) for key in _STATES}
    result.update(screened=sum(counts.values()), eligible=sum(result.values()), checked_utc=utc_now_iso())
    result["verified"] += result["recovered"]
    store.set_state(SUMMARY, result)
    return result


def _job(con, oid=None):
    # The same lookup inside the transaction checks the entire input snapshot.
    fields = f"{_FIELDS},a.first_mjd,a.latest_mjd,h.state,h.attempts,h.due"
    clause = "h.oid=?" if oid is not None else "h.due<=? ORDER BY h.due, h.rowid LIMIT 1"
    return con.execute(f"""SELECT {fields} FROM lsst_history h
        JOIN lsst_alerts a ON h.oid=a.dia_object_id
        WHERE h.state IN ('pending','deferred') AND {clause}""",
        (oid if oid is not None else int(time.time()),)).fetchone()


def _save(store, job, outcome, blob=None, pause=0):
    oid = job["dia_object_id"]
    now = int(time.time())

    def write(con):
        con.execute("BEGIN IMMEDIATE")
        if pause:
            con.execute("INSERT OR REPLACE INTO lsst_state VALUES (?,?)", (_PAUSE, json.dumps(now + pause)))
        if _job(con, oid) != job:
            return "stale"
        attempts = job["attempts"] + 1
        if outcome == "recovered":
            # Updating the blob invalidates the old index row via trigger.
            stamp = datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")
            con.execute("UPDATE lsst_alerts SET lc_blob=?,updated_at=? WHERE dia_object_id=?",
                        (blob, stamp, oid))
        backoff = max(pause, min(86400, 900 * 2 ** min(attempts - 1, 7)))
        con.execute("INSERT OR REPLACE INTO lsst_history(oid,state,due,attempts) VALUES (?,?,?,?)",
                    (oid, outcome, now + backoff, attempts))
        return outcome
    return store._exec_write(write)


def _read(client, url, lid, collection, deadline, stop):
    from .ingest.antares_lsst import MAX_ANTARES_RESPONSE_BYTES, _checked_antares_data

    remaining = deadline - time.monotonic()
    if remaining <= 0 or stop.is_set():
        raise TimeoutError
    with client.stream("GET", url, timeout=httpx.Timeout(min(remaining, 3), connect=min(remaining, 2)),
                       follow_redirects=False,
                       headers={"Accept-Encoding": "identity"}) as r:
        r.raise_for_status()
        if (r.status_code != 200 or "content-range" in r.headers
                or r.headers.get("content-encoding", "identity").lower() != "identity"):
            raise ValueError("Incomplete history response")
        size = int(r.headers.get("content-length", "0"))
        if not 0 <= size <= MAX_ANTARES_RESPONSE_BYTES:
            raise ValueError("Oversize history")
        body = bytearray()
        for chunk in r.iter_bytes():
            if stop.is_set() or time.monotonic() >= deadline:
                raise TimeoutError
            if len(body) + len(chunk) > MAX_ANTARES_RESPONSE_BYTES:
                raise ValueError("Oversize history")
            body.extend(chunk)
        if size and len(body) != size:
            raise ValueError("Truncated history")
    return _checked_antares_data(httpx.Response(200, content=bytes(body)), lid, collection=collection)


def _cooldown(response):
    from .ingest.fink_lsst import _retry_after

    retry = response.headers.get("retry-after")
    if not retry:
        return 900 if response.status_code in (429, 503) else 0
    return max(900, _retry_after(retry, time.time()))


def recover_one(store, client, stop, *, budget_s, oid=None):
    """Read one complete locus and repair only the unchanged, attributable stored history."""
    from .ingest.antares_lsst import ANTARES_V2_API_BASE
    from .ingest.antares_provenance import recover_ids
    from .lsst_db import _compress_json, _decompress_json

    if stop.is_set() or budget_s <= 0 or store.get_state(_PAUSE, 0) > time.time():
        return None
    deadline = time.monotonic() + budget_s
    job = store._exec_read(lambda c: _job(c, oid))
    if not job or job["due"] > time.time():
        return None
    oid = job["dia_object_id"]
    link = _LOCUS.fullmatch(job["fink_main_label"] or "")
    old = _decompress_json(job["lc_blob"])
    if (not link or _screen(job, old) != "pending"
            or job["first_mjd"] != min(old["mjd"]) or job["latest_mjd"] != max(old["mjd"])):
        return _save(store, job, "review")
    lid = link[1]
    base = f"{ANTARES_V2_API_BASE}/loci/{lid}"
    try:
        loc = _read(client, base, lid, False, deadline, stop)
        alerts = _read(client, base + "/alerts", lid, True, deadline, stop)
    except (httpx.HTTPError, TimeoutError, ValueError, TypeError, AttributeError, RecursionError) as exc:
        if stop.is_set():
            return None
        pause = _cooldown(exc.response) if isinstance(exc, httpx.HTTPStatusError) else 0
        return _save(store, job, "deferred", pause=pause)
    try:
        recovered = recover_ids(lid, oid, old, loc, alerts)
        if _screen(job, recovered) != "verified":
            raise ValueError("Unverified history")
        blob = _compress_json(recovered)
        if _decompress_json(blob) != recovered:
            raise ValueError("Cannot safely store history")
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
        return _save(store, job, "review")
    if stop.is_set():
        return None
    return _save(store, job, "recovered", blob)


def audit_during_idle(store, stop, *, budget_s):
    """Share one idle deadline across screening and up to four sequential histories."""
    deadline = time.monotonic() + min(12.0, budget_s)
    if budget_s <= 0 or stop.is_set():
        return
    screen_batch(store)
    if deadline - time.monotonic() >= 5 and not stop.is_set():
        with httpx.Client() as client:
            for _ in range(4):
                remaining = deadline - time.monotonic()
                if remaining < 5 or stop.is_set():
                    break
                outcome = recover_one(store, client, stop, budget_s=remaining)
                if outcome not in ("recovered", "review"):
                    break
    summarize(store)
