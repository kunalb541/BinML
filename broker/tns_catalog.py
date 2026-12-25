"""Worker-maintained public TNS cache. Never write to Rubin or change scientific inputs."""
from __future__ import annotations

from contextlib import closing
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import json
import logging
from pathlib import Path
import sqlite3
import zlib

import httpx

from . import tns_staging
from .lsst_db import _decompress_json
from .tns_match import detection_timing, match_position

log = logging.getLogger(__name__)
_HOUR = timedelta(hours=1)
_MIN_FULL = 100_000
_SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA journal_size_limit=16777216;
CREATE TABLE IF NOT EXISTS tns_objects(
    objid INTEGER PRIMARY KEY, name_prefix TEXT, name TEXT, ra REAL, declination REAL,
    type TEXT, discoverydate TEXT, time_received TEXT, lastmodified TEXT,
    reporting_group TEXT, source_group TEXT, discovery_ads_bibcode TEXT, class_ads_bibcodes TEXT);
CREATE VIRTUAL TABLE IF NOT EXISTS tns_sky USING rtree(objid, ra_min, ra_max, dec_min, dec_max);
CREATE TABLE IF NOT EXISTS tns_state(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS tns_checks(
    oid TEXT PRIMARY KEY, ra REAL, dec REAL, updated TEXT, first_mjd REAL, verified_utc TEXT,
    result TEXT, ambiguous INTEGER, earlier TEXT, broker_earlier INTEGER);
CREATE INDEX IF NOT EXISTS tns_earlier ON tns_checks(earlier DESC, oid) WHERE earlier IS NOT NULL;
"""
_INSERT = "INSERT INTO tns_objects VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)"
_UPDATE = _INSERT + """ ON CONFLICT(objid) DO UPDATE SET
    name_prefix=excluded.name_prefix, name=excluded.name, ra=excluded.ra,
    declination=excluded.declination, type=excluded.type, discoverydate=excluded.discoverydate,
    time_received=excluded.time_received, lastmodified=excluded.lastmodified,
    reporting_group=excluded.reporting_group, source_group=excluded.source_group,
    discovery_ads_bibcode=excluded.discovery_ads_bibcode, class_ads_bibcodes=excluded.class_ads_bibcodes
    WHERE rtrim(excluded.lastmodified,'Z') >= rtrim(tns_objects.lastmodified,'Z')"""


def _path(db_path):
    return Path(db_path).with_suffix(".tns.db")


def _readonly(path):
    con = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True, timeout=0.5)
    con.row_factory = sqlite3.Row
    return con


def _iso(dt):
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _date(stamp):
    return datetime.fromisoformat(stamp.replace("Z", "+00:00"))


def _target(now):
    # Allow staging to finish before requesting a newly rotated file.
    return (now - timedelta(minutes=5)).replace(minute=0, second=0, microsecond=0)


def _get(con, key):
    row = con.execute("SELECT value FROM tns_state WHERE key=?", (key,)).fetchone()
    return json.loads(row[0]) if row else {}


def _set(con, key, value):
    con.execute("INSERT OR REPLACE INTO tns_state VALUES (?,?)", (key, json.dumps(value)))


def catalog_status(db_path, *, limit=10, offset=0):
    """Return a consistent, paged snapshot without contacting TNS or opening a writer."""
    empty = {"state": "disabled", "candidates": []}
    if db_path == ":memory:" or not _path(db_path).is_file():
        return empty
    try:
        with closing(_readonly(_path(db_path))) as con:
            con.execute("BEGIN")
            state, summary = _get(con, "sync"), _get(con, "summary")
            if not summary:
                return {**empty, "state": "unavailable" if state.get("retry") else "updating"}
            now = datetime.now(timezone.utc)
            dirty = state.get("dirty")
            delayed = (state.get("retry") or summary["missing_hours"]
                       or _date(summary["through_utc"]) < _target(now) - _HOUR
                       or now - _date(summary["checked_utc"]) > timedelta(minutes=15))
            summary["state"] = "delayed" if delayed else (
                "updating" if dirty or _date(summary["through_utc"]) < _target(now) else "ready")
            summary["candidates"] = [json.loads(row[0]) for row in con.execute(
                """SELECT result FROM tns_checks WHERE earlier IS NOT NULL
                   ORDER BY earlier DESC, oid LIMIT ? OFFSET ?""", (limit, offset))]
            return summary
    except (sqlite3.Error, ValueError, KeyError, TypeError, OSError):
        return {**empty, "state": "unavailable"}


def local_match(db_path, ev):
    """Never return cached timing for a replaced Rubin history or a different position."""
    if db_path == ":memory:" or not _path(db_path).is_file():
        return None
    try:
        with closing(_readonly(_path(db_path))) as con:
            row = con.execute("""SELECT result FROM tns_checks
                WHERE oid=? AND ra=? AND dec=? AND updated=?""",
                (ev["dia_object_id"], ev["ra_deg"], ev["dec_deg"], ev["updated_at"])).fetchone()
            return json.loads(row[0]) if row and row[0] else None
    except (sqlite3.Error, ValueError, KeyError, TypeError, OSError):
        return None


def _apply(con, data, end, now):
    """CSV integrity is known only at EOF. Commit rows, index and coverage together."""
    through, rows = tns_staging.rows(data, end, now=now)
    state = _get(con, "sync")
    stamp = _iso(through)
    with con:
        if end is None:
            if (state and state.get("latest", "") > stamp) or through < _target(now) - 23 * _HOUR:
                raise ValueError("Snapshot would regress coverage or miss rotated hours")
            previous = con.execute("SELECT count(*) FROM tns_objects").fetchone()[0]
            con.execute("DELETE FROM tns_objects")
            con.execute("DELETE FROM tns_sky")
            con.executemany(_INSERT, rows)
            count = con.execute("SELECT count(*) FROM tns_objects").fetchone()[0]
            if count < max(_MIN_FULL, 0.95 * previous):
                raise ValueError("Truncated TNS snapshot")
            con.execute("INSERT INTO tns_sky SELECT objid,ra,ra,declination,declination FROM tns_objects")
            state = {"gaps": {}, "dirty": True}
        else:
            for row in rows:
                if con.execute(_UPDATE, row).rowcount:
                    con.execute("INSERT OR REPLACE INTO tns_sky VALUES (?,?,?,?,?)",
                                (row[0], row[3], row[3], row[4], row[4]))
                    state["dirty"] = True
            state["gaps"].pop(stamp, None)
        state["latest"] = max(stamp, state.get("latest", ""))
        state["cursor"] = max(stamp, state.get("cursor", ""))
        state.pop("retry", None)
        _set(con, "sync", state)


def _retry_delay(exc, now):
    if isinstance(exc, httpx.HTTPStatusError):
        header = exc.response.headers.get("retry-after", "")
        try:
            delay = int(header) if header.isdigit() else (parsedate_to_datetime(header) - now).total_seconds()
            return timedelta(seconds=max(900, delay))
        except (ValueError, TypeError, OverflowError):
            return _HOUR
    return timedelta(minutes=30)


def _sync(con, guest, now, stop):
    target = _target(now)
    for _ in range(4):  # bound catch-up requests per worker pass
        state = _get(con, "sync")
        if stop.is_set() or state.get("retry", "") > _iso(now):
            return
        gaps = state.get("gaps", {})
        cursor = _date(state["cursor"]) if "cursor" in state else None
        # Reconcile missed intervals with the next daily snapshot. A rotated
        # _HH file from a different date is never evidence for the missing hour.
        midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
        reconcile = gaps and _date(min(gaps)) <= midnight
        if reconcile and now < midnight + timedelta(minutes=15):
            return
        if cursor is None or target - cursor >= 24 * _HOUR or reconcile:
            end = None
        elif cursor < target:
            end = cursor + _HOUR
        else:
            due = sorted(key for key, retry in gaps.items() if retry <= _iso(now))
            if not due:
                return
            end = _date(due[0])
        try:
            data = tns_staging.download(tns_staging.filename(end), guest)
            if stop.is_set():
                return
            _apply(con, data, end, now)
        except tns_staging.StaleWindow:
            stamp = _iso(end)
            log.warning("TNS staging has not published the hour ending %s", stamp)
            state["cursor"] = max(state["cursor"], stamp)
            state["gaps"][stamp] = _iso(now + _HOUR)
            state.pop("retry", None)
            with con:
                _set(con, "sync", state)
        except (httpx.HTTPError, ValueError) as exc:
            # Never log headers or the guest marker.
            state["retry"] = _iso(now + _retry_delay(exc, now))
            log.warning("TNS staging %s, retry after %s", type(exc).__name__, state["retry"])
            with con:
                _set(con, "sync", state)
            return


def _timing(blob, oid, received):
    try:
        phot = _decompress_json(blob)
        ids = phot.get("point_dia_object_id") if isinstance(phot, dict) else None
        if not isinstance(ids, list) or any(p is not None and str(p) != oid for p in ids):
            return detection_timing(None, None), False
        timing = detection_timing(phot, received)
        verified = bool(ids and timing["first_detection_utc"] and all(
            str(p) == oid for p, detected in zip(ids, phot["detected"]) if detected))
        return timing, verified
    except (TypeError, ValueError, zlib.error, RecursionError):
        return detection_timing(None, None), False


def _check(con, row, now):
    oid, ra, dec = row["oid"], row["ra"], row["dec"]
    match = match_position(con, ra, dec)
    verified, first = row["verified_utc"], row["first_mjd"]
    ambiguous = bool(match and match["ambiguous"])
    earlier, before = None, False
    if match or row["changed"]:
        received = match["time_received"] if match and not ambiguous else None
        blob = con.execute("SELECT lc_blob FROM rubin.lsst_alerts WHERE dia_object_id=?", (oid,)).fetchone()[0]
        timing, identifiable = _timing(blob, oid, received)
        # Witness an actual local scored history. Never backdate to the exposure,
        # a historical import, a model replay or the alert's mutable updated_at.
        if not identifiable or _date(timing["first_detection_utc"]) > now:
            verified = None
            timing = detection_timing(None, None)
        elif not verified or not row["same_position"] or first != timing["first_detection_mjd"]:
            verified = _iso(now)
        first = timing["first_detection_mjd"]
        if match:
            if received and _date(received) > now:
                timing["days_before_report"] = None
            if (timing["days_before_report"] or 0) > 0:
                earlier = received
                before = bool(verified and _date(verified) < _date(received))
            match.update(detection_timing(None, None) if ambiguous else timing)
            match.update(dia_object_id=oid, broker_before_report=before, verified_utc=verified if before else None,
                         detection_verified=bool(verified) and not ambiguous)
    con.execute("""INSERT OR REPLACE INTO tns_checks VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (oid, ra, dec, row["updated"], first, verified,
                 json.dumps(match) if match else None, ambiguous, earlier, before))


def _refresh(con, db_path, stop):
    state = _get(con, "sync")
    if not state.get("latest") or stop.is_set():
        return
    con.execute("ATTACH DATABASE ? AS rubin", (Path(db_path).resolve().as_uri() + "?mode=ro",))
    with con:
        # Pin the read-only Rubin snapshot before timestamping any evidence.
        # Materialize the work list before writing the table used in the join.
        con.execute("BEGIN")
        con.execute("""CREATE TEMP TABLE pending AS
            SELECT a.dia_object_id oid, a.ra_deg ra, a.dec_deg dec, a.updated_at updated,
                   c.first_mjd, c.verified_utc, (a.ra_deg IS c.ra AND a.dec_deg IS c.dec) same_position,
                   (c.updated IS NOT a.updated_at OR NOT (a.ra_deg IS c.ra AND a.dec_deg IS c.dec)) changed
            FROM rubin.lsst_alerts a LEFT JOIN tns_checks c ON c.oid=a.dia_object_id
            WHERE a.ra_deg BETWEEN 0 AND 360 AND a.dec_deg BETWEEN -90 AND 90
              AND (? OR changed)""", (bool(state.get("dirty")),))
        now = datetime.now(timezone.utc)
        for row in con.execute("SELECT * FROM pending"):
            if stop.is_set():
                con.rollback()
                return
            _check(con, row, now)
        con.execute("""DELETE FROM tns_checks WHERE NOT EXISTS (
            SELECT 1 FROM rubin.lsst_alerts AS a WHERE a.dia_object_id=tns_checks.oid
            AND ra_deg BETWEEN 0 AND 360 AND dec_deg BETWEEN -90 AND 90)""")
        counts = con.execute("""SELECT count(*) checked, count(result)-total(ambiguous) matched,
            total(ambiguous) ambiguous, count(earlier) earlier, total(broker_earlier) broker_earlier,
            count(*) FILTER (WHERE result IS NOT NULL AND NOT ambiguous AND verified_utc IS NULL) unverified
            FROM tns_checks""").fetchone()
        gaps = state["gaps"]
        through = _iso(_date(min(gaps)) - _HOUR) if gaps else state["latest"]
        summary = {key: int(counts[key]) for key in counts.keys()}
        summary.update(objects=con.execute("SELECT count(*) FROM tns_objects").fetchone()[0],
                       checked_utc=_iso(now), through_utc=through, missing_hours=len(gaps),
                       last_applied_utc=state["latest"], radius_arcsec=1.0)
        state["dirty"] = False
        _set(con, "summary", summary)
        _set(con, "sync", state)


def sync_once(db_path, guest, stop):
    if not guest.strip() or str(db_path) == ":memory:" or stop.is_set():
        return
    with closing(sqlite3.connect(_path(db_path), uri=True, timeout=5)) as con:
        con.row_factory = sqlite3.Row
        con.executescript(_SCHEMA)
        _sync(con, guest, datetime.now(timezone.utc), stop)
        _refresh(con, db_path, stop)


def run_worker(db_path, guest, stop):
    """One optional loop, independent of ingestion, inference and catalog retries."""
    while not stop.is_set():
        try:
            sync_once(db_path, guest, stop)
        except Exception as exc:
            log.warning("Local TNS cache refresh failed (%s)", type(exc).__name__)
        stop.wait(120)
