"""Asteroids and comets that Rubin recognised, in a table of their own. They are not classified.

ANTARES files an alert by its position, so one asteroid is spread over many of its records. ANTARES
therefore only names the objects of each night, and Fink supplies the whole light curve of each one.
The worker calls `sync_solar_system` once per cycle. The web process only reads the table.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
import io
from itertools import accumulate
import logging
import re
import time
import zlib
from typing import Optional

import httpx
from fastapi import APIRouter, HTTPException, Query, Response

from pipeline.lsst.features_lsst import NJY_TO_FLUXCAL

from .db import utc_now_iso
from .ingest.antares_lsst import _exact_rubin_id, _valid_float
from .ingest.fink_lsst import FINK_LSST_API_BASE, _safe_json_list
from .lsst_coverage import RECENT_KEY
from .lsst_db import _compress_json, _decompress_json
from .rubin_stamps import Detection, RubinStamps
from .stream_check import FIRST_NIGHT, read_pieces, within

LOG = logging.getLogger(__name__)
STATE = "rubin_solar_system_v1"
BATCH = 20  # Objects in one Fink request: 7 to 14 seconds.
POINTS = 10_000  # Known points in one Fink request. Its answer must stay below 10 MB.
SECONDS = 40.0  # Time of one step. The rest follows in the next sync cycle.
CURVE_BYTES = 8 << 20  # Largest stored light curve, about 70,000 points.
ROOM = 15.0  # A Fink request starts only with this much time left.
PAUSE = 600
_COLUMNS = ("diaSourceId", "ssObjectId", "designation", "midpointMjdTai", "band", "psfFlux", "psfFluxErr",
            "ra", "dec", "reliability", "glint_trail", "pixelFlags_saturated", "pixelFlags_offimage")
_FIELDS = "ss_object_id, name, ra_deg, dec_deg, first_mjd, latest_mjd, n_points, updated_at"


def packed_name(ss_object_id):
    """The packed designation that a Rubin Solar System ID spells in ASCII, for example K07RQ0R."""
    number = int(ss_object_id)
    text = number.to_bytes((number.bit_length() + 7) // 8, "big").decode("ascii", "replace")
    return text if re.fullmatch(r"[A-Za-z0-9_]{7,8}", text) else None


def _enqueue(store, rows):
    """Note every listed object, and fetch it again if it was seen later than before."""
    seen = {}
    for _, ids, newest, *_ in rows:
        for oid in ids:
            seen[oid] = max(newest, seen.get(oid, 0.))
    now = int(time.time())
    # A waiting object keeps its place in the queue.
    store._exec_write(lambda con: con.executemany("""
        INSERT INTO lsst_solar_system(ss_object_id, seen_mjd, due) VALUES(?, ?, ?)
        ON CONFLICT(ss_object_id) DO UPDATE SET seen_mjd=excluded.seen_mjd,
            due=MIN(COALESCE(lsst_solar_system.due, excluded.due), excluded.due),
            failures=CASE WHEN n_points > 0 THEN 0 ELSE failures END
        WHERE excluded.seen_mjd > lsst_solar_system.seen_mjd + 1e-4""",
        [(oid, mjd, now) for oid, mjd in seen.items()]))


def _next_night(state, through):
    """New nights first, at least half a day after their end, then back to the first one."""
    last = min(int(through), int(time.time() / 86400 + 40587 - .5)) - 1
    if state.get("newest") is None:
        return last
    if state["newest"] < last:
        return state["newest"] + 1
    return state["oldest"] - 1 if state["oldest"] > FIRST_NIGHT else None


def _list_nights(store, state, through, client, stop, until, end):
    """List the Solar System objects of the next nights. No request starts after `until`, and all are over by `end`."""
    asked = False
    with ThreadPoolExecutor(3) as pool:
        while not stop.is_set():
            job = state.get("job")
            if not job:
                night = _next_night(state, through)
                if night is None:
                    return
                job = state["job"] = dict(night=night, todo=[[night + n / 12, night + (n + 1) / 12, None] for n in range(12)])
            done, job["todo"], error = read_pieces(client, pool, job["todo"], end if asked else None, "ss_object_id")
            asked = True
            rows = [row for _, records in done for row in records or ()]
            # An object without a readable ID cannot be fetched. It is counted, so that it does not vanish.
            state["unreadable"] = (state.get("unreadable", 0) + sum(row[-1] for row in rows)
                                   + sum(records is None for _, records in done))
            _enqueue(store, rows)
            if not job["todo"]:
                night = job["night"]
                state.update(job=None, newest=max(night, state.get("newest") or night),
                             oldest=min(night, state.get("oldest") or night))
            store.set_state(STATE, state)
            if error:
                raise error
            if time.monotonic() >= until:
                return


def _points(rows):
    """Fink's rows as points by detection ID. Flagged points and points without a flux are kept."""
    points = {}
    for row in rows:
        sid, t = _exact_rubin_id(row.get("r:diaSourceId")), _valid_float(row.get("r:midpointMjdTai"), 40000., 90000.)
        if not sid or t is None:
            continue
        flux, error = _valid_float(row.get("r:psfFlux")), _valid_float(row.get("r:psfFluxErr"), 1e-9, 1e15)
        # Without any flag column the mark stays empty, and a stored mark stays valid.
        flags = [row.get("r:" + key) for key in ("glint_trail", "pixelFlags_saturated", "pixelFlags_offimage")]
        points[sid] = dict(
            mjd=t, band=row.get("r:band"), flux_fluxcal=None if flux is None else round(flux * NJY_TO_FLUXCAL, 4),
            flux_err_fluxcal=None if error is None else round(error * NJY_TO_FLUXCAL, 4), detected=True, dia_source_id=sid,
            ra=_valid_float(row.get("r:ra"), 0., 360.), dec=_valid_float(row.get("r:dec"), -90., 90.),
            reliability=_valid_float(row.get("r:reliability"), 0., 1.),
            flagged=any(flags) if any(flag is not None for flag in flags) else None)
    return points


def _merged(stored, points):
    """Every point of both light curves, oldest first. Fink's answer can be old or incomplete, so a stored point
    never disappears, and a missing value never replaces a measured one."""
    merged = {point["dia_source_id"]: point for point in
              (dict(zip(stored, values)) for values in zip(*stored.values()))} if stored else {}
    for sid, point in points.items():
        before = merged.get(sid, {})
        merged[sid] = {key: before.get(key) if value is None else value for key, value in point.items()}
    return sorted(merged.values(), key=lambda point: (point["mjd"], int(point["dia_source_id"])))


def _save(store, waiting, rows, refused=False):
    """Add the points of one answer. Without any, ask again later: after ten minutes, then ever less often, at least weekly."""
    oid, now, points = waiting["ss_object_id"], int(time.time()), _points(rows)
    if not points:
        store._exec_write(lambda con: con.execute(
            "UPDATE lsst_solar_system SET failures=failures+1, refused=?, due=? WHERE ss_object_id=?",
            (refused, now + min(7 * 86400, 600 * 2 ** min(waiting["failures"], 10)), oid)))
        return False
    kept = _merged(_stored_curve(store, oid), points)
    designation, name = (next(filter(None, (str(row.get(key) or "").strip() for row in rows)), "")
                         for key in ("r:designation", "f:sso_name"))
    if name and designation and name != designation:
        name = f"{name} ({designation})"
    place = next((point for point in reversed(kept) if None not in (point["ra"], point["dec"])), kept[-1])
    # Fink can be behind. The listed time can also belong to a star at the same position. After three
    # tries the object rests until it is seen again, and the status counts it as `behind`.
    tries = waiting["failures"] if waiting["n_points"] else 0
    again = kept[-1]["mjd"] < waiting["seen_mjd"] - 1e-3 and tries < 2
    store._exec_write(lambda con: con.execute("""
        UPDATE lsst_solar_system SET name=COALESCE(?, NULLIF(name, ?), ?), ra_deg=?, dec_deg=?, first_mjd=?, latest_mjd=?,
            n_points=?, updated_at=?, lc_blob=?, failures=?, refused=0, due=? WHERE ss_object_id=?""", (
        name or None, packed_name(oid), designation or packed_name(oid), place["ra"], place["dec"], kept[0]["mjd"], kept[-1]["mjd"],
        len(kept), utc_now_iso(), _compress_json({key: [point[key] for point in kept] for key in kept[0]}),
        tries + 1 if again else 0, now + 21600 if again else None, oid)))
    return True


def _next_batch(store, state):
    """The objects of the next request, those that wait longest first.

    Fink refuses a whole request if it does not know one of the names. An object with such a name is asked for
    alone. These requests take turns with the others, so neither kind waits for the other."""
    turn = not state.get("alone")
    for alone in (turn, not turn):
        rows = store._exec_read(lambda con: [dict(row) for row in con.execute(f"""
            SELECT ss_object_id, seen_mjd, failures, n_points FROM lsst_solar_system
            WHERE due <= ? AND refused = {int(alone)} ORDER BY due, ss_object_id LIMIT ?""",
            (int(time.time()), 1 if alone else state.get("batch", BATCH)))])
        if rows:
            state["alone"] = alone
            sizes = accumulate(row["n_points"] for row in rows)
            return [row for n, (row, size) in enumerate(zip(rows, sizes)) if not n or size <= POINTS]
    return []


def _fetch_due(store, state, client, stop, until):
    """Read light curves for as long as another request should fit into the time."""
    fetched, halved = 0, False
    while not stop.is_set() and time.monotonic() + ROOM <= until:
        rows = _next_batch(store, state)
        if not rows:
            break
        groups, refused, broken = {}, False, None
        try:
            reply = client.post(f"{FINK_LSST_API_BASE}/api/v1/sso", json={
                "n_or_d": ",".join(packed_name(row["ss_object_id"]) or row["ss_object_id"] for row in rows),
                "columns": ",".join("r:" + key for key in _COLUMNS), "output-format": "json"})
            refused = reply.status_code == 400  # Fink's answer to an unknown name
            if not refused:
                reply.raise_for_status()
                for point in _safe_json_list(reply, strict=True):
                    groups.setdefault(_exact_rubin_id(point.get("r:ssObjectId")), []).append(point)
        except (httpx.HTTPError, ValueError) as exc:
            broken = exc
        if len(rows) > 1 and (refused or broken):
            # No object is to blame yet. A smaller request finds the unknown name, or gets through a slow service.
            state["batch"] = len(rows) // 2
            halved = True
            if isinstance(broken, httpx.TimeoutException):
                break
            if isinstance(broken, httpx.HTTPStatusError):
                continue
        elif not (broken and halved):  # Within one step every size failed. Rather an outage than this object.
            fetched += sum(_save(store, row, [] if broken else groups.get(row["ss_object_id"], []), refused) for row in rows)
            if not state["alone"]:
                state["batch"] = min(BATCH, 2 * state.get("batch", BATCH))
        if broken:
            raise broken
    return fetched


def _fink_alerts(client):
    """Fink's own number of Solar System alerts in all nights. Optional."""
    try:
        reply = client.post(f"{FINK_LSST_API_BASE}/api/v1/statistics", json={"date": "", "output-format": "json"})
        reply.raise_for_status()
        return sum(int(row.get("f:is_sso") or 0) for row in _safe_json_list(reply, strict=True)) or None
    except (httpx.HTTPError, ValueError, TypeError):
        return None


def sync_solar_system(store, stop):
    """One step of about SECONDS. Returns the number of light curves read.

    ANTARES has the first half of the time, and Fink has what is left, at least the other half. Each service
    rests for ten minutes after a failure, without holding up the other one."""
    state = store.get_state(STATE, {})
    through = store.get_state(RECENT_KEY, {}).get("through_mjd")  # The scan of new alerts comes first.
    if not through:
        return None
    start, fetched = time.monotonic(), None
    if not stop.is_set() and time.time() >= state.get("list_after", 0):
        try:
            with within(start + SECONDS / 2, store=store) as client:
                _list_nights(store, state, through, client, stop, start + SECONDS / 4, start + SECONDS / 2)
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            LOG.warning("Solar System list deferred (%s)", type(exc).__name__)
            state["list_after"] = int(time.time()) + PAUSE
    if not stop.is_set() and time.time() >= state.get("read_after", 0):
        try:
            with within(start + SECONDS, SECONDS) as client:
                if time.time() >= state.get("count_after", 0) and time.monotonic() + ROOM <= start + SECONDS:
                    state["count_after"] = int(time.time()) + 21600
                    state["fink_alerts"] = _fink_alerts(client) or state.get("fink_alerts")
                fetched = _fetch_due(store, state, client, stop, start + SECONDS)
        except (httpx.HTTPError, ValueError) as exc:
            LOG.warning("Solar System light curves deferred (%s)", type(exc).__name__)
            state["read_after"] = int(time.time()) + PAUSE
    store.set_state(STATE, state)
    return fetched


def solar_summary(store):
    """Public numbers. `alerts` reaches `fink_alerts` when nothing is missing."""
    state = store.get_state(STATE, {})
    objects, alerts, waiting, behind = store._exec_read(lambda con: tuple(con.execute("""
        SELECT (SELECT count(*) FROM lsst_solar_system WHERE n_points > 0),
               (SELECT coalesce(sum(n_points), 0) FROM lsst_solar_system WHERE n_points > 0),
               (SELECT count(*) FROM lsst_solar_system WHERE due IS NOT NULL),
               (SELECT count(*) FROM lsst_solar_system INDEXED BY idx_solar_behind
                WHERE due IS NULL AND n_points > 0 AND latest_mjd < seen_mjd - 0.001)""").fetchone()))
    return dict(objects=objects, alerts=alerts, waiting=waiting, behind=behind,
                unreadable=state.get("unreadable", 0), fink_alerts=state.get("fink_alerts"),
                nights_listed=state["newest"] - state["oldest"] + 1 if state.get("newest") else 0,
                complete_from_mjd=state.get("oldest"), complete_to_mjd=state["newest"] + 1 if state.get("newest") else None)


class _SolarStamps(RubinStamps):
    """The same verified images, with the stored light curve as the list of detections."""

    def __init__(self, store):
        super().__init__()
        self._store = store

    def _index(self, oid):
        curve = _stored_curve(self._store, oid) or {}
        points = {sid: Detection(sid, band, mjd, None) for sid, band, mjd in
                  zip(curve.get("dia_source_id", ()), curve.get("band", ()), curve.get("mjd", ()))}
        return points, max(points.values(), key=lambda p: (p.mjd, int(p.source)), default=None)


def _stored_curve(store, oid):
    row = store._exec_read(lambda con: con.execute(
        "SELECT lc_blob FROM lsst_solar_system WHERE ss_object_id=? AND n_points > 0", (oid,)).fetchone())
    try:
        return _decompress_json(row[0], CURVE_BYTES) if row else None
    except (ValueError, zlib.error) as exc:
        LOG.error("Unreadable Solar System light curve %s (%s)", oid, type(exc).__name__)  # The next answer replaces it.
        return None


def build_solar_router(store):
    router = APIRouter(prefix="/api/v1/lsst/solar-system", tags=["Rubin Solar System"])
    stamps = _SolarStamps(store)

    def need(value):
        if value is None:
            raise HTTPException(status_code=404, detail="No stored Solar System object with this ssObjectId")
        return value

    @router.get("")
    def list_solar_system(search: str = Query("", max_length=64), sort: str = Query("latest_mjd", pattern="^(latest_mjd|n_points)$"),
                          limit: int = Query(100, ge=1, le=5000), offset: int = Query(0, ge=0)):
        """Asteroids and comets that Rubin recognised. They have no classification."""
        where, args = "n_points > 0", []
        if search.strip():
            where += " AND (ss_object_id = ? OR instr(lower(name), lower(?)) > 0)"
            args = [search.strip()] * 2

        def read(con):
            total = con.execute(f"SELECT count(*) FROM lsst_solar_system WHERE {where}", args).fetchone()[0]
            return total, [dict(row) for row in con.execute(
                f"SELECT {_FIELDS} FROM lsst_solar_system WHERE {where} ORDER BY {sort} DESC, ss_object_id LIMIT ? OFFSET ?",
                (*args, limit, offset))]

        total, objects = store._exec_read(read)
        return dict(total=total, count=len(objects), objects=objects)

    @router.get("/{ss_object_id}")
    def get_solar_system(ss_object_id: str):
        return dict(need(store._exec_read(lambda con: con.execute(
            f"SELECT {_FIELDS} FROM lsst_solar_system WHERE ss_object_id=? AND n_points > 0", (ss_object_id,)).fetchone())))

    @router.get("/{ss_object_id}/lightcurve")
    def get_solar_curve(ss_object_id: str):
        """Every point with its position. `flagged` marks saturated, trailed and off-image points."""
        return dict(ss_object_id=ss_object_id, photometry=need(_stored_curve(store, ss_object_id)))

    @router.get("/{ss_object_id}/photometry.csv")
    def export_solar_curve(ss_object_id: str):
        curve = need(_stored_curve(store, ss_object_id))
        out = io.StringIO()
        table = csv.writer(out)
        table.writerow(["ss_object_id", *curve])
        table.writerows((ss_object_id, *point) for point in zip(*curve.values()))
        return Response(out.getvalue(), media_type="text/csv", headers={
            "Content-Disposition": f'attachment; filename="rubin_solar_system_{ss_object_id}.csv"'})

    @router.get("/{ss_object_id}/cutout")
    def get_solar_cutout(ss_object_id: str, kind: str = Query("science", pattern="^(science|template|difference)$"),
                         dia_source_id: Optional[str] = Query(None, pattern="^[1-9][0-9]{0,29}$")):
        try:
            found = stamps.get(ss_object_id, dia_source_id, kind)
        except (httpx.HTTPError, ValueError) as exc:
            raise HTTPException(status_code=502, detail="Rubin stamp provider unavailable") from exc
        point, png = need(found)
        return Response(png, media_type="image/png", headers={
            "Cache-Control": "public, max-age=3600" if dia_source_id else "no-store", "X-DiaSourceId": point.source,
            "X-Band": point.band, "X-Mjd-Tai": str(point.mjd), "X-Cutout-Kind": kind})

    return router
