"""Bounded catalog work for the Rubin daemon. One task per provider."""
from __future__ import annotations

import asyncio
from collections import Counter
import logging
import time

import httpx

from .catalogs import summarize_xmatch
from .gaia_async import query_gaia_async
from .lsst_retries import _current, _save
from .simbad_async import submit_simbad, poll_simbad, delete_simbad
from .vsx_archive import fetch_tile, match_tile

LOG = logging.getLogger(__name__)
_SIM_JOB = "simbad_async_job"
_VSX_CACHE = "vsx_fields"
_VSX_BUDGET = 26.0
_SELECT = """SELECT q.oid, q.catalog, q.failures, q.via_antares, q.due, q.archive_due,
                    a.dia_object_id, a.ra_deg, a.dec_deg, a.latest_mjd, a.enriched_mjd,
                    a.fink_main_label, a.enrich_json
             FROM lsst_catalog_retry q JOIN lsst_alerts a ON a.dia_object_id=q.oid
             WHERE q.catalog=? """


def _due(store, catalog, limit, *, archive=False):
    if limit <= 0:
        return []
    deadline = "archive_due" if archive else "due"
    rows = store._exec_read(lambda c: c.execute(
        _SELECT + f" AND q.via_antares=0 AND q.{deadline}<=? ORDER BY q.{deadline} LIMIT ?",
        (catalog, int(time.time()), limit)).fetchall())
    jobs, stale = [], []
    for row in rows:
        payload = _current(row)
        if payload and any(isinstance(m, dict) and m.get("catalog") == catalog and m.get("status") == "error"
                           for m in payload.get("matches") or []):
            jobs.append(row)
        else:
            stale.append(row)
    if stale:
        # Do not let invalid legacy records occupy the front of every batch.
        # Delete only obsolete queue entries whose alert snapshot still matches.
        store._exec_write(lambda c: c.executemany("""
            DELETE FROM lsst_catalog_retry WHERE oid=? AND catalog=? AND EXISTS (
                SELECT 1 FROM lsst_alerts a WHERE a.dia_object_id=lsst_catalog_retry.oid
                AND a.latest_mjd IS ? AND a.enriched_mjd IS ? AND a.ra_deg IS ?
                AND a.dec_deg IS ? AND a.enrich_json IS ?)""",
            [(r["oid"], catalog, r["latest_mjd"], r["enriched_mjd"], r["ra_deg"],
              r["dec_deg"], r["enrich_json"]) for r in stale]))
    return jobs


def _coords(j):
    return j["ra_deg"], j["dec_deg"]


def _defer(name, reason):
    return dict(catalog=name, matched=False, status="error",
                raw=dict(deferred=True, reason=reason, error="Catalog lookup incomplete"))


def _apply(store, jobs, answers):
    if not jobs or len(answers) != len(jobs):
        return 0
    results = {(j["oid"], j["catalog"]): r for j, r in zip(jobs, answers)}
    return store._exec_write(lambda c: _save(c, jobs, results, int(time.time()), bulk=True))["repaired"]


async def _gaia(store, client, live, now):
    state = store.get_state("gaia_async_pause", {})
    if now < state.get("until", 0):
        return [_defer("GAIA_DR3", "cooldown") for _ in live], dict(state="cooldown", repaired=0)
    # Keep live positions first. A crowded cone or malformed reply must not
    # hold the same older positions at the head of every subsequent request.
    limit = min(40, max(1, int(state.get("retry_limit", 40))))
    jobs = _due(store, "GAIA_DR3", min(limit, 40 - len(live)))
    coords = live + [_coords(j) for j in jobs]
    if not coords:
        return [], dict(state="idle", repaired=0)
    rows = await query_gaia_async(client, coords, timeout_s=38)
    if len(rows) != len(coords) or any(r.get("status") != "ok" or r.get("catalog") != "GAIA_DR3"
                                       or not isinstance(r.get("matched"), bool) for r in rows):
        reason = rows[0].get("raw", {}).get("reason", "unavailable") if rows else "unavailable"
        streak = min(5, state.get("streak", 0) + 1)
        finished = max(now, int(time.time()))
        rotated = 0
        if jobs:
            rotated = store._exec_write(lambda c: _save(c, jobs, {}, finished, bulk=True))["failed"]
            limit = max(1, len(jobs) // 2)
        store.set_state("gaia_async_pause", dict(streak=streak, until=finished + 45 * 2**(streak - 1),
                                                 retry_limit=limit))
        return [_defer("GAIA_DR3", reason) for _ in live], dict(state=reason, repaired=0, rotated=rotated)
    store.set_state("gaia_async_pause", {"retry_limit": limit * 2} if limit < 20 else {})
    repaired = _apply(store, jobs, rows[len(live):])
    return rows[:len(live)], dict(state="completed", repaired=repaired, live=len(live))


def _simbad_targets(store, targets):
    # Resolve the private job against the current queue, including any
    # independent repairs since submission. Discard moved or updated alerts.
    ids = [t[0] for t in targets]
    sql = _SELECT + " AND q.oid IN (" + ",".join("?" for _ in ids) + ")"
    rows = store._exec_read(lambda c: c.execute(sql, ("SIMBAD", *ids)).fetchall())
    by_target = {(j["oid"], *_coords(j), j["latest_mjd"]): j for j in rows if _current(j)}
    return [(i, by_target[tuple(t)]) for i, t in enumerate(targets) if tuple(t) in by_target]


def _simbad_backoff(store, jobs, now, size):
    # A dense field, bad query or expired job must not monopolize the queue.
    # A failed submission can also be service-wide, so pause the provider.
    counts = store._exec_write(lambda c: _save(c, jobs, {}, now, bulk=True))
    next_size = max(10, size // 2)
    store.set_state(_SIM_JOB, {"until": now + 300, "size": next_size})
    return counts["failed"]


async def _simbad(store, client, live, now):
    state = store.get_state(_SIM_JOB, {})
    job = state.get("id")
    size = min(80, max(10, int(state.get("size", 80))))
    outcome, repaired, rotated = "idle", 0, 0
    if job:
        targets = state["targets"]
        pts = [(x, y) for _, x, y, _ in targets]
        if now - state["created"] >= 1800:
            outcome, answers = "expired", []
        else:
            outcome, answers = await poll_simbad(client, job, pts)
        if outcome != "pending":
            current = _simbad_targets(store, targets)
            jobs = [j for _, j in current]
            if outcome == "completed" and len(answers) == len(targets):
                repaired = _apply(store, jobs, [answers[i] for i, _ in current])
                store.set_state(_SIM_JOB, {"size": size * 2} if size < 40 else {})
            else:
                if outcome == "completed":
                    outcome = "failed"
                rotated = _simbad_backoff(store, jobs, now, size)
            await delete_simbad(client, job)
    elif now < state.get("until", 0):
        outcome = "cooldown"
    else:
        jobs = _due(store, "SIMBAD", size)
        if jobs:
            targets = [(j["oid"], *_coords(j), j["latest_mjd"]) for j in jobs]
            job = await submit_simbad(client, [_coords(j) for j in jobs])
            if job:
                store.set_state(_SIM_JOB, dict(id=job, created=now, targets=targets, size=size))
                outcome = "submitted"
            else:
                rotated = _simbad_backoff(store, jobs, now, size)
                outcome = "failed"
    return [_defer("SIMBAD", "queued") for _ in live], dict(
        state=outcome, repaired=repaired, rotated=rotated, batch_limit=size)


def _center(ra, dec):
    # Each 2° square and its 5 arcsec margin fit within a 1.5° cone.
    return int(ra % 360 // 2) * 2 + 1, min(89, int(dec // 2) * 2 + 1)


async def _vsx(store, matcher, client, live, now):
    # Leave a second to return completed rows before the outer deadline.
    deadline = time.monotonic() + _VSX_BUDGET - 1.0
    # Cache a small number of fields. A mirror miss cannot disprove a VSX match.
    index = store.get_state(_VSX_CACHE, {})
    jobs = _due(store, "VSX", 180, archive=True)
    fields = Counter(_center(*p) for p in live + [_coords(j) for j in jobs])
    tiles = {}
    outcome = "idle"
    for (x, y), _ in fields.most_common():
        key = f"vsx_{x}_{y}"
        if now < index.get(key, 0):
            tile = store.get_state(key)
            if tile:
                tiles[x, y] = tile
                if outcome == "idle":
                    outcome = "cached"
            continue
        if outcome in ("updated", "unavailable"):
            continue
        tile = await fetch_tile(client, x, y)
        outcome = "updated" if tile else "unavailable"
        if tile:
            tiles[x, y] = tile
            store.set_state(key, tile)
        else:
            # A failed refresh uses the same index for its cooldown. Remove
            # any expired tile so that pause cannot make it look fresh.
            store._exec_write(lambda c: c.execute("DELETE FROM lsst_state WHERE key=?", (key,)))
        index[key] = now + (86400 if tile else 1800)
        if len(index) > 64:
            old = min(index, key=index.get)
            index.pop(old)
            store._exec_write(lambda c: c.execute("DELETE FROM lsst_state WHERE key=?", (old,)))
        store.set_state(_VSX_CACHE, index)

    def lookup(p):
        return match_tile(tiles.get(_center(*p)), *p)

    positive = [(j, result) for j in jobs if (result := lookup(_coords(j)))]
    repaired = _apply(store, [j for j, _ in positive], [result for _, result in positive])
    # Archive-only deadlines. An unavailable field should be retried after
    # its pause. A field not yet fetched goes to the back of the short queue.
    if jobs:
        def archive_deadline(j):
            x, y = _center(*_coords(j))
            if (x, y) in tiles:
                return index.get(f"vsx_{x}_{y}", now + 86400)
            return max(now + 60, index.get(f"vsx_{x}_{y}", 0))
        store._exec_write(lambda c: c.executemany("""
            UPDATE lsst_catalog_retry SET archive_due=?
            WHERE oid=? AND catalog='VSX' AND archive_due=? AND via_antares=0
            AND EXISTS (SELECT 1 FROM lsst_alerts a WHERE a.dia_object_id=lsst_catalog_retry.oid
                        AND a.ra_deg=? AND a.dec_deg=? AND a.latest_mjd=? AND a.enriched_mjd=?)""",
            [(archive_deadline(j), j["oid"], j["archive_due"], *_coords(j),
              j["latest_mjd"], j["enriched_mjd"]) for j in jobs]))
    rows = [lookup(p) for p in live]
    # Probe direct VSX on a missing target, pausing after the first outage.
    retry = store.get_state("vsx_direct_after", 0)
    direct_ok = False
    for i, p in enumerate(live):
        if rows[i] or now < retry:
            continue
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            row = await asyncio.wait_for(matcher.query_vsx(client, *p), timeout=remaining)
        except asyncio.TimeoutError:
            # Only this cycle's allowance ran out. Keep earlier verified
            # responses and do not label the whole provider unavailable.
            break
        if row["status"] != "ok":
            retry = now + 900
            store.set_state("vsx_direct_after", retry)
            break
        direct_ok = True
        rows[i] = row
    return [m or _defer("VSX", "unavailable") for m in rows], dict(
        state=outcome, repaired=repaired, direct_ok=direct_ok, direct_ready=now >= retry)


async def scheduled_catalogs(store, matcher, coords):
    now = int(time.time())
    names = ("SIMBAD", "VSX", "GAIA_DR3")
    async with httpx.AsyncClient(headers={"User-Agent": "BinML-Roman-Broker/1.0 (https://roman.bramhaand.com)"}) as client:
        columns = await asyncio.gather(
            _simbad(store, client, coords, now),
            asyncio.wait_for(_vsx(store, matcher, client, coords, now), timeout=_VSX_BUDGET),
            _gaia(store, client, coords, now),
            return_exceptions=True,
        )
    stats, rows = {}, []
    for name, column in zip(names, columns):
        if isinstance(column, Exception):
            LOG.warning("Scheduled %s lookup failed (%s)", name, type(column).__name__)
            column = ([_defer(name, "failed") for _ in coords], dict(state="failed", repaired=0))
        matches, stats[name] = column
        rows.append(matches)
    return [(list(row), summarize_xmatch(list(row))) for row in zip(*rows)], stats
