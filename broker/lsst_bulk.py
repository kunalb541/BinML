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
_SELECT = """SELECT q.oid, q.catalog, q.failures, q.via_antares,
                    a.dia_object_id, a.ra_deg, a.dec_deg, a.latest_mjd, a.enriched_mjd,
                    a.fink_main_label, a.enrich_json
             FROM lsst_catalog_retry q JOIN lsst_alerts a ON a.dia_object_id=q.oid
             WHERE q.catalog=? """


def _due(store, catalog, limit):
    rows = store._exec_read(lambda c: c.execute(
        _SELECT + " AND q.via_antares=0 AND q.due<=? ORDER BY q.due LIMIT ?",
        (catalog, int(time.time()), limit)).fetchall())
    return [j for j in rows if _current(j)]


def _coords(j):
    return j["ra_deg"], j["dec_deg"]


def _defer(name, reason):
    return dict(catalog=name, matched=False, status="error",
                raw=dict(deferred=True, reason=reason, error="Catalog lookup incomplete"))


def _apply(store, jobs, answers):
    if not jobs or len(answers) != len(jobs):
        return 0
    results = {(j["oid"], j["catalog"]): r for j, r in zip(jobs, answers)}
    return store._exec_write(lambda c: _save(c, jobs, results, int(time.time())))["repaired"]


async def _gaia(store, client, live, now):
    state = store.get_state("gaia_async_pause", {})
    if now < state.get("until", 0):
        return [_defer("GAIA_DR3", "cooldown") for _ in live], dict(state="cooldown", repaired=0)
    jobs = _due(store, "GAIA_DR3", 40 - len(live))
    coords = live + [_coords(j) for j in jobs]
    if not coords:
        return [], dict(state="idle", repaired=0)
    rows = await query_gaia_async(client, coords, timeout_s=38)
    if len(rows) != len(coords) or any(r["status"] != "ok" for r in rows):
        reason = rows[0].get("raw", {}).get("reason", "unavailable") if rows else "unavailable"
        streak = min(5, state.get("streak", 0) + 1)
        store.set_state("gaia_async_pause", dict(streak=streak, until=now + 45 * 2**(streak - 1)))
        return [_defer("GAIA_DR3", reason) for _ in live], dict(state=reason, repaired=0)
    store.set_state("gaia_async_pause", {})
    repaired = _apply(store, jobs, rows[len(live):])
    return rows[:len(live)], dict(state="completed", repaired=repaired, live=len(live))


async def _simbad(store, client, live, now):
    # This service can take minutes. Keep its private job handle across cycles.
    state = store.get_state(_SIM_JOB, {})
    job = state.get("id")
    outcome, repaired = "idle", 0
    if job:
        targets = state["targets"]
        pts = [(x, y) for _, x, y, _ in targets]
        if now - state["created"] >= 1800:
            outcome, answers = "failed", []
        else:
            outcome, answers = await poll_simbad(client, job, pts)
        if outcome == "completed":
            # Other catalogs may have changed during this job. Read current
            # snapshots and apply only where this exact epoch still needs SIMBAD.
            by_target = {tuple(t): r for t, r in zip(targets, answers)}
            ids = [t[0] for t in targets]
            sql = _SELECT + " AND q.oid IN (" + ",".join("?" for _ in ids) + ")"
            queued = store._exec_read(lambda c: c.execute(sql, ("SIMBAD", *ids)).fetchall())
            work, data = [], []
            for j in queued:
                key = (j["oid"], *_coords(j), j["latest_mjd"])
                if key in by_target and _current(j):
                    work.append(j)
                    data.append(by_target[key])
            repaired = _apply(store, work, data)
        if outcome != "pending":
            store.set_state(_SIM_JOB, {} if outcome == "completed" else {"until": now + 300})
            await delete_simbad(client, job)
    elif now < state.get("until", 0):
        outcome = "cooldown"
    else:
        jobs = _due(store, "SIMBAD", 80)
        if jobs:
            targets = [(j["oid"], *_coords(j), j["latest_mjd"]) for j in jobs]
            job = await submit_simbad(client, [_coords(j) for j in jobs])
            if job:
                store.set_state(_SIM_JOB, dict(id=job, created=now, targets=targets))
                outcome = "submitted"
            else:
                store.set_state(_SIM_JOB, {"until": now + 300})
                outcome = "failed"
    return [_defer("SIMBAD", "queued") for _ in live], dict(state=outcome, repaired=repaired)


def _center(ra, dec):
    # Each 2° square and its 5 arcsec margin fit within a 1.5° cone.
    return int(ra % 360 // 2) * 2 + 1, min(89, int(dec // 2) * 2 + 1)


async def _vsx(store, matcher, client, live, now):
    # Cache a small number of fields. A mirror miss cannot disprove a VSX match.
    index = store.get_state(_VSX_CACHE, {})
    jobs = _due(store, "VSX", 180)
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
    # Advance past already checked archive regions without claiming a
    # negative result. A direct VSX outage must not starve other fields.
    if jobs:
        store._exec_write(lambda c: c.executemany(
            "UPDATE lsst_catalog_retry SET due=? WHERE oid=? AND catalog='VSX' AND due<=?",
            [(now + (86400 if _center(*_coords(j)) in tiles else 900), j["oid"], now) for j in jobs]))
    rows = [lookup(p) for p in live]
    # Probe direct VSX on a missing target, pausing after the first outage.
    retry = store.get_state("vsx_direct_after", 0)
    direct_ok = False
    for i, p in enumerate(live):
        if rows[i] or now < retry:
            continue
        row = await matcher.query_vsx(client, *p)
        if row["status"] != "ok":
            store.set_state("vsx_direct_after", now + 900)
            break
        direct_ok = True
        rows[i] = row
    return [m or _defer("VSX", "unavailable") for m in rows], dict(state=outcome, repaired=repaired, direct_ok=direct_ok)


async def scheduled_catalogs(store, matcher, coords):
    now = int(time.time())
    names = ("SIMBAD", "VSX", "GAIA_DR3")
    async with httpx.AsyncClient(headers={"User-Agent": "BinML-Roman-Broker/1.0 (https://roman.bramhaand.com)"}) as client:
        columns = await asyncio.gather(
            _simbad(store, client, coords, now),
            asyncio.wait_for(_vsx(store, matcher, client, coords, now), timeout=26),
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
