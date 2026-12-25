"""Durable, per-catalog retries inside the standalone worker's idle interval.

The model has already seen the previous feature vector. Only the missing
catalog result can change here. Never feed a refined probability vector back
to the model. SQLite transactions do not span network calls.
"""
from __future__ import annotations

import asyncio
from collections import defaultdict
import json
import logging
import time

import httpx

from .catalogs import capture_failure, summarize_xmatch
from .db import utc_now_iso

LOG = logging.getLogger(__name__)
SOURCES = ("GAIA_DR3", "VSX", "SIMBAD")
ALTERNATIVES = {"GAIA_DR3": "gaia_dr3_gaia_source", "VSX": "vsx"}
INDEX_KEY = "catalog_retry_scan_v1"
SCAN_SIZE = 500
_TRACKING = "catalog_retry_counts_v1"


def init_retries(con):
    con.executescript("""
        CREATE TABLE IF NOT EXISTS lsst_catalog_retry (
            oid TEXT NOT NULL, catalog TEXT NOT NULL,
            via_antares INTEGER NOT NULL, due INTEGER NOT NULL, failures INTEGER NOT NULL DEFAULT 0,
            archive_due INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (oid, catalog)
        );
        CREATE INDEX IF NOT EXISTS idx_catalog_due
            ON lsst_catalog_retry(via_antares, catalog, due);
        CREATE TRIGGER IF NOT EXISTS clear_stale_catalog_retries
        AFTER UPDATE OF latest_mjd, ra_deg, dec_deg, enriched_mjd, enrich_json ON lsst_alerts
        WHEN OLD.latest_mjd IS NOT NEW.latest_mjd OR OLD.enriched_mjd IS NOT NEW.enriched_mjd
          OR OLD.ra_deg IS NOT NEW.ra_deg OR OLD.dec_deg IS NOT NEW.dec_deg
          OR NEW.enrich_json IS NULL
        BEGIN DELETE FROM lsst_catalog_retry WHERE oid=OLD.dia_object_id; END;
        CREATE TRIGGER IF NOT EXISTS clear_removed_catalog_retries
        AFTER DELETE ON lsst_alerts
        BEGIN DELETE FROM lsst_catalog_retry WHERE oid=OLD.dia_object_id; END;
    """)
    # Before v2.38 a completed archive search could also block direct VSX
    # checks for a day. Preserve its archive deadline and real error backoff.
    con.execute("BEGIN IMMEDIATE")
    if "archive_due" not in {r[1] for r in con.execute("PRAGMA table_info(lsst_catalog_retry)")}:
        con.execute("ALTER TABLE lsst_catalog_retry ADD COLUMN archive_due INTEGER NOT NULL DEFAULT 0")
        con.execute("""UPDATE lsst_catalog_retry SET archive_due=due,
                      due=CASE WHEN failures=0 THEN MIN(due, ?) ELSE due END
                      WHERE catalog='VSX' AND via_antares=0""", (int(time.time()) + 300,))
    con.execute("""CREATE INDEX IF NOT EXISTS idx_catalog_archive_due
                   ON lsst_catalog_retry(via_antares, catalog, archive_due)""")
    if not con.execute("SELECT 1 FROM lsst_state WHERE key=?", (_TRACKING,)).fetchone():
        initial = dict(con.execute("SELECT catalog,COUNT(*) FROM lsst_catalog_retry GROUP BY catalog"))
        previous = con.execute("SELECT value FROM lsst_state WHERE key='catalog_retries'").fetchone()
        total = json.loads(previous[0]).get("repaired_total", 0) if previous else 0
        baseline = dict(started=utc_now_iso(), queued=initial, repaired_total=total)
        con.execute("INSERT INTO lsst_state(key,value) VALUES(?,?)", (_TRACKING, json.dumps(baseline)))


def _count(con, name, event):
    # Commit each event with its queue change. A restart between a bulk
    # repair and the idle status update must not lose or replay that repair.
    con.execute("""INSERT INTO lsst_state(key,value) VALUES(?, '1')
                   ON CONFLICT(key) DO UPDATE SET value=value+1""",
                (f"{_TRACKING}_{name}_{event}",))


def _progress(con, now, indexing, counts):
    con.execute("BEGIN IMMEDIATE")
    records = dict(con.execute("SELECT key,value FROM lsst_state WHERE key GLOB ?", (_TRACKING + "*",)))
    baseline = json.loads(records[_TRACKING])
    previous = con.execute("SELECT value FROM lsst_state WHERE key='catalog_retries'").fetchone()
    prior = json.loads(previous[0]).get("by_catalog", {}) if previous else {}
    # This measures individual deadlines. A provider pause can still defer
    # a due job. Stale jobs and manual refreshes also affect the net change.
    pending = {name: (total, due) for name, total, due in con.execute("""
        SELECT catalog,COUNT(*),SUM(due<=?) FROM lsst_catalog_retry GROUP BY catalog
    """, (now,))}
    by_catalog = {}
    for name in SOURCES:
        queued, due = pending.get(name, (0, 0))
        detail = dict(queued=queued, due=due, net_change=queued - baseline["queued"].get(name, 0))
        for event in ("added", "repaired"):
            value = int(records.get(f"{_TRACKING}_{name}_{event}", 0))
            detail[event] = value
            detail[event + "_last"] = value - prior.get(name, {}).get(event, 0)
        by_catalog[name] = detail
    status = dict(indexing=indexing, queued={k: v["queued"] for k, v in by_catalog.items()},
                  last=counts, tracking_since_utc=baseline["started"], by_catalog=by_catalog,
                  repaired_total=baseline["repaired_total"] + sum(v["repaired"] for v in by_catalog.values()))
    con.execute("INSERT OR REPLACE INTO lsst_state(key,value) VALUES('catalog_retries',?)",
                (json.dumps(status),))
    return status


def queue_missing(con, oid, payload, *, legacy=False):
    if not isinstance(payload, dict) or payload.get("ra_deg") is None or payload.get("dec_deg") is None:
        if not legacy:
            con.execute("DELETE FROM lsst_catalog_retry WHERE oid=?", (oid,))
        return
    missing = {m.get("catalog") for m in payload.get("matches") or []
               if isinstance(m, dict) and m.get("status") == "error"}
    # Some legacy ANTARES records identify a counterpart but lack its coordinates.
    # Re-fetch those only once to verify them before trying a direct provider.
    candidates = {a.get("catalog") for a in payload.get("antares_catalogs") or []
                  if isinstance(a, dict) and not a.get("separation_source")}
    due = int(time.time()) + (0 if legacy else 300)
    for name in SOURCES:
        if name in missing:
            via = name in ALTERNATIVES and ALTERNATIVES[name] in candidates
            inserted = con.execute("""INSERT OR IGNORE INTO lsst_catalog_retry
                                   (oid,catalog,via_antares,due,archive_due) VALUES(?,?,?,?,?)""",
                                   (oid, name, int(via), due, due))
            if inserted.rowcount:
                _count(con, name, "added")
        elif not legacy:
            # A repeated error for the same observation retains its retry
            # deadline. The stale-alert trigger handles changes of epoch.
            con.execute("DELETE FROM lsst_catalog_retry WHERE oid=? AND catalog=?", (oid, name))


def _current(row):
    if row["latest_mjd"] is None or row["latest_mjd"] != row["enriched_mjd"]:
        return None
    try:
        p = json.loads(row["enrich_json"])
    except (TypeError, ValueError):
        return None
    if (isinstance(p, dict) and str(p.get("dia_object_id")) == row["dia_object_id"]
            and row["ra_deg"] is not None and 0 <= row["ra_deg"] <= 360
            and row["dec_deg"] is not None and -90 <= row["dec_deg"] <= 90
            and p.get("ra_deg") == row["ra_deg"] and p.get("dec_deg") == row["dec_deg"]):
        return p
    return None


def _seed(con):
    """Scan older data once, in bounded chunks, including after a restart."""
    row = con.execute("SELECT value FROM lsst_state WHERE key=?", (INDEX_KEY,)).fetchone()
    after = int(row[0]) if row else 0
    if after < 0:
        return False
    con.execute("BEGIN IMMEDIATE")
    rows = con.execute("""
        SELECT rowid AS seq, dia_object_id, latest_mjd, enriched_mjd, ra_deg, dec_deg, enrich_json
        FROM lsst_alerts WHERE rowid > ? AND enrich_json IS NOT NULL ORDER BY rowid LIMIT ?
    """, (after, SCAN_SIZE)).fetchall()
    for r in rows:
        payload = _current(r)
        if payload:
            queue_missing(con, r["dia_object_id"], payload, legacy=True)
    unfinished = len(rows) == SCAN_SIZE
    con.execute("INSERT OR REPLACE INTO lsst_state(key,value) VALUES(?,?)",
                (INDEX_KEY, str(rows[-1]["seq"] if unfinished else -1)))
    return unfinished


def _select(con, state, stage, now):
    jobs = []
    def due(name, via, limit):
        return con.execute("""
            SELECT q.oid, q.catalog, q.failures, q.via_antares,
                   a.dia_object_id, a.ra_deg, a.dec_deg, a.latest_mjd, a.enriched_mjd,
                   a.fink_main_label, a.enrich_json
            FROM lsst_catalog_retry q JOIN lsst_alerts a ON a.dia_object_id=q.oid
            WHERE q.via_antares=? AND q.catalog=? AND q.due<=?
            ORDER BY q.due LIMIT ?
        """, (via, name, now, limit)).fetchall()

    # At most two additional ANTARES loci and one direct provider per idle period.
    alternates = [due(name, 1, 2) for name in ALTERNATIVES]
    for i in range(2):
        jobs.extend(rows[i] for rows in alternates if len(rows) > i)
    jobs = jobs[:2]
    if stage.get("catalog_jobs"):
        # With no new live alerts the queued lookup itself probes the direct
        # service. An archived field does not determine direct availability.
        vsx = stage["catalog_jobs"].get("VSX", {})
        if (vsx.get("direct_ready", vsx.get("direct_ok"))
                and now >= state.get("resume_at", {}).get("VSX", 0)):
            jobs.extend(due("VSX", 0, 1))
        return jobs
    offset = state.get("next_provider", 0)
    unavailable = stage.get("catalog_unavailable") or {}
    checked = stage.get("checked", 0)
    for i in range(len(SOURCES)):
        idx = (offset + i) % len(SOURCES)
        name = SOURCES[idx]
        if checked and unavailable.get(name, 0) >= checked:
            continue  # regular ingestion will probe again
        if state.get("resume_at", {}).get(name, 0) > now:
            continue
        # Alternate a failed grouped query with a single-target probe.
        group = name == "GAIA_DR3" and not state.get("single_gaia")
        direct = due(name, 0, 10 if group else 1)
        if direct:
            jobs.extend(direct)
            state["next_provider"] = (idx + 1) % len(SOURCES)
            break
    return jobs


async def _lookup(matcher, jobs, budget_s):
    from .lsst_enrichment import fetch_antares_catalog_matches_async, resolve_antares_locus_id
    from .gaia_batch import query_gaia_batch

    done = {}
    loci = defaultdict(list)
    direct = []
    for j in jobs:
        if j["via_antares"]:
            loci[j["oid"]].append(j)
        else:
            direct.append(j)

    async def verify(group):
        j = group[0]
        items = await fetch_antares_catalog_matches_async(
            resolve_antares_locus_id(dict(j)), coords=(j["ra_deg"], j["dec_deg"]))
        for item in items:
            alt = item.get("_alternative")
            if alt and any(alt["catalog"] == r["catalog"] for r in group):
                done[j["oid"], alt["catalog"]] = dict(alt, provider="ANTARES", direct_status="error")

    async def request():
        name = direct[0]["catalog"]
        coords = [(j["ra_deg"], j["dec_deg"]) for j in direct]
        async with httpx.AsyncClient(headers={"User-Agent": "BinML-Roman-Broker/1.0 (https://roman.bramhaand.com)"}) as cli:
            if len(coords) > 1:
                results = await query_gaia_batch(cli, coords)
            else:
                method = {"SIMBAD": matcher.query_simbad, "VSX": matcher.query_vsx,
                          "GAIA_DR3": matcher.query_gaia_dr3}[name]
                results = [await method(cli, *coords[0])]
            if len(results) == len(direct):
                for job, result in zip(direct, results):
                    if result.get("catalog") == name and result.get("status") == "ok":
                        done[job["oid"], name] = result

    coros = [verify(group) for group in loci.values()]
    if direct:
        coros.append(request())
    try:
        completed = await asyncio.wait_for(asyncio.gather(*coros, return_exceptions=True), budget_s)
        for result in completed:
            if isinstance(result, Exception):
                LOG.warning("Catalog retry unavailable (%s)", type(result).__name__)
    except asyncio.TimeoutError:
        pass  # retain any other providers that already finished
    return done


def _independent_update(before, after, pending):
    """Permit only another successful post-score lookup on this exact alert."""
    if not before or not after:
        return False
    def prediction(p):
        return {k: v for k, v in p.items() if k not in ("summary", "matches")}
    a, b = before.get("matches"), after.get("matches")
    if (prediction(before) != prediction(after) or not isinstance(a, list)
            or not isinstance(b, list) or len(a) != len(b)):
        return False
    repaired = False
    for old, new in zip(a, b):
        if old == new:
            continue
        if (not isinstance(old, dict) or not isinstance(new, dict)
                or old.get("catalog") != new.get("catalog") or old.get("catalog") in pending
                or old.get("status") != "error" or new.get("status") != "ok"
                or new.get("post_score") is not True):
            return False
        repaired = True
    return repaired


def _save(con, jobs, results, now, *, bulk=False):
    # A single worker owns scheduling. The web service may replace an alert
    # during I/O. Verify the complete original snapshot under the write lock.
    from .lsst_enrichment import _extract_catalog_meta

    counts = dict(attempted=len(jobs), repaired=0, failed=0, stale=0)
    groups = defaultdict(list)
    for j in jobs:
        groups[j["oid"]].append(j)
    if jobs:
        con.execute("BEGIN IMMEDIATE")
    for oid, group in groups.items():
        first = group[0]
        # Other providers can finish while this bulk request is in flight.
        # Re-read under the same transaction and merge only independent edits
        # to the other catalog rows. An idle retry still requires an exact CAS.
        exists = con.execute("""
            SELECT enrich_json FROM lsst_alerts WHERE dia_object_id=?
            AND ra_deg IS ? AND dec_deg IS ? AND latest_mjd IS ? AND enriched_mjd IS ?
            AND fink_main_label IS ?
        """, (oid, first["ra_deg"], first["dec_deg"],
              first["latest_mjd"], first["enriched_mjd"], first["fink_main_label"])).fetchone()
        if not exists:
            counts["stale"] += len(group)
            continue
        payload = _current(first)
        if exists[0] != first["enrich_json"]:
            other = _current(dict(first, enrich_json=exists[0])) if bulk else None
            if not _independent_update(payload, other, {j["catalog"] for j in group}):
                counts["stale"] += len(group)
                continue
            payload = other
        changed = []
        for j in group:
            name = j["catalog"]
            target = next((m for m in (payload or {}).get("matches") or []
                           if isinstance(m, dict) and m.get("catalog") == name and m.get("status") == "error"), None)
            value = results.get((oid, name))
            if target is None:
                counts["stale"] += 1
            elif (value and value.get("status") == "ok" and value.get("catalog") == name
                  and isinstance(value.get("matched"), bool)):
                target.clear()
                target.update(value, post_score=True, checked_utc=utc_now_iso())
                changed.append(target)
                counts["repaired"] += 1
                _count(con, name, "repaired")
            else:
                # Fall through to the direct provider after one legacy check.
                delay = min(86400, 300 * 2 ** min(9, j["failures"]))
                con.execute("""UPDATE lsst_catalog_retry SET via_antares=0, failures=failures+1,
                               due=? WHERE oid=? AND catalog=?""", (now + delay, oid, name))
                counts["failed"] += 1
                continue
            con.execute("DELETE FROM lsst_catalog_retry WHERE oid=? AND catalog=?", (oid, name))
        if changed:
            payload["summary"] = summarize_xmatch(payload["matches"])
            meta = _extract_catalog_meta(changed, [])
            con.execute("""UPDATE lsst_alerts SET enrich_json=?, updated_at=?,
                           simbad_otype=COALESCE(?,simbad_otype), vsx_type=COALESCE(?,vsx_type),
                           gaia_name=COALESCE(?,gaia_name) WHERE dia_object_id=?""",
                        (json.dumps(payload, separators=(",", ":"), allow_nan=False), utc_now_iso(),
                         meta.get("simbad_otype"), meta.get("vsx_type"), meta.get("gaia_name"), oid))
    return counts


def pause_vsx(store, now, issue):
    """Share the direct AAVSO pause across scheduled and idle requests."""
    until = max(store.get_state("vsx_direct_after", 0), now + max(900, issue.get("delay", 0)))
    store.set_state("vsx_direct_after", until)
    store.set_state("vsx_direct_reason", issue.get("reason", "invalid_response"))
    return until


def retry_during_idle(store, matcher, stage, stop, budget_s=12):
    """Run once after a completed live cycle. Never overlap live catalog traffic."""
    started = time.monotonic()
    now = int(time.time())
    state = store.get_state("catalog_retry_scheduler", {})
    # Release the write lock every 500 rows, including during initial recovery.
    while True:
        indexing = store._exec_write(_seed)
        if not indexing or stop.is_set() or time.monotonic() - started >= min(2, budget_s / 3):
            break
    resume = state.setdefault("resume_at", {})
    resume["VSX"] = max(resume.get("VSX", 0), store.get_state("vsx_direct_after", 0))
    jobs = store._exec_read(lambda con: _select(con, state, stage, now))
    valid = [j for j in jobs if _current(j)]
    remaining = budget_s - (time.monotonic() - started)
    if stop.is_set() or remaining <= 0:
        return
    with capture_failure() as issue:
        results = asyncio.run(_lookup(matcher, valid, remaining)) if valid else {}
    if stop.is_set():
        return
    counts = store._exec_write(lambda con: _save(con, jobs, results, now))
    # One direct provider per pass. Recovery from another locus through
    # ANTARES tells us nothing about availability of the direct endpoint.
    direct = [(j["oid"], j["catalog"]) for j in valid if not j["via_antares"]]
    if direct:
        name = direct[0][1]
        success = any(key in results for key in direct)
        resume[name] = now + (0 if success else 300)
        if name == "VSX" and not success:
            resume[name] = pause_vsx(store, int(time.time()), issue)
        if name == "GAIA_DR3":
            state["single_gaia"] = not success and len(direct) > 1
    store.set_state("catalog_retry_scheduler", state)
    counts.update(elapsed_seconds=round(time.monotonic() - started, 2), finished_utc=utc_now_iso())
    status = store._exec_write(lambda con: _progress(con, int(time.time()), indexing, counts))
    LOG.info("Catalog repairs %s", counts)
    return status
