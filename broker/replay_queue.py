"""Durable, single-consumer work queue for Rubin classification replay.

The queue and derived data live outside the scientific store. Only the existing
ingestion worker writes that store. The web service runs one local consumer.
"""
from __future__ import annotations

import asyncio
from contextlib import closing
import hashlib
import heapq
import json
import logging
import os
from pathlib import Path
import shutil
import sqlite3
import threading
import time

log = logging.getLogger(__name__)
_COLUMNS = """rowid, dia_object_id, lc_blob, ra_deg, dec_deg, hostgal_photoz,
              hostgal_photoz_err, n_valid_obs, n_dia_sources, fink_main_label"""
_RESERVE = 2 * 1024**3
# The host earns burst credit only below about 20% of its two CPUs, and ingestion needs most of that.
_SHARE = 0.10
_MAX_REST = 300


def cpu_share():
    """Largest part of one CPU that background replay may use, from BINML_REPLAY_CPU_SHARE."""
    try:
        value = float(os.environ.get("BINML_REPLAY_CPU_SHARE", _SHARE))
    except ValueError:
        value = _SHARE
    return min(max(value, 0.01), 1.0) if value == value else _SHARE


def clocks():
    return time.monotonic(), time.process_time()


def rest(before, share):
    """Seconds to wait after a slice of work. Process time counts every thread, so replay also yields to visitors."""
    work = max(b - a for a, b in zip(before, clocks()))
    return min(_MAX_REST, max(0.0, work) * (1 / share - 1))


def snapshot(store, oid):
    """One SQLite read keeps photometry and the associated metadata together."""
    return store._exec_read(lambda db: db.execute(
        f"SELECT {_COLUMNS} FROM lsst_alerts WHERE dia_object_id=?", (oid,)).fetchone())


def _source(row, model):
    # updated_at and latest_mjd both miss some same-night repairs. Catalog
    # enrichment, by itself, must not enqueue the same observations again.
    meta = [model, row["dia_object_id"], row["ra_deg"], row["dec_deg"],
            row["hostgal_photoz"], row["hostgal_photoz_err"]]
    digest = hashlib.sha256(json.dumps(meta, separators=(",", ":")).encode())
    digest.update(row["lc_blob"] or b"")
    return digest.digest()


def _lane(row):
    n = max(row["n_valid_obs"], row["n_dia_sources"])
    return 0 if n <= 3 else 1 if n <= 120 else 2


class ReplayQueue:
    def __init__(self, directory, model):
        self.directory = Path(directory) / "rubin-replay-v2"
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.model = model
        self._largest = ()
        self._high_water = None
        self._generation = None
        self.lock = threading.RLock()
        self.db = sqlite3.connect(self.directory / "plots.sqlite", check_same_thread=False, timeout=5)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            PRAGMA synchronous=NORMAL;
            PRAGMA busy_timeout=5000;
            PRAGMA cache_size=-4096;
            CREATE TABLE IF NOT EXISTS jobs (
                oid TEXT PRIMARY KEY, source BLOB NOT NULL, lane INTEGER NOT NULL,
                queued REAL NOT NULL, urgent INTEGER DEFAULT 0, seen INTEGER NOT NULL,
                state TEXT NOT NULL DEFAULT 'pending', due REAL DEFAULT 0, attempts INTEGER DEFAULT 0,
                page INTEGER DEFAULT 0, revision TEXT, epochs INTEGER DEFAULT 0);
            CREATE INDEX IF NOT EXISTS pending ON jobs(lane,queued)
                WHERE state IN ('pending','retry');
            CREATE INDEX IF NOT EXISTS expedited ON jobs(lane,urgent DESC,queued)
                WHERE state IN ('pending','retry');
            CREATE TABLE IF NOT EXISTS parts (
                oid TEXT, page INTEGER, data BLOB NOT NULL, PRIMARY KEY(oid,page));
            CREATE TABLE IF NOT EXISTS plots (
                oid TEXT PRIMARY KEY, model TEXT, revision TEXT, data BLOB NOT NULL);
            CREATE INDEX IF NOT EXISTS plot_inputs ON plots(oid,model,revision);
            CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY CHECK(id=1), generation INTEGER, finished REAL);
            INSERT OR IGNORE INTO scans VALUES(1,0,NULL);
        """)

    def close(self):
        with self.lock:
            self.db.close()

    def _discover(self, rows, generation, new):
        now = time.time()
        entries = [(r["dia_object_id"], _source(r, self.model), _lane(r), now, new, generation)
                   for r in rows]
        with self.lock, self.db:
            self.db.executemany("""
                INSERT INTO jobs(oid,source,lane,queued,urgent,seen) VALUES(?,?,?,?,?,?)
                ON CONFLICT(oid) DO UPDATE SET
                  source=excluded.source, lane=excluded.lane,
                  queued=CASE WHEN jobs.state IN ('pending','retry') THEN jobs.queued ELSE excluded.queued END,
                  urgent=1, seen=excluded.seen, state='pending', due=0, attempts=0,
                  page=0, revision=NULL, epochs=0
                WHERE jobs.source <> excluded.source""", entries)
            self.db.executemany("UPDATE jobs SET seen=? WHERE oid=? AND seen<>?",
                                ((generation, e[0], generation) for e in entries))

    async def scan(self, store):
        # Capture a high-water mark. Continuous arrivals cannot extend a scan
        # indefinitely. Each bounded read releases the live WAL snapshot.
        with self.lock, self.db:
            self.db.execute("UPDATE scans SET generation=generation+1")
            generation, last = self.db.execute("SELECT generation,finished FROM scans").fetchone()
        hi = await asyncio.to_thread(store._exec_read, lambda db: db.execute(
            "SELECT max(rowid) FROM lsst_alerts").fetchone()[0])
        largest = []
        cursor, share = None, cpu_share()
        while hi is not None and cursor != hi:
            def batch(db):
                if cursor is None:
                    return db.execute(f"SELECT {_COLUMNS} FROM lsst_alerts WHERE rowid<=? "
                                      "ORDER BY rowid LIMIT 512", (hi,)).fetchall()
                return db.execute(f"SELECT {_COLUMNS} FROM lsst_alerts WHERE rowid>? AND rowid<=? "
                                  "ORDER BY rowid LIMIT 512", (cursor, hi)).fetchall()
            start = clocks()
            rows = await asyncio.to_thread(store._exec_read, batch)
            if not rows:
                break
            await asyncio.to_thread(self._discover, rows, generation, int(last is not None))
            # Keep just the first dashboard page, without storing a second
            # alert index or extending the source database snapshot.
            for row in rows:
                if row["n_dia_sources"] > 120:
                    entry = (row["n_dia_sources"], row["dia_object_id"])
                    if len(largest) < 200:
                        heapq.heappush(largest, entry)
                    else:
                        heapq.heappushpop(largest, entry)
            cursor = rows[-1]["rowid"]
            await asyncio.sleep(rest(start, share))
        start = clocks()
        await asyncio.to_thread(self._finish_scan, generation)
        await asyncio.sleep(rest(start, share))
        with self.lock:
            self._largest = tuple(oid for _, oid in sorted(largest, reverse=True))

        self._generation, self._high_water = generation, hi or 0

    def discover_arrivals(self, store):
        """Read just the next bounded slice of inserts between full reconciliations.

        Only the consumer advances this in-memory cursor. It is deliberately
        forgotten on restart. Never prune or change the full scan timestamp here.
        """
        if self._generation is None:
            return False
        def changes(db):
            inserts = db.execute(
                f"SELECT {_COLUMNS} FROM lsst_alerts WHERE rowid>? ORDER BY rowid LIMIT 512",
                (self._high_water,)).fetchall()
            # An UPSERT can add measurements without changing rowid. Bound the
            # second read by idx_lsst_latest_mjd, including at a shared epoch.
            recent = db.execute(
                f"SELECT {_COLUMNS} FROM lsst_alerts WHERE latest_mjd IS NOT NULL "
                "ORDER BY latest_mjd DESC,rowid LIMIT 512").fetchall()
            return inserts, recent

        inserts, recent = store._exec_read(changes)
        rows = inserts + [r for r in recent if r["rowid"] <= self._high_water]
        if rows:
            self._discover(rows, self._generation, 1)
        if inserts:
            self._high_water = inserts[-1]["rowid"]
        return len(inserts) == 512

    def _finish_scan(self, generation):
        with self.lock, self.db:
            # Only prune after a complete scan. Never prune the research data.
            self.db.execute("DELETE FROM jobs WHERE seen<>?", (generation,))
            self.db.execute("DELETE FROM parts WHERE oid NOT IN (SELECT oid FROM jobs WHERE page>0)")
            self.db.execute("DELETE FROM plots WHERE oid NOT IN (SELECT oid FROM jobs)")
            self.db.execute("""UPDATE jobs SET state='pending', revision=NULL, epochs=0
                WHERE state='ready' AND NOT EXISTS (SELECT 1 FROM plots INDEXED BY plot_inputs WHERE plots.oid=jobs.oid
                AND plots.model=? AND plots.revision=jobs.revision)""", (self.model,))
            self.db.execute("UPDATE scans SET finished=?", (time.time(),))

    def promote(self, oid):
        """An explicitly requested plot can use a priority turn, never the oldest turn."""
        try:
            with self.lock, self.db:
                self.db.execute("UPDATE jobs SET urgent=2 WHERE oid=? AND state='pending'", (oid,))
        except sqlite3.Error:
            log.warning("Could not prioritize replay", exc_info=True)

    def publish(self, store, row, data, times):
        """Do not replace a more recent completion when a browser finishes an old page."""
        with self.lock:
            if row is not None:
                current = snapshot(store, data["dia_object_id"])
                if current is None or _source(current, self.model) != _source(row, self.model):
                    return False
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                if not self.save(data, times):
                    return False
                # A browser may finish before the worker gets another turn.
                # Retire its checkpoint only for an identical input snapshot.
                if row is not None and self.db.execute("""UPDATE jobs SET state='ready',
                        epochs=?, revision=?, page=0, attempts=0, due=0, urgent=0
                        WHERE oid=? AND source=?""", (len(times), data["revision"],
                        data["dia_object_id"], _source(row, self.model))).rowcount:
                    self.db.execute("DELETE FROM parts WHERE oid=?", (data["dia_object_id"],))
                return True

    def next_job(self, lane, priority):
        ordering = "urgent DESC,queued" if priority else "queued"
        with self.lock:
            now = time.time()
            job = self.db.execute(
                "SELECT * FROM jobs WHERE state IN ('pending','retry') AND lane=? AND due<=? "
                f"ORDER BY {ordering} LIMIT 1", (lane, now)).fetchone()
            # Only use otherwise unclaimed priority turns. Clicks and new data
            # stay ahead, and every alternate turn still serves the oldest job.
            if lane == 2 and priority and job and not job["urgent"] and self._largest:
                marks = ",".join("?" for _ in self._largest)
                candidates = {row["oid"]: row for row in self.db.execute(
                    f"SELECT * FROM jobs WHERE oid IN ({marks}) AND lane=2 "
                    "AND state IN ('pending','retry') AND due<=?", (*self._largest, now))}
                return next((candidates[k] for k in self._largest if k in candidates), job)
            return job

    def retry(self, job, store=None):
        # A correction can invalidate a cursor before the API returns a
        # page. Schedule the changed input immediately, even on an old night.
        if store is not None and self._generation is not None:
            row = snapshot(store, job["oid"])
            if row is not None and _source(row, self.model) != job["source"]:
                self._discover([row], self._generation, 1)
                return
        with self.lock, self.db:
            if self.db.execute("""UPDATE jobs SET state='retry', attempts=attempts+1, due=?,
                    page=0,revision=NULL,epochs=0 WHERE oid=? AND source=? AND page=? AND state IN ('pending','retry')""",
                    (time.time() + min(3600, 30 * 2**min(job["attempts"], 7)),
                     job["oid"], job["source"], job["page"])).rowcount:
                self.db.execute("DELETE FROM parts WHERE oid=?", (job["oid"],))

    def record(self, store, job, part, join):
        oid, page = job["oid"], job["page"]
        row = snapshot(store, oid)
        if row is None or _source(row, self.model) != job["source"]:
            # Never attach an old result to a newer observation or repaired association.
            self.retry(job, store)
            return
        if part["dia_object_id"] != oid:
            raise ValueError("Wrong replay object")
        empty = not part["points"]
        if not empty and (part["page"] != page or (page and part["revision"] != job["revision"])
                          or part.get("tns_report") is not None):
            raise ValueError("Inconsistent replay page")
        following = None if empty else part["next_page"]
        if following is not None and following <= page:
            raise ValueError("Non-advancing replay cursor")
        with self.lock, self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if not self.db.execute("SELECT 1 FROM jobs WHERE oid=? AND source=? AND page=? AND state IN ('pending','retry')",
                                   (oid, job["source"], page)).fetchone():
                return
            if not page:
                self.db.execute("DELETE FROM parts WHERE oid=?", (oid,))
            if following is not None:
                payload = json.dumps(part, separators=(",", ":"), allow_nan=False).encode()
                self.db.execute("INSERT OR REPLACE INTO parts VALUES(?,?,?)", (oid, page, payload))
                self.db.execute("UPDATE jobs SET page=?, revision=?, epochs=epochs+? WHERE oid=?",
                                (following, part["revision"], len(part["points"]), oid))
                return
            if empty and page:
                raise ValueError("Empty continuation")
            if not empty and page:
                saved = [r[0] for r in self.db.execute(
                    "SELECT data FROM parts WHERE oid=? ORDER BY page", (oid,))]
                saved.append(json.dumps(part, separators=(",", ":"), allow_nan=False).encode())
                last = part.get("through_page", page)
                part = json.loads(join(saved).body)
                part["through_page"] = last
            if not empty:
                times = [p["mjd"] for p in part["points"]]
                if not self.save(part, times):
                    raise ValueError("Could not retain complete replay")
            self.db.execute("UPDATE jobs SET state=?, epochs=?, page=0, attempts=0, due=0, "
                            "revision=?,urgent=0 WHERE oid=?",
                            ("empty" if empty else "ready", len(part["points"]), part.get("revision"), oid))
            self.db.execute("DELETE FROM parts WHERE oid=?", (oid,))


class _LaneBudget:
    """Share service time across busy lanes, without counting a lane's sleeps."""

    # New objects are predominantly short. Let long histories borrow all
    # unused time but guarantee them a majority even under sustained arrivals.
    weights = (0.25, 0.10, 0.65)

    def __init__(self):
        self.cost = [0.0] * 3
        self.turns = [0] * 3

    def choose(self, archive):
        idle = []
        for lane in sorted(range(3), key=self.cost.__getitem__):
            job = archive.next_job(lane, self.turns[lane] % 2)
            if job is not None:
                for empty in idle:
                    self.cost[empty] = self.cost[lane]
                self.turns[lane] += 1
                return lane, job
            idle.append(lane)
        self.cost[:] = [0.0] * 3
        return None

    def charge(self, lane, elapsed):
        self.cost[lane] += max(0.0001, elapsed) / self.weights[lane]


async def backfill(archive, store, fetch, join):
    """Alternate due queues by actual service cost. Preserve the oldest turn within each."""
    next_scan = next_arrivals = 0
    budget = _LaneBudget()
    shortcut = getattr(archive, "prepared_part", None)
    share = cpu_share()
    while True:
        try:
            if shutil.disk_usage(archive.directory).free < _RESERVE:
                log.warning("Rubin replay backfill paused to protect ingestion disk space")
                await asyncio.sleep(60)
                continue
            if time.monotonic() >= next_scan:
                await archive.scan(store)
                # In-place fixes, reused rowids and deletions still need the
                # independent source digest and a complete high-water scan.
                next_scan = time.monotonic() + 1800
                next_arrivals = time.monotonic() + 15
            if time.monotonic() >= next_arrivals:
                start = clocks()
                more = await asyncio.to_thread(archive.discover_arrivals, store)
                next_arrivals = time.monotonic() + (1 if more else 15)
                await asyncio.sleep(rest(start, share))

            start = clocks()
            selected = await asyncio.to_thread(budget.choose, archive)
            if selected is None:
                await asyncio.sleep(5)
                continue
            lane, job = selected
            try:
                part = None
                if shortcut is not None:
                    part = await asyncio.to_thread(shortcut, store, job)
                if part is None:
                    part = await fetch(job["oid"], job["page"], job["revision"])
                await asyncio.to_thread(archive.record, store, job, part, join)
            except Exception:
                await asyncio.to_thread(archive.retry, job, store)
                log.warning("Deferred a Rubin replay page", exc_info=True)
            # Include selection, validation and checkpoint I/O in the charge.
            budget.charge(lane, time.monotonic() - start[0])
            await asyncio.sleep(rest(start, share))
        except Exception:
            log.warning("Retrying Rubin replay backfill", exc_info=True)
            await asyncio.sleep(30)


def status(directory):
    path = Path(directory) / "rubin-replay-v2" / "plots.sqlite"
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT state,count(*),sum(epochs) FROM jobs GROUP BY state").fetchall()
        finished = db.execute("SELECT finished FROM scans").fetchone()[0]
        partial = db.execute("SELECT count(*) FROM jobs WHERE page>0").fetchone()[0]
    return dict(total=sum(r[1] for r in rows), states={r[0]: r[1] for r in rows},
                ready_epochs=sum(r[2] for r in rows if r[0] == "ready"),
                partial=partial, last_scan_unix=finished)


if __name__ == "__main__":
    print(json.dumps(status(os.environ["BINML_REPLAY_CACHE_DIR"])))
