"""Recover individual ANTARES failures independently of the rolling page audit.

Only the scheduled worker consumes this queue. Web status never exposes locus
IDs. No SQLite transaction spans a provider request.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import re
import time

import httpx

from .db import utc_now_iso

LOG = logging.getLogger(__name__)
LEDGER_KEY = "antares_backfill_ledger_v1"
RECOVERY_KEY = "antares_recovery_v1"
_VALID_ID = re.compile(r"[A-Za-z0-9_:-][A-Za-z0-9_.:-]{0,63}")


def enqueue(con, ids, due):
    con.executemany(
        "INSERT OR IGNORE INTO lsst_locus_retry(locus_id, due) VALUES(?, ?)",
        ((lid, due) for lid in ids if isinstance(lid, str) and _VALID_ID.fullmatch(lid)
         and ".." not in lid),
    )


def init_recovery(con):
    """Import retained failures once inside the existing schema transaction."""
    con.execute("""CREATE TABLE IF NOT EXISTS lsst_locus_retry (
                   locus_id TEXT PRIMARY KEY, due INTEGER NOT NULL,
                   attempts INTEGER NOT NULL DEFAULT 0)""")
    con.execute("CREATE INDEX IF NOT EXISTS idx_locus_due ON lsst_locus_retry(due)")
    con.execute("CREATE INDEX IF NOT EXISTS idx_lsst_locus_epoch ON lsst_alerts(fink_main_label,latest_mjd)")
    if not con.execute("SELECT 1 FROM lsst_state WHERE key=?", (RECOVERY_KEY,)).fetchone():
        old = con.execute("SELECT value FROM lsst_state WHERE key=?", (LEDGER_KEY,)).fetchone()
        if old:
            enqueue(con, (lid for page in json.loads(old[0]) for lid in page["failed_locus_ids"]),
                    int(time.time()))
        con.execute("INSERT INTO lsst_state(key,value) VALUES(?, '{}')", (RECOVERY_KEY,))


def _pause(attempts):
    return min(86400, 600 * 2 ** min(8, attempts))


def recovery_summary(store):
    """`longest_wait_hours` is the least time since the first failure of the entry that has failed most often."""
    queued, due, attempts = store._exec_read(lambda c: c.execute(
        "SELECT count(*), min(due), max(attempts) FROM lsst_locus_retry").fetchone())
    summary = store.get_state(RECOVERY_KEY, {})
    waited = sum(_pause(n) for n in range((attempts or 0) - 1)) / 3600
    return dict(summary, queued=queued, most_attempts=attempts or 0, longest_wait_hours=round(waited, 1), next_due_utc=(
        datetime.fromtimestamp(due, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        if due is not None else None))


def retry_one(store, scorer, stop, *, cap=0, timeout=3.0):
    """One due object per idle pass. A stale or failed fetch never blocks later entries."""
    from .ingest.antares_lsst import antares_waits, note_rate_limit, retry_antares_locus

    if stop.is_set() or timeout <= 0 or antares_waits(store):
        return
    row = store._exec_read(lambda c: c.execute("""
        SELECT locus_id, attempts, due FROM lsst_locus_retry WHERE due<=?
        ORDER BY due, rowid LIMIT 1""", (int(time.time()),)).fetchone())
    budget = min(12, cap - store.count_alerts()) if row and cap else 12
    if not row or budget <= 0:
        return
    lid, attempts, due = row
    try:
        with httpx.Client(timeout=timeout, follow_redirects=False, event_hooks=note_rate_limit(store)) as client:
            outcome = retry_antares_locus(store, scorer, lid, client=client, stop_event=stop, budget=budget)
    except Exception as exc:
        LOG.warning("ANTARES recovery deferred (%s)", type(exc).__name__)
        outcome = "failed"
    if stop.is_set() or outcome == "stopped":
        return
    if outcome not in ("scored", "unchanged", "filtered"):
        outcome = "failed"

    def save(con):
        if outcome == "failed":
            retry_at = int(time.time()) + _pause(attempts)
            cursor = con.execute("""UPDATE lsst_locus_retry SET attempts=attempts+1,due=?
                WHERE locus_id=? AND attempts=? AND due=?""", (retry_at, lid, attempts, due))
        else:
            cursor = con.execute("""DELETE FROM lsst_locus_retry
                WHERE locus_id=? AND attempts=? AND due=?""", (lid, attempts, due))
        if cursor.rowcount:
            state = json.loads(con.execute("SELECT value FROM lsst_state WHERE key=?",
                                           (RECOVERY_KEY,)).fetchone()[0])
            state[outcome] = state.get(outcome, 0) + 1
            state.update(last_result=outcome, last_attempt_utc=utc_now_iso())
            con.execute("UPDATE lsst_state SET value=? WHERE key=?", (json.dumps(state), RECOVERY_KEY))
    store._exec_write(save)
    return outcome
