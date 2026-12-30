"""Bounded historical ANTARES audit. Totals count consumed rows, including replays.

Each entry describes one scheduler pass over [mjd_lo, mjd_hi), through the first
unconsumed offset. A pass may read several HTTP pages. The single scheduled
worker owns the ledger. Failed IDs stay in SQLite for targeted recovery.
"""
from __future__ import annotations

import time
from typing import Any, Dict

from .lsst_db import LSSTAlertStore
from .lsst_recovery import LEDGER_KEY, enqueue, recovery_summary

RECENT_KEY = "antares_recent_scan_v1"
PAGE_LIMIT = 128
FAILED_IDS_PER_PAGE = 60  # Maximum historical batch size
_COUNTERS = ("scanned", "filtered", "duplicates", "scored", "failed", "fetch_errors")


def record_backfill_page(store: LSSTAlertStore, cursor: Dict[str, Any],
                         result: Dict[str, Any], *, recent: bool = False) -> Dict[str, Any]:
    """Append one page attempt and return only safe status fields."""
    audit = result.get("audit")
    if audit is None:
        # Do not invent counts if a legacy poller does not provide audit data.
        return {}
    page = {
        "polled_at": result["polled_at"],
        "mjd_lo": cursor["mjd_lo"],
        "mjd_hi": cursor["mjd_hi"],
        **({"ra": cursor["ra"]} if cursor.get("ra") else {}),
        "start_offset": cursor["offset"],
        "next_offset": result["next_offset"],
        "reached_end": result["reached_end"],
        "es_total_hits": result["es_total_hits"],
        "scored": result["scored"] - audit.get("extra_objects", 0),
        "extra_objects": audit.get("extra_objects", 0),
        **{key: audit[key] for key in _COUNTERS if key != "scored"},
    }
    # The cursor may move only after failed IDs are safely persisted. Jobs
    # outlive the page ledger and duplicate observations preserve backoff.
    if audit["failed_locus_ids"]:
        store._exec_write(lambda c: enqueue(c, audit["failed_locus_ids"], int(time.time()) + 300))
    if recent:
        return page
    ledger = store.get_state(LEDGER_KEY, [])
    ledger.append({"page": page, "failed_locus_ids": audit["failed_locus_ids"][:FAILED_IDS_PER_PAGE]})
    store.set_state(LEDGER_KEY, ledger[-PAGE_LIMIT:])
    return page


def unread(state):
    """The intervals [mjd_lo, mjd_hi) of new alerts that the scan has not finished. `state` is that of RECENT_KEY."""
    parts = [(gap["mjd_lo"], gap["mjd_hi"]) for gap in state.get("gaps", ())]
    if state.get("cursor"):
        parts.append((state["floor_mjd"], state["target_mjd"] + 1e-7))
    return parts


def scan_progress(store: LSSTAlertStore) -> Dict[str, Any]:
    """How far the scan of new alerts is. It has left nothing unread before `complete_to_mjd`, except slices of older
    history whose search kept failing. Parts that it reads again after a nightly check are counted under `repairs`."""
    state, watermark = store.get_state(RECENT_KEY, {}), store.get_state("antares_head_mjd_watermark")
    gaps = state.get("gaps", [])
    first = [gap for gap in gaps if "night" not in gap]
    new = [gap for gap in first if "history" not in gap]
    complete = min((lo for lo, _ in unread(dict(state, gaps=new))), default=state.get("through_mjd"))
    # After an error in the fast poll the watermark stays, although the scan has seen newer alerts.
    newest = max((mjd for mjd in (watermark, state.get("through_mjd"), state.get("target_mjd")) if mjd), default=None)
    left = [(gap["mjd_lo"], (gap.get("cursor") or gap)["mjd_hi"]) for gap in first]
    if state.get("cursor"):
        left.append((state["floor_mjd"], state["cursor"]["mjd_hi"]))
    days, end = 0., 0.
    for lo, hi in sorted(left):  # Neighbours overlap by 15 minutes. Those count once.
        days += max(0., hi - max(lo, end))
        end = max(end, hi)
    return dict(complete_to_mjd=complete, newest_mjd=newest, watermark_is_old=bool(newest and newest != watermark),
                behind_days=round(newest - complete, 3) if newest and complete else None,
                unread_parts=len(left), unread_days=round(days, 3), repairs=len(gaps) - len(first))


def backfill_summary(store: LSSTAlertStore) -> Dict[str, Any]:
    """Return recent attempt counts. Repeated offsets can include the same loci."""
    from .solar_system import solar_summary
    from .stream_check import stream_summary

    ledger = store.get_state(LEDGER_KEY, [])
    return {
        "page_limit": PAGE_LIMIT,
        "recovery": recovery_summary(store),
        "recent_scan": store.get_state(RECENT_KEY, {}),
        "progress": scan_progress(store),
        # Reported here because every edit of lsst_api.py discards all prepared replays (replay_cache.scorer_key).
        "stream_check": stream_summary(store),
        "solar_system": solar_summary(store),
        "pages": len(ledger),
        "latest": ledger[-1]["page"] if ledger else None,
        "totals": {key: sum(entry["page"].get(key, 0) for entry in ledger)
                   for key in (*_COUNTERS, "extra_objects")},
        "retained_failed_ids": len({lid for entry in ledger for lid in entry["failed_locus_ids"]}),
    }
