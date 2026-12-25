"""Bounded historical ANTARES audit. Totals count consumed rows, including replays.

Each entry describes one scheduler pass over [mjd_lo, mjd_hi), through the first
unconsumed offset. A pass may read several HTTP pages. The single scheduled
worker owns the ledger. Failed IDs stay in SQLite for targeted recovery.
"""
from __future__ import annotations

from typing import Any, Dict

from .lsst_db import LSSTAlertStore

LEDGER_KEY = "antares_backfill_ledger_v1"
PAGE_LIMIT = 128
FAILED_IDS_PER_PAGE = 60  # Maximum historical batch size
_COUNTERS = ("scanned", "filtered", "duplicates", "scored", "failed", "fetch_errors")


def record_backfill_page(store: LSSTAlertStore, cursor: Dict[str, Any],
                         result: Dict[str, Any]) -> Dict[str, Any]:
    """Append one page attempt and return only safe status fields."""
    audit = result.get("audit")
    if audit is None:
        # Do not invent counts if a legacy poller does not provide audit data.
        return {}
    page = {
        "polled_at": result["polled_at"],
        "mjd_lo": cursor["mjd_lo"],
        "mjd_hi": cursor["mjd_hi"],
        "start_offset": cursor["offset"],
        "next_offset": result["next_offset"],
        "reached_end": result["reached_end"],
        "es_total_hits": result["es_total_hits"],
        "scored": result["scored"],
        **{key: audit[key] for key in _COUNTERS if key != "scored"},
    }
    ledger = store.get_state(LEDGER_KEY, [])
    ledger.append({"page": page, "failed_locus_ids": audit["failed_locus_ids"][:FAILED_IDS_PER_PAGE]})
    store.set_state(LEDGER_KEY, ledger[-PAGE_LIMIT:])
    return page


def backfill_summary(store: LSSTAlertStore) -> Dict[str, Any]:
    """Return recent attempt counts. Repeated offsets can include the same loci."""
    ledger = store.get_state(LEDGER_KEY, [])
    return {
        "page_limit": PAGE_LIMIT,
        "pages": len(ledger),
        "latest": ledger[-1]["page"] if ledger else None,
        "totals": {key: sum(entry["page"][key] for entry in ledger) for key in _COUNTERS},
        "retained_failed_ids": len({lid for entry in ledger for lid in entry["failed_locus_ids"]}),
    }
