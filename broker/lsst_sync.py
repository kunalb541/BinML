"""Shared incremental Rubin polling for standalone web and isolated workers."""
import logging
import time
from datetime import datetime, timezone

from .db import utc_now_iso
from .ingest.antares_lsst import ALL_ANTARES_LSST_TAGS, poll_live_antares_lsst
from .ingest.fink_lsst import DEFAULT_FINK_LSST_TAGS, poll_live_fink_lsst
from .lsst_coverage import record_backfill_page
from .lsst_enrichment import enrich_batch_sync

LOG = logging.getLogger(__name__)
BATCH_SIZE = 20
MIN_MJD = 60500.0
CURSOR = "antares_mjd_slice_cursor"


def next_slice(cursor, result):
    """Advance only consumed rows. Subdivide dense intervals before the ES cap."""
    hi, lo = float(cursor["mjd_hi"]), float(cursor["mjd_lo"])
    offset = int(result.get("next_offset", cursor["offset"]))
    if int(result.get("es_total_hits") or 0) >= 9500 or offset >= 9800:
        mid = (hi + lo) / 2
        if not lo < mid < hi or hi - lo < 1e-7:
            raise RuntimeError("ANTARES time interval too dense to paginate safely")
        return dict(mjd_hi=hi, mjd_lo=mid, offset=0, done=False)
    if result.get("reached_end"):
        return dict(mjd_hi=lo, mjd_lo=max(MIN_MJD, lo - min(14.0, (hi - lo) * 2)),
                    offset=0, done=lo <= MIN_MJD)
    return dict(cursor, offset=offset)


def sync_once(store, scorer, matcher, stop, cap):
    """One bounded pass. A failed source must not stop enrichment of saved alerts."""
    stats = dict(started_utc=utc_now_iso(), errors=0)
    started = time.monotonic()
    watermark = store.get_state("antares_head_mjd_watermark")
    try:
        head = poll_live_antares_lsst(
            store, scorer, tags=ALL_ANTARES_LSST_TAGS, per_tag=30, max_total=90,
            start_offset=0, max_scan=1000, sort_field="-properties.newest_alert_observation_time",
            mjd_lo=float(watermark) if watermark is not None else None,
            mjd_lo_exclusive=watermark is not None, skip_solar_system=True,
            stop_event=stop, skip_existing=True, max_workers=4,
        )
        stats["antares_head"] = head["scored"]
        stats["errors"] += head["errors"]
        newest = head.get("newest_mjd_seen")
        if newest is not None and not head["errors"] and not stop.is_set():
            watermark = max(float(watermark or 0), float(newest))
            store.set_state("antares_head_mjd_watermark", watermark)
    except Exception:
        stats["errors"] += 1
        LOG.exception("ANTARES head poll failed")
    if stop.is_set():
        return stats
    try:
        fink = poll_live_fink_lsst(
            store, scorer, tags=DEFAULT_FINK_LSST_TAGS, per_tag=15, max_total=30,
            include_fp=True, stop_event=stop, skip_existing=True, max_workers=3,
        )
        stats["fink"] = fink["scored"]
        stats["fink_tags"] = fink.get("tag_poll")
        stats["errors"] += fink.get("errors", 0)
    except Exception:
        stats["errors"] += 1
        LOG.exception("Fink poll failed")
    if stop.is_set():
        return stats
    cur = store.get_state(CURSOR)
    remaining = cap - store.count_alerts() if cap else 60
    if remaining > 0 and not (cur and cur.get("done")):
        try:
            if not cur:
                hi = float(watermark or (datetime.now(timezone.utc).timestamp() / 86400 + 40587)) + .05
                cur = dict(mjd_hi=hi, mjd_lo=max(MIN_MJD, hi - 14), offset=0, done=False)
            # Preserve live polling. When fusion falls behind, spend fewer slots
            # on historical retrieval and leave room to drain the existing queue.
            budget = 60
            if getattr(scorer, "v91_physics_fusion", None) and store.pending_enrichment_count() >= BATCH_SIZE * 5:
                live = stats.get("antares_head", 0) + stats.get("fink", 0)
                budget = max(2, BATCH_SIZE // 2 - live)
            stats["backfill_limit"] = min(budget, remaining)
            page = poll_live_antares_lsst(
                store, scorer, tags=("rubin_all",), per_tag=60, max_total=stats["backfill_limit"],
                start_offset=int(cur["offset"]), max_scan=600,
                sort_field="-properties.newest_alert_observation_time",
                mjd_lo=cur["mjd_lo"], mjd_hi=cur["mjd_hi"],
                skip_solar_system=True, stop_event=stop, skip_existing=True, max_workers=5, audit_backfill=True,
            )
            stats["backfill"] = page["scored"]
            stats["errors"] += page["errors"]
            if not stop.is_set():
                stats["backfill_page"] = record_backfill_page(store, cur, page)
            if not stop.is_set() and page.get("by_tag"):
                nxt = next_slice(cur, page)
                store.set_state(CURSOR, nxt)
                store.set_state("antares_backfill_phase", "live" if nxt["done"] else "mjd_sweep")
                store.set_state("antares_backfill_offset", nxt["offset"])
                stats["advanced"] = nxt != cur
        except Exception:
            stats["errors"] += 1
            LOG.exception("ANTARES backfill failed")
    if stop.is_set():
        return stats
    try:
        batch = enrich_batch_sync(store, scorer, matcher, batch_size=BATCH_SIZE, stop_event=stop, max_workers=3)
        stats["stage_b"] = batch
        stats["errors"] += batch["errors"]
    except Exception:
        stats["errors"] += 1
        LOG.exception("Stage B failed")
    if not stop.is_set():
        if getattr(scorer, "v91_physics_fusion", None):
            stats["pending_after"] = store.pending_enrichment_count()
        stats["elapsed_seconds"] = round(time.monotonic() - started, 2)
        stats["finished_utc"] = utc_now_iso()
        store.set_state("last_sync_cycle", stats)
        LOG.info("Rubin sync %s", stats)
    return stats
