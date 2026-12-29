"""Shared incremental Rubin polling for standalone web and isolated workers."""
import logging
import time
from datetime import datetime, timezone

from .db import utc_now_iso
from .ingest.antares_lsst import ALL_ANTARES_LSST_TAGS, ANTARES_MAX_ES_OFFSET, poll_live_antares_lsst
from .ingest.fink_lsst import DEFAULT_FINK_LSST_TAGS, poll_live_fink_lsst
from .lsst_coverage import RECENT_KEY, record_backfill_page
from .lsst_enrichment import enrich_batch_sync

LOG = logging.getLogger(__name__)
BATCH_SIZE = 20
MIN_MJD = 60500.0
CURSOR = "antares_mjd_slice_cursor"


def _unreached(result):
    """Objects behind the last row ANTARES lets us page to. Its count can stop at 10,000."""
    offset = int(result.get("next_offset") or 0)
    if result.get("reached_end") or offset < ANTARES_MAX_ES_OFFSET:
        return 0
    return max(0, int(result.get("es_total_hits") or 0) - offset)


def next_slice(cursor, result, *, floor=MIN_MJD):
    """Advance only consumed rows. Subdivide dense intervals before the ES cap."""
    hi, lo = float(cursor["mjd_hi"]), float(cursor["mjd_lo"])
    offset = int(result.get("next_offset", cursor["offset"]))
    end = bool(result.get("reached_end"))
    if int(result.get("es_total_hits") or 0) >= 9500 or offset >= 9800:
        mid = (hi + lo) / 2
        if lo < mid < hi and hi - lo >= 1e-7:
            return dict(mjd_hi=hi, mjd_lo=mid, offset=0, done=False)
        # Every alert of one exposure has the same time, so a crowded field
        # cannot be divided further. Read as far as ANTARES allows, then go on.
        # An object left behind returns with its next observation.
        end = end or offset >= ANTARES_MAX_ES_OFFSET
    if end:
        return dict(mjd_hi=lo, mjd_lo=max(floor, lo - min(14.0, (hi - lo) * 2)),
                    offset=0, done=lo <= floor)
    return dict(cursor, offset=offset)


def _recent_window(store, previous, newest):
    """Freeze a second, independent interval before advancing the fast poll.

    Revisit 15 minutes below the prior observation boundary. The upper bound
    stays fixed across pages even while the fast poll keeps finding new alerts.
    A later pass handles anything that arrives beyond the frozen interval.
    """
    state = store.get_state(RECENT_KEY, {})
    if previous is None and not state:
        # A fresh installation starts its historical sweep at the first head.
        return {}
    if state.get("cursor"):
        return state
    through = state.get("through_mjd", previous)
    if through is None:
        return state
    target = max(float(previous or through), float(newest or through), float(through))
    if target == through and time.time() < state.get("revisit_after", 0):
        return state
    floor = max(MIN_MJD, float(through) - 15.0 / 1440)
    if target < floor:
        return state
    state.update(target_mjd=target, floor_mjd=floor,
                 cursor=dict(mjd_hi=target + 1e-7, mjd_lo=floor, offset=0, done=False))
    store.set_state(RECENT_KEY, state)
    return state


def _advance_recent(store, state, page, audit):
    state["last_page"] = audit
    for key in ("scored", "extra_objects", "scanned", "failed", "fetch_errors"):
        state[key] = state.get(key, 0) + audit.get(key, 0)
    if page.get("by_tag"):
        nxt = next_slice(state["cursor"], page, floor=state["floor_mjd"])
        if nxt["mjd_hi"] <= state["cursor"]["mjd_lo"]:
            state["unreached"] = state.get("unreached", 0) + _unreached(page)
        if nxt["done"]:
            state.update(through_mjd=state["target_mjd"], cursor=None,
                         completed_utc=utc_now_iso(), revisit_after=int(time.time()) + 3600)
        else:
            state["cursor"] = nxt
    store.set_state(RECENT_KEY, state)


def sync_once(store, scorer, matcher, stop, cap):
    """One bounded pass. A failed source must not stop enrichment of saved alerts."""
    stats = dict(started_utc=utc_now_iso(), errors=0)
    started = time.monotonic()
    watermark = store.get_state("antares_head_mjd_watermark")
    recent = {}
    newest = None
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
        if not stop.is_set():
            recent = _recent_window(store, watermark, newest)
            if newest is not None and not head["errors"]:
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
    history = store.get_state(CURSOR)
    history_done = bool(history and history.get("done"))
    remaining = cap - store.count_alerts() if cap else 60
    # Alternate work on the recent interval with older history. Both share
    # the original single-page budget and neither can starve the other.
    check_recent = bool(recent.get("cursor")) and (history_done or not recent.get("history_next"))
    if remaining > 0 and (check_recent or not history_done):
        try:
            if recent.get("cursor"):
                recent["history_next"] = check_recent
                store.set_state(RECENT_KEY, recent)
            cur = recent["cursor"] if check_recent else history
            if not cur:
                hi = float(watermark or (datetime.now(timezone.utc).timestamp() / 86400 + 40587)) + .05
                cur = dict(mjd_hi=hi, mjd_lo=max(MIN_MJD, hi - 14), offset=0, done=False)
            budget = 60
            if getattr(scorer, "v91_physics_fusion", None) and store.pending_enrichment_count() >= BATCH_SIZE * 5:
                live = stats.get("antares_head", 0) + stats.get("fink", 0)
                budget = max(2, BATCH_SIZE // 2 - live)
            kind = "recent" if check_recent else "backfill"
            stats[kind + "_limit"] = min(budget, remaining)
            page = poll_live_antares_lsst(
                store, scorer, tags=("rubin_all",), per_tag=60, max_total=stats[kind + "_limit"],
                start_offset=int(cur["offset"]), max_scan=600,
                sort_field="-properties.newest_alert_observation_time",
                mjd_lo=cur["mjd_lo"], mjd_hi=cur["mjd_hi"],
                skip_solar_system=True, stop_event=stop, skip_existing=True, max_workers=5, audit_backfill=True,
            )
            stats[kind] = page["scored"]
            stats["errors"] += page["errors"]
            if not stop.is_set():
                audit = record_backfill_page(store, cur, page, recent=check_recent)
                stats[kind + "_page"] = audit
                if check_recent:
                    _advance_recent(store, recent, page, audit)
                elif page.get("by_tag"):
                    nxt = next_slice(cur, page)
                    store.set_state(CURSOR, nxt)
                    store.set_state("antares_backfill_phase", "live" if nxt["done"] else "mjd_sweep")
                    store.set_state("antares_backfill_offset", nxt["offset"])
                    stats["advanced"] = nxt != cur
        except Exception:
            stats["errors"] += 1
            LOG.exception("ANTARES page processing failed")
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
