"""Shared incremental Rubin polling for standalone web and isolated workers."""
import logging
import os
import shutil
import time
from datetime import datetime, timezone

from .db import utc_now_iso
from .ingest.antares_lsst import ALL_ANTARES_LSST_TAGS, WAIT_KEY, antares_waits, poll_live_antares_lsst
from .ingest.fink_lsst import DEFAULT_FINK_LSST_TAGS, poll_live_fink_lsst
from .lsst_coverage import RECENT_KEY, record_backfill_page
from .lsst_enrichment import enrich_batch_sync
from .lsst_recovery import retry_one
from .solar_system import sync_solar_system
from .stream_check import check_stream, next_gap

LOG = logging.getLogger(__name__)
BATCH_SIZE = 20
MIN_MJD = 60500.0
CURSOR = "antares_mjd_slice_cursor"
# Time per cycle for further scan pages after the first one.
SCAN_SECONDS = float(os.environ.get("BINML_LSST_SCAN_SECONDS", "180"))
# Objects on one page whose history may lag behind the search result without ending the scan.
FEW_MISMATCHES = 5
# If the scan itself reached the rate limit, it goes on this many seconds after the smaller steps. They get their turn.
SCAN_LATER = 300
SCAN_FROM = "antares_scan_from"
# The database shares its disk with the site.
MIN_FREE_BYTES = 5e9
# Objects whose first reading failed, tried again in one cycle.
RETRIES = 10


def next_slice(cursor, result, *, floor=MIN_MJD):
    """Advance only consumed rows. Subdivide dense intervals before the ES cap.

    All alerts of one exposure share one time. An exposure with too many
    objects is divided by right ascension instead, from 0 to 360 degrees.
    """
    hi, lo = float(cursor["mjd_hi"]), float(cursor["mjd_lo"])
    offset = int(result.get("next_offset", cursor["offset"]))
    ra = cursor.get("ra")
    here = dict(mjd_hi=hi, mjd_lo=lo, offset=0, done=False)
    if int(result.get("es_total_hits") or 0) >= 9500 or offset >= 9800:
        mid = (hi + lo) / 2
        if not ra and lo < mid < hi and hi - lo >= 1e-7:
            return dict(here, mjd_lo=mid)
        west, east = ra or (0., 360.)
        if east - west < 1e-6:
            raise RuntimeError("ANTARES sky interval too dense to paginate safely")
        return dict(here, ra=[west, (west + east) / 2])
    found = cursor.get("found", 0) + int(result.get("scored") or 0)
    if not result.get("reached_end"):
        return dict(cursor, offset=offset, **({"found": found} if found else {}))
    # An object observed again leaves the interval, and the rows behind it move
    # up past the saved offset. Read an interval of several pages again until
    # nothing new turns up. Saved objects are skipped without a request.
    if found and int(cursor["offset"]) and cursor.get("again", 0) < 3:
        return dict(here, again=cursor.get("again", 0) + 1, **({"ra": ra} if ra else {}))
    if ra and ra[1] < 360:
        return dict(here, ra=[ra[1], min(360., 3 * ra[1] - 2 * ra[0])])
    return dict(mjd_hi=lo, mjd_lo=max(floor, lo - min(14.0, (hi - lo) * 2)),
                offset=0, done=lo <= floor)


def _next_cursor(cursor, page, healthy, floor=MIN_MJD):
    """The position after one page. A failed search is tried again at the same position.

    If the same search fails three times while ANTARES answers others, half of
    the interval is read first. Nothing is skipped.
    """
    clean = {key: value for key, value in cursor.items() if key != "failed"}
    if page.get("by_tag"):
        return next_slice(clean, page, floor=floor)
    failed = cursor.get("failed", 0) + bool(healthy)
    if failed >= 3:
        return next_slice(clean, dict(es_total_hits=9500), floor=floor)
    return dict(clean, failed=failed) if failed else clean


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
        # Nothing new. Read a piece again in which the nightly check missed objects.
        gap = next_gap(store)
        if gap:
            state.update(target_mjd=through, floor_mjd=gap[0],
                         cursor=dict(mjd_hi=gap[1], mjd_lo=gap[0], offset=0, done=False))
            store.set_state(RECENT_KEY, state)
        return state
    floor = max(MIN_MJD, float(through) - 15.0 / 1440)
    if target < floor:
        return state
    state.update(target_mjd=target, floor_mjd=floor,
                 cursor=dict(mjd_hi=target + 1e-7, mjd_lo=floor, offset=0, done=False))
    store.set_state(RECENT_KEY, state)
    return state


def _advance_recent(store, state, page, audit, healthy=False):
    state["last_page"] = audit
    for key in ("scored", "extra_objects", "scanned", "failed", "fetch_errors"):
        state[key] = state.get(key, 0) + audit.get(key, 0)
    nxt = _next_cursor(state["cursor"], page, healthy, floor=state["floor_mjd"])
    if nxt.get("done"):
        state.update(through_mjd=state["target_mjd"], cursor=None,
                     completed_utc=utc_now_iso(), revisit_after=int(time.time()) + 3600)
    else:
        state["cursor"] = nxt
    store.set_state(RECENT_KEY, state)


def _keep_reading(page):
    """Leave a failing service alone until the next cycle.

    A few histories that lag behind the search result are no sign of that if
    the page also holds saved objects. They wait in the recovery queue.
    """
    audit = page.get("audit") or {}
    progress = page["scored"] + audit.get("duplicates", 0)
    lagging = min(FEW_MISMATCHES, audit.get("mismatched", 0)) if progress else 0
    return bool(page.get("by_tag")) and page["errors"] - lagging <= page["scored"]


def _disk_full(store):
    return store.db_path != ":memory:" and shutil.disk_usage(
        os.path.dirname(os.path.abspath(store.db_path))).free < MIN_FREE_BYTES


def _scan_page(store, scorer, stop, cap, stats, recent, watermark):
    """Read one page of the recent interval or of older history. True if another may follow."""
    history = store.get_state(CURSOR)
    history_done = bool(history and history.get("done"))
    remaining = cap - store.count_alerts() if cap else 60
    if _disk_full(store):
        stats["scan_paused"] = "disk"
        return False
    # Alternate work on the recent interval with older history. Neither can
    # starve the other.
    check_recent = bool(recent.get("cursor")) and (history_done or not recent.get("history_next"))
    if remaining <= 0:
        stats["scan_paused"] = "object limit"
        return False
    if antares_waits(store) or 0 < store.get_state(SCAN_FROM, 0) - time.time() <= 3600 + SCAN_LATER:
        stats["scan_paused"] = "ANTARES rate limit"
        return False
    if history_done and not check_recent:
        return False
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
            mjd_lo=cur["mjd_lo"], mjd_hi=cur["mjd_hi"], **({"ra": cur["ra"]} if cur.get("ra") else {}),
            skip_solar_system=True, stop_event=stop, skip_existing=True, max_workers=8, audit_backfill=True,
        )
        stats[kind] = stats.get(kind, 0) + page["scored"]
        stats["errors"] += page["errors"]
        stats["scan_pages"] = stats.get("scan_pages", 0) + 1
        if not stop.is_set():
            audit = record_backfill_page(store, cur, page, recent=check_recent)
            stats[kind + "_page"] = audit
            healthy = stats.get("antares_head_errors") == 0
            if antares_waits(store):
                healthy = False  # A rate limit says nothing about this one search.
                store.set_state(SCAN_FROM, store.get_state(WAIT_KEY) + SCAN_LATER)
            if check_recent:
                _advance_recent(store, recent, page, audit, healthy)
            else:
                nxt = _next_cursor(cur, page, healthy)
                store.set_state(CURSOR, nxt)
                store.set_state("antares_backfill_phase", "live" if nxt.get("done") else "mjd_sweep")
                store.set_state("antares_backfill_offset", nxt["offset"])
                stats["advanced"] = bool(page.get("by_tag")) and nxt != cur
        return _keep_reading(page)
    except Exception:
        stats["errors"] += 1
        LOG.exception("ANTARES page processing failed")
        return False


def _refine(store, scorer, matcher, stop, stats):
    try:
        batch = enrich_batch_sync(store, scorer, matcher, batch_size=BATCH_SIZE, stop_event=stop, max_workers=3)
        stats["errors"] += batch["errors"]
        for key in ("checked", "upgraded", "errors"):
            if key in batch and key in stats.get("stage_b", {}):
                batch[key] += stats["stage_b"][key]
        stats["stage_b"] = batch
    except Exception:
        stats["errors"] += 1
        LOG.exception("Stage B failed")


def sync_once(store, scorer, matcher, stop, cap):
    """One bounded pass. A failed source must not stop enrichment of saved alerts."""
    stats = dict(started_utc=utc_now_iso(), errors=0)
    started = time.monotonic()
    watermark = store.get_state("antares_head_mjd_watermark")
    recent = {}
    newest = None
    waits = antares_waits(store)
    try:
        head = poll_live_antares_lsst(
            store, scorer, tags=ALL_ANTARES_LSST_TAGS, per_tag=30, max_total=90,
            start_offset=0, max_scan=1000, sort_field="-properties.newest_alert_observation_time",
            mjd_lo=float(watermark) if watermark is not None else None,
            mjd_lo_exclusive=watermark is not None, skip_solar_system=True,
            stop_event=stop, skip_existing=True, max_workers=4,
        )
        # During a wait nothing was asked, which says nothing about ANTARES.
        stats["antares_head"], stats["antares_head_errors"] = head["scored"], None if waits else head["errors"]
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
    scan_until = time.monotonic() + SCAN_SECONDS
    while True:
        more = _scan_page(store, scorer, stop, cap, stats, recent, watermark)
        if stop.is_set():
            return stats
        # Later passes refine only when a batch is waiting.
        if "stage_b" not in stats or (getattr(scorer, "v91_physics_fusion", None)
                                      and store.pending_enrichment_count() >= BATCH_SIZE):
            _refine(store, scorer, matcher, stop, stats)
        if not more or stop.is_set() or time.monotonic() >= scan_until:
            break
    try:
        for _ in range(RETRIES):
            if retry_one(store, scorer, stop, cap=cap, timeout=10.0) in (None, "failed"):
                break
        checked = None if antares_waits(store) else check_stream(store, stop, history=store.get_state(CURSOR))
        if checked:
            stats["stream_check"] = checked
    except Exception:
        stats["errors"] += 1
        LOG.exception("Rubin stream check failed")
    try:
        if not _disk_full(store) and not antares_waits(store):
            stats["solar_system"] = sync_solar_system(store, stop)
    except Exception:
        stats["errors"] += 1
        LOG.exception("Solar System step failed")
    if not stop.is_set():
        if getattr(scorer, "v91_physics_fusion", None):
            stats["pending_after"] = store.pending_enrichment_count()
        stats["elapsed_seconds"] = round(time.monotonic() - started, 2)
        if antares_waits(store):
            stats.setdefault("scan_paused", "ANTARES rate limit")
        stats["finished_utc"] = utc_now_iso()
        store.set_state("last_sync_cycle", stats)
        LOG.info("Rubin sync %s", stats)
    return stats
