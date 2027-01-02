"""Shared incremental Rubin polling for standalone web and isolated workers."""
import logging
import math
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from threading import Event

from .db import utc_now_iso
from .ingest.antares_lsst import ALL_ANTARES_LSST_TAGS, WAIT_KEY, antares_waits, poll_live_antares_lsst
from .ingest.fink_lsst import DEFAULT_FINK_LSST_TAGS, poll_live_fink_lsst
from .lsst_coverage import RECENT_KEY, record_backfill_page
from .lsst_enrichment import enrich_batch_sync
from .lsst_recovery import retry_one
from .solar_system import sync_solar_system
from .stream_check import check_stream

LOG = logging.getLogger(__name__)
BATCH_SIZE = 20
MIN_MJD = 60500.0
CURSOR = "antares_mjd_slice_cursor"
# Days. An interval of new alerts is at most this long, so that the newest night is read first.
NIGHT = 0.5
# Ten scan pages in turn: new alerts, what was left unread before them, older history. The position in this list
# is saved, so short cycles and restarts do not change the shares.
TURNS = ("recent",) * 4 + ("gap",) + ("recent",) * 4 + ("backfill",)
# Time per cycle for further scan pages after the first one.
SCAN_SECONDS = float(os.environ.get("BINML_LSST_SCAN_SECONDS", "180"))
# One full page after the next refined batch is better than many small ones. If refinement is stuck, small ones go on.
ROOM_SECONDS = 30
# A search that fails this often while ANTARES answers others is divided.
TRIES = 3
# With this many unread parts in the list, none is split any more. What keeps failing then holds up the rest of its part.
MAX_GAPS = 100
# Objects on one page whose history may lag behind the search result without ending the scan.
FEW_MISMATCHES = 5
# If the scan itself reached the rate limit, it goes on this many seconds after the smaller steps. They get their turn.
SCAN_LATER = 300
SCAN_FROM = "antares_scan_from"
# The database shares its disk with the site.
MIN_FREE_BYTES = 5e9
# Time per cycle for objects whose first reading failed. The more the scan reads, the more of them there are.
RETRY_SECONDS = 60
# After so many failures in a row the cause may be ANTARES and not the object.
RETRY_FAILURES = 3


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
    hits = cursor.get("hits", result.get("es_total_hits"))
    if not result.get("reached_end"):
        return dict(cursor, offset=offset, **({"found": found} if found else {}), **({"hits": hits} if hits else {}))
    # An object observed again leaves the interval, and the rows behind it move
    # up past the saved offset. Read an interval of several pages again until
    # nothing new turns up, or once if nothing was new but objects have left.
    # Saved objects are skipped without a request.
    left = not cursor.get("again") and int(result.get("es_total_hits") or 0) < int(hits or 0)
    if (found or left) and int(cursor["offset"]) and cursor.get("again", 0) < 3:
        return dict(here, again=cursor.get("again", 0) + 1, **({"ra": ra} if ra else {}))
    if ra and ra[1] < 360:
        return dict(here, ra=[ra[1], min(360., 3 * ra[1] - 2 * ra[0])])
    return dict(mjd_hi=lo, mjd_lo=max(floor, lo - min(14.0, (hi - lo) * 2)),
                offset=0, done=lo <= floor)


def _next_cursor(cursor, page, healthy, floor=MIN_MJD):
    """The position after one page. A failed search is tried again at the same position.

    If the same search fails three times while ANTARES answers others, half of
    the interval is read first, down to a single place at a single time.
    `failed` already counts this page (see _scan_page).
    """
    clean = {key: value for key, value in cursor.items() if key != "failed"}
    if page.get("by_tag"):
        return next_slice(clean, page, floor=floor)
    failed = cursor.get("failed", 0) if healthy else max(0, cursor.get("failed", 0) - 1)
    # Interrupted attempts may already have reached TRIES before this outage.
    if healthy and failed >= TRIES:
        try:
            return next_slice(clean, dict(es_total_hits=9500), floor=floor)
        except RuntimeError:
            # It cannot be divided. Everything older would wait forever, so go on behind it. The nightly check reports
            # this place as unreadable and has it read again.
            LOG.error("ANTARES never answers for one single place and time")
            return next_slice(dict(clean, offset=0, found=0, hits=0), dict(reached_end=True), floor=floor)
    return dict(clean, failed=failed) if failed else clean


def _set_aside(state, lo, hi):
    """Keep an unread part of the new alerts for later, day by day, so that the nightly check can follow."""
    for day in range(math.floor(lo), math.ceil(hi)):
        _keep_gap(state, dict(mjd_lo=max(lo, day), mjd_hi=min(hi, day + 1)))


def _keep_gap(state, gap):
    """The newest day comes first, but after the parts in which the nightly check missed objects: they are short."""
    gaps = state.setdefault("gaps", [])
    gaps.insert(sum("night" in other for other in gaps), gap)


def _recent_window(store, previous, newest):
    """Freeze a second, independent interval before advancing the fast poll.

    Revisit 15 minutes below the prior observation boundary. The upper bound
    stays fixed across pages even while the fast poll keeps finding new alerts.
    A later pass handles anything that arrives beyond the frozen interval.

    The interval ends early when the next night has begun. Whatever it leaves
    unread waits in `gaps`. Both are in one database row.
    """
    state = store.get_state(RECENT_KEY, {})
    if previous is None and not state:
        # A fresh installation starts its historical sweep at the first head. New alerts are read from there on,
        # also if this poll had errors and leaves no watermark.
        if newest is not None:
            state = dict(through_mjd=float(newest))
            store.set_state(RECENT_KEY, state)
        return state
    through = state.get("through_mjd", previous)
    if through is None:
        return state
    target = max(float(previous or through), float(newest or through), float(through))
    if state.get("cursor") and state.get("through_mjd") and state["floor_mjd"] < through - 16.0 / 1440:
        # 2.48.0 was reading a part of an older night again. It used the same cursor for that.
        state["gaps"] = [dict(mjd_lo=state["floor_mjd"], mjd_hi=state["cursor"]["mjd_hi"], night=int(state["floor_mjd"])),
                         *state.get("gaps", [])]
        state["cursor"] = None
        store.set_state(RECENT_KEY, state)
    if state.get("cursor"):
        if target - state["target_mjd"] <= NIGHT:
            return state
        # Objects leave the interval while it waits, so its rest starts again at the first row.
        _keep_gap(state, dict(mjd_lo=state["floor_mjd"], mjd_hi=state["cursor"]["mjd_hi"]))
        through = state["through_mjd"] = state["target_mjd"]
    elif target == through and time.time() < state.get("revisit_after", 0):
        return state
    # Not below the end of a gap, which is read anyway. A search that fails there must not come back with every overlap.
    floor = max(MIN_MJD, float(through) - 15.0 / 1440, *(gap["mjd_hi"] for gap in state.get("gaps", ())))
    if target < floor:
        return state
    if target - floor > NIGHT:
        _set_aside(state, floor, target - NIGHT)
        floor = target - NIGHT
    state.update(target_mjd=target, floor_mjd=floor, window=dict(opened_utc=utc_now_iso(), pages=0, new_objects=0),
                 cursor=dict(mjd_hi=target + 1e-7, mjd_lo=floor, offset=0, done=False))
    store.set_state(RECENT_KEY, state)
    return state


def _next_part(recent, history_done):
    """Whose page it is: its kind, and the interval or gap that gets it. A kind without work leaves its page to the
    others, and older history keeps every tenth. If the last page of every gap failed, the gaps keep one of ten."""
    turn, gaps = recent.get("turn", 0) % len(TURNS), recent.get("gaps", ())
    work = dict(recent=recent.get("cursor"), gap=gaps, backfill=not history_done)
    order = [TURNS[turn], "recent", "gap", "backfill"]
    if all(gap.get("asked") for gap in gaps):
        order.append(order.pop(2))  # No spare pages. Their own turn stays.
    kind = next((kind for kind in order if work[kind]), None)
    return kind, _next_gap(gaps, recent.get("gap_turn", 0)) if kind == "gap" else None


def _next_gap(gaps, turn):
    """Repairs and then the newest day in one page, the oldest day in the next. New days can come faster than they are
    read, and without a turn of its own the oldest would wait forever.

    `asked` marks a gap whose last page failed. All of those share every fourth page, so they hold up no other gap."""
    failed = [gap for gap in gaps if gap.get("asked")]
    others = [gap for gap in gaps if not gap.get("asked")]
    if failed and (not others or turn % 4 == 3):
        return min(failed, key=lambda gap: gap["asked"])
    unread = [gap for gap in others if "night" not in gap]
    return min(unread, key=lambda gap: gap["mjd_lo"]) if unread and turn % 2 else others[0]


def _count(state, kind, cursor, page, new):
    """What each kind has read, and when it last got further. Only for the status."""
    kinds = [state.setdefault("by_kind", {}).setdefault(kind, dict(pages=0, new_objects=0))]
    if kind == "recent":
        kinds.append(state.setdefault("window", {}))
    for count in kinds:
        count["pages"] = count.get("pages", 0) + 1
        count["new_objects"] = count.get("new_objects", 0) + new
    if page.get("by_tag") and (page["reached_end"] or page["next_offset"] > cursor["offset"]):
        kinds[0]["progress_utc"] = utc_now_iso()


def _keeps_failing(cursor, page, healthy):
    return bool(healthy) and not page.get("by_tag") and cursor.get("failed", 0) >= TRIES


def _advance_recent(store, state, page, audit, healthy=False, gap=None):
    """Save the position in the interval of new alerts or in a gap. A gap stays in the list until it is read.

    What keeps failing becomes a gap of its own, so that nothing else waits for it."""
    state["last_page"] = audit
    for key in ("scored", "extra_objects", "scanned", "failed", "fetch_errors"):
        state[key] = state.get(key, 0) + audit.get(key, 0)
    part, floor = (state, state["floor_mjd"]) if gap is None else (gap, gap["mjd_lo"])
    failing = _keeps_failing(part["cursor"], page, healthy)
    if failing and gap is None:
        _keep_gap(state, dict(mjd_lo=floor, mjd_hi=state["cursor"]["mjd_hi"]))
        state.update(through_mjd=state["target_mjd"], cursor=None, revisit_after=int(time.time()) + 3600)
        store.set_state(RECENT_KEY, state)
        return
    part["cursor"] = _next_cursor(part["cursor"], page, healthy, floor=floor)
    if failing and floor < part["cursor"]["mjd_lo"] and len(state["gaps"]) < MAX_GAPS:
        rest = {key: value for key, value in gap.items() if key not in ("cursor", "asked")}
        gap["mjd_lo"] = part["cursor"]["mjd_lo"]
        state["gaps"].insert(state["gaps"].index(gap) + 1, dict(rest, mjd_hi=gap["mjd_lo"]))
    if part["cursor"].get("done"):
        if gap is not None:
            state["gaps"] = [other for other in state["gaps"] if other is not gap]
        else:
            state.update(through_mjd=state["target_mjd"], cursor=None,
                         completed_utc=utc_now_iso(), revisit_after=int(time.time()) + 3600)
            state["last_window"] = dict(state.pop("window", {}), mjd_lo=floor, mjd_hi=state["target_mjd"],
                                        completed_utc=state["completed_utc"])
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
    """Read one page of the recent interval, of a gap or of older history. True if another may follow."""
    history = store.get_state(CURSOR)
    history_done = bool(history and history.get("done"))
    stored = store.count_alerts()
    remaining = cap - stored if cap else 60
    if _disk_full(store):
        stats["scan_paused"] = "disk"
        return False
    known = "through_mjd" in recent or "cursor" in recent
    kind, part = _next_part(recent, history_done)
    if remaining <= 0:
        stats["scan_paused"] = "object limit"
        return False
    if antares_waits(store) or 0 < store.get_state(SCAN_FROM, 0) - time.time() <= 3600 + SCAN_LATER:
        stats["scan_paused"] = "ANTARES rate limit"
        return False
    if kind is None:
        return False
    if not history and not known and watermark is None:
        return False  # Nothing tells yet where the new alerts begin.
    try:
        if kind == "recent":
            cur = recent["cursor"]
        elif kind == "gap":
            cur = part.setdefault("cursor", dict(mjd_hi=part["mjd_hi"], mjd_lo=part["mjd_lo"], offset=0, done=False))
            recent["gap_turn"] = recent.get("gap_turn", 0) + 1
        elif not history:
            hi = float(watermark or (datetime.now(timezone.utc).timestamp() / 86400 + 40587)) + .05
            cur = dict(mjd_hi=hi, mjd_lo=max(MIN_MJD, hi - 14), offset=0, done=False)
        else:
            cur = history
        # The turn and the attempt are saved before the page is read. A page that fails, raises or ends the process
        # cannot hold up the others, and after three attempts it is divided.
        tried = cur.get("failed", 0)
        cur["failed"] = tried + 1
        if known:
            recent["turn"] = (recent.get("turn", 0) + 1) % len(TURNS)
            if part is not None:
                part["asked"] = recent.get("gap_turn", 0) + 1
            store.set_state(RECENT_KEY, recent)
        if kind == "backfill":
            store.set_state(CURSOR, cur)
        budget = 60
        if _crowded(store, scorer):
            live = stats.get("antares_head", 0) + stats.get("fink", 0)
            budget = max(2, BATCH_SIZE // 2 - live)
        stats[kind + "_limit"] = min(budget, remaining)
        page = dict(by_tag={}, errors=1, scored=0, next_offset=cur["offset"], reached_end=False, es_total_hits=None)
        if tried < TRIES:  # More than that only if this page has ended the process each time.
            try:
                page = poll_live_antares_lsst(
                    store, scorer, tags=("rubin_all",), per_tag=60, max_total=stats[kind + "_limit"],
                    start_offset=int(cur["offset"]), max_scan=600,
                    sort_field="-properties.newest_alert_observation_time",
                    mjd_lo=cur["mjd_lo"], mjd_hi=cur["mjd_hi"], **({"ra": cur["ra"]} if cur.get("ra") else {}),
                    skip_solar_system=True, stop_event=stop, skip_existing=True, max_workers=8, audit_backfill=True,
                )
            except Exception:
                LOG.exception("ANTARES page processing failed")
        stats[kind] = stats.get(kind, 0) + page["scored"]
        stats["errors"] += page["errors"]
        stats["scan_pages"] = stats.get("scan_pages", 0) + 1
        if not stop.is_set():
            audit = record_backfill_page(store, cur, page, recent=kind != "backfill")
            stats[kind + "_page"] = audit
            healthy = stats.get("antares_answers", stats.get("antares_head_errors") == 0)
            if antares_waits(store):
                healthy = False  # A rate limit says nothing about this one search.
                store.set_state(SCAN_FROM, store.get_state(WAIT_KEY) + SCAN_LATER)
            if known:
                _count(recent, kind, cur, page, store.count_alerts() - stored)
                if part and (page.get("by_tag") or not healthy):  # An outage says nothing about this part.
                    part.pop("asked", None)
            if kind != "backfill":
                _advance_recent(store, recent, page, audit, healthy, part if kind == "gap" else None)
            else:
                stats["advanced"] = _advance_history(store, recent if known else None, cur, page, healthy)
        return _keep_reading(page)
    except Exception:
        stats["errors"] += 1
        LOG.exception("ANTARES page processing failed")
        return False


def _advance_history(store, recent, cursor, page, healthy):
    """Save the position in older history. True if it got further. A slice that keeps failing goes to `gaps`, so that
    the history behind it does not wait."""
    if recent is not None and _keeps_failing(cursor, page, healthy):
        lo, hi = cursor["mjd_lo"], cursor["mjd_hi"]
        for day in range(math.floor(lo), math.ceil(hi)):
            recent.setdefault("gaps", []).append(dict(mjd_lo=max(lo, day), mjd_hi=min(hi, day + 1), history=True))
        page = dict(by_tag=dict(rubin_all=0), reached_end=True)
        cursor = dict(mjd_hi=hi, mjd_lo=lo, offset=0, done=False)
    after = _next_cursor(cursor, page, healthy)
    if recent is not None:
        store.set_state(RECENT_KEY, recent)
    store.set_state(CURSOR, after)
    store.set_state("antares_backfill_phase", "live" if after.get("done") else "mjd_sweep")
    store.set_state("antares_backfill_offset", after["offset"])
    return bool(page.get("by_tag")) and after != cursor


def _crowded(store, scorer):
    """So many stored objects wait for their refinement that a page may add only a few."""
    return bool(getattr(scorer, "v91_physics_fusion", None)) and store.pending_enrichment_count() >= BATCH_SIZE * 5


def _refine(store, scorer, matcher, stop, stats):
    try:
        batch = enrich_batch_sync(store, scorer, matcher, batch_size=BATCH_SIZE, stop_event=stop, max_workers=3)
        stats["errors"] += batch["errors"]
        for key in ("checked", "upgraded", "errors"):
            if key in batch and key in stats.get("stage_b", {}):
                batch[key] += stats["stage_b"][key]
        stats["stage_b"] = batch
        return True
    except Exception:
        stats["errors"] += 1
        LOG.exception("Stage B failed")
        return False


def _refine_beside(store, scorer, matcher, stop, over):
    """Refine stored objects in batches while the same cycle reads new ones. Both mostly wait for other services.

    The first batch starts at once, however few objects wait, each further one when enough do. None starts after `over`.
    While ANTARES has asked for a pause there is only the first, with objects that need nothing from ANTARES."""
    stats, first = dict(errors=0), True
    while not stop.is_set():
        ending = over.is_set()
        if first or (not ending and getattr(scorer, "v91_physics_fusion", None) and not antares_waits(store)
                     and store.pending_enrichment_count() >= BATCH_SIZE):
            first = False
            if not _refine(store, scorer, matcher, stop, stats):
                over.wait(30)
        elif ending:
            break
        else:
            over.wait(1)
    return stats


def _retry(store, scorer, stop, cap):
    """Read objects again whose first reading failed. Without an entry that is due, this takes no time."""
    until, failed = time.monotonic() + RETRY_SECONDS, 0
    while failed < RETRY_FAILURES and time.monotonic() < until:
        outcome = retry_one(store, scorer, stop, cap=cap, timeout=10.0)
        if outcome is None:
            break
        failed = failed + 1 if outcome == "failed" else 0


def sync_once(store, scorer, matcher, stop, cap):
    """One bounded pass. A failed source must not stop enrichment of saved alerts."""
    stats = dict(started_utc=utc_now_iso(), errors=0)
    started = time.monotonic()
    watermark = store.get_state("antares_head_mjd_watermark")
    # The watermark stays where it is while one search fails. What lies before the scan's own boundary is the scan's.
    begin = max((float(mjd) for mjd in (watermark, store.get_state(RECENT_KEY, {}).get("through_mjd")) if mjd), default=None)
    recent = {}
    newest = None
    waits = antares_waits(store)
    try:
        head = poll_live_antares_lsst(
            store, scorer, tags=ALL_ANTARES_LSST_TAGS, per_tag=30, max_total=90,
            start_offset=0, max_scan=1000, sort_field="-properties.newest_alert_observation_time",
            mjd_lo=begin, mjd_lo_exclusive=begin is not None, skip_solar_system=True,
            stop_event=stop, skip_existing=True, max_workers=4,
        )
        # During a wait nothing was asked, which says nothing about ANTARES.
        stats["antares_head"], stats["antares_head_errors"] = head["scored"], None if waits else head["errors"]
        if "by_tag" in head:  # One broken object, or one of five searches that fails, is no outage.
            stats["antares_answers"] = bool(head["by_tag"])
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
    more = _scan_page(store, scorer, stop, cap, stats, recent, watermark)
    if stop.is_set():
        return stats
    # Not earlier: a refined object no longer takes the same alert from the other broker, and a batch that ends the
    # process must not keep the scan from its first page.
    over = Event()
    with ThreadPoolExecutor(1, thread_name_prefix="refine") as pool:
        beside = pool.submit(_refine_beside, store, scorer, matcher, stop, over)
        try:
            _go_on(store, scorer, stop, cap, stats, recent, watermark, scan_until if more else 0)
        finally:
            over.set()
        try:
            refined = beside.result()
            stats["errors"] += refined.pop("errors")
            stats.update(refined)
        except Exception:
            stats["errors"] += 1
            LOG.exception("Refinement failed")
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


def _go_on(store, scorer, stop, cap, stats, recent, watermark, scan_until):
    """Further pages of the scan, then the smaller steps of the cycle."""
    waited = 0
    while not stop.is_set() and time.monotonic() < scan_until:
        if waited < ROOM_SECONDS and _crowded(store, scorer):
            stop.wait(1)
            waited += 1
            continue
        waited = 0
        if not _scan_page(store, scorer, stop, cap, stats, recent, watermark):
            break
    if stop.is_set():
        return
    try:
        _retry(store, scorer, stop, cap)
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
