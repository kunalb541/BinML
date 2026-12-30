"""New Rubin alerts first, nothing left out: both scans, the repairs and the nightly check on one made-up sky.

ANTARES is a list of objects here. The scans, the positions in the database and the nightly check are the real ones.
"""
from collections import Counter
from contextlib import closing
import json
import random
from threading import Event
import time
from types import SimpleNamespace

import httpx
import pytest

from broker import lsst_coverage as coverage, lsst_recovery as retry, lsst_sync as sync, stream_check as check
from broker.ingest import antares_lsst as ant
from broker.lsst_db import LSSTAlertStore

NIGHT = 61000
TEXT = ("top_class_sky", "top_class_pl", "probs_sky_json", "probs_pl_json", "superclass_sky_json",
        "conformal_set_sky_json", "conformal_set_pl_json", "updated_at")


class Killed(BaseException):
    """The process ends here. `except Exception` does not see it."""


class Sky:
    """Objects as {number: [time of the newest alert, right ascension]}, and what the site has stored of them."""

    def __init__(self, monkeypatch, seconds=0):
        self.objects, self.saved, self.pages, self.failing, self.db = {}, {}, [], lambda _lo, _hi: False, None
        self.head, self.now = {}, time.time()
        for module in (sync, check, coverage):
            monkeypatch.setattr(module, "time", SimpleNamespace(time=lambda: self.now, monotonic=time.monotonic))
        real = httpx.Client
        monkeypatch.setattr(check.httpx, "Client", lambda **_: real(transport=httpx.MockTransport(self.answer)))
        nothing = dict(scored=0, errors=0)
        monkeypatch.setattr(sync, "SCAN_SECONDS", seconds)
        monkeypatch.setattr(sync, "poll_live_antares_lsst", self.poll)
        monkeypatch.setattr(sync, "poll_live_fink_lsst", lambda *_a, **_k: nothing)
        monkeypatch.setattr(sync, "enrich_batch_sync", lambda *_a, **_k: nothing)
        monkeypatch.setattr(sync, "retry_one", lambda *_a, **_k: None)
        monkeypatch.setattr(sync, "sync_solar_system", lambda *_a: None)

    def add(self, times, ra=None):
        for mjd in times:
            n = len(self.objects)
            self.objects[n] = [mjd, ra(n) if ra else n * 0.618 % 1 * 360]
        return range(len(self.objects) - len(times), len(self.objects))

    def rows(self, lo, hi, ra):
        west, east = ra or (0, 360)
        return [n for n, (mjd, place) in self.objects.items() if lo <= mjd < hi and west <= place < east]

    def fails(self, lo, hi, ra):
        """`failing` gets the right ascension too if it takes one. Only then does it hold for the nightly check."""
        return self.failing(*(lo, hi, ra or (0, 360))[:self.failing.__code__.co_argcount])

    def save(self, numbers):
        rows = [(str(170000000000000000 + n), self.objects[n][0]) for n in numbers]
        self.db._exec_write(lambda c: c.executemany(
            f"INSERT OR REPLACE INTO lsst_alerts(dia_object_id,latest_mjd,top_prob_sky,top_prob_pl,{','.join(TEXT)}) "
            f"VALUES(?,?,0,0,{','.join(['?'] * len(TEXT))})", [(*row, *[""] * len(TEXT)) for row in rows]))
        self.saved.update({n: self.objects[n][0] for n in numbers})

    def poll(self, _store, _scorer, *, tags, mjd_lo=None, mjd_hi=None, start_offset=0, max_total=60, max_scan=600, ra=None, **_k):
        if tags != ("rubin_all",):  # The fast poll only moves the head. The scans have to find everything.
            return dict(newest_mjd_seen=max(mjd for mjd, _ in self.objects.values()), scored=0, errors=0) | self.head
        audit = dict(scanned=0, filtered=0, duplicates=0, failed=0, fetch_errors=0, failed_locus_ids=[])
        if self.fails(mjd_lo, mjd_hi, ra):
            self.pages.append((mjd_lo, mjd_hi, []))
            return dict(polled_at="now", by_tag={}, errors=1, scored=0, next_offset=start_offset, reached_end=False,
                        es_total_hits=None, audit=audit)
        rows = sorted(self.rows(mjd_lo, mjd_hi, ra), key=lambda n: (-self.objects[n][0], n))
        new, offset = [], start_offset
        for n in rows[start_offset:min(start_offset + max_scan, ant.ANTARES_MAX_ES_OFFSET)]:
            offset += 1
            if self.saved.get(n) != self.objects[n][0]:
                new.append(n)
                if len(new) == max_total:
                    break
        self.save(new)
        self.pages.append((mjd_lo, mjd_hi, new))
        return dict(polled_at="now", by_tag={"rubin_all": len(new)}, errors=0, scored=len(new), next_offset=offset,
                    reached_end=offset >= len(rows), es_total_hits=min(len(rows), 10000), audit=audit)

    def answer(self, request):
        """The searches of the nightly check."""
        if request.method == "POST":
            return httpx.Response(200, json=[{"f:objects": 1, "f:alerts": 1}])
        params = request.url.params
        ranges = {key: limits for clause in json.loads(params["elasticsearch_query"])["query"]["bool"]["must"]
                  for key, limits in clause.get("range", {}).items()}
        when, ra = ranges["properties.newest_alert_observation_time"], ranges.get("ra", {})
        place = (ra.get("gte", 0), ra.get("lt", 361))
        if self.failing.__code__.co_argcount > 2 and self.fails(when["gte"], when["lt"], place):
            return httpx.Response(500)
        rows = sorted(self.rows(when["gte"], when["lt"], place))
        return httpx.Response(200, json=dict(meta=dict(count=min(10000, len(rows))), data=[
            dict(locus_id=f"ANT{n}", properties=dict(newest_alert_observation_time=self.objects[n][0], survey={
                "lsst": {"dia_object_id": [str(170000000000000000 + n)]}})) for n in rows[:int(params["limit"])]]))

    def cycle(self, path):
        """One cycle of a worker that has just started, four minutes after the last one."""
        self.now += 240
        with closing(LSSTAlertStore(path)) as self.db:
            stats = sync.sync_once(self.db, SimpleNamespace(), None, Event(), 0)
            state = self.db.get_state(sync.RECENT_KEY)
            nights = self.db.get_state(check.STATE, {})
            if nights.get("due"):  # No pause between two nights.
                self.db.set_state(check.STATE, dict(nights, due=0))
        return stats, state


def _start(sky, path, *, through, swept, floor=NIGHT - 20):
    """A site that has read everything between `swept` and `through`."""
    with closing(LSSTAlertStore(path)) as sky.db:
        sky.save([n for n, (mjd, _) in sky.objects.items() if swept <= mjd <= through])
        sky.db.set_state(sync.RECENT_KEY, dict(through_mjd=through, cursor=None, revisit_after=0))
        sky.db.set_state(sync.CURSOR, dict(mjd_lo=swept - 1, mjd_hi=swept, offset=0, done=False))
        sky.db.set_state("antares_head_mjd_watermark", through)
        sky.db.set_state(check.STATE, dict(nights={str(n): dict(listed=0, stored=0, missing=0, older=0)
                                                   for n in range(check.FIRST_NIGHT, floor)}))


def _kind(stats):
    return next(kind for kind in ("recent", "gap", "backfill") if kind + "_page" in stats)


@pytest.mark.parametrize("seconds", [0, 60])
def test_the_newest_night_comes_first_and_nothing_is_left_out(tmp_path, monkeypatch, seconds):
    """Four nights behind, with a crowded exposure, older history, and alerts that keep arriving."""
    monkeypatch.setattr(sync, "MIN_MJD", NIGHT - 20.)
    sky, path = Sky(monkeypatch, seconds), tmp_path / "sky.db"
    for night in range(5):
        sky.add([NIGHT + night + n * .4 / 700 for n in range(700)])
    sky.add([NIGHT + 2.2] * 10500, ra=lambda n: 150 + n * 0.618 % 1 * 3.5)
    sky.add([NIGHT - 20 + n * 19.9 / 3000 for n in range(3000)])
    _start(sky, path, through=NIGHT + .45, swept=NIGHT)
    newest, kinds, checked, early = NIGHT + 4.4, [], {}, 0
    for cycle in range(2500):
        stats, state = sky.cycle(path)
        assert stats["errors"] == 0
        if cycle < 20 and not seconds:
            kinds.append(_kind(stats))
        if stats.get("stream_check"):
            record = stats["stream_check"]
            assert record["missing"] == record["unreadable"] == 0  # An unread night is never called a loss.
            checked[cycle] = record["listed"]
            early += bool(state["cursor"] or state["gaps"])
        if cycle < 60:  # New objects, and others that are observed again and so leave their old place.
            newest += .002
            sky.add([newest] * 15)
            for n in random.Random(cycle).sample(range(3500), 5):
                sky.objects[n][0] = newest
        elif cycle == 300:
            monkeypatch.setattr(sync, "SCAN_SECONDS", 60)
        elif not state["cursor"] and not state["gaps"] and len(checked) >= 24:
            break
    assert sky.saved == {n: mjd for n, (mjd, _) in sky.objects.items()}
    with closing(LSSTAlertStore(path)) as sky.db:
        progress = coverage.scan_progress(sky.db)
        assert state["through_mjd"] == newest and sky.db.get_state(sync.CURSOR)["done"]
        assert progress["unread_parts"] == progress["unread_days"] == progress["repairs"] == 0
        assert sum(kind["new_objects"] for kind in state["by_kind"].values()) == len(sky.objects) - 700
    if not seconds:
        assert early >= 3  # Finished nights are checked while the scan is still busy with others.
        # Eight pages of ten for the newest night, one for what is left of the others, one for history.
        assert Counter(kinds[:10]) == Counter(kinds[10:]) == dict(recent=8, gap=1, backfill=1)
        last = {n for n, (mjd, _) in enumerate(sky.objects.values()) if NIGHT + 4 <= mjd}
        order = [n for *_, new in sky.pages for n in new]
        assert set(order[:700]) & last and len(set(order[:900]) & last) >= 600


@pytest.mark.parametrize("seed", range(3))
def test_a_worker_that_dies_anywhere_loses_nothing(tmp_path, monkeypatch, seed):
    """Three hundred stored objects are lost. The check finds them, and the scan reads them again while alerts keep
    arriving. The process ends before or after any write to the database."""
    monkeypatch.setattr(sync, "MIN_MJD", NIGHT - 3.)
    monkeypatch.setattr(check, "FIRST_NIGHT", NIGHT - 3)
    chance, sky, path, deaths = random.Random(seed), Sky(monkeypatch), tmp_path / "sky.db", 0
    for night in range(-3, 3):
        sky.add([NIGHT + night + n * .4 / 600 for n in range(600)])
    _start(sky, path, through=NIGHT + 1.45, swept=NIGHT)
    lost = [n for n, (mjd, _) in sky.objects.items() if NIGHT + .1 <= mjd < NIGHT + .3]
    for n in lost:
        del sky.saved[n]
    with closing(LSSTAlertStore(path)) as sky.db:
        sky.db._exec_write(lambda c: c.executemany("DELETE FROM lsst_alerts WHERE dia_object_id=?", [
            (str(170000000000000000 + n),) for n in lost]))
    write, armed = LSSTAlertStore._exec_write, [True]
    put = LSSTAlertStore.set_state

    def dies(real):
        def save(self, *args, **kwargs):
            when = chance.random() if armed[0] else 1
            if when < .02:
                raise Killed
            done = real(self, *args, **kwargs)
            if when < .04:
                raise Killed
            return done
        return save

    newest, records = NIGHT + 2.4, []
    for cycle in range(1500):
        monkeypatch.setattr(LSSTAlertStore, "_exec_write", dies(write))
        monkeypatch.setattr(LSSTAlertStore, "set_state", dies(put))
        try:
            stats, state = sky.cycle(path)
        except Killed:
            deaths += 1
            continue
        finally:
            monkeypatch.setattr(LSSTAlertStore, "_exec_write", write)
            monkeypatch.setattr(LSSTAlertStore, "set_state", put)
            sky.saved = _stored(path, sky)
        records += [stats["stream_check"]] if stats.get("stream_check") else []
        if cycle < 120:
            newest += .001
            sky.add([newest] * 5)
        elif not state["cursor"] and not state["gaps"] and sky.saved == {n: mjd for n, (mjd, _) in sky.objects.items()}:
            break
    assert deaths > 5 and sky.saved == {n: mjd for n, (mjd, _) in sky.objects.items()}
    assert not state["gaps"] and state["through_mjd"] == newest
    with closing(LSSTAlertStore(path)) as sky.db:
        assert check.stream_summary(sky.db)["missing"] == 0
        assert sky.db.get_state(check.STATE)["nights"][str(NIGHT)]["rereads"] == 1


def _stored(path, sky):
    with closing(LSSTAlertStore(path)) as db:
        rows = db._exec_read(lambda c: c.execute("SELECT dia_object_id, latest_mjd FROM lsst_alerts").fetchall())
    return {int(oid) - 170000000000000000: mjd for oid, mjd in rows}


def test_a_search_that_always_fails_leaves_the_others_their_pages(tmp_path, monkeypatch):
    monkeypatch.setattr(sync, "MIN_MJD", NIGHT - 3.)
    sky, path = Sky(monkeypatch), tmp_path / "sky.db"
    for night in range(-3, 4):
        sky.add([NIGHT + night + n * .4 / 900 for n in range(900)])
    monkeypatch.setattr(sync, "MAX_GAPS", 10)
    _start(sky, path, through=NIGHT + 1.45, swept=NIGHT)
    sky.failing = lambda lo, hi: NIGHT + 2 <= lo and hi < NIGHT + 2.95  # The night before the last one.
    for _ in range(300):
        sky.cycle(path)
    assert {n for n, (mjd, _) in sky.objects.items() if not NIGHT + 2 <= mjd < NIGHT + 2.9} == set(sky.saved)
    with closing(LSSTAlertStore(path)) as sky.db:
        progress = coverage.scan_progress(sky.db)
        assert progress["complete_to_mjd"] == NIGHT + 2 and progress["behind_days"] > 1.3
        # Every part that fails is tried in halves. All of them lie in that night, and there is no end of ever smaller ones.
        assert 1 < progress["unread_parts"] <= 10 and progress["unread_days"] <= 1
        assert not check.stream_summary(sky.db)["missing"]
    sky.failing = lambda _lo, _hi: False
    for _ in range(400):
        _, state = sky.cycle(path)
        if not state["cursor"] and not state["gaps"]:
            break
    assert sky.saved == {n: mjd for n, (mjd, _) in sky.objects.items()}


def test_a_page_that_raises_leaves_the_others_their_pages(tmp_path, monkeypatch):
    """The turn is saved before the page is read."""
    monkeypatch.setattr(sync, "MIN_MJD", NIGHT - 3.)
    sky, path = Sky(monkeypatch), tmp_path / "sky.db"
    for night in range(-3, 4):
        sky.add([NIGHT + night + n * .4 / 200 for n in range(200)])
    _start(sky, path, through=NIGHT + 1.45, swept=NIGHT)

    def broken(lo, _hi):
        if lo > NIGHT + 2.5:
            raise ValueError("The newest interval cannot be read")
        return False

    sky.failing = broken
    errors = sum(sky.cycle(path)[0]["errors"] for _ in range(150))
    assert errors > 50 and {n for n, (mjd, _) in sky.objects.items() if mjd < NIGHT + 2.5} == set(sky.saved)
    # Now this part is a gap, the first one in the list. A newer night comes and goes, and so does an older part.
    sky.failing = lambda lo, hi: broken(lo, hi) if hi < NIGHT + 4 else False
    sky.add([NIGHT + 4 + n * .4 / 200 for n in range(200)])
    old = sky.add([NIGHT - 2 + n * .4 / 200 for n in range(200)])
    with closing(LSSTAlertStore(path)) as db:
        state = db.get_state(sync.RECENT_KEY)
        db.set_state(sync.RECENT_KEY, dict(state, gaps=[*state["gaps"], dict(mjd_lo=NIGHT - 2, mjd_hi=NIGHT - 1)]))
    errors = sum(sky.cycle(path)[0]["errors"] for _ in range(100))
    assert errors > 20 and set(old) <= set(sky.saved) and sum(mjd >= NIGHT + 4 for mjd in sky.saved.values()) == 200


@pytest.fixture
def store():
    with closing(LSSTAlertStore(":memory:")) as db:
        yield db


# The site on 30 December 2026 at 17:44 UTC, under 2.48.0.
LIVE = dict(through_mjd=61400.12095274909, target_mjd=61400.215486886664, floor_mjd=61400.11053608242, history_next=False,
            revisit_after=1798265522, cursor=dict(mjd_hi=61400.17951430475, mjd_lo=61400.176234618775, offset=3785, done=False))
HEAD = 61404.361775932295


def test_an_interval_of_the_previous_version_is_continued(store):
    store.set_state(sync.RECENT_KEY, LIVE)
    state = sync._recent_window(store, HEAD, HEAD)
    assert state["cursor"] == dict(mjd_hi=HEAD + 1e-7, mjd_lo=HEAD - .5, offset=0, done=False)
    *days, old = state["gaps"]
    # Only what is still unread waits. Objects leave it meanwhile, so it starts at its first row.
    assert old == dict(mjd_lo=LIVE["floor_mjd"], mjd_hi=LIVE["cursor"]["mjd_hi"])
    # The days follow on each other without a hole. The overlap of 15 minutes stays.
    assert [day["mjd_hi"] for day in days] == [HEAD - .5, 61403, 61402, 61401]
    assert [day["mjd_lo"] for day in days] == [61403, 61402, 61401, pytest.approx(LIVE["target_mjd"] - 15 / 1440)]
    assert store.get_state(sync.RECENT_KEY) == state and sync._recent_window(store, HEAD, HEAD + .4) == state
    # The same numbers before and after the fast poll has saved its own mark. The overlaps count once.
    for old_mark in (True, False):
        assert coverage.scan_progress(store) == dict(
            complete_to_mjd=LIVE["floor_mjd"], newest_mjd=HEAD, watermark_is_old=old_mark, behind_days=4.251, unread_parts=6,
            unread_days=pytest.approx(HEAD - LIVE["target_mjd"] + 15 / 1440 + LIVE["cursor"]["mjd_hi"] - LIVE["floor_mjd"], abs=.001),
            repairs=0)
        store.set_state("antares_head_mjd_watermark", HEAD)


def test_the_lag_is_never_negative(store):
    """The fast poll reports an error in every cycle, so its mark stays. The scan goes on and finishes."""
    store.set_state("antares_head_mjd_watermark", NIGHT + .1)
    store.set_state(sync.RECENT_KEY, dict(through_mjd=NIGHT + .1, cursor=None))
    state = sync._recent_window(store, NIGHT + .1, NIGHT + .4)
    assert coverage.scan_progress(store)["behind_days"] == round(.3 + 15 / 1440, 3)
    page = dict(by_tag={"rubin_all": 3}, reached_end=True, next_offset=3, scored=3, es_total_hits=3)
    sync._advance_recent(store, state, page, {}, True)
    assert coverage.scan_progress(store) == dict(complete_to_mjd=NIGHT + .4, newest_mjd=NIGHT + .4, watermark_is_old=True,
                                                 behind_days=0, unread_parts=0, unread_days=0, repairs=0)
    # Parts that lie in each other count once.
    store.set_state(sync.RECENT_KEY, dict(state, gaps=[dict(mjd_lo=1, mjd_hi=3), dict(mjd_lo=1.5, mjd_hi=2),
                                                       dict(mjd_lo=2.5, mjd_hi=3.5), dict(mjd_lo=5, mjd_hi=6)]))
    assert coverage.scan_progress(store)["unread_days"] == 3.5


def test_nights_that_can_be_checked_while_the_scan_is_behind(monkeypatch):
    now = (61404.7393 - 40587) * 86400
    monkeypatch.setattr(check, "time", SimpleNamespace(time=lambda: now))
    nights, swept, through = {}, 61395.35604204763, LIVE["through_mjd"]
    active = coverage.unread(LIVE)
    assert active == [(LIVE["floor_mjd"], LIVE["target_mjd"] + 1e-7)]
    while (night := check._next_night(nights, through, swept, active)) is not None:
        nights[str(night)] = {}
    assert list(nights) == ["61399", "61398", "61397", "61396"]
    # Everything that the boundary has passed except what waits in the list, and no night that ended just now.
    waiting = [(61402, 61403), (61400.1, 61400.2)]
    nights = {}
    while (night := check._next_night(nights, 61404.36, 61400., waiting)) is not None:
        nights[str(night)] = {}
    assert list(nights) == ["61403", "61401"]
    now += .8 * 86400  # Night 61404 ended 0.54 days ago.
    assert check._next_night(nights, 61405.1, 61401.) == 61404


def test_a_rate_limit_moves_no_position(store):
    store.set_state(sync.RECENT_KEY, dict(LIVE, gaps=[dict(mjd_lo=61398, mjd_hi=61399)], turn=4))
    store.set_state(ant.WAIT_KEY, time.time() + 600)
    before, stats = store.get_state(sync.RECENT_KEY), dict(errors=0)
    assert not sync._scan_page(store, SimpleNamespace(), Event(), 0, stats, store.get_state(sync.RECENT_KEY), HEAD)
    assert stats["scan_paused"] == "ANTARES rate limit" and store.get_state(sync.RECENT_KEY) == before


def test_pages_go_to_whoever_has_work():
    everything = dict(cursor=dict(mjd_hi=1), gaps=[dict(mjd_lo=0, mjd_hi=1)])
    kinds = lambda state, done: Counter(sync._next_part(dict(state, turn=turn), done)[0] for turn in range(10))
    assert kinds(everything, False) == dict(recent=8, gap=1, backfill=1)
    assert kinds(dict(cursor=everything["cursor"]), False) == dict(recent=9, backfill=1)
    assert kinds(dict(gaps=everything["gaps"]), False) == dict(gap=9, backfill=1)
    assert kinds({}, False) == dict(backfill=10) and kinds({}, True) == {None: 10}
    assert kinds(everything, True) == dict(recent=9, gap=1)
    # If the last page of every gap failed, they leave the spare pages to the others.
    failed = dict(gaps=[dict(asked=5), dict(asked=3)])
    assert kinds(failed, False) == dict(gap=1, backfill=9) and kinds(failed, True) == dict(gap=10)
    assert kinds(dict(failed, cursor=everything["cursor"]), False) == dict(recent=8, gap=1, backfill=1)


def test_every_second_page_for_gaps_goes_to_the_oldest():
    repair, new, old = dict(mjd_lo=2, mjd_hi=3, night=2), dict(mjd_lo=8, mjd_hi=9), dict(mjd_lo=5, mjd_hi=6)
    pages = lambda *gaps: [sync._next_gap(gaps, turn) for turn in range(4)]
    assert pages(repair, new, old) == [repair, old] * 2 and pages(new, old) == [new, old] * 2 and pages(repair) == [repair] * 4
    # Those whose last page failed share every fourth page, whoever waited longest.
    dead, other = dict(old, asked=7), dict(repair, asked=3)
    assert pages(dead, other, new) == [new, new, new, other] and pages(dead, other) == [other] * 4


@pytest.mark.parametrize("night", [True, False])
def test_gaps_that_keep_failing_do_not_hold_up_the_others(tmp_path, monkeypatch, night):
    """Two of six gaps never answer while ANTARES answers other searches, and new alerts need nearly every page."""
    sky, path = Sky(monkeypatch), tmp_path / "sky.db"
    for day in range(-6, 0):
        sky.add([NIGHT + day + n * .4 / 100 for n in range(100)])
    _start(sky, path, through=NIGHT + .45, swept=NIGHT)
    with closing(LSSTAlertStore(path)) as db:
        db.set_state(sync.CURSOR, dict(done=True))
        db.set_state(sync.RECENT_KEY, dict(through_mjd=NIGHT + .45, cursor=None, gaps=[
            dict(mjd_lo=NIGHT + day, mjd_hi=NIGHT + day + .9, **(dict(night=NIGHT + day) if night else {}))
            for day in (-6, -5, -1, -2, -3, -4)]))
    sky.failing = lambda lo, _hi: lo < NIGHT - 4
    for cycle in range(400):
        sky.add([NIGHT + 1 + cycle * .001] * 50)
        _, state = sky.cycle(path)
    assert {n for n in sky.saved if sky.objects[n][0] < NIGHT} == set(range(200, 600))
    assert all(gap["mjd_lo"] < NIGHT - 4 for gap in state["gaps"])


def test_the_oldest_part_is_read_although_new_ones_keep_coming(tmp_path, monkeypatch):
    """Codex's case: seventy of a hundred pages are needed for the present night, and every day leaves a new part."""
    path, seen = str(tmp_path / "sky.db"), Counter()
    oldest = dict(mjd_lo=NIGHT - 3, mjd_hi=NIGHT - 2)

    def poll(*_a, mjd_lo, mjd_hi, start_offset, max_total, max_scan, **_k):
        total = 60 * (73 if mjd_hi < NIGHT - 3 else 63 if mjd_hi - mjd_lo >= .5 else 8)
        end = min(total, start_offset + max_scan, seen[mjd_lo, mjd_hi] + max_total)
        new = max(0, end - seen[mjd_lo, mjd_hi])
        seen[mjd_lo, mjd_hi] += new
        return dict(scored=new, errors=0, by_tag={"rubin_all": new}, next_offset=end, reached_end=end >= total, es_total_hits=total)

    monkeypatch.setattr(sync, "poll_live_antares_lsst", poll)
    with closing(LSSTAlertStore(path)) as db:
        db.set_state(sync.CURSOR, dict(mjd_lo=NIGHT - 10, mjd_hi=NIGHT - 9, offset=0, done=False))
        db.set_state(sync.RECENT_KEY, dict(through_mjd=NIGHT - .25, gaps=[oldest]))
    kinds, waiting = Counter(), []
    for day in range(20):
        for restart in range(8):
            with closing(LSSTAlertStore(path)) as db:
                sync._recent_window(db, NIGHT - .25 + day, NIGHT + .75 + day)
                for _ in range(13 if restart < 4 else 12):
                    stats = dict(errors=0, antares_head_errors=0)
                    sync._scan_page(db, SimpleNamespace(), Event(), 0, stats, db.get_state(sync.RECENT_KEY), NIGHT + .75 + day)
                    kinds[_kind(stats)] += 1
                state = db.get_state(sync.RECENT_KEY)
        assert state["cursor"] is None  # The present night is always finished on its own day.
        waiting.append([gap["mjd_lo"] for gap in state["gaps"]])
    assert kinds == dict(recent=1400, gap=400, backfill=200)
    assert oldest["mjd_lo"] in waiting[5] and oldest["mjd_lo"] not in waiting[7]
    assert max(map(len, waiting)) <= 8 and len(waiting[-1]) <= 4 and min(waiting[-1]) > NIGHT + 5


def test_repairs_come_before_unread_days_and_the_newest_day_before_older_ones():
    state = dict(gaps=[dict(mjd_lo=5, mjd_hi=6, night=5), dict(mjd_lo=7, mjd_hi=8)])
    sync._set_aside(state, 8, 9.5)
    assert [(gap["mjd_lo"], gap["mjd_hi"]) for gap in state["gaps"]] == [(5, 6), (9, 9.5), (8, 9), (7, 8)]


def test_a_repair_joins_the_unread_parts(store, monkeypatch):
    """A night with many lost objects is found while other nights are still unread. Both stay in the list."""
    monkeypatch.setattr(check, "FIRST_NIGHT", NIGHT)
    sky = Sky(monkeypatch)
    sky.add([NIGHT + .1 + n * .3 / 900 for n in range(900)])
    other = dict(mjd_lo=NIGHT + 2, mjd_hi=NIGHT + 2.9, cursor=dict(mjd_hi=NIGHT + 2.8, mjd_lo=NIGHT + 2.7, offset=60, done=False))
    store.set_state(sync.RECENT_KEY, dict(through_mjd=NIGHT + 3.4, cursor=None, gaps=[other], turn=7))
    store.set_state("antares_head_mjd_watermark", NIGHT + 3.4)
    store.set_state(check.STATE, dict(nights={str(NIGHT + 1): dict(listed=0, stored=0, missing=0, older=0)}))
    while not (record := check.check_stream(store, Event(), history=dict(done=True))):
        pass
    state = store.get_state(sync.RECENT_KEY)
    *repairs, last = state["gaps"]
    assert record["missing"] == 900 and last == other and state["turn"] == 7
    assert repairs and all(gap["night"] == NIGHT for gap in repairs)
    assert repairs[0]["mjd_lo"] <= NIGHT + .1 and repairs[-1]["mjd_hi"] >= NIGHT + .4
    # The repairs do not move the boundary back.
    assert coverage.scan_progress(store) == dict(complete_to_mjd=NIGHT + 2, newest_mjd=NIGHT + 3.4, watermark_is_old=False,
                                                 behind_days=1.4, unread_parts=1, unread_days=.8, repairs=len(repairs))


@pytest.mark.parametrize("kind", ["recent", "gap", "backfill"])
@pytest.mark.parametrize("indivisible", [False, True])
def test_outage_after_interrupted_pages_preserves_position(store, monkeypatch, kind, indivisible):
    """The last interruption left the attempt counter at the limit, without a response."""
    cur = dict(mjd_lo=NIGHT, mjd_hi=NIGHT + 1., offset=0, done=False)
    if indivisible:
        cur.update(mjd_hi=NIGHT + 1e-9, ra=[360. - 1e-7, 360.])
    recent = dict(through_mjd=NIGHT + 1.)
    if kind == "gap":
        recent["gaps"] = [dict(mjd_lo=NIGHT, mjd_hi=cur["mjd_hi"], cursor=cur)]
    elif kind == "recent":
        recent.update(floor_mjd=NIGHT, target_mjd=cur["mjd_hi"], cursor=cur)
    store.set_state(sync.CURSOR, cur if kind == "backfill" else dict(done=True))
    store.set_state(sync.RECENT_KEY, recent)

    def position():
        state = store.get_state(sync.RECENT_KEY)
        if kind == "backfill":
            return store.get_state(sync.CURSOR)
        if kind == "gap":
            return (state["gaps"] or [{}])[0].get("cursor")
        return state.get("cursor")

    def scan(healthy):
        stats = dict(errors=0, antares_answers=healthy)
        sync._scan_page(store, SimpleNamespace(), Event(), 0, stats, store.get_state(sync.RECENT_KEY), NIGHT + 1.)

    def interrupt(*args, **kwargs):
        raise Killed()

    monkeypatch.setattr(sync, "poll_live_antares_lsst", interrupt)
    for _ in range(sync.TRIES):
        with pytest.raises(Killed):
            scan(True)
    saved = position()
    assert saved == dict(cur, failed=sync.TRIES)
    for _ in range(2):
        scan(False)
        assert position() == saved
    scan(True)
    assert position() != saved  # Resume the split or set the persistent failure aside.


@pytest.mark.parametrize("outage", [True, False])
def test_a_place_that_cannot_be_divided(store, monkeypatch, outage):
    """An outage of the whole service changes nothing. If one place alone never answers and cannot be divided any
    more, the scan goes on behind it."""
    place = dict(mjd_lo=NIGHT, mjd_hi=NIGHT + 1, cursor=dict(
        mjd_hi=NIGHT + .5, mjd_lo=NIGHT + .5 - 1e-9, ra=[10., 10. + 1e-7], offset=0, done=False, failed=2))
    other = dict(mjd_lo=NIGHT - 1, mjd_hi=NIGHT)
    before = dict(through_mjd=NIGHT + 1, cursor=None, gaps=[place, other], turn=4)
    store.set_state(sync.RECENT_KEY, before)
    sky, stats = Sky(monkeypatch), dict(errors=0, antares_head_errors=int(outage))
    sky.failing = lambda _lo, _hi: True
    assert not sync._scan_page(store, SimpleNamespace(), Event(), 0, stats, store.get_state(sync.RECENT_KEY), NIGHT + 1)
    gaps = store.get_state(sync.RECENT_KEY)["gaps"]
    assert stats["errors"] == 1 and sky.pages
    if outage:
        assert gaps == before["gaps"]
    else:
        # What lies below it does not wait for the rest of its exposure either.
        ahead = dict(place["cursor"], ra=[10. + 1e-7, pytest.approx(10. + 3e-7)])
        del ahead["failed"]
        low = ahead["mjd_lo"]
        assert gaps == [dict(place, mjd_lo=low, cursor=ahead, asked=2), dict(mjd_lo=NIGHT, mjd_hi=low), other]


@pytest.mark.parametrize("day", [1, -3])
def test_everything_behind_a_dead_place_is_read(tmp_path, monkeypatch, day):
    """Every search that contains one object fails, in a night of new alerts or in older history. Only this one stays
    out, and the nightly check reports it."""
    monkeypatch.setattr(sync, "MIN_MJD", NIGHT - 4.)
    monkeypatch.setattr(check, "FIRST_NIGHT", NIGHT - 4)
    sky, path = Sky(monkeypatch), tmp_path / "sky.db"
    for night in range(-4, 3):
        sky.add([NIGHT + night + n * .4 / 50 for n in range(50)])
    _start(sky, path, through=NIGHT + .45, swept=NIGHT, floor=NIGHT - 4)
    dead = next(n for n, (mjd, _) in sky.objects.items() if mjd > NIGHT + day + .2)
    mjd, place = sky.objects[dead]
    sky.failing = lambda lo, hi, ra: lo <= mjd < hi and ra[0] <= place < ra[1]
    for _ in range(700):
        _, state = sky.cycle(path)
    assert set(sky.objects) - set(sky.saved) == {dead} and not state["cursor"]
    with closing(LSSTAlertStore(path)) as db:
        summary = check.stream_summary(db)
        # The last of the seven nights has not ended.
        assert summary["listed"] == summary["stored"] == 299 and summary["unreadable"] == 1 and db.get_state(sync.CURSOR)["done"]


@pytest.mark.parametrize("error", [ValueError, Killed])
@pytest.mark.parametrize("day", [1, -3])
def test_a_page_that_always_raises_or_ends_the_process_is_set_aside(tmp_path, monkeypatch, day, error):
    """Its time cannot be read at any place in the sky. It stays in the list, and everything else is read."""
    monkeypatch.setattr(sync, "MIN_MJD", NIGHT - 4.)
    monkeypatch.setattr(check, "FIRST_NIGHT", NIGHT - 4)
    sky, path = Sky(monkeypatch), tmp_path / "sky.db"
    for night in range(-4, 3):
        sky.add([NIGHT + night + n * .4 / 50 for n in range(50)])
    _start(sky, path, through=NIGHT + .45, swept=NIGHT, floor=NIGHT - 4)
    dead = next(n for n, (mjd, _) in sky.objects.items() if mjd > NIGHT + day + .2)

    def failing(lo, hi):
        if lo <= sky.objects[dead][0] < hi:
            raise error
        return False
    sky.failing = failing
    for _ in range(700):
        try:
            sky.cycle(path)
        except Killed:
            pass
    assert set(sky.objects) - set(_stored(path, sky)) == {dead}
    with closing(LSSTAlertStore(path)) as db:
        state, history, progress = db.get_state(sync.RECENT_KEY), db.get_state(sync.CURSOR), coverage.scan_progress(db)
    assert [int(gap["mjd_lo"]) for gap in state["gaps"]] == [NIGHT + day] and not state["cursor"] and history["done"]
    # A part of older history does not count as a lag of the new alerts.
    assert progress["unread_parts"] == 1 and (progress["behind_days"] > 0) is (day > 0)


@pytest.mark.parametrize("key", [dict(night=NIGHT), dict(history=True)])
def test_the_parts_of_a_failing_gap_stay_what_they_are(store, monkeypatch, key):
    """A repair holds the check of its night until all of it is read."""
    cursor = dict(mjd_hi=NIGHT + .8, mjd_lo=NIGHT, offset=120, done=False, failed=sync.TRIES - 1)
    store.set_state(sync.RECENT_KEY, dict(through_mjd=NIGHT + 2, cursor=None, turn=4, gaps=[
        dict(mjd_lo=NIGHT, mjd_hi=NIGHT + .8, cursor=cursor, **key)]))
    sky, stats = Sky(monkeypatch), dict(errors=0, antares_answers=True)
    sky.failing = lambda _lo, _hi: True
    sync._scan_page(store, SimpleNamespace(), Event(), 0, stats, store.get_state(sync.RECENT_KEY), NIGHT + 2)
    upper, lower = store.get_state(sync.RECENT_KEY)["gaps"]
    assert upper == dict(mjd_lo=NIGHT + .4, mjd_hi=NIGHT + .8, asked=2, cursor=dict(
        mjd_hi=NIGHT + .8, mjd_lo=NIGHT + .4, offset=0, done=False), **key)
    assert lower == dict(mjd_lo=NIGHT, mjd_hi=NIGHT + .4, **key)


def test_a_dead_place_in_the_newest_night_holds_up_no_newer_alert(tmp_path, monkeypatch):
    """Alerts keep arriving, and every search that contains one of the first of them fails."""
    sky, path = Sky(monkeypatch), tmp_path / "sky.db"
    sky.now = (NIGHT + 1 - 40587) * 86400
    sky.add([NIGHT + .4])
    _start(sky, path, through=NIGHT + .45, swept=NIGHT)
    with closing(LSSTAlertStore(path)) as db:
        db.set_state(sync.CURSOR, dict(done=True))
    waited, dead = {}, None
    for cycle in range(140):
        now = sky.now / 86400 + 40587
        new = sky.add([now - i * 1e-4 for i in range(5)])
        if cycle == 5:
            dead = new[2]
            mjd, place = sky.objects[dead]
            sky.failing = lambda lo, hi, ra: lo <= mjd < hi and ra[0] <= place < ra[1]
        _, state = sky.cycle(path)
        for n in sky.saved:
            waited.setdefault(n, sky.now / 86400 + 40587 - sky.objects[n][0])
    late = [n for n, days in waited.items() if days > .05 and n]
    assert len(late) <= 10 and all(abs(sky.objects[n][0] - mjd) < .01 for n in late)
    # One part holds it. The overlap of 15 minutes does not bring it back.
    assert sum(gap["mjd_lo"] <= mjd < gap["mjd_hi"] for gap in state["gaps"]) == 1
    assert not state["cursor"] or state["floor_mjd"] > mjd


def test_the_fast_poll_starts_where_the_scan_has_passed(tmp_path, monkeypatch):
    """One of its searches keeps failing, so its own mark stays. Then the scan has read the place that fails."""
    sky, path, begins = Sky(monkeypatch), tmp_path / "sky.db", []
    sky.add([NIGHT + .4, NIGHT + 1.2])
    _start(sky, path, through=NIGHT + .45, swept=NIGHT)
    sky.head = dict(errors=1, by_tag=dict(rubin_all=0))
    real = sky.poll

    def poll(*args, tags, mjd_lo=None, **kwargs):
        if tags != ("rubin_all",):
            begins.append((mjd_lo, kwargs["mjd_lo_exclusive"]))
        return real(*args, tags=tags, mjd_lo=mjd_lo, **kwargs)
    monkeypatch.setattr(sync, "poll_live_antares_lsst", poll)
    for _ in range(4):
        sky.cycle(path)
    assert begins[0] == (NIGHT + .45, True) and begins[-1] == (NIGHT + 1.2, True)
    with closing(LSSTAlertStore(path)) as db:
        assert db.get_state("antares_head_mjd_watermark") == NIGHT + .45


@pytest.mark.parametrize("answered", [["rubin_all"], []])
def test_one_failing_search_of_the_fast_poll_is_no_outage(tmp_path, monkeypatch, answered):
    """The fast poll finds an object that it can never read, or one of its searches fails. The others answer."""
    monkeypatch.setattr(sync, "MIN_MJD", NIGHT - 1.)
    sky, path = Sky(monkeypatch), tmp_path / "sky.db"
    for night in range(4):
        sky.add([NIGHT + night + n * .4 / 100 for n in range(100)])
    _start(sky, path, through=NIGHT + .45, swept=NIGHT)
    sky.head = dict(errors=1, by_tag=dict.fromkeys(answered, 0))
    sky.failing = lambda lo, hi: lo <= NIGHT + 2.301 < hi and hi - lo > .01
    for _ in range(150):
        sky.cycle(path)
    assert (len(sky.saved) == 400) is bool(answered)


def test_a_rate_limit_is_no_failure_of_the_search(store, monkeypatch):
    """The fast poll was answered, and then ANTARES asked for a pause. The place is neither divided nor put last."""
    cursor = dict(mjd_hi=NIGHT + .5, mjd_lo=NIGHT + .25, offset=0, done=False, failed=2)
    gaps = [dict(mjd_lo=NIGHT, mjd_hi=NIGHT + 1, cursor=cursor)]
    store.set_state(sync.RECENT_KEY, dict(through_mjd=NIGHT + 1, cursor=None, gaps=gaps, turn=4))
    sky, stats = Sky(monkeypatch), dict(errors=0, antares_answers=True)
    waits = iter([False])
    monkeypatch.setattr(sync, "antares_waits", lambda _store: next(waits, True))
    store.set_state(sync.WAIT_KEY, sky.now + 600)
    sky.failing = lambda _lo, _hi: True
    assert not sync._scan_page(store, SimpleNamespace(), Event(), 0, stats, store.get_state(sync.RECENT_KEY), NIGHT + 1)
    assert sky.pages and store.get_state(sync.RECENT_KEY)["gaps"] == gaps


def test_history_waits_until_the_new_alerts_have_a_beginning(store, monkeypatch):
    """Without one the history would start at the clock, and the first alert that is seen later would leave a hole."""
    sky, stats = Sky(monkeypatch), dict(errors=0, antares_answers=False)
    assert not sync._scan_page(store, SimpleNamespace(), Event(), 0, stats, {}, None)
    assert not sky.pages and store.get_state(sync.CURSOR) is None and not stats["errors"]


def test_a_repair_that_the_previous_version_was_reading_is_no_new_alert(store):
    """2.48.0 kept its place in the cursor of the new alerts."""
    cursor = dict(mjd_hi=NIGHT - 4.6, mjd_lo=NIGHT - 4.7, offset=300, done=False)
    store.set_state(sync.RECENT_KEY, dict(through_mjd=NIGHT + .4, target_mjd=NIGHT + .4, floor_mjd=NIGHT - 5 + .25, cursor=cursor))
    state = sync._recent_window(store, NIGHT + .4, NIGHT + .41)
    assert state["gaps"] == [dict(mjd_lo=NIGHT - 4.75, mjd_hi=NIGHT - 4.6, night=NIGHT - 5)]
    assert state["floor_mjd"] == NIGHT + .4 - 15 / 1440 and state["target_mjd"] == NIGHT + .41
    assert coverage.scan_progress(store)["behind_days"] < .03 and coverage.scan_progress(store)["repairs"] == 1
    assert sync._recent_window(store, NIGHT + .4, NIGHT + .41) == state


def test_rows_that_move_up_while_a_part_waits_are_read(tmp_path, monkeypatch):
    """Three thousand rows of this interval were read. Objects among them are observed again and leave it."""
    monkeypatch.setattr(sync, "MIN_MJD", NIGHT - 1.)
    sky, path = Sky(monkeypatch), tmp_path / "sky.db"
    sky.add([NIGHT + .4 - n * 1e-5 for n in range(3600)])
    _start(sky, path, through=NIGHT + .45, swept=NIGHT + .3995 - .03)
    unread = [n for n in range(3600) if n not in sky.saved]
    with closing(LSSTAlertStore(path)) as db:
        db.set_state(sync.CURSOR, dict(done=True))
        db.set_state(sync.RECENT_KEY, dict(through_mjd=NIGHT, target_mjd=NIGHT + .45, floor_mjd=NIGHT, cursor=dict(
            mjd_hi=NIGHT + .45, mjd_lo=NIGHT, offset=3600 - len(unread), done=False)))
    for n in range(len(unread)):
        sky.objects[n][0] = NIGHT + 1.4
    for _ in range(100):
        _, state = sky.cycle(path)
    assert len(unread) > 400 and not state["gaps"] and sky.saved == {n: mjd for n, (mjd, _) in sky.objects.items()}


@pytest.mark.parametrize("outage", [False, True])
def test_a_new_site_reads_everything_although_its_first_polls_fail(tmp_path, monkeypatch, outage):
    monkeypatch.setattr(sync, "MIN_MJD", NIGHT - 1.)
    sky, path = Sky(monkeypatch), tmp_path / "sky.db"
    sky.now = (NIGHT + .1 - 40587) * 86400
    sky.add([NIGHT + n * .1 / 50 for n in range(50)])
    sky.head = dict(errors=5, by_tag={}, newest_mjd_seen=None) if outage else dict(errors=1, by_tag=dict(rubin_all=0))
    sky.failing = lambda _lo, _hi: outage
    for cycle in range(120):
        sky.cycle(path)
        if cycle < 60:
            sky.add([(sky.now / 86400) + 40587])
        elif cycle == 60:
            sky.head, sky.failing = {}, lambda _lo, _hi: False
    assert sky.saved == {n: mjd for n, (mjd, _) in sky.objects.items()}


def test_a_slice_that_shrank_is_read_once_more():
    """Its first row count is kept. If objects have left, rows moved up past the position, even if nothing was new."""
    place = dict(mjd_hi=NIGHT + 1, mjd_lo=NIGHT, offset=0, done=False)
    page = lambda total, offset, new=0: dict(es_total_hits=total, next_offset=offset, reached_end=offset >= total, scored=new)
    second = sync.next_slice(place, page(900, 600), floor=NIGHT)
    assert second == dict(place, offset=600, hits=900)
    again = sync.next_slice(second, page(700, 700), floor=NIGHT)
    assert again == dict(place, again=1)
    assert sync.next_slice(sync.next_slice(again, page(700, 600), floor=NIGHT), page(650, 650), floor=NIGHT)["done"]
    assert sync.next_slice(second, page(900, 900), floor=NIGHT)["done"]


def test_the_real_poll_tells_a_failed_search_from_a_broken_object(store, monkeypatch):
    """And one row with a date ahead of time does not move the scans there. Neither does a row of an unknown shape raise."""
    now = time.time() / 86400 + 40587
    lsst = [{"dia_object_id": ["170000000000000001"]}, "text"]
    rows = [dict(id=f"ANT{n}", properties=dict(newest_alert_observation_time=mjd, num_alerts=1, survey=dict(lsst=lsst[n])))
            for n, mjd in enumerate([now + .9, now - .5])]
    broken = [False]

    def answer(request):
        if request.url.path.endswith("/loci") and not broken[0]:
            return httpx.Response(200, json=dict(meta=dict(count=2), data=rows))
        return httpx.Response(500)

    real = httpx.Client
    monkeypatch.setattr(ant.httpx, "Client", lambda **_: real(transport=httpx.MockTransport(answer)))
    ask = lambda: ant.poll_live_antares_lsst(store, SimpleNamespace(), tags=("rubin_all",), skip_existing=True, audit_backfill=True)
    result = ask()
    assert result["errors"] and result["by_tag"] == dict(rubin_all=0) and result["newest_mjd_seen"] == pytest.approx(now - .5)
    broken[0] = True
    result = ask()
    assert result["errors"] == 1 and result["by_tag"] == {}


def test_how_long_the_worst_retry_waits(store, monkeypatch):
    clock = [1_000_000]
    monkeypatch.setattr(retry.time, "time", lambda: clock[0])
    monkeypatch.setattr(ant, "retry_antares_locus", lambda *_a, **_k: "failed")
    store._exec_write(lambda c: retry.enqueue(c, ["ANT1"], clock[0]))
    assert retry.recovery_summary(store)["longest_wait_hours"] == 0
    first = clock[0]
    for attempts in range(1, 13):
        assert retry.retry_one(store, None, Event()) == "failed"
        summary = retry.recovery_summary(store)
        assert summary["most_attempts"] == attempts
        assert summary["longest_wait_hours"] == round((clock[0] - first) / 3600, 1)
        clock[0] = store._exec_read(lambda c: c.execute("SELECT due FROM lsst_locus_retry").fetchone()[0])
