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

    def save(self, numbers):
        rows = [(str(170000000000000000 + n), self.objects[n][0]) for n in numbers]
        self.db._exec_write(lambda c: c.executemany(
            f"INSERT OR REPLACE INTO lsst_alerts(dia_object_id,latest_mjd,top_prob_sky,top_prob_pl,{','.join(TEXT)}) "
            f"VALUES(?,?,0,0,{','.join(['?'] * len(TEXT))})", [(*row, *[""] * len(TEXT)) for row in rows]))
        self.saved.update({n: self.objects[n][0] for n in numbers})

    def poll(self, _store, _scorer, *, tags, mjd_lo=None, mjd_hi=None, start_offset=0, max_total=60, max_scan=600, ra=None, **_k):
        if tags != ("rubin_all",):  # The fast poll only moves the head. The scans have to find everything.
            return dict(newest_mjd_seen=max(mjd for mjd, _ in self.objects.values()), scored=0, errors=0)
        audit = dict(scanned=0, filtered=0, duplicates=0, failed=0, fetch_errors=0, failed_locus_ids=[])
        if self.failing(mjd_lo, mjd_hi):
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
        rows = sorted(self.rows(when["gte"], when["lt"], (ra.get("gte", 0), ra.get("lt", 361))))
        return httpx.Response(200, json=dict(meta=dict(count=min(10000, len(rows))), data=[
            dict(locus_id=f"ANT{n}", properties=dict(newest_alert_observation_time=self.objects[n][0], survey={
                "lsst": {"dia_object_id": [str(170000000000000000 + n)]}})) for n in rows[:int(params["limit"])]]))

    def cycle(self, path):
        """One cycle of a worker that has just started."""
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
    _start(sky, path, through=NIGHT + 1.45, swept=NIGHT)
    sky.failing = lambda lo, hi: NIGHT + 2 <= lo and hi < NIGHT + 2.95  # The night before the last one.
    for _ in range(300):
        sky.cycle(path)
    assert {n for n, (mjd, _) in sky.objects.items() if not NIGHT + 2 <= mjd < NIGHT + 2.9} == set(sky.saved)
    with closing(LSSTAlertStore(path)) as sky.db:
        progress = coverage.scan_progress(sky.db)
        assert progress["complete_to_mjd"] == NIGHT + 2 and progress["behind_days"] > 1.3 and progress["unread_parts"] == 1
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
    assert old == dict(mjd_lo=LIVE["floor_mjd"], mjd_hi=LIVE["target_mjd"] + 1e-7, cursor=LIVE["cursor"])
    # The days follow on each other without a hole. The overlap of 15 minutes stays.
    assert [day["mjd_hi"] for day in days] == [HEAD - .5, 61403, 61402, 61401]
    assert [day["mjd_lo"] for day in days] == [61403, 61402, 61401, pytest.approx(LIVE["target_mjd"] - 15 / 1440)]
    assert store.get_state(sync.RECENT_KEY) == state and sync._recent_window(store, HEAD, HEAD + .4) == state
    assert coverage.scan_progress(store)["behind_days"] is None
    store.set_state("antares_head_mjd_watermark", HEAD)
    assert coverage.scan_progress(store) == dict(complete_to_mjd=LIVE["floor_mjd"], behind_days=4.251, unread_parts=6,
                                                 unread_days=4.262, repairs=0)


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
    kinds = lambda state, done: Counter(sync._next_kind(dict(state, turn=turn), done) for turn in range(10))
    assert kinds(everything, False) == dict(recent=8, gap=1, backfill=1)
    assert kinds(dict(cursor=everything["cursor"]), False) == dict(recent=9, backfill=1)
    assert kinds(dict(gaps=everything["gaps"]), False) == dict(gap=5, backfill=5)
    assert kinds({}, False) == dict(backfill=10) and kinds({}, True) == {None: 10}
    assert kinds(everything, True) == dict(recent=9, gap=1)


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
    assert coverage.scan_progress(store) == dict(complete_to_mjd=NIGHT + 2, behind_days=1.4, unread_parts=1,
                                                 unread_days=.9, repairs=len(repairs))


@pytest.mark.parametrize("outage", [True, False])
def test_failing_gaps(store, monkeypatch, outage):
    """An outage of the whole service changes nothing. If one place alone never answers and cannot be divided any
    more, it moves behind the other gaps and is asked again later."""
    place = dict(mjd_lo=NIGHT, mjd_hi=NIGHT + 1, cursor=dict(
        mjd_hi=NIGHT + .5, mjd_lo=NIGHT + .5 - 1e-9, ra=[10., 10. + 1e-7], offset=0, done=False, failed=2))
    other = dict(mjd_lo=NIGHT - 1, mjd_hi=NIGHT)
    before = dict(through_mjd=NIGHT + 1, cursor=None, gaps=[place, other], turn=4)
    store.set_state(sync.RECENT_KEY, before)
    sky, stats = Sky(monkeypatch), dict(errors=0, antares_head_errors=int(outage))
    sky.add([NIGHT + .5])
    sky.failing = lambda _lo, _hi: True
    assert not sync._scan_page(store, SimpleNamespace(), Event(), 0, stats, store.get_state(sync.RECENT_KEY), NIGHT + 1)
    gaps = store.get_state(sync.RECENT_KEY)["gaps"]
    assert stats["errors"] == 1 and sky.pages
    if outage:
        assert gaps == before["gaps"]
    else:
        assert gaps == [other, dict(place, cursor=dict(place["cursor"], failed=3))]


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
