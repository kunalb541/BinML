"""Live-head overflow, restart safety and targeted recovery without external services."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
import json
import sqlite3
import time
from threading import Barrier, Event, Lock
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest

from broker import lsst_coverage as coverage, lsst_sync as sync, lsst_recovery as retry
from broker.ingest import antares_lsst as ant
from broker.lsst_db import LSSTAlertStore


@pytest.fixture
def store():
    with closing(LSSTAlertStore(":memory:")) as db:
        yield db


def _page(lids=(), *, done=True, errors=0, offset=1):
    return dict(polled_at="2026-12-25T08:01:05Z", next_offset=offset, reached_end=done,
                by_tag={"rubin_all": 0} if not errors else {}, es_total_hits=offset,
                scored=0, errors=len(lids)+errors,
                audit=dict(scanned=len(lids), duplicates=0, filtered=0, failed=len(lids),
                           fetch_errors=errors, failed_locus_ids=list(lids)))


def _queue(db, *lids):
    db._exec_write(lambda c: retry.enqueue(c, lids, 1))


def _rows(db):
    return db._exec_read(lambda c: [tuple(r) for r in c.execute(
        "SELECT locus_id,attempts,due FROM lsst_locus_retry ORDER BY due,rowid")])


def test_one_time_migration_and_recovery_after_restart(tmp_path, monkeypatch):
    path = tmp_path / "old.db"
    with closing(LSSTAlertStore(path)) as db:
        db.set_state(coverage.LEDGER_KEY, [{"page": {}, "failed_locus_ids": ["ANT1", "ANT1", "../bad"]}])
    with closing(sqlite3.connect(path)) as c, c:
        c.execute("DROP TABLE lsst_locus_retry")
        c.execute("DELETE FROM lsst_state WHERE key=?", (retry.RECOVERY_KEY,))
    monkeypatch.setattr(ant, "retry_antares_locus", lambda *a, **k: "scored")
    with closing(LSSTAlertStore(path)) as db:
        assert [r[0] for r in _rows(db)] == ["ANT1"]
        assert retry.retry_one(db, None, Event()) == "scored"
    with closing(LSSTAlertStore(path)) as db:
        assert not _rows(db)
        assert retry.recovery_summary(db)["scored"] == 1


def test_locus_outlives_audit_rotation_and_backoff_survives_duplicate(store, monkeypatch):
    monkeypatch.setattr(coverage, "PAGE_LIMIT", 1)
    monkeypatch.setattr(retry.time, "time", lambda: 1200)
    cursor = dict(mjd_lo=61000, mjd_hi=61001, offset=0)
    coverage.record_backfill_page(store, cursor, _page(["ANTbad", "ANTold"]))
    assert retry.retry_one(store, None, Event()) is None
    monkeypatch.setattr(retry.time, "time", lambda: 1500)
    def fake_retry(db, scorer, lid, **kwargs):
        assert not db._mem_con.in_transaction
        if lid == "ANTbad":
            raise httpx.ReadTimeout("transient")
        return "unchanged"

    monkeypatch.setattr(ant, "retry_antares_locus", fake_retry)
    assert retry.retry_one(store, None, Event()) == "failed"
    coverage.record_backfill_page(store, cursor, _page(["ANTbad"]), recent=True)
    coverage.record_backfill_page(store, cursor, _page())
    assert _rows(store) == [("ANTold", 0, 1500), ("ANTbad", 1, 2100)]
    assert retry.retry_one(store, None, Event()) == "unchanged"
    assert retry.retry_one(store, None, Event()) is None
    audit = coverage.backfill_summary(store)
    assert audit["retained_failed_ids"] == 0 and audit["recovery"]["queued"] == 1
    assert "ANTbad" not in json.dumps(audit)
    assert audit["recovery"]["failed"] == audit["recovery"]["unchanged"] == 1


def test_shutdown_and_cap_never_consume_a_job(store, monkeypatch):
    _queue(store, "ANT1")
    sentinel = MagicMock(return_value="stopped")
    monkeypatch.setattr(ant, "retry_antares_locus", sentinel)
    monkeypatch.setattr(store, "count_alerts", lambda: 250000)
    stop = Event()
    retry.retry_one(store, None, stop, cap=250000)
    stop.set()
    retry.retry_one(store, None, stop)
    sentinel.assert_not_called()
    stop.clear()
    retry.retry_one(store, None, stop)
    assert sentinel.call_count == 1 and _rows(store) == [("ANT1", 0, 1)]


def _setup(db, monkeypatch, done=True):
    monkeypatch.setattr(sync, "SCAN_SECONDS", 0)  # One page per cycle, so that each step can be checked.
    # The night check asks ANTARES. tests/test_stream_check.py covers it without the network.
    monkeypatch.setattr(sync, "check_stream", lambda *_a, **_k: None)
    monkeypatch.setattr(sync, "sync_solar_system", lambda *_a: None)  # tests/test_solar_system.py
    db.set_state(sync.CURSOR, dict(mjd_lo=60980, mjd_hi=60994, offset=70, done=done))
    db.set_state("antares_head_mjd_watermark", 61000.0)
    monkeypatch.setattr(sync, "poll_live_fink_lsst", lambda *a, **k: {"scored": 0})
    monkeypatch.setattr(sync, "enrich_batch_sync", lambda *a, **k: {"errors": 0})


def _cycle(db):
    return sync.sync_once(db, SimpleNamespace(), None, Event(), 250000)


def test_head_overflow_equal_mjds_and_late_arrival(store, monkeypatch):
    _setup(store, monkeypatch)
    # 31 simultaneous loci exceed the per-tag limit, and the 32nd is earlier.
    data = {f"ANT{i}": 61001.0 for i in range(31)}
    data["ANTearlier"] = 61000.9
    saved = {}
    monkeypatch.setattr(store, "get_known_antares_loci", lambda: dict(saved))
    monkeypatch.setattr(store, "upsert_alert", lambda **kw: saved.update(
        {kw["dia_object_id"]: data[kw["dia_object_id"]]}))
    monkeypatch.setattr(ant, "fetch_antares_locus_alerts_and_cats", lambda *_a, **_k: ([], []))
    monkeypatch.setattr(ant, "tokenize_antares_v2_lsst_locus", lambda loc, *_a, **_k: dict(
        n_valid=1, live_meta={"dia_object_id": loc["locus_id"]}, raw_photometry={}))
    def search(request):
        params = request.url.params
        clauses = json.loads(params["elasticsearch_query"])["query"]["bool"]["must"]
        bounds = clauses[1]["range"]["properties.newest_alert_observation_time"]
        rows = []
        if "exists" in clauses[0]:
            rows = [dict(locus_id=lid, properties=dict(newest_alert_id="lsst:123",
                         newest_alert_observation_time=mjd)) for lid, mjd in data.items()
                    if bounds.get("gt", -1) < mjd and bounds.get("gte", -1) <= mjd < bounds.get("lt", 99999)]
        start = int(params["offset"])
        return httpx.Response(200, json={"meta": {"count": len(rows)},
            "data": rows[start:start+int(params["limit"])]})
    client = httpx.Client
    monkeypatch.setattr(ant.httpx, "Client", lambda **_: client(transport=httpx.MockTransport(search)))
    run = lambda: sync.sync_once(store, MagicMock(), None, Event(), 250000)
    first = run()
    assert first["antares_head"] == 30 and first["recent"] == 2
    assert saved == data and store.get_state(sync.CURSOR)["done"]
    # A late insert just below the previous upper boundary is caught on the next sweep.
    data["ANTlate"] = 61000.999
    assert "recent" not in run()
    recent = store.get_state(sync.RECENT_KEY)
    recent["revisit_after"] = 0
    store.set_state(sync.RECENT_KEY, recent)
    assert run()["recent"] == 1 and saved == data


def test_frozen_range_resumes_after_restart_and_handles_new_arrivals(tmp_path, monkeypatch):
    path = tmp_path / "data.db"
    head = lambda mjd: dict(newest_mjd_seen=mjd, scored=0, errors=0)
    calls = MagicMock(side_effect=[head(61001), _page(done=False, offset=600),
                                   head(61002), _page(done=False, offset=80), head(None), _page(offset=610),
                                   head(None), _page(done=False, offset=90), head(None), _page(errors=1, offset=0)])
    monkeypatch.setattr(sync, "poll_live_antares_lsst", calls)
    monkeypatch.setattr(sync, "TURNS", ("recent", "backfill"))  # The order itself: tests/test_scan_order.py
    monkeypatch.setattr(sync, "NIGHT", 9)
    with closing(LSSTAlertStore(path)) as db:
        _setup(db, monkeypatch, done=False)
        assert _cycle(db)["recent_page"]["next_offset"] == 600
        assert db.get_state(sync.CURSOR)["offset"] == 70
    with closing(LSSTAlertStore(path)) as db:
        assert _cycle(db)["backfill_page"]["start_offset"] == 70
        second = _cycle(db)["recent_page"]
        assert second["start_offset"] == 600 and 61001 < second["mjd_hi"] < 61002
        assert db.get_state(sync.RECENT_KEY)["through_mjd"] == 61001
        assert _cycle(db)["backfill_page"]["start_offset"] == 80
        last = _cycle(db)["recent_page"]
        assert last["mjd_hi"] > 61002 and last["mjd_lo"] < 61001
        assert db.get_state(sync.RECENT_KEY)["cursor"]["offset"] == 0
        assert db.get_state(sync.CURSOR)["offset"] == 90
        assert coverage.backfill_summary(db)["pages"] == 2


def test_recent_scan_clamps_subdivision_to_its_own_floor():
    window = dict(mjd_lo=61000, mjd_hi=61004, offset=0)
    cut = sync.next_slice(window, {"es_total_hits": 12000}, floor=61000)
    lower = sync.next_slice(cut, {"reached_end": True}, floor=61000)
    assert lower == dict(mjd_lo=61000, mjd_hi=61002, offset=0, done=False)
    assert sync.next_slice(lower, {"reached_end": True}, floor=61000)["done"]


def test_one_crowded_exposure_is_divided_on_the_sky():
    # The width at which the live scan stood still on 2026-12-28.
    window = dict(mjd_hi=61400.195912684576, mjd_lo=61400.19591263453, offset=0, done=False)
    crowded, last = dict(es_total_hits=12000, next_offset=60), dict(es_total_hits=5000, reached_end=True)
    west = sync.next_slice(window, crowded, floor=61400)
    assert west == dict(window, ra=[0, 180])
    assert sync.next_slice(west, crowded, floor=61400)["ra"] == [0, 90]
    east = sync.next_slice(dict(west, ra=[0, 90]), last, floor=61400)
    assert east == dict(window, ra=[90, 270])
    east = sync.next_slice(east, last, floor=61400)
    assert east["ra"] == [270, 360]
    below = sync.next_slice(east, last, floor=61400)
    assert below["mjd_hi"] == window["mjd_lo"] and "ra" not in below and not below["done"]
    # Time still divides a wider interval.
    assert sync.next_slice(dict(mjd_lo=61000, mjd_hi=61004, offset=0), crowded)["mjd_lo"] == 61002
    query = lambda ra: json.dumps(ant._build_antares_es_query("rubin_all", mjd_lo=1, mjd_hi=2, ra=ra))
    assert '{"ra": {"lt": 90.0}}' in query([0, 90]) and '{"ra": {"gte": 270.0}}' in query([270, 360])
    assert '{"ra": {"gte": 90.0, "lt": 270.0}}' in query([90, 270]) and '"ra"' not in query(None)


@pytest.mark.parametrize("seconds", [0, 60])
def test_recent_scan_leaves_nothing_behind(store, monkeypatch, seconds):
    """A crowded exposure, and objects that Rubin observes again while the scan is running."""
    times = {f"ANT{i}": 61000.9 for i in range(12000)}
    times |= {f"ANTlow{i}": 61000.0 + i / 100 for i in range(90)}
    times |= {f"ANThigh{i}": 61000.9 + i / 20000 for i in range(1, 1800)}
    ra = {lid: (i * 0.6180339887 % 1) * 3.5 + 150 for i, lid in enumerate(times)}
    everything, saved, pages = set(times), {}, []

    def poll(*_a, tags, mjd_lo=None, mjd_hi=None, start_offset=0, ra=(0, 360), positions=ra, **_k):
        if tags != ("rubin_all",):
            return dict(newest_mjd_seen=61001.0, scored=0, errors=0)
        rows = sorted((lid for lid in times if mjd_lo <= times[lid] < mjd_hi and ra[0] <= positions[lid] < ra[1]),
                      key=lambda lid: (-times[lid], lid))
        end = min(start_offset + 600, ant.ANTARES_MAX_ES_OFFSET)
        new = [lid for lid in rows[start_offset:end] if saved.get(lid) != times[lid]]
        saved.update({lid: times[lid] for lid in new})
        pages.append(len(new))
        # Fifty objects already read are observed again, beyond the frozen interval.
        for lid in rows[:50] if len(pages) % 4 == 0 and len(pages) < 60 else ():
            times[lid] = saved[lid] = 61002.0 + len(pages) / 1000
        return _page(done=end >= len(rows), offset=min(end, len(rows))) | dict(es_total_hits=len(rows), scored=len(new))

    _setup(store, monkeypatch)
    monkeypatch.setattr(sync, "SCAN_SECONDS", seconds)
    monkeypatch.setattr(sync, "poll_live_antares_lsst", poll)
    for cycle in range(1, 500):
        assert _cycle(store)["errors"] == 0
        if not store.get_state(sync.RECENT_KEY)["cursor"] and not store.get_state(sync.RECENT_KEY).get("gaps"):
            break
    assert store.get_state(sync.RECENT_KEY)["through_mjd"] == 61001.0
    assert set(saved) == everything
    assert cycle == (1 if seconds else len(pages))


def test_failing_search_and_full_disk_end_the_pass(store, monkeypatch):
    _setup(store, monkeypatch, done=False)
    monkeypatch.setattr(sync, "SCAN_SECONDS", 60)
    calls = MagicMock(side_effect=[dict(newest_mjd_seen=None, scored=0, errors=0), _page(errors=1, offset=70)] * 2)
    monkeypatch.setattr(sync, "poll_live_antares_lsst", calls)
    cycle = _cycle(store)
    assert cycle["errors"] == 1 and cycle["scan_pages"] == 1 and store.get_state(sync.CURSOR)["offset"] == 70
    monkeypatch.setattr(sync, "_disk_full", lambda _store: True)
    cycle = _cycle(store)
    assert cycle["scan_paused"] == "disk" and calls.call_count == 3


def _antares(monkeypatch, answer=None, search=None, ids=None, **row):
    """ANTARES with 5,500 objects per search: ANTH in older history, ANTR in the recent interval, ANTN in the head poll.

    `answer` replies to a request about one object, and `search` may refuse a search. Returns the requests of both kinds.
    """
    asked, searched, real = [], [], httpx.Client

    def reply(request):
        if request.url.path.endswith(("/alerts", "/catalog-matches")):
            asked.append(request.url.path.split("/")[-2])
            return answer(request)
        params = request.url.params
        bounds = json.loads(params["elasticsearch_query"])["query"]["bool"]["must"][1]["range"] if len(params) else {}
        top = bounds.get("properties.newest_alert_observation_time", {}).get("lt")
        kind = "N" if top is None else "R" if top > 60995 else "H"
        searched.append(kind)
        refused = search and search(kind)
        if refused:
            return refused
        props = dict(num_alerts=4, newest_alert_id="lsst:123", newest_alert_observation_time=60990.0,
                     **({"survey": {"lsst": ids}} if ids else {}))
        start = int(params["offset"])
        return httpx.Response(200, json=dict(meta=dict(count=5500), data=[
            dict(row, locus_id=f"ANT{kind}{i}", properties=props) for i in range(start, start + int(params["limit"]))]))

    monkeypatch.setattr(ant.httpx, "Client", lambda **k: real(
        transport=httpx.MockTransport(reply), event_hooks=k.get("event_hooks")))
    return asked, searched


def _known(db, monkeypatch, *new):
    monkeypatch.setattr(db, "get_known_antares_loci", lambda: {
        f"ANT{kind}{i}": 60990.0 for kind in "HRN" for i in range(6000) if f"ANT{kind}{i}" not in new})
    monkeypatch.setattr(db, "mixed_antares_complete", lambda lid, _snapshot: lid not in new)


def _clock(monkeypatch):
    clock = [1.8e9]
    monkeypatch.setattr(time, "time", lambda: clock[0])
    return clock


def _timeout(_request):
    raise httpx.ReadTimeout("no answer")


LAGGING = lambda _request: httpx.Response(200, json=dict(meta=dict(count=0), data=[]))
LIMITED = lambda _request: httpx.Response(429, headers={"Retry-After": "120"})
TWO, MOVING = {"dia_object_id": ["170000000000000001", "170000000000000002"]}, {
    "dia_object_id": ["170000000000000001"], "ss_object_id": ["23133931615303729"]}


@pytest.mark.parametrize("new, answer, ids, goes_on", [
    (1, LAGGING, None, True), (5, LAGGING, None, True), (6, LAGGING, None, False), (1, LAGGING, TWO, True),
    (1, LAGGING, MOVING, True), (1, LIMITED, None, False), (1, _timeout, None, False),
    (1, lambda _r: httpx.Response(503, headers={"Retry-After": "120"}), None, False), (1, lambda _r: httpx.Response(500), None, False)])
def test_only_lagging_histories_let_the_scan_go_on(tmp_path, monkeypatch, new, answer, ids, goes_on):
    """On 30 December 2026 one lagging history among 599 saved objects ended the scan of a whole cycle."""
    (asked, _), stats = _antares(monkeypatch, answer, ids=ids), dict(errors=0, antares_head_errors=0)
    with closing(LSSTAlertStore(tmp_path / "a.db")) as db:
        db.set_state(sync.CURSOR, dict(mjd_lo=60980, mjd_hi=60994, offset=0, done=False))
        _known(db, monkeypatch, *(f"ANTH{600 - i}" for i in range(1, new + 1)))
        assert sync._scan_page(db, SimpleNamespace(), Event(), 250000, stats, {}, 61000) is goes_on
        assert stats["errors"] == stats["backfill_page"]["failed"] == new and stats["backfill_page"]["duplicates"] == 600 - new
    # Nothing is skipped: the position moves on, and the queue survives a restart.
    with closing(LSSTAlertStore(tmp_path / "a.db")) as db:
        assert db.get_state(sync.CURSOR)["offset"] == 600 and ant.antares_waits(db) is (answer is LIMITED)
        assert {row[0] for row in _rows(db)} == set(asked) and len(asked) == new


@pytest.mark.parametrize("answer", [LAGGING, LIMITED, _timeout])
def test_a_page_without_progress_ends_the_pass(store, monkeypatch, answer):
    """Pages of two objects while refinement waits. Every history fails."""
    _setup(store, monkeypatch, done=False)
    monkeypatch.setattr(sync, "SCAN_SECONDS", 3)
    monkeypatch.setattr(store, "pending_enrichment_count", lambda: 102)
    monkeypatch.setattr(sync, "retry_one", lambda *_a, **_k: None)
    (asked, _), poll = _antares(monkeypatch, answer), sync.poll_live_antares_lsst
    monkeypatch.setattr(sync, "poll_live_antares_lsst", lambda *a, **k: poll(*a, **k) if k.get("audit_backfill")
                        else dict(newest_mjd_seen=61001.0, scored=8, errors=0))
    cycle = sync.sync_once(store, SimpleNamespace(v91_physics_fusion=True), None, Event(), 250000)
    assert cycle["scan_pages"] == 1 and {row[0] for row in _rows(store)} == {"ANTR0", "ANTR1"}
    assert len(asked) == 2 or answer is LIMITED and len(asked) == 1  # The second request can come after the first answer.


def test_a_refused_page_goes_to_the_queue_after_one_wave(store, monkeypatch):
    asked, _ = _antares(monkeypatch, LIMITED)
    store.set_state(sync.CURSOR, dict(mjd_lo=60980, mjd_hi=60994, offset=0, done=False))
    stats = dict(errors=0, antares_head_errors=0)
    assert not sync._scan_page(store, SimpleNamespace(), Event(), 250000, stats, {}, 61000)
    assert 1 <= len(asked) <= 8 and stats["errors"] == 60 and store.get_state(sync.CURSOR)["offset"] == 60
    assert {row[0] for row in _rows(store)} == {f"ANTH{i}" for i in range(60)}


@pytest.mark.parametrize("catalogs", [[], ["vsx"]])
def test_objects_that_need_no_request_are_saved_during_a_rate_limit(store, monkeypatch, catalogs):
    """Fink has already sent their whole history. An object that still needs its catalogs is not saved without them."""
    asked, _ = _antares(monkeypatch, LIMITED, catalogs=catalogs)
    ready = {f"ANTH{i}": [] for i in range(60) if i % 5}
    monkeypatch.setattr("broker.ingest.sparse_lsst.fetch_sparse_histories", lambda *_a: ready)
    monkeypatch.setattr(ant, "tokenize_antares_v2_lsst_locus", lambda loc, *_a, **_k: dict(
        n_valid=1, live_meta=dict(dia_object_id=loc["locus_id"], latest_mjd=60990.0), raw_photometry={}))
    saved = []
    monkeypatch.setattr(store, "upsert_alert", lambda **kw: saved.append(kw["dia_object_id"]))
    store.set_state(sync.CURSOR, dict(mjd_lo=60980, mjd_hi=60994, offset=0, done=False))
    stats = dict(errors=0, antares_head_errors=0)
    sync._scan_page(store, SimpleNamespace(score_one=lambda _tok: {}), Event(), 250000, stats, {}, 61000)
    queued = {row[0] for row in _rows(store)}
    if catalogs:
        assert not saved and len(asked) <= 8 and queued == {f"ANTH{i}" for i in range(60)}
    else:
        assert sorted(saved) == sorted(ready) and stats["errors"] == 12 and len(asked) <= 2
        assert queued == {f"ANTH{i}" for i in range(0, 60, 5)}


def test_a_rate_limit_stops_every_step_until_it_ends(tmp_path, monkeypatch):
    clock, limited, steps = _clock(monkeypatch), [True], []
    _, searched = _antares(monkeypatch, search=lambda _kind: httpx.Response(429, headers={"Retry-After": "600"}) if limited[0] else None)
    for cycle in range(3):
        with closing(LSSTAlertStore(tmp_path / "a.db")) as db:
            db.set_state("last_antares_poll_utc", "before")
            if not cycle:
                _setup(db, monkeypatch, done=False)
                _queue(db, "ANTold")
                for name in ("check_stream", "sync_solar_system"):
                    monkeypatch.setattr(sync, name, lambda *_a, name=name, **_k: steps.append(name))
            _known(db, monkeypatch)
            stats = _cycle(db)
            if cycle < 2:  # One search in the first cycle, none in the second.
                assert searched == ["N"] and not steps and stats["scan_paused"] == "ANTARES rate limit"
                assert "scan_pages" not in stats
                assert db.get_state(sync.CURSOR)["offset"] == 70 and _rows(db) == [("ANTold", 0, 1)]
                assert db.get_state("antares_head_mjd_watermark") == 61000.0 and stats["errors"] == 1 - cycle
                assert (db.get_state("last_antares_poll_utc") == "before") is bool(cycle)
        clock[0] += (599, 2, 0)[cycle]
        limited[0] = not cycle
    assert stats["scan_pages"] == 1 and "scan_paused" not in stats and steps == ["check_stream", "sync_solar_system"]


def test_after_a_limited_scan_the_smaller_steps_go_first(store, monkeypatch):
    clock, limited, steps = _clock(monkeypatch), [True], []
    _, searched = _antares(monkeypatch, search=lambda kind: httpx.Response(429) if limited[0] and kind != "N" else None)
    _setup(store, monkeypatch, done=False)
    _known(store, monkeypatch)
    monkeypatch.setattr(sync, "check_stream", lambda *_a, **_k: steps.append(clock[0]))
    seen = []
    for wait in (0, 30, 31, 200, 100):  # The limit ends after 60 seconds, and the scan goes on after 360.
        clock[0] += wait
        stats = _cycle(store)
        limited[0] = False
        seen.append((stats.get("scan_pages", 0), stats.get("scan_paused"), len(steps)))
    limit = "ANTARES rate limit"
    assert seen == [(1, limit, 0), (0, limit, 0), (0, limit, 1), (0, limit, 2), (1, None, 3)]


@pytest.mark.parametrize("cause", ["disk", "object limit"])
def test_a_rate_limit_does_not_hide_another_reason(store, monkeypatch, cause):
    _setup(store, monkeypatch, done=False)
    store.set_state(ant.WAIT_KEY, time.time() + 600)
    monkeypatch.setattr(sync, "_disk_full", lambda _store: cause == "disk")
    monkeypatch.setattr(store, "count_alerts", lambda *_a: 250000 if cause == "object limit" else 0)
    assert _cycle(store)["scan_paused"] == cause


def test_a_skipped_head_poll_is_no_sign_of_health(store, monkeypatch):
    """The wait ends between the head poll and the scan, and then the scan search fails."""
    clock = _clock(monkeypatch)
    _antares(monkeypatch, search=lambda _kind: httpx.Response(500))
    _setup(store, monkeypatch, done=False)
    monkeypatch.setattr(sync, "poll_live_fink_lsst", lambda *_a, **_k: clock.__setitem__(0, clock[0] + 90) or {"scored": 0})
    start = store.get_state(sync.CURSOR)
    for _ in range(4):
        store.set_state(ant.WAIT_KEY, clock[0] + 60)
        assert _cycle(store)["scan_pages"] == 1
    assert store.get_state(sync.CURSOR) == start


def test_a_rate_limit_does_not_divide_the_interval(store, monkeypatch):
    """Three failures of one search divide its interval, but not if ANTARES only wants to wait."""
    clock = _clock(monkeypatch)
    _, searched = _antares(monkeypatch, search=lambda kind: None if kind == "N" else httpx.Response(429))
    _setup(store, monkeypatch, done=False)
    store.set_state(sync.RECENT_KEY, dict(through_mjd=61000.0, revisit_after=9e9))
    _known(store, monkeypatch)
    start = store.get_state(sync.CURSOR)
    for _ in range(5):
        stats = _cycle(store)
        assert stats["antares_head_errors"] == 0 and stats["scan_paused"] == "ANTARES rate limit"
        clock[0] += 400
    assert searched.count("H") == 5 and store.get_state(sync.CURSOR) == start


def test_a_broken_new_object_does_not_stop_the_scan(store, monkeypatch):
    """The head poll asks for it again in every cycle, because its position stays."""
    clock = _clock(monkeypatch)
    asked, _ = _antares(monkeypatch, lambda _r: httpx.Response(503, headers={"Retry-After": "600"}))
    _setup(store, monkeypatch, done=False)
    store.set_state(sync.RECENT_KEY, dict(through_mjd=61000.0, revisit_after=9e9))
    _known(store, monkeypatch, "ANTN0")
    for cycle in range(1, 5):
        assert _cycle(store)["scan_pages"] == 1 and store.get_state(sync.CURSOR)["offset"] == 70 + 600 * cycle
        clock[0] += 30
    assert asked.count("ANTN0") >= 4


def test_a_refused_retry_leaves_the_others_alone(store, monkeypatch):
    _, searched = _antares(monkeypatch, search=LIMITED)
    _queue(store, "ANT1", "ANT2")
    assert [retry.retry_one(store, None, Event()) for _ in range(2)] == ["failed", None]
    assert len(searched) == 1 and [row[1] for row in _rows(store)] == [0, 1]


@pytest.mark.parametrize("status, header, seconds", [
    (429, "120", 120), (429, "", 60), (429, "1", 60), (429, "nonsense", 60), (429, "86400", 3600), (503, "120", 0), (200, "", 0)])
def test_how_long_antares_is_left_alone(store, monkeypatch, status, header, seconds):
    clock, reply = _clock(monkeypatch), httpx.Response(status, headers={"Retry-After": header} if header else {})
    with httpx.Client(transport=httpx.MockTransport(lambda _r: reply), event_hooks=ant.note_rate_limit(store)) as client:
        client.get("https://api.lsst.fink-portal.org/api/v1/sources")
        assert not ant.antares_waits(store)
        with pytest.raises(ant.AntaresWait) if seconds else nullcontext():
            client.get(ant.ANTARES_V2_API_BASE + "/loci")
    assert ant.antares_waits(store) is bool(seconds)
    clock[0] += seconds
    assert not ant.antares_waits(store)
    clock[0] -= seconds + 86400  # A corrected clock must not prolong the wait.
    assert not ant.antares_waits(store)


def test_the_longest_wait_counts(store, monkeypatch):
    """Eight answers at the same moment, one of them with a longer wait."""
    clock, together = _clock(monkeypatch), Barrier(8)

    def reply(request):
        together.wait(5)
        return httpx.Response(429, headers={"Retry-After": request.url.params["wait"]})

    def ask(wait):
        with pytest.raises(ant.AntaresWait):
            client.get(ant.ANTARES_V2_API_BASE + "/loci", params=dict(wait=wait))

    with httpx.Client(transport=httpx.MockTransport(reply), event_hooks=ant.note_rate_limit(store)) as client:
        for _ in range(10):
            with ThreadPoolExecutor(8) as pool:
                list(pool.map(ask, [60, 60, 60, 1800, 60, 60, 60, 60]))
            clock[0] += 1799
            assert ant.antares_waits(store)
            clock[0] += 1
            assert not ant.antares_waits(store)


@pytest.mark.parametrize("step", ["check_stream", "sync_solar_system"])
def test_the_smaller_steps_note_a_rate_limit(store, monkeypatch, step):
    from broker import solar_system, stream_check

    _, searched = _antares(monkeypatch, search=LIMITED)
    store.set_state(sync.RECENT_KEY, dict(through_mjd=61002.5, target_mjd=61002.5, floor_mjd=61000.0, cursor=None))
    if step == "check_stream":
        stream_check.check_stream(store, Event(), history=dict(done=True))
    else:
        solar_system.sync_solar_system(store, Event())
    assert searched and ant.antares_waits(store)


def test_no_request_starts_during_a_wait(store, monkeypatch):
    """Not even on a client that is already open. Other services are not affected."""
    clock, asked = _clock(monkeypatch), []

    def reply(request):
        asked.append(request.url.host)
        return httpx.Response(200)

    with httpx.Client(transport=httpx.MockTransport(reply), event_hooks=ant.note_rate_limit(store)) as client:
        store.set_state(ant.WAIT_KEY, clock[0] + 60)
        with pytest.raises(ant.AntaresWait):
            client.get(ant.ANTARES_V2_API_BASE + "/loci")
        client.get("https://api.lsst.fink-portal.org/api/v1/sources")
        clock[0] += 60
        client.get(ant.ANTARES_V2_API_BASE + "/loci")
    assert asked == ["api.lsst.fink-portal.org", httpx.URL(ant.ANTARES_V2_API_BASE).host]


def _together(db, n, limited, others):
    """The first `n` requests start together. One is refused, and the others are answered after that."""
    gate, lock, asked = Barrier(n), Lock(), []

    def reply(request):
        with lock:
            number, waits = len(asked), ant.antares_waits(db())
            asked.append((request, waits))
        if number < n:
            gate.wait(5)
            if limited(request, number):
                return httpx.Response(429, headers={"Retry-After": "600"})
            for _ in range(500):
                if ant.antares_waits(db()):
                    break
                time.sleep(.002)
            else:
                raise AssertionError("no wait was stored")
        return others(request, number)

    return asked, reply


@pytest.mark.parametrize("peer", ["empty", "second query", "timeout"])
@pytest.mark.parametrize("step", ["check_stream", "sync_solar_system"])
def test_a_pause_keeps_the_pieces_of_a_night(tmp_path, monkeypatch, step, peer):
    """One of three requests is refused while its two peers are answered. What was put off has not failed."""
    from broker import solar_system, stream_check

    clock, real, path, db = _clock(monkeypatch), httpx.Client, tmp_path / "night.db", None

    def others(request, number):
        if number == 0 and peer == "timeout":
            raise httpx.ReadTimeout("no answer")
        count = 2 if number == 0 and peer == "second query" else 0
        return httpx.Response(200, json=dict(meta=dict(count=count), data=[dict(locus_id="ANT1", properties={})][:count]))

    asked, reply = _together(lambda: db, 3, lambda _request, number: number == 2, others)
    monkeypatch.setattr(httpx, "Client", lambda **k: real(transport=httpx.MockTransport(
        lambda r: reply(r) if r.url.host == httpx.URL(ant.ANTARES_V2_API_BASE).host else httpx.Response(200, json=[])),
        event_hooks=k.get("event_hooks")))
    module = stream_check if step == "check_stream" else solar_system

    def run():
        if module is stream_check:
            module.check_stream(db, Event(), history=dict(done=True))
        else:
            module.sync_solar_system(db, Event())
        return (db.get_state(module.STATE).get("job") or {}).get("todo", [])

    with closing(LSSTAlertStore(path)) as db:
        db.set_state(sync.RECENT_KEY, dict(through_mjd=stream_check.FIRST_NIGHT + 1, cursor=None))
        if module is solar_system:
            db.set_state(module.STATE, dict(read_after=clock[0] + 5000))
        run()
    with closing(LSSTAlertStore(path)) as db:
        todo = db.get_state(module.STATE)["job"]["todo"]
        assert len(asked) == 3 and not any(waits for _, waits in asked) and ant.antares_waits(db)
        assert len(todo) == (10 if peer == "empty" else 11)
        assert [piece[3] for piece in todo if len(piece) > 3 and piece[3]] == ([1] if peer == "timeout" else [])
        clock[0] += 601
        assert not run() and len(asked) == 3 + len(todo)


@pytest.mark.parametrize("step", ["check_stream", "sync_solar_system"])
def test_repeated_rate_limits_do_not_divide_a_night(store, monkeypatch, step):
    from broker import solar_system, stream_check

    clock, module = _clock(monkeypatch), stream_check if step == "check_stream" else solar_system
    _, searched = _antares(monkeypatch, search=LIMITED)
    store.set_state(sync.RECENT_KEY, dict(through_mjd=stream_check.FIRST_NIGHT + 1, cursor=None))
    if module is solar_system:
        store.set_state(module.STATE, dict(read_after=clock[0] + 50000))
    for turn in range(1, 13):
        before = len(searched)
        if module is stream_check:
            module.check_stream(store, Event(), history=dict(done=True))
        else:
            module.sync_solar_system(store, Event())
        todo = store.get_state(module.STATE)["job"]["todo"]
        assert 1 <= len(searched) - before <= 3 and len(todo) == 12, turn
        assert all(round(hi - lo, 6) == round(1 / 12, 6) and not failures for lo, hi, _, failures in
                   ([*piece, 0][:4] for piece in todo))
        clock[0] += 610


@pytest.mark.parametrize("catalogs", [["allwise"], ["vsx"], None])
def test_no_catalog_is_asked_after_a_refused_history(store, monkeypatch, catalogs):
    """Eight histories are under way and one is refused. The other seven objects are complete unless they are in a
    catalog that the site uses. Without a list of catalogs that is unknown."""
    real, saved, props = httpx.Client, [], dict(
        num_alerts=4, newest_alert_id="lsst:123", newest_alert_observation_time=60990.0)
    histories, reply = _together(
        lambda: store, 8, lambda request, _n: request.url.path.endswith("/ANT0/alerts"),
        lambda request, _n: httpx.Response(200, json=dict(meta=dict(count=4), data=[dict(properties={})] * 4)))
    page = dict(meta=dict(count=600), data=[
        dict(locus_id=f"ANT{i}", properties=props, **({"catalogs": catalogs} if catalogs else {})) for i in range(60)])
    monkeypatch.setattr(httpx, "Client", lambda **k: real(event_hooks=k.get("event_hooks"), transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json=page) if r.url.path.endswith("/loci") else reply(r))))
    monkeypatch.setattr("broker.ingest.sparse_lsst.fetch_sparse_histories", lambda *_a: {})
    monkeypatch.setattr(ant, "tokenize_antares_v2_lsst_locus", lambda loc, *_a, **_k: dict(
        n_valid=1, live_meta=dict(dia_object_id=loc["locus_id"], latest_mjd=60990.0), raw_photometry={}))
    monkeypatch.setattr(store, "upsert_alert", lambda **kw: saved.append(kw["dia_object_id"]))
    store.set_state(sync.CURSOR, dict(mjd_lo=60980, mjd_hi=60994, offset=0, done=False))
    sync._scan_page(store, SimpleNamespace(score_one=lambda _tok: {}), Event(), 250000,
                    dict(errors=0, antares_head_errors=0), {}, 61000)
    assert len(histories) == 8 and not any(waits for _, waits in histories)
    assert sorted(saved) == ([f"ANT{i}" for i in range(1, 8)] if catalogs == ["allwise"] else [])
    assert {row[0] for row in _rows(store)} == {f"ANT{i}" for i in range(60)} - set(saved)


@pytest.mark.parametrize("done", [True, False])
def test_a_search_that_keeps_failing_is_read_in_halves(store, monkeypatch, done):
    """The provider answers other searches, but never the page at the saved position."""
    objects = {f"ANT{i}": 60981 + i / 100 for i in range(1200)}
    saved, head_errors = set(), [0]

    def poll(*_a, tags, mjd_lo=None, mjd_hi=None, start_offset=0, **_k):
        if tags != ("rubin_all",):
            return dict(newest_mjd_seen=61000.0, scored=0, errors=head_errors[0])
        rows = sorted((lid for lid, mjd in objects.items() if mjd_lo <= mjd < mjd_hi), key=objects.get, reverse=True)
        if start_offset >= 600 or head_errors[0]:
            return dict(polled_at="now", by_tag={}, errors=1, scored=0, next_offset=start_offset, reached_end=False,
                        es_total_hits=None, audit=_page()["audit"])
        saved.update(rows[:600])
        return _page(done=len(rows) <= 600, offset=min(600, len(rows))) | dict(es_total_hits=len(rows), scored=0)

    _setup(store, monkeypatch)
    monkeypatch.setattr(sync, "poll_live_antares_lsst", poll)
    start = dict(mjd_lo=60980, mjd_hi=60994, offset=0, done=False)
    if done:  # The same path for the recent interval.
        store.set_state(sync.RECENT_KEY, dict(through_mjd=60980, target_mjd=61000.0, floor_mjd=60980, cursor=start))
    else:
        store.set_state(sync.CURSOR, start)
        store.set_state(sync.RECENT_KEY, dict(through_mjd=61000.0, revisit_after=time.time() + 9e9))
    # During an outage of the whole service nothing is divided.
    head_errors[0] = 1
    for _ in range(5):
        _cycle(store)
    now = lambda: store.get_state(sync.RECENT_KEY)["cursor"] if done else store.get_state(sync.CURSOR)
    assert now() == start
    head_errors[0] = 0
    for _ in range(4):
        _cycle(store)
    # What fails three times goes to the list of unread parts, so that nothing else waits for it.
    gaps = [(gap["mjd_lo"], gap["mjd_hi"]) for gap in store.get_state(sync.RECENT_KEY)["gaps"]]
    if done:
        assert now() is None and gaps == [(60980, 60994)] and store.get_state(sync.RECENT_KEY)["through_mjd"] == 61000.0
    else:
        assert now()["mjd_hi"] == 60980 and gaps == [(day, day + 1) for day in range(60980, 60994)]
    for _ in range(30):
        _cycle(store)
    assert saved == set(objects)
