"""Live-head overflow, restart safety and targeted recovery without external services."""
from contextlib import closing
import json
import sqlite3
from threading import Event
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


def test_one_crowded_exposure_does_not_stop_the_scan():
    # The width at which the live scan stood still on 2026-12-28.
    window = dict(mjd_hi=61400.195912684576, mjd_lo=61400.19591263453, offset=0, done=False)
    page = lambda offset, **kw: dict(es_total_hits=12000, next_offset=offset, reached_end=False, **kw)
    assert sync.next_slice(window, page(60), floor=61400) == dict(window, offset=60)
    assert sync.next_slice(window, page(9900), floor=61400) == dict(window, offset=9900)
    below = sync.next_slice(window, page(ant.ANTARES_MAX_ES_OFFSET), floor=61400)
    assert below["mjd_hi"] == window["mjd_lo"] and below["offset"] == 0 and not below["done"]
    # Time still divides a wider interval, whatever the position in it.
    wide = dict(mjd_lo=61000, mjd_hi=61004, offset=9900, done=False)
    assert sync.next_slice(wide, page(ant.ANTARES_MAX_ES_OFFSET))["mjd_lo"] == 61002


def test_recent_scan_passes_a_crowded_exposure_and_counts_the_rest(store, monkeypatch):
    crowded, floor = 61000.9, 61000.0 - 15 / 1440
    times = {f"ANT{i}": crowded for i in range(12000)}
    times |= {f"ANTlow{i}": 61000.0 + i / 100 for i in range(90)}
    times |= {f"ANThigh{i}": 61000.9 + i / 1000 for i in range(1, 100)}
    order = sorted(times, key=times.get, reverse=True)
    seen = set()

    def poll(*_a, tags, mjd_lo=None, mjd_hi=None, start_offset=0, **_k):
        if tags != ("rubin_all",):
            return dict(newest_mjd_seen=61001.0, scored=0, errors=0)
        rows = [lid for lid in order if mjd_lo <= times[lid] < mjd_hi]
        stop = min(start_offset + 600, ant.ANTARES_MAX_ES_OFFSET)
        seen.update(rows[start_offset:stop])
        return _page(done=stop >= len(rows), offset=min(stop, len(rows))) | dict(es_total_hits=len(rows))

    _setup(store, monkeypatch)
    monkeypatch.setattr(sync, "poll_live_antares_lsst", poll)
    for cycle in range(400):
        assert _cycle(store)["errors"] == 0
        state = store.get_state(sync.RECENT_KEY)
        if not state["cursor"]:
            break
    assert state["through_mjd"] == 61001.0 and state["floor_mjd"] == pytest.approx(floor)
    assert {lid for lid in times if times[lid] != crowded} <= seen
    assert len(seen) == ant.ANTARES_MAX_ES_OFFSET + 189
    assert state["unreached"] == 12000 - ant.ANTARES_MAX_ES_OFFSET
