"""Refinement runs beside the scan in one cycle, and a batch asks all its services at the same time."""
from contextlib import closing
import json
from threading import Event, Lock, current_thread, enumerate as enumerate_threads
import time
from types import SimpleNamespace

import httpx
import pytest

from broker import lsst_enrichment as enrich, lsst_sync as sync
from broker.ingest import antares_lsst as ant
from broker.lsst_db import LSSTAlertStore
from tests.test_lsst_refinement_inputs import score

FUSION = SimpleNamespace(v91_physics_fusion=True)
SOON = 5  # Seconds to wait for another thread. Only a failing test needs them.


@pytest.fixture
def store(tmp_path):
    with closing(LSSTAlertStore(tmp_path / "a.db")) as db:
        db.set_state(sync.CURSOR, dict(mjd_hi=61000.0, mjd_lo=60990.0, offset=0, done=False))
        yield db


@pytest.fixture
def cycle(store, monkeypatch):
    """One cycle. `page(n)` is called for each page of the scan, `batch(n)` for each refined batch, and `waiting`
    is the number of stored objects that wait."""
    run = SimpleNamespace(waiting=0, pages=[], batches=0, last=3, page=lambda _n: None, batch=lambda _n: None, stop=Event())

    def poll(_store, _scorer, *, tags, max_total, start_offset=0, **_k):
        if tags != ("rubin_all",):
            return dict(scored=0, errors=0, by_tag={"head": 0}, newest_mjd_seen=None)
        run.pages.append(max_total)
        run.page(len(run.pages))
        return dict(polled_at="now", by_tag={"rubin_all": 1}, errors=0, scored=1, next_offset=start_offset + 60,
                    reached_end=False, es_total_hits=5000, audit=dict(
                        scanned=60, filtered=0, duplicates=0, failed=0, fetch_errors=0, failed_locus_ids=[]))

    def refine(*_a, stop_event, **_k):
        assert stop_event is run.stop
        run.batches += 1
        run.batch(run.batches)
        return dict(checked=2, upgraded=1, errors=0)

    keep = sync._keep_reading
    monkeypatch.setattr(sync, "_keep_reading", lambda page: keep(page) and len(run.pages) < run.last)
    monkeypatch.setattr(sync, "poll_live_antares_lsst", poll)
    monkeypatch.setattr(sync, "poll_live_fink_lsst", lambda *_a, **_k: dict(scored=0, errors=0))
    monkeypatch.setattr(sync, "enrich_batch_sync", refine)
    monkeypatch.setattr(sync, "retry_one", lambda *_a, **_k: None)
    monkeypatch.setattr(sync, "check_stream", lambda *_a, **_k: None)
    monkeypatch.setattr(sync, "sync_solar_system", lambda *_a: None)
    monkeypatch.setattr(store, "pending_enrichment_count", lambda: run.waiting)
    run.go = lambda: sync.sync_once(store, FUSION, None, run.stop, 0)
    return run


def test_pages_are_read_while_a_batch_is_refined(cycle):
    read, overlap = Event(), []
    cycle.waiting = 20
    cycle.page = lambda n: read.set() if n == 3 else None
    cycle.batch = lambda n: overlap.append(read.wait(SOON)) if n == 1 else None
    stats = cycle.go()
    assert overlap == [True] and stats["scan_pages"] == 3 and stats["errors"] == 0


def test_every_cycle_refines_once_however_few_wait(cycle):
    cycle.waiting = 1
    stats = cycle.go()
    assert cycle.batches == 1 and stats["pending_after"] == 1
    assert stats["stage_b"] == dict(checked=2, upgraded=1, errors=0)


def test_refinement_waits_for_both_polls_and_the_first_page(cycle, monkeypatch):
    """A refined object no longer takes the same alert from the other broker."""
    def slow(*_a, **_k):
        time.sleep(.2)
        assert cycle.batches == 0
        return dict(scored=0, errors=0)
    seen = []
    cycle.waiting = 50
    monkeypatch.setattr(sync, "poll_live_fink_lsst", slow)
    cycle.page = lambda n: seen.append(cycle.batches) if n == 1 else None
    assert cycle.go()["errors"] == 0 and seen == [0] and cycle.batches >= 1


def test_batches_add_up_and_end_with_the_cycle(cycle):
    third = Event()

    def batch(n):
        if n == 3:
            cycle.waiting = 1
            third.set()
    cycle.waiting = 20
    cycle.batch = batch
    cycle.page = lambda n: third.wait(SOON) if n == 3 else None
    stats = cycle.go()
    assert cycle.batches == 3 and stats["stage_b"]["checked"] == 6
    time.sleep(.1)
    assert cycle.batches == 3


def test_a_pause_of_antares_leaves_one_batch_per_cycle(cycle, store):
    cycle.waiting = 50
    store.set_state(ant.WAIT_KEY, time.time() + 600)
    stats = cycle.go()
    assert cycle.batches == 1 and stats["scan_paused"] == "ANTARES rate limit" and stats["finished_utc"]


def test_no_further_batch_starts_when_antares_asks_for_a_pause(cycle, store, monkeypatch):
    def check(*_a, **_k):
        time.sleep(.2)
    cycle.waiting = 50
    cycle.batch = lambda _n: store.set_state(ant.WAIT_KEY, time.time() + 600)
    monkeypatch.setattr(sync, "sync_solar_system", check)
    cycle.go()
    assert cycle.batches == 1


def test_an_error_in_the_scan_ends_the_cycle_and_its_thread(cycle, store, monkeypatch):
    """The error goes to the caller, as before. The worker must not wait for the thread for good."""
    def count():
        if cycle.pages and not current_thread().name.startswith("refine"):
            raise OSError("locked")
        return 20
    monkeypatch.setattr(store, "pending_enrichment_count", count)
    with pytest.raises(OSError):
        cycle.go()
    assert not [t for t in enumerate_threads() if t.name.startswith("refine")]


def test_a_failed_batch_does_not_stop_the_scan(cycle):
    """It may fail before its first request. Then the next one must not follow at once."""
    def broken(_n):
        raise OSError("no")
    cycle.waiting = 50
    cycle.batch = broken
    cycle.page = lambda _n: time.sleep(.1)
    started = time.monotonic()
    stats = cycle.go()
    assert stats["scan_pages"] == 3 and stats["finished_utc"] and time.monotonic() - started < SOON
    assert cycle.batches == stats["errors"] == 1


def test_a_failed_thread_does_not_stop_the_scan(cycle, store, monkeypatch):
    failed = Event()

    def count():
        if current_thread().name.startswith("refine"):
            failed.set()
            raise OSError("no")
        return 0
    monkeypatch.setattr(store, "pending_enrichment_count", count)
    cycle.page = lambda n: failed.wait(SOON) if n > 1 else None
    stats = cycle.go()
    assert stats["scan_pages"] == 3 and stats["errors"] == 1 and stats["finished_utc"] and "stage_b" not in stats


def test_a_stop_ends_the_scan_and_the_refinement(cycle, store):
    cycle.waiting = 20
    cycle.last = 1000
    cycle.page = lambda n: cycle.stop.set() if n == 2 else None
    started = time.monotonic()
    stats = cycle.go()
    assert len(cycle.pages) == 2 and "finished_utc" not in stats and time.monotonic() - started < SOON
    assert store.get_state("last_sync_cycle") is None


def test_the_scan_waits_for_room_and_then_reads_a_full_page(cycle):
    """Small pages cost as many searches as full ones."""
    cycle.waiting = 100
    cycle.last = 2

    def batch(_n):
        time.sleep(.3)
        cycle.waiting = 80
    cycle.batch = batch
    cycle.go()
    assert cycle.pages == [10, 60]


def test_a_stuck_refinement_does_not_hold_up_the_scan(cycle, monkeypatch):
    monkeypatch.setattr(sync, "ROOM_SECONDS", 1)
    cycle.waiting = 100
    cycle.go()
    assert cycle.pages == [10, 10, 10]


def retries(monkeypatch, outcomes, seconds=0.):
    """The outcomes that one cycle takes from the queue of failed objects."""
    left, clock, stop = list(outcomes), [0.], Event()

    def one(_store, _scorer, stop_event, *, cap, **_k):
        assert stop_event is stop and cap == 7
        clock[0] += seconds
        return left.pop(0) if left else None
    monkeypatch.setattr(sync, "retry_one", one)
    monkeypatch.setattr(sync, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    sync._retry(None, None, stop, 7)
    return len(outcomes) - len(left)


def test_a_cycle_tries_all_failed_objects_again_that_are_due(monkeypatch):
    """A fixed number per cycle would let the queue grow with the pace of the scan."""
    assert retries(monkeypatch, ["scored"] * 45) == 45


def test_single_failures_do_not_end_the_retries_but_an_outage_does(monkeypatch):
    assert retries(monkeypatch, ["failed", "failed", "scored"] * 5) == 15
    assert retries(monkeypatch, ["scored"] + ["failed"] * 20) == 4


def test_retries_leave_time_for_the_rest_of_the_cycle(monkeypatch):
    assert retries(monkeypatch, ["scored"] * 100, seconds=5.) == sync.RETRY_SECONDS / 5


# One batch of refinement with the real requests.

IDS = [str(170000000000000000 + n) for n in range(6)]


@pytest.fixture
def batch(store, monkeypatch):
    """Six objects. Every service tells them apart, so a mixed-up answer shows."""
    for n, oid in enumerate(IDS):
        base = score("AGN", .6, 2)
        store.upsert_alert(oid, base, dict(ra=10.0 * n, dec=1.0, latest_mjd=61000.0 + n, first_mjd=60999.0, n_dia_sources=2,
                                           fink_main_label=f"ANTARES:ANT{oid}"),
                           dict(mjd=[60999.0, 61000.0 + n], band=["r"] * 2, flux_fluxcal=[20., 35.],
                                flux_err_fluxcal=[2.] * 2, detected=[True] * 2), source_broker="antares")
    run = SimpleNamespace(seen=[], calls={}, lock=Lock(), refuse=lambda _path: None, catalogs=lambda: None)

    def answer(request):
        path = request.url.path
        with run.lock:
            run.calls[path.rsplit("/", 1)[-1]] = run.calls.get(path.rsplit("/", 1)[-1], 0) + 1
        refused = run.refuse(path)
        if refused is not None:
            return refused
        if path.endswith("/catalog-matches"):
            oid = path.split("/")[-2][3:]
            return httpx.Response(200, json=dict(data=[dict(catalog_name="allwise", object_id=oid, properties={},
                                                            extra=dict(separation=1))]))
        body = json.loads(request.content)
        if path.endswith("/sources"):
            oid = body["diaObjectId"]
            return httpx.Response(200, json=[{"r:diaObjectId": oid, "r:diaSourceId": oid, "r:snr": 9}])
        return httpx.Response(200, json={"b:cutout" + kind: body["diaSourceId"] for kind in
                                         ("Science", "Template", "Difference")})

    def physics(base, **given):
        run.seen.append((given["ra_deg"], given["dia_sources"][0]["r:diaObjectId"], given["science"],
                         given["dia_object"], given["gaia"]["match_name"]))
        return dict(score("SNIa", .9, 2), modalities_used=["Cutout"])

    class Matcher:
        async def crossmatch_batch(self, coords):
            run.catalogs()
            return [([dict(catalog="GAIA_DR3", matched=True, status="ok", match_name=f"at {ra:.0f}")], "ok") for ra, _ in coords]

    real = httpx.Client
    monkeypatch.setattr(enrich.httpx, "Client", lambda **k: real(transport=httpx.MockTransport(answer), **k))
    monkeypatch.setattr(enrich, "fetch_fink_objects_batch", lambda ids: {oid: f"object {oid}" for oid in ids})
    scorer = SimpleNamespace(class_names=(), is_v2=True, v91_physics_fusion=True, refine_with_physics_v91=physics)
    run.go = lambda **k: enrich.enrich_batch_sync(store, scorer, Matcher(), batch_size=20, **k)
    return run


def test_a_batch_asks_its_services_at_the_same_time(batch):
    asked, overlap = Event(), []
    batch.refuse = lambda path: asked.set() if path.endswith("/cutouts") else None
    batch.catalogs = lambda: overlap.append(asked.wait(SOON))
    assert batch.go()["upgraded"] == 6 and overlap == [True]


def test_every_object_gets_its_own_answers(batch, store):
    result = batch.go()
    assert result["checked"] == result["upgraded"] == 6 and result["errors"] == 0
    assert sorted(batch.seen) == [(10.0 * n, oid, oid, f"object {oid}", f"at {10 * n}") for n, oid in enumerate(IDS)]
    assert batch.calls == {"catalog-matches": 6, "sources": 6, "cutouts": 6}
    for oid in IDS:
        assert store.get_enrich_payload(oid)["antares_catalogs"][0]["match_name"] == oid
    assert store.pending_enrichment_count() == 0


def test_objects_keep_their_place_when_antares_asks_for_a_pause(batch, store):
    """Without the catalogs of ANTARES the answer could differ. These objects are refined after the pause."""
    batch.refuse = lambda path: httpx.Response(429) if IDS[2] in path else None
    result = batch.go(max_workers=1)
    assert ant.antares_waits(store) and result["errors"] == 0
    assert result["upgraded"] == 6 - store.pending_enrichment_count() and store.pending_enrichment_count() >= 1
    assert batch.calls["catalog-matches"] == result["upgraded"] + 1  # None after the answer.
    store.set_state(ant.WAIT_KEY, 0)
    batch.refuse = lambda _path: None
    batch.go()
    assert store.pending_enrichment_count() == 0 and len(batch.seen) == 6


def test_objects_of_fink_alone_are_refined_during_a_pause(batch, store):
    """Otherwise new ones would keep their first score as long as ANTARES refuses."""
    oid = "170000000000000099"
    store.upsert_alert(oid, score("AGN", .6, 2), dict(ra=0.0, dec=1.0, latest_mjd=60990.0, first_mjd=60989.0, n_dia_sources=2),
                       dict(mjd=[60989.0, 60990.0], band=["r"] * 2, flux_fluxcal=[20., 35.], flux_err_fluxcal=[2.] * 2,
                            detected=[True] * 2), source_broker="fink")
    store.set_state(ant.WAIT_KEY, time.time() + 600)
    assert batch.go()["upgraded"] == 1 and batch.seen[0][1] == oid and "catalog-matches" not in batch.calls
    assert store.pending_enrichment_count() == 6 and batch.go()["checked"] == 0
    store.set_state(ant.WAIT_KEY, 0)
    assert batch.go()["upgraded"] == 6 and store.pending_enrichment_count() == 0


def test_an_object_without_an_answer_from_antares_is_refined_as_before(batch, store):
    batch.refuse = lambda path: httpx.Response(500) if path.endswith("/catalog-matches") else None
    assert batch.go()["upgraded"] == 6 and not ant.antares_waits(store)


def test_a_stop_during_the_catalogs_refines_nothing_more(batch, store):
    stop = Event()
    batch.catalogs = stop.set
    assert batch.go(stop_event=stop)["upgraded"] == 0 and store.pending_enrichment_count() == 6
