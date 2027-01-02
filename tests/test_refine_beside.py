"""Refinement runs beside the scan in one cycle, and a batch asks all its services at the same time."""
from contextlib import closing
import json
from threading import Event, Lock, current_thread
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

    def refine(*_a, **_k):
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


def test_every_cycle_refines_once_after_its_first_page_however_few_wait(cycle):
    seen = []
    cycle.waiting = 1
    cycle.batch = lambda _n: seen.append(len(cycle.pages))
    stats = cycle.go()
    assert len(seen) == 1 and seen[0] >= 1
    assert stats["stage_b"] == dict(checked=2, upgraded=1, errors=0) and stats["pending_after"] == 1


def test_a_batch_that_was_asked_for_during_another_still_follows(cycle):
    """The running batch does not hold the alerts of this cycle's polls."""
    started, seen = Event(), []
    cycle.waiting = 20

    def batch(n):
        seen.append(len(cycle.pages))
        if n == 1:
            started.set()
            deadline = time.monotonic() + SOON
            while len(cycle.pages) < 3 and time.monotonic() < deadline:
                time.sleep(.01)
            cycle.waiting = 1
    cycle.batch = batch
    cycle.page = lambda n: started.wait(SOON) if n == 1 else None
    stats = cycle.go()
    assert len(seen) == 2 and seen[1] == 3 and stats["stage_b"]["checked"] == 4


def test_no_batch_starts_while_antares_has_asked_for_a_pause(cycle, store):
    cycle.waiting = 50
    store.set_state(ant.WAIT_KEY, time.time() + 600)
    stats = cycle.go()
    assert cycle.batches == 0 and stats["scan_paused"] == "ANTARES rate limit" and stats["finished_utc"]


def test_a_failed_batch_does_not_stop_the_scan(cycle):
    def broken(_n):
        raise OSError("no")
    cycle.batch = broken
    stats = cycle.go()
    assert stats["scan_pages"] == 3 and stats["errors"] == 1 and stats["finished_utc"]


def test_a_failed_thread_does_not_stop_the_scan(cycle, store, monkeypatch):
    failed = Event()

    def count():
        if current_thread().name.startswith("refine"):
            failed.set()
            raise OSError("no")
        return 0
    monkeypatch.setattr(store, "pending_enrichment_count", count)
    cycle.page = lambda _n: failed.wait(SOON)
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
    page = Event()
    cycle.waiting = 100
    cycle.last = 2
    cycle.page = lambda _n: page.set()

    def batch(_n):
        page.wait(SOON)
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


def test_an_object_without_an_answer_from_antares_is_refined_as_before(batch, store):
    batch.refuse = lambda path: httpx.Response(500) if path.endswith("/catalog-matches") else None
    assert batch.go()["upgraded"] == 6 and not ant.antares_waits(store)


def test_a_stop_during_the_catalogs_refines_nothing_more(batch, store):
    stop = Event()
    batch.catalogs = stop.set
    assert batch.go(stop_event=stop)["upgraded"] == 0 and store.pending_enrichment_count() == 6
