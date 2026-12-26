"""Persistent catalog accounting and bounded recovery, offline."""
import asyncio
from contextlib import closing
from email.utils import formatdate
from threading import Event
import time
from types import SimpleNamespace

import httpx
import pytest

from broker import lsst_bulk as bulk, lsst_retries as retry
from broker.catalogs import CatalogMatcher
from broker.lsst_db import LSSTAlertStore


_SCORE = dict(top_class="SNIa", top_prob=0.95, top_class_plasticc="SNIa", top_prob_plasticc=0.95,
              probabilities={"SNIa": 0.95}, probabilities_plasticc={"SNIa": 0.95}, superclass_probabilities={},
              conformal_set_95=["SNIa"], conformal_set_size=1, conformal_set_95_plasticc=["SNIa"],
              mahalanobis_norm_score=0, is_ood_95=False, is_ood_99=False, epistemic_jsd=0,
              is_class99_anomaly_candidate=False)


@pytest.fixture
def store():
    with closing(LSSTAlertStore(":memory:")) as db:
        yield db


def _queue(db, i, *catalogs):
    oid = str(i)
    db.upsert_alert(oid, _SCORE, dict(ra=10 + i, dec=22, latest_mjd=61000))
    payload = dict(dia_object_id=oid, ra_deg=10 + i, dec_deg=22,
                   matches=[dict(catalog=name, status="error", matched=False) for name in catalogs])
    assert db.update_enrichment(oid, score=_SCORE, model_stage="v9.1", enriched_mjd=61000,
                                enrich_payload=payload)
    db._exec_write(lambda c: c.execute("UPDATE lsst_catalog_retry SET due=0 WHERE oid=?", (oid,)))


def _ok(name):
    return dict(catalog=name, status="ok", matched=False)


def _idle(db):
    return retry.retry_during_idle(db, None, {"catalog_jobs": {"VSX": {"direct_ready": False}}}, Event())


def test_progress_survives_upgrade_restart_and_does_not_recount_repairs(tmp_path, monkeypatch):
    path = tmp_path / "catalog.db"
    with closing(LSSTAlertStore(path)) as db:
        _queue(db, 1, "SIMBAD", "VSX")
        db.set_state("catalog_retries", {"repaired_total": 137})
        db._exec_write(lambda c: c.execute("DELETE FROM lsst_state WHERE key GLOB ?", (retry._TRACKING + "*",)))
    with closing(LSSTAlertStore(path)) as db:
        _queue(db, 2, "GAIA_DR3")
        jobs = bulk._due(db, "SIMBAD", 1)
        assert bulk._apply(db, jobs, [_ok("SIMBAD")]) == 1
        assert bulk._apply(db, jobs, [_ok("SIMBAD")]) == 0
        # Simulate a restart between bulk work and the idle status snapshot.
    with closing(LSSTAlertStore(path)) as db:
        async def lookup(_, jobs, budget):
            assert [job["catalog"] for job in jobs] == ["GAIA_DR3"]
            return {("2", "GAIA_DR3"): _ok("GAIA_DR3")}
        monkeypatch.setattr(retry, "_lookup", lookup)
        first = retry.retry_during_idle(db, None, {}, Event())
        assert first["repaired_total"] == 139
        assert first["queued"] == {"SIMBAD": 0, "GAIA_DR3": 0, "VSX": 1}
        assert first["by_catalog"]["SIMBAD"] == dict(queued=0, due=0, net_change=-1, added=0,
                                                     added_last=0, repaired=1, repaired_last=1)
        assert first["by_catalog"]["GAIA_DR3"] == dict(queued=0, due=0, net_change=0, added=1,
                                                       added_last=1, repaired=1, repaired_last=1)
        assert first["by_catalog"]["VSX"]["due"] == 1
        # Stale observation removal changes backlog but never counts as a repair.
        db.upsert_alert("1", _SCORE, dict(ra=11, dec=22, latest_mjd=61001))
        second = _idle(db)
        assert second["tracking_since_utc"] == first["tracking_since_utc"]
        assert second["repaired_total"] == 139
        assert second["by_catalog"]["VSX"]["net_change"] == -1
        assert all(not r["added_last"] and not r["repaired_last"] for r in second["by_catalog"].values())


def test_duplicate_error_keeps_existing_backoff_and_new_epoch_starts_fresh(store):
    _queue(store, 1, "SIMBAD")
    jobs = bulk._due(store, "SIMBAD", 1)
    now = int(time.time())
    store._exec_write(lambda c: retry._save(c, jobs, {}, now))
    payload = store.get_enrich_payload("1")
    assert store.update_enrichment("1", score=_SCORE, model_stage="v9.1", enriched_mjd=61000,
                                   enrich_payload=payload)
    row = store._exec_read(lambda c: c.execute("SELECT failures,due FROM lsst_catalog_retry").fetchone())
    assert tuple(row) == (1, now + 300)
    assert _idle(store)["by_catalog"]["SIMBAD"]["added"] == 1
    store.upsert_alert("1", _SCORE, dict(ra=11, dec=22, latest_mjd=61001))
    assert store.update_enrichment("1", score=_SCORE, model_stage="v9.1", enriched_mjd=61001,
                                   enrich_payload=payload)
    stats = _idle(store)["by_catalog"]["SIMBAD"]
    assert (stats["added"], stats["added_last"], stats["due"], stats["queued"]) == (2, 1, 0, 1)


def test_rolled_back_repairs_are_not_counted(store):
    _queue(store, 1, "VSX")
    jobs = bulk._due(store, "VSX", 1)

    def interrupt(con):
        retry._save(con, jobs, {("1", "VSX"): _ok("VSX")}, 123)
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        store._exec_write(interrupt)
    stats = _idle(store)["by_catalog"]["VSX"]
    assert (stats["queued"], stats["repaired"]) == (1, 0)
    assert store.get_enrich_payload("1")["matches"][0]["status"] == "error"


def test_gaia_rotates_and_shrinks_failed_group_with_backoff(store, monkeypatch):
    for i in range(10):
        _queue(store, i, "GAIA_DR3", "SIMBAD")
    live = [(120 + i, 5) for i in range(36)]
    calls = []

    async def query(client, coords, timeout_s):
        assert coords[:len(live)] == live and len(coords) <= 40
        calls.append(coords[len(live):])
        rows = [_ok("GAIA_DR3") for _ in coords]
        return rows[:-1] if len(calls) == 1 else rows

    monkeypatch.setattr(bulk, "query_gaia_async", query)
    now = int(time.time())
    rows, stats = asyncio.run(bulk._gaia(store, None, live, now))
    assert all(row["status"] == "error" for row in rows)
    assert stats["rotated"] == 4 and not stats["repaired"]
    assert len(bulk._due(store, "SIMBAD", 10)) == 10
    assert asyncio.run(bulk._gaia(store, None, live, now + 1))[1]["state"] == "cooldown"
    assert len(calls) == 1
    assert asyncio.run(bulk._gaia(store, None, live, now + 50))[1]["repaired"] == 2
    assert asyncio.run(bulk._gaia(store, None, live, now + 100))[1]["repaired"] == 4
    assert len(set().union(*calls)) == 10
    assert _idle(store)["by_catalog"]["GAIA_DR3"]["repaired"] == 6


def test_failed_vsx_refresh_cannot_revive_expired_positive(store, monkeypatch):
    now = int(time.time())
    store.set_state("vsx_direct_after", now + 900)
    store.set_state(bulk._VSX_CACHE, {"vsx_11_23": now - 1})
    store.set_state("vsx_11_23", {"version": "2026-10-18", "rows": [["1", "old", 11, 22, "RRAB", 0.4]]})
    calls = []

    async def failed(client, x, y):
        calls.append((x, y))
        return None

    monkeypatch.setattr(bulk, "fetch_tile", failed)
    for t in (now, now + 10):
        rows, _ = asyncio.run(bulk._vsx(store, None, None, [(11, 22)], t))
        assert rows[0]["status"] == "error"
    assert calls == [(11, 23)]


def test_vsx_deadline_keeps_completed_lookups(store, monkeypatch):
    async def query(client, x, y):
        if x > 11:
            await asyncio.sleep(5)
        return _ok("VSX")

    now = int(time.time())
    store.set_state(bulk._VSX_CACHE, {"vsx_11_23": now + 3600})
    monkeypatch.setattr(bulk, "_VSX_BUDGET", 1.1)
    rows, status = asyncio.run(bulk._vsx(store, SimpleNamespace(query_vsx=query), None,
                                          [(11, 22), (11.5, 22)], now))
    assert rows[0] == _ok("VSX") and rows[1]["status"] == "error"
    assert status["direct_ok"] and status["direct_ready"]


def test_full_vsx_cache_does_not_evict_field_cooldown(store, monkeypatch):
    _queue(store, 1, "VSX")
    store._exec_write(lambda c: c.execute("UPDATE lsst_catalog_retry SET archive_due=0"))
    now = int(time.time()) + 10
    cached = {f"vsx_{i * 2 + 1}_13": now + 86000 for i in range(64)}
    store.set_state(bulk._VSX_CACHE, cached)
    store.set_state("vsx_direct_after", now + 900)
    requests = []

    async def unavailable(client, x, y):
        requests.append((x, y))
        return None

    monkeypatch.setattr(bulk, "fetch_tile", unavailable)
    asyncio.run(bulk._vsx(store, None, None, [], now))
    _, stats = asyncio.run(bulk._vsx(store, None, None, [(11, 22)], now + 60))
    assert requests == [(11, 23)] and stats["archive_retry_after_seconds"] == 1740
    assert store.get_state(bulk._VSX_CACHE) == cached
    assert bulk._due(store, "VSX", 1)[0]["archive_due"] == now + 1800


@pytest.mark.parametrize("header,delay", [("1", 300), ("1300", 1300), ("9999999", 86400), ("bad", 300)])
def test_simbad_submission_respects_retry_after_and_redacts_failures(store, header, delay):
    _queue(store, 1, "SIMBAD")
    now = int(time.time()) + 10
    calls = []

    def respond(request):
        calls.append(request.method)
        return httpx.Response(503, headers={"Retry-After": header}, text="private response")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            _, first = await bulk._simbad(store, client, [], now)
            _, later = await bulk._simbad(store, client, [], now + 90)
            assert first["reason"] == later["reason"] == "http_503"
            assert first["operation"] == "submit" and first["retry_after_seconds"] == delay
            assert later["state"] == "cooldown" and later["retry_after_seconds"] == delay - 90
            assert "private" not in str((first, later))
    asyncio.run(run())
    assert calls == ["POST"]


def test_simbad_transient_poll_pauses_existing_job_and_resumes(store):
    _queue(store, 1, "SIMBAD")
    now = int(time.time()) + 10
    store.set_state(bulk._SIM_JOB, dict(id="private-job", created=now, targets=[["1", 11, 22, 61000]]))
    calls = []
    replies = iter([httpx.Response(429, headers={"Retry-After": "600"}),
                    httpx.Response(200, text="COMPLETED"), httpx.Response(200, json={"data": []}),
                    httpx.Response(303)])

    def respond(request):
        calls.append(request.method)
        return next(replies)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            _, stats = await bulk._simbad(store, client, [], now)
            assert stats["reason"] == "http_429" and stats["operation"] == "poll"
            assert stats["state"] == "pending" and "private-job" not in str(stats)
            assert (await bulk._simbad(store, client, [], now + 599))[1]["state"] == "cooldown"
            assert calls == ["GET"] and store.get_state(bulk._SIM_JOB)["id"] == "private-job"
            assert (await bulk._simbad(store, client, [], now + 600))[1]["repaired"] == 1

    asyncio.run(run())
    assert calls == ["GET", "GET", "GET", "DELETE"]


def test_concurrent_failures_have_independent_diagnostics(store, monkeypatch):
    now = 1900000000
    monkeypatch.setattr(time, "time", lambda: now)
    _queue(store, 1, "SIMBAD")
    store.set_state(bulk._VSX_CACHE, {"vsx_11_23": now + 3600})

    async def respond(request):
        await asyncio.sleep(0)
        if request.method == "POST":
            return httpx.Response(503, headers={"Retry-After": formatdate(now + 600, usegmt=True)})
        raise httpx.ReadTimeout("private")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            return await asyncio.gather(bulk._simbad(store, client, [], now),
                                        bulk._vsx(store, CatalogMatcher(), client, [(11, 22)], now))

    (_, sim), (_, vsx) = asyncio.run(run())
    assert sim["reason"] == "http_503" and sim["retry_after_seconds"] == 600
    assert vsx["direct_reason"] == "timeout" and vsx["direct_retry_after_seconds"] == 900
    assert "private" not in str((sim, vsx))


def test_vsx_retry_after_separates_archive_and_direct_across_fields(store):
    now = int(time.time()) + 10
    calls = []

    def respond(request):
        calls.append(request.url.host)
        if request.url.host == "vizier.cfa.harvard.edu":
            return httpx.Response(503, headers={"Retry-After": "2400"})
        return httpx.Response(429, headers={"Retry-After": "1900"})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            _, stats = await bulk._vsx(store, CatalogMatcher(), client, [(11, 22)], now)
            assert stats["archive_reason"] == "http_503" and stats["archive_retry_after_seconds"] == 2400
            assert stats["direct_reason"] == "http_429" and stats["direct_retry_after_seconds"] == 1900
            await bulk._vsx(store, CatalogMatcher(), client, [(35, 22)], now + 1200)
    asyncio.run(run())
    assert calls == ["vizier.cfa.harvard.edu", "vsx.aavso.org"]


def test_idle_vsx_retry_after_applies_to_subsequent_cycle(tmp_path, monkeypatch):
    path = tmp_path / "idle.db"
    calls = []
    now = int(time.time())

    def respond(request):
        calls.append(request.url.host)
        return httpx.Response(503, headers={"Retry-After": "3600"})

    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient",
                        lambda **kw: client(transport=httpx.MockTransport(respond), **kw))
    stage = {"catalog_jobs": {"VSX": {"direct_ready": True}}}
    with closing(LSSTAlertStore(path)) as db:
        _queue(db, 1, "VSX")
        result = retry.retry_during_idle(db, CatalogMatcher(), stage, Event())
        assert result["last"]["failed"] == 1 and db.get_state("vsx_direct_after") >= now + 3600
    with closing(LSSTAlertStore(path)) as db:
        _queue(db, 2, "VSX")
        status = retry.retry_during_idle(db, CatalogMatcher(), stage, Event())
        assert status["last"]["attempted"] == 0
        assert db.get_state("vsx_direct_reason") == "http_503"
    assert calls == ["vsx.aavso.org"]


def test_simbad_sync_after_submit_failure_can_resume_on_restart(tmp_path, monkeypatch):
    path = tmp_path / "retry.db"
    now = 1900000000
    monkeypatch.setattr(time, "time", lambda: now)
    calls = []
    metadata = [{"name": n} for n in ("main_id", "otype", "ra", "dec")]

    def respond(req):
        calls.append((req.method, req.url.path))
        if req.method == "POST":
            return httpx.Response(503, headers={"Retry-After": "750"})
        assert req.url.host == "simbad.cfa.harvard.edu" and req.url.path.endswith("/sync")
        assert req.url.params["MAXREC"] == "501" and "PHASE" not in req.url.params
        assert req.url.params["QUERY"].count("CONTAINS") == 2
        return httpx.Response(200, json={"metadata": metadata,
                                        "data": [["RR TEST", "RR*", 11, 22]]})

    async def run():
        nonlocal now
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            with closing(LSSTAlertStore(path)) as db:
                for n in (1, 2):
                    _queue(db, n, "SIMBAD")
                _, stats = await bulk._simbad(db, client, [], now)
                assert stats["rotated"] == 2 and len(calls) == 1
            with closing(LSSTAlertStore(path)) as db:
                now += 749
                assert (await bulk._simbad(db, client, [], now))[1]["state"] == "cooldown"
                assert len(calls) == 1
                now += 1
                _, stats = await bulk._simbad(db, client, [], now)
                assert stats["repaired"] == 2 and len(calls) == 2
                hit, miss = [db.get_enrich_payload(k)["matches"][0] for k in ("1", "2")]
                assert hit["match_name"] == "RR TEST" and hit["post_score"]
                assert hit["raw"]["mirror"].endswith("/sync")
                assert miss["matched"] is False and miss["status"] == "ok"
                assert not bulk._due(db, "SIMBAD", 2)
                assert db.get_alert("1")["probabilities"] == _SCORE["probabilities"]

    asyncio.run(run())


def test_sync_simbad_keeps_failure_retryable_and_limits_next_query(store, monkeypatch):
    now = 1900000000
    monkeypatch.setattr(time, "time", lambda: now)
    store.set_state(bulk._SIM_JOB, dict(mode="sync", size=80))
    for i in range(28):
        _queue(store, i, "SIMBAD")
    calls = []

    def respond(req):
        calls.append(req.method)
        assert req.url.params["QUERY"].count("CONTAINS") == 26
        assert len(str(req.url)) < 4096
        return httpx.Response(429, headers={"Retry-After": "800"}, text="private reason")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            _, stats = await bulk._simbad(store, client, [], now)
            assert stats["rotated"] == 26 and len(bulk._due(store, "SIMBAD", 80)) == 2
            assert stats["operation"] == "sync" and stats["reason"] == "http_429"
            assert stats["retry_after_seconds"] == 800 and "private" not in str(stats)
            assert (await bulk._simbad(store, client, [], now + 799))[1]["state"] == "cooldown"
            assert calls == ["GET"]
    asyncio.run(run())


def test_simbad_rotates_after_sync_outage_and_persists_working_mirror(tmp_path, monkeypatch):
    path = tmp_path / "mirrors.db"
    now = 1900000000
    monkeypatch.setattr(time, "time", lambda: now)
    calls = []
    metadata = [{"name": n} for n in ("main_id", "otype", "ra", "dec")]

    def respond(req):
        calls.append(req.url.host)
        assert req.method == "GET" and req.url.scheme == "https"
        assert req.url.path == "/simbad/sim-tap/sync"
        if len(calls) == 1:
            raise httpx.ConnectTimeout("private")
        if len(calls) == 2:
            return httpx.Response(503, headers={"Retry-After": "800"})
        assert req.url.host == "simbad.cds.unistra.fr"
        return httpx.Response(200, json={"metadata": metadata,
                                        "data": [["RR TEST", "RR*", 11, 22]] if len(calls) == 3 else []})

    async def run():
        nonlocal now
        with closing(LSSTAlertStore(path)) as db:
            # Old sync state, including an untrusted mirror value, must
            # still resolve to a fixed endpoint without exposing that value.
            db.set_state(bulk._SIM_JOB, dict(mode="sync", mirror="https://invalid.test/private"))
            for i in (1, 2):
                _queue(db, i, "SIMBAD")
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            for i, (mirror, delay) in enumerate((("Harvard", 300), ("IDIA", 800)), 1):
                with closing(LSSTAlertStore(path)) as db:
                    _, stats = await bulk._simbad(db, client, [], now)
                    assert stats["mirror"] == mirror and stats["rotated"] == 2
                    assert stats["retry_after_seconds"] == delay and "private" not in str(stats)
                    assert len(calls) == i
                now += delay - 1
                with closing(LSSTAlertStore(path)) as db:
                    assert (await bulk._simbad(db, client, [], now))[1]["state"] == "cooldown"
                    assert len(calls) == i
                now += 1
            with closing(LSSTAlertStore(path)) as db:
                _, stats = await bulk._simbad(db, client, [], now)
                assert stats["mirror"] == "CDS" and stats["repaired"] == 2
                hit, miss = [db.get_enrich_payload(k)["matches"][0] for k in ("1", "2")]
                assert hit["matched"] and hit["match_name"] == "RR TEST" and not miss["matched"]
                for row in (hit, miss):
                    assert row["post_score"] and row["provider"] == "SIMBAD CDS"
                    assert row["raw"]["mirror"] == "https://simbad.cds.unistra.fr/simbad/sim-tap/sync"
                assert db.get_alert("1")["probabilities"] == _SCORE["probabilities"]
            with closing(LSSTAlertStore(path)) as db:
                _queue(db, 3, "SIMBAD")
                assert (await bulk._simbad(db, client, [], now))[1]["repaired"] == 1
        assert calls == ["simbad.cfa.harvard.edu", "simbad.idia.ac.za",
                         "simbad.cds.unistra.fr", "simbad.cds.unistra.fr"]

    asyncio.run(run())


@pytest.mark.parametrize("status", [200, 302, 429, 502])
def test_last_simbad_mirror_only_returns_to_async_on_outage(store, status):
    store.set_state(bulk._SIM_JOB, dict(mode="sync", mirror="CDS"))
    _queue(store, 1, "SIMBAD")
    calls = []

    def respond(req):
        calls.append(req.url.host)
        return httpx.Response(status, text="invalid", headers={"Location": "https://invalid.test/"})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond), follow_redirects=True) as client:
            _, stats = await bulk._simbad(store, client, [], int(time.time()))
            assert stats["state"] == "failed" and stats["mirror"] == "CDS"
            assert calls == ["simbad.cds.unistra.fr"]
            saved = store.get_state(bulk._SIM_JOB)
            assert saved["until"] > time.time()
            if status == 502:
                assert "mode" not in saved and "mirror" not in saved
            else:
                assert saved["mode"] == "sync" and saved["mirror"] == "CDS"
            assert store.get_enrich_payload("1")["matches"][0]["status"] == "error"

    asyncio.run(run())


@pytest.mark.parametrize("failure,delay,host", [
    (httpx.ReadTimeout("private"), 300, "vizier.idia.ac.za"),
    (httpx.Response(503, headers={"Retry-After": "900"}), 900, "vizier.idia.ac.za"),
    (httpx.Response(429), 1800, "vizier.cfa.harvard.edu"),
])
def test_vsx_archive_mirror_waits_and_stays_positive_only(store, failure, delay, host):
    now = int(time.time()) + 10
    store.set_state("vsx_direct_after", now + 5000)
    calls = []
    tile = ("#Title: Variable Star indeX, Version 2026-10-18\n"
            "OID\tName\tRAJ2000\tDEJ2000\tType\tPeriod\tl_Period\tu_Period\n"
            " \t \tdeg\tdeg\t \td\t \t \n"
            "--\t---\t---\t---\t---\t---\t-\t-\n"
            "12\tStar\t35\t22\tRRAB\t0.44\t \t \n")

    def respond(req):
        calls.append(req.url.host)
        if len(calls) == 1:
            if isinstance(failure, Exception):
                raise failure
            return failure
        return httpx.Response(200, text=tile)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            await bulk._vsx(store, None, client, [(11, 22)], now)
            await bulk._vsx(store, None, client, [(35, 22)], now + delay - 1)
            assert calls == ["vizier.cfa.harvard.edu"]
            rows, _ = await bulk._vsx(store, None, client, [(35, 22), (35.5, 22)], now + delay)
            assert calls == ["vizier.cfa.harvard.edu", host]
            assert rows[0]["matched"] is True and host in rows[0]["raw"]["mirror"]
            assert rows[1]["status"] == "error"
    asyncio.run(run())
