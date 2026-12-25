"""Persistent catalog accounting and bounded recovery, offline."""
import asyncio
from contextlib import closing
from threading import Event
import time
from types import SimpleNamespace

import pytest

from broker import lsst_bulk as bulk, lsst_retries as retry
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
