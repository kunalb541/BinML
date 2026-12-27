"""Prepared Rubin plots must match the ordinary, revision-checked replay exactly."""
import asyncio
from contextlib import closing, contextmanager
import gzip
import json
import os
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from broker import lsst_api, replay_cache

OID = "170000000000000008"
URL = "/api/v1/lsst/alerts/" + OID + "/prob-curve"
FIRST = {"progressive": True, "defer_timeline": True}


def photometry(n):
    return dict(mjd=list(range(60000, 60000 + n)), band=["g"] * n,
                flux_fluxcal=[5.0] * n, flux_err_fluxcal=[1.0] * n)


@contextmanager
def server(tmp_path, monkeypatch, phot, calls, model="v1"):
    def score(tokens):
        calls.extend([1] * len(tokens))
        return [dict(top_class="SNIa", top_prob=.65, probabilities={"SNIa": .65, "AGN": .35})
                for _ in tokens]

    monkeypatch.setenv("BINML_REPLAY_CACHE_DIR", str(tmp_path / "charts"))
    monkeypatch.setattr(replay_cache, "scorer_key", lambda *args: model)
    monkeypatch.setattr(lsst_api, "OnnxLSSTEnsembleScorer", lambda *a, **kw:
                        SimpleNamespace(is_v2=True, meta_dim=15, score_batch=score))
    monkeypatch.setattr(lsst_api, "tokenize_lsst_v2_lightcurve",
                        lambda **kw: {"meta": kw["meta_vec"], "n_valid": min(384, len(kw["mjd"]))})
    sem = asyncio.Semaphore(2)
    router, _, store = lsst_api.build_lsst_router(
        db_path=tmp_path / "light.db", bundle_dir=tmp_path, require_admin=lambda _: None,
        compute_sem_getter=lambda: sem)
    monkeypatch.setattr(store, "get_alert", lambda oid: {"fink_main_label": "ANTARES:test"})
    monkeypatch.setattr(store, "get_lightcurve", lambda oid: phot)
    monkeypatch.setattr(store, "list_alerts", lambda **kw:
                        [{"dia_object_id": OID, "n_dia_sources": len(phot["mjd"])}])
    app = FastAPI()
    app.include_router(router)
    with closing(store), TestClient(app) as client:
        yield client


def fill(client):
    data = client.get(URL, params=FIRST).raise_for_status().json()
    pts = data["points"]
    while data["next_page"] is not None:
        data = client.get(URL, params=dict(page=data["next_page"], revision=data["revision"],
                                           progressive=True)).raise_for_status().json()
        pts.extend(data["points"])
    return sorted(pts, key=lambda p: p["epoch"]), data


def test_all_1902_epochs_in_one_response_after_restart(tmp_path, monkeypatch):
    phot = photometry(1902)
    calls = []
    with server(tmp_path, monkeypatch, phot, calls) as client:
        points, last = fill(client)
        assert last["page"] == 40 and len(calls) == len(points) == 1902
    calls.clear()
    with server(tmp_path, monkeypatch, phot, calls) as client:
        data = client.get(URL, params=FIRST).raise_for_status().json()
        assert data["through_page"] == 40 and data["next_page"] is None
        assert data["points"] == points and not calls
        assert data["replay_scope"] != last["replay_scope"]
        assert data["tns_report"] is None and data["timeline_deferred"]
        assert client.get(URL, params=dict(FIRST, revision="wrong")).status_code == 409
        assert len(client.get(URL, params={"max_points": 7}).json()["points"]) == 7
        assert len(calls) == 7
        phot["flux_fluxcal"][33] += 1
        assert client.get(URL, params=FIRST).json()["next_page"] == 1
        assert len(calls) == 31


def test_automatic_preparation_through_router_lifespan(tmp_path, monkeypatch):
    calls, done = [], []

    async def one_sweep(targets, fetch):
        replay_cache.warming.set(True)
        assert targets() == [OID]
        done.append(await replay_cache.prepare_curve(OID, fetch, pause=0))

    monkeypatch.setenv("BINML_REPLAY_PREWARM", "1")
    monkeypatch.setattr(replay_cache, "warm_loop", one_sweep)
    phot = photometry(145)
    with server(tmp_path, monkeypatch, phot, calls) as client:
        async def wait():
            for _ in range(100):
                if done:
                    return
                await asyncio.sleep(.01)
        client.portal.call(wait)
        assert done == [145] and len(calls) == 145
        assert len(client.get(URL, params=FIRST).json()["points"]) == 145
        assert len(calls) == 145
    monkeypatch.delenv("BINML_REPLAY_PREWARM")
    with server(tmp_path, monkeypatch, phot, calls, model="v2") as client:
        assert client.get(URL, params=FIRST).json()["next_page"] == 1
        assert len(calls) == 145 + 28


def test_archive_rejects_incomplete_curves_and_bad_entries(tmp_path, monkeypatch):
    cache = replay_cache.ReplayArchive(tmp_path, "m")
    times = list(range(150))
    data = dict(dia_object_id=OID, points=[dict(epoch=t, mjd=t, probs={}) for t in times],
                total_epochs=len(times), revision="r", page=0, through_page=3, next_page=None,
                timeline_deferred=True, tns_report=None, replay_scope="retired")
    for changes in (dict(next_page=4), dict(tns_report={"name": "X"}), dict(points=data["points"][:-1]),
                    dict(dia_object_id="../path"), dict(points=data["points"][::-1])):
        assert not cache.save(dict(data, **changes), times)
    other = tmp_path / (OID + ".json.gz")
    other.write_bytes(b"unrelated")
    assert cache.save(data, times)
    path = cache.directory / (OID + ".json.gz")
    assert "replay_scope" not in json.loads(gzip.decompress(path.read_bytes()))
    assert cache.load(OID, "x", times, "new") is None
    assert cache.load(OID, "r", times[::-1], "new") is None
    assert cache.load("../path", "r", times, "new") is None
    assert cache.load(OID, "r", times, "new")
    os.utime(path, (0, 0))
    assert cache.load(OID, "r", times, "new") is None
    path.write_bytes(b"truncated")
    assert cache.load(OID, "r", times, "new") is None
    monkeypatch.setattr(replay_cache, "_MAX_FILES", 1)
    assert cache.save(dict(data, dia_object_id="321"), times)
    assert cache.recent(5) == ["321"]
    assert other.read_bytes() == b"unrelated"


def test_invalid_cursor_stops_preparation():
    async def stalled(oid, page, revision):
        return dict(dia_object_id=oid, points=[{}], page=page, revision="r", next_page=page)
    with pytest.raises(ValueError, match="Non-advancing"):
        asyncio.run(replay_cache.prepare_curve(OID, stalled, pause=0))


def test_scheduler_rotates_past_slow_or_failing_objects(monkeypatch):
    attempts = []
    clock = [0]

    async def prepare(oid, _fetch):
        attempts.append(oid)
        clock[0] += 600
        if oid == "1":
            raise OSError("disk full")
        if len(attempts) == 4:
            raise asyncio.CancelledError

    async def sleep(delay):
        clock[0] += delay

    monkeypatch.setattr(replay_cache, "prepare_curve", prepare)
    monkeypatch.setattr(replay_cache, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(replay_cache, "asyncio", SimpleNamespace(sleep=sleep, to_thread=asyncio.to_thread))
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(replay_cache.warm_loop(lambda: ["1", "2", "3"], None))
    assert attempts == ["1", "2", "3", "2"]
