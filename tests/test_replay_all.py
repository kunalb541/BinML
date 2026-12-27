"""Offline end-to-end coverage of Rubin replay preparation, persistence and repairs."""
import asyncio
from collections import Counter
from contextlib import closing, contextmanager
from threading import Event
from types import SimpleNamespace

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from broker import lsst_api, replay_cache

SIZES = (1, 2, 3, 10, 73, 120, 121, 145)


def oid(n):
    return str(170000000000000000 + n)


def url(n):
    return f"/api/v1/lsst/alerts/{oid(n)}/prob-curve"


def put(store, n, repair=False):
    times = [61000.25 + i / 8 for i in range(n)]
    flux = [10. + n / 10 + i % 5 for i in range(n)]
    if repair:
        flux[4] += 100.
    # A real history can contain many forced points but very few alert packets.
    detections = 1 if n == 121 else n
    phot = dict(mjd=times, band=["griz"[i % 4] for i in range(n)],
                flux_fluxcal=flux, flux_err_fluxcal=[1.] * n,
                detected=[i < detections for i in range(n)], point_dia_object_id=[oid(n)] * n)
    meta = dict(ra=150., dec=-2., first_mjd=times[0], latest_mjd=times[-1],
                n_dia_sources=detections, n_forced_sources=n - detections,
                hostgal_photoz=.1, hostgal_photoz_err=.01)
    if n in (73, 145):
        meta["fink_main_label"] = f"ANTARES:ANT2026test{n}"
    score = dict(n_valid_obs=n, top_class="SNIa", top_prob=.7, top_class_plasticc="SNIa",
                 top_prob_plasticc=.6, probabilities={"SNIa": .7, "AGN": .3},
                 probabilities_plasticc={"SNIa": .6, "AGN": .4},
                 superclass_probabilities={"SN": .7}, conformal_set_95=["SNIa"],
                 conformal_set_size=1, conformal_set_95_plasticc=["SNIa"],
                 mahalanobis_norm_score=.4, is_ood_95=False, is_ood_99=False,
                 epistemic_jsd=.01, is_class99_anomaly_candidate=False)
    store.upsert_alert(oid(n), score, meta, phot, model_stage="v2.1")


@contextmanager
def server(tmp_path, monkeypatch, calls, *, seed=False):
    # Exercise the real tokenizer. Make each synthetic score depend on the flux
    # history so the same-count repair cannot pass by updating only a revision.
    def score(tokens):
        result = []
        for token in tokens:
            n = token["n_valid"]
            calls.append(n)
            p = .55 + n / 1000 + float(token["obs_feats"][:n, 2].mean()) / 100
            result.append(dict(top_class="SNIa", top_prob=p, probabilities={"SNIa": p, "AGN": 1 - p}))
        return result

    monkeypatch.setattr(lsst_api, "OnnxLSSTEnsembleScorer", lambda *a, **kw:
                        SimpleNamespace(is_v2=True, meta_dim=15, max_batch_size=4, score_batch=score))
    slots = asyncio.Semaphore(2)
    router, _, store = lsst_api.build_lsst_router(
        db_path=tmp_path / "light.db", bundle_dir=tmp_path, require_admin=lambda _: None,
        compute_sem_getter=lambda: slots)
    app = FastAPI()
    app.include_router(router)
    with closing(store):
        if seed:
            for n in SIZES:
                put(store, n)
        with TestClient(app) as client:
            yield client, store


def cold_curve(client, n):
    params = {"progressive": True, "defer_timeline": True} if n > 120 else {}
    page = client.get(url(n), params=params).raise_for_status().json()
    points = page["points"]
    while page["next_page"] is not None:
        params = dict(page=page["next_page"], revision=page["revision"], progressive=n > 120)
        page = client.get(url(n), params=params).raise_for_status().json()
        points.extend(page["points"])
    points.sort(key=lambda p: p["epoch"])
    assert [p["epoch"] for p in points] == list(range(n))
    return points


def test_automatic_archive_matches_cold_router_after_restart(tmp_path, monkeypatch):
    calls, requests = [], []
    expected = Counter(k for size in SIZES for k in range(1, size + 1))

    def catalog(request):
        requests.append(request.url.path)
        match = dict(catalog_name="tns_public_objects", ra=150., dec=-2.,
                     properties=dict(name="2026test", name_prefix="AT",
                                     time_received="2026-01-10T12:00:00Z"))
        return httpx.Response(200, json={"data": [match]})

    client_cls = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient",
                        lambda **kw: client_cls(transport=httpx.MockTransport(catalog), **kw))
    monkeypatch.setattr(replay_cache, "scorer_key", lambda *args: "fixture-v1")
    monkeypatch.delenv("BINML_REPLAY_PREWARM", raising=False)
    monkeypatch.delenv("BINML_REPLAY_CACHE_DIR", raising=False)
    with server(tmp_path, monkeypatch, calls, seed=True) as (client, _):
        cold = {n: cold_curve(client, n) for n in SIZES}
    assert Counter(calls) == expected
    assert requests == ["/v2/loci/ANT2026test73/catalog-matches"]

    # Wait for durable writes, not just inference. Do not hit any replay URL
    # during preparation, even for the sparse rows hidden by the dashboard.
    calls.clear()
    requests.clear()
    saved, finished = set(), Event()
    save = replay_cache.ReplayArchive.save

    def record_save(self, data, times):
        ok = save(self, data, times)
        if ok:
            saved.add(data["dia_object_id"])
            if len(saved) == len(SIZES):
                finished.set()
        return ok

    monkeypatch.setattr(replay_cache.ReplayArchive, "save", record_save)
    monkeypatch.setenv("BINML_REPLAY_CACHE_DIR", str(tmp_path / "charts"))
    monkeypatch.setenv("BINML_REPLAY_PREWARM", "1")
    with server(tmp_path, monkeypatch, calls):
        assert finished.wait(10), (saved, len(calls))
    assert saved == {oid(n) for n in SIZES}
    assert Counter(calls) == expected
    assert not requests

    calls.clear()
    monkeypatch.delenv("BINML_REPLAY_PREWARM")
    with server(tmp_path, monkeypatch, calls) as (client, store):
        for n in SIZES:
            params = {"progressive": True, "defer_timeline": True} if n > 120 else {}
            data = client.get(url(n), params=params).raise_for_status().json()
            assert data["next_page"] is None and data["total_epochs"] == n
            assert data["points"] == cold[n]
            if n == 73:
                assert data["tns_report"]["name"] == "AT 2026test"
            if n > 120:
                assert data["timeline_deferred"] and data["tns_report"] is None
            if n == 10:
                old_revision = data["revision"]
        assert not calls
        assert requests == ["/v2/loci/ANT2026test73/catalog-matches"]

        put(store, 10, repair=True)
        assert client.get(url(10), params={"revision": old_revision}).status_code == 409
        updated = client.get(url(10)).raise_for_status().json()
        assert updated["revision"] != old_revision and calls
        assert updated["points"][:4] == cold[10][:4]
        assert updated["points"][4]["top_prob"] != cold[10][4]["top_prob"]
