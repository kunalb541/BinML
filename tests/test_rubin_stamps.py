"""Regression checks for Rubin channel identity and epoch integrity."""
import asyncio
import math
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from broker import rubin_stamps
from broker.lsst_api import build_lsst_router
from broker.lsst_enrichment import fetch_fink_cutouts_and_sources_sync

OID = "313976545432567829"
OLDER = "171374319605645402"
NEWER = "171387549176037398"
PATH = f"/api/v1/lsst/alerts/{OID}/cutout"
PNG = b"\x89PNG\r\n\x1a\n"


def row(sid, mjd, flux, band="y", oid=OID):
    return {"r:diaObjectId": int(oid), "r:diaSourceId": int(sid),
            "r:midpointMjdTai": mjd, "r:band": band, "r:psfFlux": flux, "r:snr": flux / 50}


@pytest.fixture
def source_rows():
    return [row(OLDER, 61396.248503961, -112094), row(NEWER, 61399.345226618, 28581),
            row("100", 61400, 900000, oid="1234")]


@pytest.fixture
def source_api(monkeypatch, source_rows):
    calls = []
    rows = source_rows

    def fake(self, url, *, json, **kwargs):
        calls.append(json)
        req = httpx.Request("POST", url)
        if url.endswith("/sources"):
            assert json["diaObjectId"] == OID
            return httpx.Response(200, json=rows, request=req)
        assert url.endswith("/cutouts")
        assert json["output-format"] == "PNG"
        return httpx.Response(200, content=PNG + json["kind"].encode(), request=req)

    monkeypatch.setattr(rubin_stamps.httpx.Client, "post", fake)
    return rows, calls


@pytest.fixture
def client(tmp_path):
    router, _, _ = build_lsst_router(
        db_path=tmp_path/"alerts.db", bundle_dir=tmp_path, require_admin=lambda _: None,
        compute_sem_getter=lambda: asyncio.Semaphore(2))
    api = FastAPI()
    api.include_router(router)
    with TestClient(api) as c:
        yield c


def test_verified_triplet_exact_id_and_latest_semantics(source_api, client):
    rows, calls = source_api
    for kind in ("science", "template", "difference"):
        r = client.get(PATH, params={"kind": kind, "dia_source_id": OLDER})
        assert r.status_code == 200 and r.content == PNG + kind.capitalize().encode()
        assert r.headers["X-Cutout-Kind"] == kind
        assert r.headers["X-DiaSourceId"] == OLDER
        assert r.headers["X-Band"] == "y"
        assert float(r.headers["X-Mjd-Tai"]) == rows[0]["r:midpointMjdTai"]
    assert len(calls) == 4
    assert [c["diaSourceId"] for c in calls[1:]] == [OLDER] * 3
    assert client.get(PATH, params={"dia_source_id": OLDER}).status_code == 200
    assert len(calls) == 4
    latest = client.get(PATH)
    assert latest.headers["Cache-Control"] == "no-store"
    assert latest.headers["X-DiaSourceId"] == NEWER
    assert calls[-1]["diaSourceId"] == NEWER


def test_latest_rollover_uses_one_new_epoch_for_all_channels(source_api, monkeypatch):
    rows, _ = source_api
    now = [1000.]
    monkeypatch.setattr(rubin_stamps, "time", SimpleNamespace(monotonic=lambda: now[0]))
    stamps = rubin_stamps.RubinStamps()
    assert stamps.get(OID, None, "science")[0].source == NEWER
    rows.append(row("999", 61401, 1234))
    now[0] += 121
    for kind in ("science", "template", "difference"):
        assert stamps.get(OID, None, kind)[0].source == "999"


def test_reject_unverified_epoch_without_requesting_png(source_api, client):
    rows, calls = source_api
    rows.extend([row("101", 61400, 101), row("101", 61400, 101, band="i"),
                 {"r:diaObjectId": int(OID), "r:diaSourceId": float(OLDER),
                  "r:midpointMjdTai": 61400, "r:band": "g"}])
    for sid in ("100", "101", "102", str(int(float(OLDER)))):
        assert client.get(PATH, params={"dia_source_id": sid}).status_code == 404
    for sid in ("", " ", "0", "+2", "3.14"):
        assert client.get(PATH, params={"dia_source_id": sid}).status_code == 400
    assert len(calls) == 1


def test_unavailable_provider_never_returns_unrelated_image(monkeypatch, client):
    def fail(*args, **kwargs):
        raise httpx.ReadTimeout("unavailable")
    monkeypatch.setattr(rubin_stamps.httpx.Client, "post", fail)
    assert client.get(PATH).status_code == 502


def test_recover_only_unambiguous_signed_detections(source_api):
    rows, _ = source_api
    rows += [row("103", 61401, -112094), row("104", 61401, -112094)]
    mag = round(31.4 - 2.5 * math.log10(112094), 4)
    curve = dict(dia_source_id=[None]*6, is_upper_limit=[False]*5+[True],
                 mjd=[61396.248504]*4+[61401, 61396.248504], band=list("yyryyy"),
                 mag=[mag, mag, mag, mag+1, mag, None], is_negative=[True, False]+[True]*4)
    rubin_stamps.RubinStamps().recover_ids(OID, curve)
    assert curve["dia_source_id"] == [OLDER, None, None, None, None, None]


def test_model_names_channels_and_preserves_negative_sign(source_rows):
    rows = source_rows
    def handler(request):
        import json
        if request.url.path.endswith("/sources"):
            return httpx.Response(200, json=rows)
        assert json.loads(request.content) == {"diaSourceId": OLDER, "kind": "All", "output-format": "array"}
        return httpx.Response(200, json={"b:cutoutDifference": [[-30.0]], "b:cutoutScience": [[10.0]],
                                        "b:cutoutTemplate": [[40.0]]})
    with httpx.Client(transport=httpx.MockTransport(handler)) as c:
        result = fetch_fink_cutouts_and_sources_sync(OID, SimpleNamespace(v91_physics_fusion=True), client=c)
    assert result["dia_source_id"] == OLDER
    assert result["stamp_meta"] == {"band": "y", "mjd_tai": 61396.248503961, "psf_flux_njy": -112094}
    assert [result[k] for k in ("science", "template", "difference")] == [[[10]], [[40]], [[-30]]]
    assert result["dia_sources"] == rows[:2]


def test_explicit_cached_image_survives_provider_outage(monkeypatch, source_api):
    stamps = rubin_stamps.RubinStamps()
    now = [1000.]
    monkeypatch.setattr(rubin_stamps, "time", SimpleNamespace(monotonic=lambda: now[0]))
    saved = stamps.get(OID, OLDER, "science")
    now[0] += 121

    def fail(*args, **kwargs):
        raise httpx.ReadTimeout("unavailable")

    monkeypatch.setattr(rubin_stamps.httpx.Client, "post", fail)
    assert stamps.get(OID, OLDER, "science") == saved
    for sid, kind in [(None, "science"), (OLDER, "template"), (NEWER, "science")]:
        with pytest.raises(httpx.ReadTimeout):
            stamps.get(OID, sid, kind)
    now[0] += 3600
    with pytest.raises(httpx.ReadTimeout):
        stamps.get(OID, OLDER, "science")


def test_retry_is_bounded_and_honors_retry_after(monkeypatch):
    import threading
    delays = []
    monkeypatch.setattr(rubin_stamps, "time", SimpleNamespace(sleep=delays.append))
    replies = iter([httpx.Response(502), httpx.Response(200), httpx.Response(503),
                    httpx.Response(504, headers={"Retry-After": "60"}), httpx.Response(429)])
    client = SimpleNamespace(post=lambda *a, **kw: next(replies))
    budget = threading.Semaphore(1)
    call = rubin_stamps.stamp_request
    assert call(client, "sources", retry_budget=budget).status_code == 200
    assert call(client, "sources", retry_budget=budget).status_code == 503
    assert call(client, "cutouts").status_code == 504
    assert call(client, "sources").status_code == 429
    assert delays == [0.75]


def test_async_retry_stops_after_one_gateway_retry(monkeypatch):
    calls = []

    async def post(path):
        calls.append(path)
        return httpx.Response(502)

    async def pause(seconds):
        assert seconds == 0.75

    monkeypatch.setattr(rubin_stamps.asyncio, "sleep", pause)
    result = asyncio.run(rubin_stamps.stamp_request_async(SimpleNamespace(post=post), "cutouts"))
    assert result.status_code == 502
    assert calls == ["cutouts", "cutouts"]


def test_concurrent_identical_requests_share_one_verified_png(monkeypatch, source_rows):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    stamps = rubin_stamps.RubinStamps()
    entered = threading.Event()
    release = threading.Event()
    calls = []

    def post(self, url, *, json, **kwargs):
        calls.append((id(self), url))
        request = httpx.Request("POST", url)
        if url.endswith("/sources"):
            return httpx.Response(200, json=source_rows, request=request)
        entered.set()
        assert release.wait(5)
        return httpx.Response(200, content=PNG + b"shared", request=request)

    monkeypatch.setattr(httpx.Client, "post", post)
    with ThreadPoolExecutor(max_workers=4) as pool:
        first = pool.submit(stamps.get, OID, OLDER, "science")
        assert entered.wait(5)
        others = [pool.submit(stamps.get, OID, OLDER, "science") for _ in range(3)]
        release.set()
        assert all(f.result() == first.result() for f in others)
    assert len(calls) == 2 and calls[0][0] == calls[1][0]
    assert not stamps._inflight
