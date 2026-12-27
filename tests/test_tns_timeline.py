"""Offline regression checks for the Rubin probability replay timeline."""
import asyncio
from contextlib import closing
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from broker import lsst_api

_OID = "171172017820139611"
_PATH = f"/api/v1/lsst/alerts/{_OID}/prob-curve"


@pytest.fixture
def replay(tmp_path, monkeypatch):
    def scores(tokens):
        # Values just below the thresholds would pass if rounded first.
        probabilities = (.49999, .84999, .95) + (.95,) * len(tokens)
        return [dict(top_class="SNIa", top_prob=p, probabilities={"SNIa": p})
                for p in probabilities[:len(tokens)]]

    scorer = SimpleNamespace(is_v2=True, meta_dim=15, score_batch=scores)
    monkeypatch.setattr(lsst_api, "OnnxLSSTEnsembleScorer", lambda *args, **kwargs: scorer)
    router, _, store = lsst_api.build_lsst_router(
        db_path=tmp_path / "replay.db", bundle_dir=tmp_path, require_admin=lambda _: None,
        compute_sem_getter=lambda: asyncio.Semaphore(1))
    event = dict(fink_main_label="ANTARES:ANT2026test", ra_deg=359.9999, dec_deg=0)
    phot = dict(mjd=[60001, 60000, 60000.0002], band=["g", "r", "i"],
                flux_fluxcal=[12, 5, -20], flux_err_fluxcal=[1, 1, 1], detected=[True, False, True])
    monkeypatch.setattr(store, "get_alert", lambda oid: event)
    monkeypatch.setattr(store, "get_lightcurve", lambda oid: phot)

    candidate = dict(catalog_name="tns_public_objects", ra=0.0001, dec=0,
                     properties=dict(name_prefix="AT", name="2023abc", type="SN Ia",
                                     time_received="2023-02-25T05:29:23+05:30",
                                     discoverydate="2023-02-23 23:59:23",
                                     creationdate="2023-02-24 18:00:00",
                                     lastmodified="2023-02-26 23:59:23"))
    items = [candidate]

    def handle(req):
        assert req.url.path == "/v2/loci/ANT2026test/catalog-matches"
        return httpx.Response(200, json={"data": items})

    client_class = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient",
                        lambda **kw: client_class(transport=httpx.MockTransport(handle), **kw))
    app = FastAPI()
    app.include_router(router)
    with closing(store), TestClient(app) as client:
        yield client, items, phot


def test_thresholds_are_replayed_without_lookahead_and_report_is_separate(replay):
    client, items, _ = replay
    items[0] = {"attributes": items[0]}
    data = client.get(_PATH).json()
    assert [p["n_obs"] for p in data["points"]] == [1, 2, 3]
    ms = data["milestones"]
    assert ms["mjd_scale"] == "TAI" and ms["mode"] == "replay"
    assert ms["first_obs_utc"] == data["points"][0]["utc"] == "2023-02-24T23:59:23Z"
    assert ms["first_call_mjd"] == 60000.0002
    assert ms["first_call_utc"] == data["points"][1]["utc"]
    assert ms["high_conf_mjd"] == 60001
    assert ms["high_conf_utc"] == ms["latest_obs_utc"] == "2023-02-25T23:59:23Z"
    report = data["tns_report"]
    assert report["name"] == "AT 2023abc"
    assert report["added_utc"] == ms["first_obs_utc"] and report["added_mjd"] == 60000
    assert report["discovery_mjd"] == 59999 and report["lastmodified_mjd"] == 60002
    assert not {"lead_days", "typed_lead_days", "first_call_class"}.intersection(report)


@pytest.mark.parametrize("receipt", [None, "", "2023-02-25", "not a date"])
def test_missing_receipt_never_uses_discovery_or_creation(replay, receipt):
    client, items, _ = replay
    items[0]["properties"]["time_received"] = receipt
    report = client.get(_PATH).json()["tns_report"]
    assert report["added_mjd"] is None and report["added_utc"] is None
    assert report["discovery_utc"] == "2023-02-23T23:59:23Z"
    assert report["lastmodified_utc"] == "2023-02-26T23:59:23Z"


@pytest.mark.parametrize("invalid", ["ambiguous", "distant", "missing_coordinates", "malformed"])
def test_unreliable_antares_associations_leave_replay_intact(replay, invalid):
    client, items, _ = replay
    if invalid == "ambiguous":
        items.append(dict(items[0], properties={"name": "2023xyz"}))
    elif invalid == "distant":
        items[0]["ra"] = 0.002
    elif invalid == "missing_coordinates":
        items[0].pop("dec")
    else:
        items[0]["attributes"] = "bad"
    data = client.get(_PATH).json()
    assert data["tns_report"] is None and len(data["points"]) == 3


def test_replay_uses_only_the_requested_rubin_object(replay):
    client, _, phot = replay
    phot["point_dia_object_id"] = [_OID, str(int(_OID) + 1), _OID]
    data = client.get(_PATH).json()
    assert [p["mjd"] for p in data["points"]] == [60000.0002, 60001]
    assert data["milestones"]["first_obs_mjd"] == 60000.0002


@pytest.mark.parametrize("size", [1, 64, 72, 73, 120, 121, 384, 760, 1902])
def test_replay_pages_cover_every_epoch_once(size):
    page, seen = 0, []
    while page is not None:
        indices, following = lsst_api._replay_page(size, page)
        assert indices.tolist() == sorted(indices)
        if page == 0:
            assert indices[:64].tolist() == list(range(min(64, size)))
            assert indices[-1] == size - 1 and len(indices) <= 72
        else:
            assert 0 < len(indices) <= 48
        seen.extend(indices)
        page = following
    assert sorted(seen) == list(range(size))


def test_replay_uses_valid_rows_grouped_by_time_and_rejects_stale_pages(replay):
    client, items, phot = replay
    # Two invalid rows and one simultaneous pair. Reverse order tests causal sorting.
    phot.update(mjd=list(range(60400, 60000, -1)) + [60001, 60000, 59999],
                band=["r"] * 402 + ["unknown"], flux_fluxcal=[12] * 403,
                flux_err_fluxcal=[1] * 401 + [1e-7, 1], detected=[True] * 403)
    first = client.get(_PATH).json()
    assert first["total_epochs"] == 400 and first["next_page"] == 1
    assert first["points"][0]["mjd"] == 60001
    assert first["points"][0]["n_obs"] == 2
    assert first["points"][-1]["n_obs"] == 401 and first["points"][-1]["n_model"] == 384
    assert first["tns_report"] is not None
    assert client.get(_PATH, params={"max_points": 4}).json()["next_page"] is None
    assert client.get(_PATH, params={"page": 1}).status_code == 422
    params = {"page": 1, "revision": first["revision"]}
    assert client.get(_PATH, params=dict(params, max_points=4)).status_code == 422
    assert client.get(_PATH, params=dict(params, page=35)).status_code == 422
    later = client.get(_PATH, params=params).json()
    assert later["points"][0]["n_obs"] == 66
    assert later["milestones"]["first_call_mjd"] is None
    assert later["tns_report"] is None
    phot["flux_fluxcal"][120] += 1
    assert client.get(_PATH, params=params).status_code == 409
    assert client.get(_PATH).json()["revision"] != first["revision"]


def test_preview_reports_only_gaps_in_complete_valid_history(replay):
    client, _, phot = replay
    # The preview skips more than 60 days even in continuously sampled seasons.
    # Neither point bracketing the actual break needs to appear in the preview.
    dates = list(range(60000, 60177)) + list(range(60236, 60660))
    phot.update(mjd=dates + [60200], band=["r"] * len(dates) + ["unknown"],
                flux_fluxcal=[12] * 602, flux_err_fluxcal=[1] * 602, detected=[True] * 602)
    first = client.get(_PATH).raise_for_status().json()
    assert first["total_epochs"] == 601
    assert not {176, 177}.intersection(p["epoch"] for p in first["points"])
    gap, = first["time_gaps"]
    assert gap == dict(after_epoch=176, start_mjd=60176, end_mjd=60236,
                       start_utc="2023-08-19T23:59:23Z", end_utc="2023-10-18T23:59:23Z")
    more = client.get(_PATH, params={"page": 1, "revision": first["revision"]}).json()
    assert more["replay_scope"] == first["replay_scope"] and first["replay_scope"]
    assert "time_gaps" not in more
    phot["mjd"][177] -= .001
    changed = client.get(_PATH).raise_for_status().json()
    assert changed["revision"] != first["revision"] and changed["time_gaps"] == []


@pytest.mark.parametrize("size", [1, 72, 120, 121, 167, 168, 350, 702, 703, 1815, 1902, 4097])
def test_progressive_replay_covers_all_epochs_without_changing_scoring_width(size):
    def sequence(progressive):
        page, result, widths = 0, [], {}
        while page is not None:
            selected, following = lsst_api._replay_page(size, page, progressive=progressive)
            assert list(selected) == sorted(selected)
            if progressive and size > 120:
                assert len(selected) <= 48
                if page == 0:
                    assert selected[:20].tolist() == list(range(20))
                    assert len(selected) <= 28 and selected[-1] == size - 1
                if page == 2 and size >= 1815:
                    assert selected[0] == 64 and selected[-1] > .85 * size
            for i in range(0, len(selected), 4):
                batch = selected[i:i+4]
                for idx in batch:
                    widths[idx] = min(batch[-1] + 1, 384)
            result.extend(selected)
            page = following
        assert sorted(result) == list(range(size))
        return widths

    assert sequence(False) == sequence(True)


def test_warm_progressive_replay_combines_only_consecutive_pages(replay):
    client, items, phot = replay
    n = 225
    phot.update(mjd=list(range(60000, 60000+n)), band=["r"] * n, flux_fluxcal=[12] * n,
                flux_err_fluxcal=[1] * n, detected=[True] * n)
    initial = client.get(_PATH, params={"progressive": True}).raise_for_status().json()
    params = {"progressive": True, "revision": initial["revision"]}
    assert initial["next_page"] == 1 and initial["tns_report"] is not None
    assert client.get(_PATH, params={"revision": params["revision"], "page": 1}).status_code == 409

    def load(page):
        return client.get(_PATH, params=dict(params, page=page)).raise_for_status().json()

    second = load(1)
    fourth = load(3)
    partial = load(0)
    assert partial["next_page"] == 2 and partial["through_page"] == 1
    assert len(partial["points"]) == 72
    assert partial["points"] == sorted(initial["points"] + second["points"], key=lambda p: p["epoch"])
    third = load(2)
    assert load(1)["through_page"] == 3
    pages = [initial, second, third, fourth]
    while pages[-1]["next_page"] is not None:
        pages.append(load(pages[-1]["next_page"]))
    full = load(0)
    assert full["next_page"] is None and full["through_page"] == len(pages)-1
    assert full["points"] == sorted((p for batch in pages for p in batch["points"]), key=lambda p: p["epoch"])
    assert full["milestones"] == initial["milestones"]
    assert full["time_gaps"] == initial["time_gaps"]
    assert full["tns_report"] == initial["tns_report"]
    assert load(1)["milestones"]["first_call_mjd"] is None
    assert client.get(_PATH, params=dict(params, page=len(pages))).status_code == 422
    assert client.get(_PATH).json()["next_page"] == 1
    phot["flux_fluxcal"][120] += 1
    assert client.get(_PATH, params=params).status_code == 409
    assert client.get(_PATH, params={"progressive": True}).json()["next_page"] == 1


def test_two_spare_slots_score_each_progressive_batch_once(tmp_path, monkeypatch):
    import threading

    both = threading.Barrier(2)
    slots = asyncio.Semaphore(2)
    calls = []

    def score(tokens):
        calls.append([t["n_valid"] for t in tokens])
        both.wait(timeout=5)
        return [dict(top_class="EB", top_prob=t["n_valid"]/200, probabilities={"EB": t["n_valid"]/200})
                for t in tokens]

    sc = SimpleNamespace(is_v2=True, meta_dim=15, score_batch=score)
    monkeypatch.setattr(lsst_api, "OnnxLSSTEnsembleScorer", lambda *a, **kw: sc)
    router, _, store = lsst_api.build_lsst_router(
        db_path=tmp_path / "parallel.db", bundle_dir=tmp_path, require_admin=lambda _: None,
        compute_sem_getter=lambda: slots)
    monkeypatch.setattr(store, "get_alert", lambda oid: {})
    monkeypatch.setattr(store, "get_lightcurve", lambda oid: dict(
        mjd=list(range(60000, 60200)), band=["r"]*200, flux_fluxcal=[12]*200, flux_err_fluxcal=[1]*200))
    app = FastAPI()
    app.include_router(router)
    with closing(store), TestClient(app) as client:
        first = client.get(_PATH, params={"progressive": True}).raise_for_status().json()
        assert len(calls) == 2 and not slots.locked()
        assert sorted(calls[0]+calls[1]) == [p["n_obs"] for p in first["points"]]
        assert all(p["top_prob"] == p["n_obs"]/200 for p in first["points"])
        assert first["milestones"]["first_call_mjd"] is None
        assert client.get(_PATH, params={"progressive": True}).json() == first
        assert len(calls) == 2


@pytest.mark.parametrize("size", [121, 225, 703, 1815, 1816])
def test_focus_uses_original_four_epoch_group_including_short_tail(size):
    page = 0
    while page is not None:
        rows, page = lsst_api._replay_page(size, page, progressive=True)
        for start in range(0, len(rows), 4):
            batch = rows[start:start+4]
            for i in set((int(batch[0]), int(batch[-1]))):
                assert lsst_api._replay_batch_for_epoch(size, i).tolist() == batch.tolist()


def test_focus_and_timeline_are_revision_bound_and_separate(replay, monkeypatch):
    client, items, phot = replay
    n = 286
    phot.update(mjd=list(range(60000, 60000+n)), band=["r"] * n, flux_fluxcal=[12] * n,
                flux_err_fluxcal=[1] * n, detected=[True] * n)
    get = lambda **params: client.get(_PATH, params={"progressive": True, **params})
    assert get(focus_epoch=5).status_code == get(timeline_only=True).status_code == 422
    # The deferred preview does no external I/O. The ordinary preview keeps TNS.
    with monkeypatch.context() as m:
        m.setattr(httpx, "AsyncClient", lambda **kw: pytest.fail("ANTARES blocking preview"))
        first = get(defer_timeline=True).raise_for_status().json()
        assert first["timeline_deferred"] and first["tns_report"] is None
        rev = first["revision"]
        focus = get(revision=rev, focus_epoch=n-2).raise_for_status().json()
        assert focus["point"]["epoch"] == n-2 and focus["replay_scope"] == first["replay_scope"]
        assert get(revision=rev, focus_epoch=n).status_code == 422
        assert get(revision=rev, focus_epoch=2, page=1).status_code == 422
        assert get(revision=rev, focus_epoch=0, timeline_only=True).status_code == 422
    timeline = get(revision=rev, timeline_only=True).raise_for_status().json()
    assert "points" not in timeline
    assert timeline["tns_report"] and timeline["tns_report"] == get().json()["tns_report"]
    assert get(defer_timeline=True).json()["tns_report"] is None
    phot["flux_err_fluxcal"][0] += 1
    assert get(revision=rev, focus_epoch=2).status_code == 409
    assert get(revision=rev, timeline_only=True).status_code == 409


def test_replay_append_reuses_only_compatible_prefixes_and_recovers_all_pages(tmp_path, monkeypatch):
    calls = []

    def score(tokens):
        calls.extend(t["n_valid"] for t in tokens)
        return [dict(top_class="EB", top_prob=.5, probabilities={"EB": .5}) for _ in tokens]

    sc = SimpleNamespace(is_v2=True, meta_dim=15, max_batch_size=4, score_batch=score)
    monkeypatch.setattr(lsst_api, "OnnxLSSTEnsembleScorer", lambda *a, **kw: sc)
    router, _, store = lsst_api.build_lsst_router(
        db_path=tmp_path / "append.db", bundle_dir=tmp_path, require_admin=lambda _: None,
        compute_sem_getter=lambda: asyncio.Semaphore(1))
    event = dict(ra_deg=35., dec_deg=2., mwebv=.01)
    n = 811
    phot = dict(mjd=list(range(60000, 60000+n)), band=["r"] * n, flux_fluxcal=[15.] * n,
                flux_err_fluxcal=[1.] * n, detected=[True] * n)
    monkeypatch.setattr(store, "get_alert", lambda oid: event)
    monkeypatch.setattr(store, "get_lightcurve", lambda oid: phot)
    app = FastAPI()
    app.include_router(router)

    def traverse():
        calls.clear()
        params = {"progressive": True}
        rows = []
        requests = 0
        while True:
            part = client.get(_PATH, params=params).raise_for_status().json()
            rows.extend(part["points"])
            requests += 1
            if part["next_page"] is None:
                break
            params.update(revision=part["revision"], page=part["next_page"])
        rows.sort(key=lambda p: p["epoch"])
        assert [p["epoch"] for p in rows] == list(range(part["total_epochs"]))
        return rows, requests

    with closing(store), TestClient(app) as client:
        original, pages = traverse()
        assert len(calls) == n
        assert traverse() == (original, 1) and not calls
        for key, values in phot.items():
            values.append(60000+n if key == "mjd" else values[-1])
        appended, fewer = traverse()
        assert appended[:-1] == original and appended[-1]["n_obs"] == n+1
        assert 0 < len(calls) < n//4 and fewer < pages
        assert traverse() == (appended, 1) and not calls
        # A repair changes all subsequent inputs even if the end date, flux
        # values and number of observations remain unchanged.
        phot["detected"][400] = False
        traverse()
        assert n+1-400 <= len(calls) < n
        phot["mjd"][-1] = phot["mjd"][-2]
        tied, _ = traverse()
        assert len(tied) == n and tied[-1]["n_obs"] == n+1 and calls
        event["mwebv"] = .03
        traverse()
        assert len(calls) == n
