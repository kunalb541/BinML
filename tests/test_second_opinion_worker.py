"""Exercise the real physics stage with isolated archive and Fink responses."""
import asyncio
import json
from threading import Event

import httpx
import pytest

from broker.gaia_dr4 import COLUMNS, _ASYNC_URL
from broker.second_opinion import VERSION
from broker.second_opinion import worker as w

OID = "313976545432567829"
JOB = _ASYNC_URL + "/opaque"


def candidate(**overrides):
    return dict(dict(oid=OID, ra=12., dec=5., epoch=61001., gaia=None, top_class="AGN", failures=0,
                     n_valid_obs=12, model_stage="v9.1", live=json.dumps({k: float(k == "AGN") for k in w.LIVE})),
                **overrides)


def point(i, oid=OID, **changes):
    data = dict(diaObjectId=oid, diaSourceId=10**17 + i, midpointMjdTai=61000. + i,
                band="r", psfFlux=100 + 10 * i, psfFluxErr=5., apFlux=80., reliability=.9,
                isDipole=False, templateFlux=300., scienceFlux=400., psfChi2=13., psfNdata=5.,
                ixxPSF=1., iyyPSF=1., glint_trail="False", pixelFlags_offimage=False)
    data.update(changes)
    return {"r:" + k: v for k, v in data.items()}


class Store:
    def __init__(self, *rows):
        self.rows = rows
        self.saved = []
        self.current = True

    def pending_second_opinions(self, limit, now):
        return self.rows[:limit]

    def save_second_opinion(self, row, answer, **options):
        if self.current:
            self.saved.append((row["oid"], answer, options))
        return self.current


class Archive:
    def __init__(self):
        self.calls = []
        self.phase = "COMPLETED"
        self.gaia = {"metadata": [{"name": c} for c in COLUMNS], "data": []}
        self.points = [point(i) for i in range(4)]

    def __call__(self, request):
        self.calls.append(request.method + " " + request.url.path.split("/")[-1])
        if request.url.path.endswith("/sources"):
            cols = json.loads(request.content)["columns"].split(",")
            assert "r:glint_trail" in cols and "r:pixelFlags_offimage" in cols
            return httpx.Response(200, json=self.points)
        if request.method == "POST":
            return httpx.Response(303, headers={"Location": JOB})
        if request.method == "DELETE":
            return httpx.Response(303)
        if request.url.path.endswith("/phase"):
            return httpx.Response(200, text=self.phase)
        return httpx.Response(200, json=self.gaia)


@pytest.fixture
def archive(monkeypatch):
    async def pause(delay):
        pass

    monkeypatch.setattr(asyncio, "sleep", pause)
    return Archive()


def step(worker):
    worker._next = 0  # advance to the next poll without sleeping
    return worker.run(Event(), budget_s=10)


def test_multiple_idle_windows_real_scoring_and_quality_flags(archive):
    archive.points.extend([point(4, glint_trail="True"), point(5, pixelFlags_offimage="true")])
    store = Store(candidate())
    worker = w.SecondOpinionWorker(store, transport=httpx.MockTransport(archive))
    assert step(worker) is None
    assert archive.calls == ["POST async"]
    archive.phase = "EXECUTING"
    assert step(worker) is None and not store.saved
    archive.phase = "COMPLETED"
    assert step(worker)["ready"] == 1
    assert archive.calls == ["POST async", "GET phase", "GET phase", "GET result", "DELETE opaque", "POST sources"]
    oid, answer, opts = store.saved[0]
    assert oid == OID and opts["gaia"] == "null"
    assert answer["state"] == "ready" and answer["model"] == VERSION
    assert answer["latest_mjd"] == 61003.0  # neither cut at stored epoch nor extended by masked rows
    assert answer["facts"]["detections"] == 4 and answer["facts"]["gaia"] is None
    assert answer["category"] and sum(answer["probabilities"].values()) == pytest.approx(1)
    json.dumps(answer, allow_nan=False)


@pytest.mark.parametrize("changed", [dict(n_valid_obs=3), dict(top_class="Flat"), dict(model_stage="v9.1-base"),
                                      dict(model_stage="v2.1"), dict(oid="1.2")])
def test_worker_obeys_primary_eligibility(changed, archive):
    both = Store(candidate(**changed))
    assert step(w.SecondOpinionWorker(both, transport=httpx.MockTransport(archive))) is None
    assert not archive.calls and not both.saved


def test_sparse_after_filters_is_not_scored(archive):
    archive.points[-1]["r:glint_trail"] = "True"
    store = Store(candidate(gaia="null"))
    worker = w.SecondOpinionWorker(store, transport=httpx.MockTransport(archive))
    assert step(worker)["not_possible"] == 1
    assert store.saved[0][1] == dict(state="not_possible", model=VERSION, reason="insufficient_detections",
                                     latest_mjd=61002.0)
    assert archive.calls == ["POST sources"]


@pytest.mark.parametrize("points", [
    [], {"error": "unavailable"}, [point(0, float(OID))], [point(0, "123")], [point(1), point(1)],
    [point(1, glint_trail=None)], [point(1, psfFluxErr=-1)], [point(1, band="invalid")],
    [point(1, midpointMjdTai="nan")], [{}], [None],
])
def test_invalid_or_absent_photometry_is_retried(archive, points):
    archive.points = points
    store = Store(candidate(gaia="null"))
    worker = w.SecondOpinionWorker(store, transport=httpx.MockTransport(archive))
    assert step(worker)["waiting"] == 1
    _, result, opts = store.saved[0]
    assert result is None and opts["due"] > 0 and opts["failures"] == 1 and opts["gaia"] == "null"


@pytest.mark.parametrize("phase", ["ERROR", "ABORTED", "COMPLETED"])
def test_gaia_failure_never_means_empty_cone(archive, phase):
    store = Store(candidate())
    archive.phase, archive.gaia = phase, {"error": "server problem", "data": []}
    worker = w.SecondOpinionWorker(store, transport=httpx.MockTransport(archive))
    assert step(worker) is None
    assert step(worker)["waiting"] == 1
    assert store.saved[0][1] is None and store.saved[0][2]["gaia"] is None
    assert archive.calls[-1] == "DELETE opaque" and "POST sources" not in archive.calls
    worker.run(Event(), 12)
    assert archive.calls.count("POST async") == 1  # service backoff


def test_stop_budget_and_cleanup(archive):
    stop = Event()
    worker = w.SecondOpinionWorker(Store(candidate()), transport=httpx.MockTransport(archive))
    worker.run(stop, 4.9)
    stop.set()
    worker.run(stop, 10)
    assert not archive.calls
    step(worker)
    worker.close()
    assert archive.calls == ["POST async", "DELETE opaque"]


def test_score_change_while_gaia_job_pending_discards_answer(archive):
    store = Store(candidate())
    worker = w.SecondOpinionWorker(store, transport=httpx.MockTransport(archive))
    step(worker)
    store.current = False
    assert step(worker)["stale"] == 1
    assert not store.saved


def test_cache_verified_match_on_fink_failure_then_retry_without_gaia(archive):
    archive.gaia["data"] = [[123, 12., 5., 12., 1., 1., 1., 2., 1., 17., 0., .02, .01, 1., 300, 900., "RR"]]
    archive.points = []
    store = Store(candidate())
    worker = w.SecondOpinionWorker(store, transport=httpx.MockTransport(archive))
    step(worker)
    assert step(worker)["waiting"] == 1
    cached = store.saved[0][2]["gaia"]
    assert json.loads(cached)["source_id"] == "123"
    store.rows = [candidate(gaia=cached)]
    archive.points = [point(i) for i in range(4)]
    assert step(worker)["ready"] == 1
    assert archive.calls.count("POST async") == 1
    assert store.saved[-1][1]["facts"]["gaia"]["in_milky_way"]


def test_database_round_trip_keeps_primary_unchanged_and_invalidates_on_new_data(tmp_path, archive):
    from contextlib import closing
    from broker.lsst_db import LSSTAlertStore

    probs = json.loads(candidate()["live"])
    score = dict(n_valid_obs=12, top_class="AGN", top_prob=1., probabilities=probs,
                 top_class_plasticc="AGN", top_prob_plasticc=1., probabilities_plasticc=probs,
                 superclass_probabilities={}, conformal_set_95=["AGN"], conformal_set_size=1,
                 conformal_set_95_plasticc=["AGN"], mahalanobis_norm_score=.4, is_ood_95=False,
                 is_ood_99=False, epistemic_jsd=.01, is_class99_anomaly_candidate=False)
    times = [60990. + i for i in range(12)]
    photometry = dict(mjd=times, band=["r"] * 12, flux_fluxcal=[1.] * 12,
                      flux_err_fluxcal=[1.] * 12, detected=[True] * 12)
    meta = dict(ra=12., dec=5., latest_mjd=times[-1], first_mjd=times[0], n_dia_sources=12)
    with closing(LSSTAlertStore(tmp_path / "idle.db")) as store:
        store.upsert_alert(OID, score, meta, photometry, source_broker="antares")
        assert store.update_enrichment(OID, score=score, model_stage="v9.1", enriched_mjd=times[-1],
                                       enrich_payload={"matches": []})
        before = store.get_alert(OID)
        assert store.get_alert(OID, with_opinion=True)["second_opinion"]["state"] == "waiting"
        worker = w.SecondOpinionWorker(store, transport=httpx.MockTransport(archive))
        step(worker)
        assert step(worker)["ready"] == 1
        assert store.get_alert(OID) == before
        answer = store.get_alert(OID, with_opinion=True)["second_opinion"]
        assert answer["state"] == "ready" and answer["latest_mjd"] == 61003.
        assert step(worker) is None
        store.upsert_alert(OID, score, dict(meta, latest_mjd=61005.), photometry, source_broker="antares")
        assert not store.get_alert(OID, with_opinion=True).get("second_opinion")


def test_request_timeout_cannot_hold_the_daemon(archive):
    async def stalled(request):
        await asyncio.Event().wait()

    worker = w.SecondOpinionWorker(Store(candidate()), transport=httpx.MockTransport(stalled))
    worker._rows = [candidate(gaia="null")]
    with pytest.raises(w.Unavailable):
        asyncio.run(worker._fetch(Event(), .01))


def test_expired_job_cancels_only_its_own_request(archive):
    store = Store(candidate())
    worker = w.SecondOpinionWorker(store, transport=httpx.MockTransport(archive))
    step(worker)
    worker._job._expires = 0
    assert step(worker)["waiting"] == 1
    assert archive.calls == ["POST async", "DELETE opaque"]


@pytest.mark.parametrize("invalid", [dict(ixx="unknown"), dict(isDipole=None), dict(templateFlux="infinity")])
def test_malformed_features_are_not_silently_converted_to_null(archive, invalid):
    archive.points[-1] = point(3, **invalid)
    store = Store(candidate(gaia="null"))
    worker = w.SecondOpinionWorker(store, transport=httpx.MockTransport(archive))
    assert step(worker)["waiting"] == 1 and store.saved[0][1] is None


def test_late_sparse_history_retries_but_complete_older_history_can_score(archive):
    store = Store(candidate(gaia="null", epoch=61005.))
    worker = w.SecondOpinionWorker(store, transport=httpx.MockTransport(archive))
    archive.points = archive.points[:3]
    assert step(worker)["waiting"] == 1
    assert store.saved[0][1] is None and store.saved[0][2]["due"] > 0
    archive.points.append(point(3))
    assert step(worker)["ready"] == 1
    assert store.saved[-1][1]["latest_mjd"] == 61003.


def test_cached_nonmatch_and_new_match_are_mapped_to_correct_ids(archive):
    other = str(int(OID) + 1)
    store = Store(candidate(gaia="null"), candidate(oid=other, ra=15.))
    archive.gaia["data"] = [[123, 15., 5., 12., 1., 1., 1., 2., 1., 17., 0., .02, .01, 1., 300, 900., "RR"]]
    archive.points = [point(i + 10, other) for i in range(4)] + archive.points
    worker = w.SecondOpinionWorker(store, transport=httpx.MockTransport(archive))
    step(worker)
    assert step(worker)["ready"] == 2
    outputs = {oid: result["facts"]["gaia"] for oid, result, _ in store.saved}
    assert outputs[OID] is None and outputs[other]["in_milky_way"]
    categories = {oid: result["category"] for oid, result, _ in store.saved}
    assert outputs[other]["listed_type"] == categories[other] == "RRL" != categories[OID]


def test_a_match_saved_without_the_new_columns_is_looked_up_again(archive):
    archive.gaia["data"] = [[123, 12., 5., 12., 1., 1., 1., 2., 1., 17., 0., .02, .01, 1., 300, 900., "RR"]]
    old = {**{c: 1. for c in w.GAIA_COLUMNS}, "source_id": "123"}  # everything but the variability type
    store = Store(candidate(gaia=json.dumps(old)))
    worker = w.SecondOpinionWorker(store, transport=httpx.MockTransport(archive))
    step(worker)
    archive.points = [point(i) for i in range(4)]
    assert step(worker)["ready"] == 1
    assert archive.calls.count("POST async") == 1
    assert json.loads(store.saved[-1][2]["gaia"])["phot_g_n_obs"] == 300
