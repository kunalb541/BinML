"""Offline history screening and worker-only provenance repair."""
from contextlib import closing
from threading import Event

import httpx
import pytest

from broker import lsst_history as history
from broker.lsst_db import LSSTAlertStore, _compress_json
from pipeline.lsst.features_lsst import NJY_TO_FLUXCAL

OID = "170587112785576147"
LID = "ANT2026example"
TIMES = [61000 + i * 4 for i in range(10)]
SIDS = [str(9007199254740993 + i) for i in range(10)]


def phot():
    return dict(mjd=TIMES.copy(), band=["i"] * 10, detected=[True] * 10,
                flux_fluxcal=[round((i - 5) * NJY_TO_FLUXCAL, 4) for i in range(10)],
                flux_err_fluxcal=[round(NJY_TO_FLUXCAL, 4)] * 10)


def insert(store, oid=OID, lc=None, tag="antares:rubin_all", source="antares"):
    store._exec_write(lambda c: c.execute("""INSERT INTO lsst_alerts(
        dia_object_id,source_broker,fink_tag,fink_main_label,first_mjd,latest_mjd,
        n_dia_sources,lc_blob,top_class_sky,top_prob_sky,top_class_pl,top_prob_pl,
        probs_sky_json,probs_pl_json,superclass_sky_json,conformal_set_sky_json,
        conformal_set_pl_json,updated_at,model_stage,enriched_mjd,enrich_json)
        VALUES (?,?,?,?,?,?,10,?,'RRL',0.95,'RRL',0.8,'{}','{}','{}','[]','[]','old',
                'v9.1',61036,'{"matches":[]}')""",
        (oid, source, tag, "ANTARES:" + LID, TIMES[0], TIMES[-1], _compress_json(lc or phot()))))


@pytest.fixture
def store(tmp_path):
    with closing(LSSTAlertStore(tmp_path / "alerts.db")) as db:
        insert(db)
        yield db


def response(request):
    if request.url.path.endswith("/alerts"):
        rows = [dict(id=f"lsst:{sid}", mjd=t, locus_id=LID, properties=dict(
            ant_survey=4, lsst_diaSource_diaObjectId=int(OID), lsst_diaSource_diaSourceId=int(sid),
            lsst_diaSource_midpointMjdTai=t, lsst_diaSource_band="i",
            lsst_diaSource_psfFlux=i - 5, lsst_diaSource_psfFluxErr=1))
                for i, (t, sid) in enumerate(zip(TIMES, SIDS))]
        return httpx.Response(200, json={"data": rows[::-1], "meta": {"count": len(rows)}})
    assert request.url.path == f"/v2/loci/{LID}"
    loc = dict(id=LID, internal_properties=dict(
        survey={"lsst": {"dia_object_id": [int(OID)]}}, num_alerts=10,
        newest_alert_id="lsst:" + SIDS[-1], newest_alert_observation_time=TIMES[-1]))
    return httpx.Response(200, json={"data": loc})


def run(store, handler=response, stop=None):
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        return history.recover_one(store, client, stop or Event(), budget_s=6)


def test_id_only_repair_and_reopen(store):
    store.set_state("antares_mjd_slice_cursor", {"offset": 39})
    before = store.get_alert(OID)
    assert history.screen_batch(store) == 1
    assert history.summarize(store)["pending"] == 1
    assert run(store) == "recovered"
    assert store.get_lightcurve(OID) == dict(phot(), dia_source_id=SIDS, point_dia_object_id=[OID] * 10)
    after = store.get_alert(OID)
    assert after.pop("updated_at") != before.pop("updated_at")
    assert before == after and store.get_enrich_payload(OID)["matches"] == []
    assert store.get_state("antares_mjd_slice_cursor") == {"offset": 39}
    assert history.screen_batch(store) == 0
    with closing(LSSTAlertStore(store.db_path)) as reopened:
        assert run(reopened, pytest.fail) is None
        s = history.summarize(reopened)
        assert s["recovered"] == s["verified"] == s["eligible"] == s["screened"] == 1
        assert s["pending"] == s["review"] == 0


def test_i_band_screen_excludes_limits_repeats_bad_flux_and_short_spans(store):
    for i, lc in enumerate([
        dict(phot(), detected=[True] * 9 + [False]),
        dict(phot(), band=["i"] * 9 + ["r"]),
        dict(phot(), mjd=TIMES[:9] + [TIMES[8]]),
        dict(phot(), mjd=[61000 + t for t in range(10)]),
        dict(phot(), flux_err_fluxcal=[1] * 9 + [0]),
        dict(phot(), flux_fluxcal=[0] * 9 + [float("nan")]),
    ]):
        insert(store, str(i + 1), lc)
    insert(store, "90", dict(phot(), point_dia_object_id=["90"] * 10, dia_source_id=SIDS))
    insert(store, "91", dict(phot(), point_dia_object_id=["91"] * 10, dia_source_id=["44"] * 10))
    insert(store, "92", source="fink")
    insert(store, "93", tag="in_tns")
    insert(store, "94", dict(phot(), point_dia_object_id=["94"] * 9 + ["88"]))
    assert history.screen_batch(store, limit=2) == 2
    assert history.screen_batch(store) == 10
    s = history.summarize(store)
    assert (s["eligible"], s["verified"], s["review"], s["unsupported"], s["pending"]) == (6, 1, 2, 2, 1)


def test_mismatch_never_overwrites_or_queues_forever(store):
    lc = phot()
    lc["flux_fluxcal"][1] *= -1
    store._exec_write(lambda c: c.execute("UPDATE lsst_alerts SET lc_blob=?", (_compress_json(lc),)))
    history.screen_batch(store)
    assert run(store) == "review"
    assert run(store, pytest.fail) is None
    assert store.get_lightcurve(OID) == lc
    assert history.summarize(store)["review"] == 1


def test_edit_at_same_epoch_while_fetching_and_pruning(store):
    history.screen_batch(store)
    lc = dict(phot(), band=["r"] * 10)

    def change(req):
        if req.url.path.endswith("/alerts"):
            store._exec_write(lambda c: c.execute("UPDATE lsst_alerts SET lc_blob=?", (_compress_json(lc),)))
        return response(req)

    assert run(store, change) == "stale"
    assert store.get_lightcurve(OID) == lc
    assert history.screen_batch(store) == 1
    assert history.summarize(store)["eligible"] == 0
    store._exec_write(lambda c: c.execute("DELETE FROM lsst_alerts"))
    assert history.summarize(store)["screened"] == 0


@pytest.mark.parametrize("reply", [
    httpx.Response(302, headers={"Location": "https://example.invalid/"}),
    httpx.Response(200, headers={"Content-Range": "bytes 0-10/99"}, json={}),
    httpx.Response(200, json={"data": {"id": "wrong"}}),
    httpx.Response(200, headers={"content-length": "99999999"}, json={}),
    httpx.Response(200, json={"errors": ["partial"]}),
])
def test_incomplete_envelopes_defer_without_loss(store, reply):
    history.screen_batch(store)
    assert run(store, lambda request: reply) == "deferred"
    assert history.summarize(store)["deferred"] == 1
    assert run(store, pytest.fail) is None
    assert store.get_lightcurve(OID) == phot()


def test_persistent_rate_limit_and_stop(store, monkeypatch):
    monkeypatch.setattr(history.time, "time", lambda: 10000)
    insert(store, "92")
    history.screen_batch(store)
    stop = Event()
    stop.set()
    assert run(store, pytest.fail, stop) is None
    assert run(store, lambda _: httpx.Response(429, headers={"Retry-After": "3600"})) == "deferred"
    assert store.get_state(history._PAUSE) == 13600
    with closing(LSSTAlertStore(store.db_path)) as reopened:
        assert run(reopened, pytest.fail) is None
        assert history.summarize(reopened)["pending"] == 1


def test_streaming_interruption_stops_between_small_chunks(store):
    history.screen_batch(store)
    stop = Event()

    class Interrupted(httpx.SyncByteStream):
        def __iter__(self):
            stop.set()
            yield b"{"
            pytest.fail("read past the stop signal")

    assert run(store, lambda req: httpx.Response(200, stream=Interrupted()), stop) is None
    assert history.summarize(store)["pending"] == 1


def test_implausible_retry_header_stays_within_sqlite_range(store):
    history.screen_batch(store)
    assert run(store, lambda _: httpx.Response(503, headers={"Retry-After": "9" * 90})) == "deferred"
    assert history.summarize(store)["deferred"] == 1


def test_corrected_epoch_can_be_reviewed_again(store):
    store._exec_write(lambda c: c.execute("UPDATE lsst_alerts SET latest_mjd=61035"))
    history.screen_batch(store)
    assert run(store, pytest.fail) == "review"
    store._exec_write(lambda c: c.execute("UPDATE lsst_alerts SET latest_mjd=61036"))
    assert history.screen_batch(store) == 1
    assert run(store) == "recovered"


def test_idle_audit_reuses_client_and_stops_after_four_checked_histories(store, monkeypatch):
    # Only OID matches the returned locus. Each other ID requires review.
    for oid in ("91", "92", "93", "94"):
        insert(store, oid)
    requests = []

    def handler(req):
        requests.append(req.url.path)
        return response(req)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(history.httpx, "Client", lambda: client)
    history.audit_during_idle(store, Event(), budget_s=30)
    summary = store.get_state(history.SUMMARY)
    assert (summary["recovered"], summary["review"], summary["pending"]) == (1, 3, 1)
    assert client.is_closed and requests == [f"/v2/loci/{LID}", f"/v2/loci/{LID}/alerts"] * 4
    assert store.get_lightcurve("91") == phot()


@pytest.mark.parametrize(("budget", "outcome", "expected"), [
    (30, "recovered", [12, 8]), (9, "review", [9, 5]), (4, "review", []),
    (12, None, [12]), (12, "deferred", [12]), (12, "stale", [12]), (12, "shutdown", [12]),
])
def test_idle_audit_shares_deadline_and_stops_on_interruption(store, monkeypatch, budget, outcome, expected):
    budgets = []
    monkeypatch.setattr(history.time, "monotonic", lambda: 4 * len(budgets))

    def recover(store, client, stop, *, budget_s):
        budgets.append(budget_s)
        if outcome == "shutdown":
            stop.set()
            return "recovered"
        return outcome

    monkeypatch.setattr(history, "recover_one", recover)
    history.audit_during_idle(store, Event(), budget_s=budget)
    assert budgets == expected
    assert store.get_state(history.SUMMARY)["pending"] == 1
