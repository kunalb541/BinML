"""Offline ANTARES v2 single-locus recovery, including the direct endpoint's wire format."""
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from broker.ingest import antares_lsst as ant
from broker.lsst_db import LSSTAlertStore


LID = "ANT2026retry"
OID = "171777777777777777"
MJD = 61381.2
SCORE = dict(
    n_valid_obs=1, top_class="SNIa", top_class_plasticc="SNIa", top_prob=.9, top_prob_plasticc=.9,
    probabilities={"SNIa": .9}, probabilities_plasticc={"SNIa": .9}, superclass_probabilities={},
    conformal_set_95=["SNIa"], conformal_set_size=1, conformal_set_95_plasticc=["SNIa"],
    mahalanobis_norm_score=.5, is_ood_95=False, is_ood_99=False, epistemic_jsd=.01,
    is_class99_anomaly_candidate=False,
)


@pytest.fixture
def run(tmp_path):
    store = LSSTAlertStore(tmp_path / "recovery.db")
    props = dict(num_alerts=1, newest_alert_id="lsst:123", newest_alert_observation_time=MJD,
                 survey={"lsst": {"dia_object_id": [OID], "ss_object_id": []}})
    loc = dict(id=LID, ra=150.0, dec=1.25, internal_properties=props)
    point = dict(ant_survey=4, lsst_diaSource_diaSourceId=123, lsst_diaSource_diaObjectId=int(OID),
                 lsst_diaSource_midpointMjdTai=MJD, lsst_diaSource_band="r",
                 lsst_diaSource_psfFlux=-1234., lsst_diaSource_psfFluxErr=82.)
    row = dict(id="lsst:123", mjd=MJD, properties=point)
    alerts = dict(meta={"count": 1}, data=[row])
    cats = dict(meta={"count": 0}, data=[])
    state = SimpleNamespace(store=store, props=props, loc=loc, point=point, row=row, alerts=alerts,
                            cats=cats, calls=[], stop=threading.Event(), stop_after=None,
                            scorer=SimpleNamespace(is_v2=True, score_one=Mock(return_value=SCORE)))
    state.responses = {"": {"data": loc}, "/alerts": alerts, "/catalog-matches": cats}

    def respond(request):
        suffix = request.url.path.removeprefix(f"/v2/loci/{LID}")
        state.calls.append(suffix)
        if suffix == state.stop_after:
            state.stop.set()
        reply = state.responses[suffix]
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, httpx.Response):
            return reply
        return httpx.Response(200, json=reply)

    state.client = httpx.Client(transport=httpx.MockTransport(respond))
    state.retry = lambda lid=LID: ant.retry_antares_locus(
        store, state.scorer, lid, client=state.client, stop_event=state.stop)
    try:
        yield state
    finally:
        state.client.close()
        store.close()


def test_recovery_reuses_scoring_and_never_refreshes_poll_timestamp(run):
    assert run.retry() == "scored"
    alert = run.store.get_alert(OID)
    assert alert["latest_mjd"] == MJD and alert["fink_main_label"] == f"ANTARES:{LID}"
    assert alert["fink_tag"] == "antares:rubin_all"
    curve = run.store.get_lightcurve(OID)
    assert curve["point_dia_object_id"] == [OID] and curve["flux_fluxcal"][0] < 0
    assert run.store.get_state("last_antares_poll_utc") is None
    assert run.retry() == "unchanged"
    assert run.calls == ["", "/alerts", "/catalog-matches", ""]
    assert run.scorer.score_one.call_count == 1 and not run.client.is_closed


@pytest.mark.parametrize("lid", ["", "..", "a/../b", ".hidden", "ANT?x=1", None])
def test_invalid_locus_avoids_network(run, lid):
    assert run.retry(lid) == "failed"
    assert run.calls == []


@pytest.mark.parametrize("break_payload", [
    lambda r: r.loc.update(id="ANTwrong"),
    lambda r: r.loc.pop("internal_properties"),
    lambda r: r.props.pop("newest_alert_observation_time"),
    lambda r: r.props.update(newest_alert_id="lsst:999"),
    lambda r: r.props.update(num_alerts=2),
    lambda r: r.props["survey"]["lsst"].update(dia_object_id=[OID, "123"]),
    lambda r: r.row.update(locus_id="ANTother"),
    lambda r: r.row.update(mjd=MJD - 1),
    lambda r: r.point.update(lsst_diaSource_diaObjectId=float(OID)),
    lambda r: r.point.update(lsst_diaSource_diaSourceId=456),
    lambda r: r.point.update(lsst_diaSource_psfFluxErr=0),
    lambda r: r.alerts.update(data=[None]),
    lambda r: r.alerts.update(meta={"count": 2}),
    lambda r: r.alerts.update(links={"next": "more"}),
    lambda r: r.cats.update(meta={"count": 1}),
    lambda r: r.cats.update(errors=[{"status": 502}]),
    lambda r: r.responses.update({"/alerts": httpx.Response(206, json=r.alerts)}),
    lambda r: r.responses.update({"/catalog-matches": httpx.Response(502)}),
    lambda r: r.responses.update({"": httpx.ReadTimeout("timeout")}),
])
def test_incomplete_or_mismatched_data_cannot_clear_a_retry(run, break_payload):
    break_payload(run)
    assert run.retry() == "failed"
    assert run.store.count_alerts() == 0 and not run.scorer.score_one.called


def test_duplicate_alerts_cannot_satisfy_expected_count(run):
    run.props["num_alerts"] = run.alerts["meta"]["count"] = 2
    run.alerts["data"].append(run.row)
    assert run.retry() == "failed"
    assert not run.scorer.score_one.called


def test_malformed_point_cannot_disappear_into_an_otherwise_valid_curve(run):
    run.props["num_alerts"] = run.alerts["meta"]["count"] = 2
    other = dict(run.point, lsst_diaSource_diaSourceId=122, lsst_diaSource_midpointMjdTai=MJD - 1)
    other.pop("lsst_diaSource_psfFlux")
    run.alerts["data"].append(dict(id="lsst:122", mjd=MJD - 1, properties=other))
    assert run.retry() == "failed" and not run.scorer.score_one.called
    assert ant.tokenize_antares_v2_lsst_locus(run.loc, run.alerts["data"])["n_valid"] == 1


@pytest.mark.parametrize("solar", [True, False])
def test_non_rubin_and_solar_system_only_are_filtered_before_history(run, solar):
    if solar:
        run.props["survey"]["lsst"].update(dia_object_id=[], ss_object_id=["123"])
    else:
        run.props.update(newest_alert_id="ztf:42", survey={"ztf": {"id": ["42"]}})
    assert run.retry() == "filtered" and run.calls == [""]


def test_all_artifacts_are_filtered(run):
    run.point["lsst_diaSource_glint_trail"] = True
    assert run.retry() == "filtered"
    assert not run.scorer.score_one.called


@pytest.mark.parametrize("by_label", [True, False])
def test_newer_saved_data_by_locus_or_object_skips_history(run, by_label):
    run.store.upsert_alert("older-alias" if by_label else OID, SCORE,
                           dict(latest_mjd=MJD + 1, fink_main_label=f"ANTARES:{LID}" if by_label else ""))
    assert run.retry() == "unchanged" and run.calls == [""]


def test_mixed_survey_locus_uses_latest_usable_rubin_epoch(run):
    run.props.update(num_alerts=2, newest_alert_id="ztf:456", newest_alert_observation_time=MJD + 1)
    run.alerts["meta"]["count"] = 2
    run.alerts["data"].append(dict(id="ztf:456", mjd=MJD + 1, properties={"ant_survey": 2}))
    run.store.upsert_alert(OID, SCORE, dict(latest_mjd=MJD))
    assert run.retry() == "unchanged" and "/alerts" in run.calls
    assert not run.scorer.score_one.called


def test_newer_alert_arriving_during_scoring_wins(run):
    def concurrent_update(_tok):
        run.store.upsert_alert(OID, SCORE, dict(latest_mjd=MJD + 1, ra=211., dec=5.),
                               raw_photometry={"mjd": [MJD + 1]})
        return SCORE

    run.scorer.score_one.side_effect = concurrent_update
    assert run.retry() == "unchanged"
    assert run.store.get_alert(OID)["ra_deg"] == 211.
    assert run.store.get_lightcurve(OID)["mjd"] == [MJD + 1]


def test_stop_between_fetches_or_before_write(run):
    run.stop_after = "/alerts"
    assert run.retry() == "stopped" and run.calls == ["", "/alerts"]
    assert run.retry() == "stopped" and len(run.calls) == 2
    run.stop.clear()
    run.stop_after = None
    run.scorer.score_one.side_effect = lambda _tok: run.stop.set() or SCORE
    assert run.retry() == "stopped" and run.store.count_alerts() == 0


@pytest.mark.parametrize("bad_count", ["snapshot", "response", "invalid"])
def test_audited_page_preserves_retry_id_on_bad_counts(run, monkeypatch, bad_count):
    run.props["num_alerts"] = 2 if bad_count == "snapshot" else 1
    if bad_count != "snapshot":
        run.alerts["meta"]["count"] = 2 if bad_count == "response" else True
    loc = dict(locus_id=LID, properties=run.props)
    monkeypatch.setattr(ant, "fetch_antares_lsst_loci", lambda *a, **kw: [loc])
    monkeypatch.setattr(ant.httpx, "Client", lambda **kw: run.client)
    page = ant.poll_live_antares_lsst(run.store, run.scorer, tags=("rubin_all",), audit_backfill=True)
    assert page["errors"] == 1 and page["scored"] == 0
    assert page["audit"]["failed_locus_ids"] == [LID] and run.calls == ["/alerts"]


def test_ordinary_fetch_keeps_existing_behavior_and_audited_fetch_accepts_complete_page(run):
    alerts, _ = ant.fetch_antares_locus_alerts_and_cats(LID, client=run.client, audit_properties=run.props)
    assert alerts == [run.row]
    run.alerts["meta"]["count"] = 99
    alerts, _ = ant.fetch_antares_locus_alerts_and_cats(LID, client=run.client)
    assert alerts == [run.row]
