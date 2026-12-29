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


FLAT = dict(SCORE, n_valid_obs=0, top_class="Flat", top_class_plasticc="Flat")


def test_an_object_with_only_flagged_points_is_stored_and_its_points_reach_no_model(run):
    run.point["lsst_diaSource_glint_trail"] = True
    run.scorer.score_one.return_value = FLAT
    assert run.retry() == "scored"
    assert run.scorer.score_one.call_args[0][0]["n_valid"] == 0
    alert, curve = run.store.get_alert(OID), run.store.get_lightcurve(OID)
    assert alert["top_class"] == "Flat" and alert["n_valid_obs"] == 0
    assert (alert["latest_mjd"], alert["n_dia_sources"], alert["ra_deg"]) == (MJD, 1, 150.0)
    assert curve["mjd"] == [] and curve["flagged"]["mjd"] == [MJD] and curve["flagged"]["dia_source_id"] == ["123"]
    assert curve["flagged"]["flux_fluxcal"][0] < 0
    assert run.retry() == "unchanged"


def test_the_first_usable_point_replaces_a_flagged_light_curve(run):
    run.point["lsst_diaSource_glint_trail"] = True
    run.scorer.score_one.return_value = FLAT
    assert run.retry() == "scored"
    later = dict(run.point, lsst_diaSource_diaSourceId=124, lsst_diaSource_midpointMjdTai=MJD + 1, lsst_diaSource_glint_trail=False)
    run.alerts["data"].append(dict(id="lsst:124", mjd=MJD + 1, properties=later))
    run.alerts["meta"]["count"] = 2
    run.props.update(num_alerts=2, newest_alert_id="lsst:124", newest_alert_observation_time=MJD + 1)
    run.scorer.score_one.return_value = SCORE
    assert run.retry() == "scored"
    curve = run.store.get_lightcurve(OID)
    assert curve["mjd"] == [MJD + 1] and "flagged" not in curve and run.store.get_alert(OID)["n_valid_obs"] == 1


def test_one_flagged_object_does_not_block_the_others_at_its_position(run):
    other = "171777777777777778"
    run.point.update(lsst_diaSource_ra=150., lsst_diaSource_dec=1.25)
    run.props["survey"]["lsst"]["dia_object_id"].append(other)
    run.props["num_alerts"] = run.alerts["meta"]["count"] = 2
    point = dict(run.point, lsst_diaSource_diaSourceId=122, lsst_diaSource_diaObjectId=int(other),
                 lsst_diaSource_midpointMjdTai=MJD - 1, lsst_diaSource_pixelFlags_saturated=True)
    run.alerts["data"].append(dict(id="lsst:122", mjd=MJD - 1, properties=point))
    run.scorer.score_one.side_effect = lambda tok: SCORE if tok["n_valid"] else FLAT
    assert run.retry() == "scored"
    assert run.store.get_alert(OID)["top_class"] == "SNIa" and run.store.get_alert(other)["top_class"] == "Flat"
    assert run.store.get_lightcurve(other)["flagged"]["mjd"] == [MJD - 1]


@pytest.mark.parametrize("flagged_later", [True, False])
@pytest.mark.parametrize("flagged_first", [True, False])
def test_flagged_points_never_replace_usable_ones_whatever_their_order(run, flagged_first, flagged_later):
    def token(usable):
        point = dict(run.point, lsst_diaSource_diaSourceId=123 if usable else 124, lsst_diaSource_glint_trail=not usable,
                     lsst_diaSource_midpointMjdTai=MJD if usable == flagged_later else MJD + 1)
        row = dict(id=f"lsst:{point['lsst_diaSource_diaSourceId']}", properties=point)
        return ant.tokenize_antares_v2_lsst_locus(dict(run.loc, id=LID if usable else "ANTOTHER"), [row])

    for only_if_newer in (False, True):
        for usable in (not flagged_first, flagged_first):
            tok = token(usable)
            run.store.upsert_alert(OID, SCORE if usable else FLAT, tok["live_meta"], tok["raw_photometry"],
                                   fink_tag="antares:rubin_all", source_broker="antares", only_if_newer=only_if_newer)
        assert run.store.get_alert(OID)["n_valid_obs"] == 1 and run.store.get_lightcurve(OID)["dia_source_id"] == ["123"]
        run.store._exec_write(lambda con: con.execute("DELETE FROM lsst_alerts"))


def test_usable_points_are_fetched_although_later_flagged_ones_are_stored(run):
    point = dict(run.point, lsst_diaSource_diaSourceId=124, lsst_diaSource_glint_trail=True, lsst_diaSource_midpointMjdTai=MJD + 1)
    tok = ant.tokenize_antares_v2_lsst_locus(dict(run.loc, id="ANTOTHER"), [dict(id="lsst:124", properties=point)])
    run.store.upsert_alert(OID, FLAT, tok["live_meta"], tok["raw_photometry"], source_broker="antares")
    assert run.retry() == "scored" and run.store.get_alert(OID)["n_valid_obs"] == 1
    assert run.retry() == "unchanged"


def test_a_stored_flagged_light_curve_does_not_block_a_split(run):
    run.point.update(lsst_diaSource_glint_trail=True, lsst_diaSource_ra=150., lsst_diaSource_dec=1.25)
    run.scorer.score_one.side_effect = lambda tok: SCORE if tok["n_valid"] else FLAT
    assert run.retry() == "scored"
    other = "171777777777777778"
    run.props["survey"]["lsst"]["dia_object_id"].append(other)
    run.props.update(num_alerts=3, newest_alert_id="lsst:125", newest_alert_observation_time=MJD + 2)
    for sid, oid in ((124, OID), (125, other)):
        point = dict(run.point, lsst_diaSource_diaSourceId=sid, lsst_diaSource_diaObjectId=int(oid),
                     lsst_diaSource_midpointMjdTai=MJD + sid - 123, lsst_diaSource_glint_trail=False)
        run.alerts["data"].append(dict(id=f"lsst:{sid}", mjd=MJD + sid - 123, properties=point))
    run.alerts["meta"]["count"] = 3
    assert run.retry() == "scored"
    assert [run.store.get_alert(oid)["n_valid_obs"] for oid in (OID, other)] == [1, 1]


def test_a_flagged_point_without_a_flux_is_kept(run):
    run.point.update(lsst_diaSource_pixelFlags_saturated=True, lsst_diaSource_psfFlux=None)
    run.scorer.score_one.return_value = FLAT
    assert run.retry() == "scored"
    curve = run.store.get_lightcurve(OID)["flagged"]
    assert curve["mjd"] == [MJD] and curve["flux_fluxcal"] == [None] and curve["flux_err_fluxcal"][0] > 0


def test_a_scan_page_waits_if_an_unflagged_point_cannot_be_read(run, monkeypatch):
    broken = dict(id="lsst:124", mjd=MJD, properties=dict(run.point, lsst_diaSource_diaSourceId=124, lsst_diaSource_psfFlux="x"))
    run.point["lsst_diaSource_glint_trail"] = True
    monkeypatch.setattr(ant, "fetch_antares_lsst_loci", lambda *_a, **_k: [dict(locus_id=LID, properties=run.props)])
    monkeypatch.setattr("broker.ingest.sparse_lsst.fetch_sparse_histories", lambda *_a: {})
    monkeypatch.setattr(ant, "fetch_antares_locus_alerts_and_cats", lambda *_a, **_k: ([run.row, broken], []))
    page = ant.poll_live_antares_lsst(run.store, run.scorer, tags=("rubin_all",), audit_backfill=True)
    assert page["audit"]["failed_locus_ids"] == [LID] and run.store.count_alerts() == 0


def test_a_scan_page_stores_an_object_with_only_flagged_points(run, monkeypatch):
    run.point["lsst_diaSource_pixelFlags_offimage"] = True
    run.scorer.score_one.return_value = FLAT
    page = dict(meta={"count": 1}, data=[dict(locus_id=LID, ra=150., dec=1.25, properties=run.props)])
    client = httpx.Client
    monkeypatch.setattr(ant.httpx, "Client", lambda **_: client(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json=page) if request.method == "GET" else httpx.Response(503))))
    monkeypatch.setattr(ant, "fetch_antares_locus_alerts_and_cats", lambda *_a, **_k: ([run.row], []))
    result = ant.poll_live_antares_lsst(run.store, run.scorer, tags=("rubin_all",), audit_backfill=True,
                                        mjd_lo=MJD - 1, mjd_hi=MJD + 1)
    assert (result["scored"], result["errors"], result["audit"]["failed"]) == (1, 0, 0)
    assert run.store.get_alert(OID)["top_class"] == "Flat"


def test_a_flagged_point_without_an_object_id_still_waits_for_another_reading(run):
    run.point.update(lsst_diaSource_glint_trail=True)
    run.point.pop("lsst_diaSource_diaObjectId")
    assert run.retry() == "failed" and run.store.count_alerts() == 0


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
    # The history comes from ANTARES here. tests/test_stream_check.py covers the batches from Fink.
    monkeypatch.setattr("broker.ingest.sparse_lsst.fetch_sparse_histories", lambda *_a: {})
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


OTHER = "171777777777777778"


@pytest.fixture
def mixed(run):
    run.props["survey"]["lsst"]["dia_object_id"] = [OTHER, OID]
    run.props.update(num_alerts=2, newest_alert_id="lsst:124", newest_alert_observation_time=MJD+1)
    run.point.update(lsst_diaObject_ra=150.001, lsst_diaObject_dec=1.24)
    other = dict(run.point, lsst_diaSource_diaObjectId=int(OTHER), lsst_diaSource_diaSourceId=124,
                 lsst_diaSource_midpointMjdTai=MJD+1, lsst_diaObject_ra=150.002,
                 lsst_diaSource_psfFlux=125.)
    run.alerts["data"].append(dict(id="lsst:124", mjd=MJD+1, properties=other))
    run.alerts["meta"]["count"] = 2
    run.other = other
    return run


def legacy(mixed):
    rows = [ant.tokenize_antares_v2_lsst_locus(mixed.loc, [a])["raw_photometry"]
            for a in mixed.alerts["data"]]
    phot = {k: rows[0][k] + rows[1][k] for k in ("mjd", "band", "flux_fluxcal",
                                                 "flux_err_fluxcal", "detected")}
    mixed.store.upsert_alert(OID, SCORE, dict(fink_main_label="ANTARES:"+LID, latest_mjd=MJD+1,
                             first_mjd=MJD, n_dia_sources=2, ra=150., dec=1.25), phot,
                             fink_tag="antares:rubin_all", model_stage="v9.1",
                             enrich_payload=dict(matches=[]))


def test_split_verified_legacy_before_scoring_and_reject_late_enrichment(mixed):
    legacy(mixed)
    before = mixed.store.get_alert(OID)
    assert mixed.retry() == "scored"
    assert mixed.scorer.score_one.call_count == 2
    for oid, sid, ra, when in [(OID, "123", 150.001, MJD), (OTHER, "124", 150.002, MJD+1)]:
        row = mixed.store.get_alert(oid)
        assert row["first_mjd"] == row["latest_mjd"] == when
        assert row["ra_deg"] == ra and row["model_stage"] == "v2.1"
        assert mixed.store.get_enrich_payload(oid) is None
        phot = mixed.store.get_lightcurve(oid)
        assert phot["point_dia_object_id"] == [oid] and phot["dia_source_id"] == [sid]
        assert (phot["flux_fluxcal"][0] < 0) == (oid == OID)
        assert not mixed.store.update_enrichment(oid, score=SCORE, model_stage="v9.1",
                                                 enriched_mjd=MJD+1, expected_alert=before)
    assert not mixed.store.update_enrichment(OID, score=SCORE, model_stage="v9.1", enriched_mjd=MJD+1)
    assert mixed.store.update_enrichment(OID, score=SCORE, model_stage="v9.1", enriched_mjd=MJD)
    assert mixed.retry() == "unchanged" and mixed.scorer.score_one.call_count == 2
    assert mixed.store.get_alert(OID)["model_stage"] == "v9.1"
    assert mixed.store.get_known_antares_loci()[LID] == MJD+1


def test_same_band_and_epoch_across_objects(mixed):
    mixed.props.update(newest_alert_observation_time=MJD)
    mixed.alerts["data"][1]["mjd"] = mixed.other["lsst_diaSource_midpointMjdTai"] = MJD
    assert mixed.retry() == "scored"
    assert mixed.store.get_lightcurve(OID)["dia_source_id"] == ["123"]
    assert mixed.store.get_lightcurve(OTHER)["dia_source_id"] == ["124"]


@pytest.mark.parametrize("problem", ["unknown", "duplicate", "float", "mismatch", "artifact",
                                     "missing", "epoch", "legacy", "score", "transaction"])
def test_split_failure_keeps_old_curve_score_and_checkpoint(mixed, problem):
    legacy(mixed)
    before = mixed.store.get_lightcurve(OID)
    if problem == "unknown":
        mixed.other.update(lsst_diaSource_diaObjectId=99)
    elif problem == "duplicate":
        mixed.alerts["data"][1].update(id="lsst:123")
        mixed.other.update(lsst_diaSource_diaSourceId=123)
    elif problem == "float":
        mixed.other.update(lsst_diaSource_diaObjectId=float(OTHER))
    elif problem == "mismatch":
        mixed.other.update(lsst_diaObject_diaObjectId=int(OID))
    elif problem == "artifact":
        mixed.other.update(lsst_diaSource_glint_trail=True)
    elif problem == "missing":
        mixed.other.pop("lsst_diaSource_diaSourceId")
    elif problem == "epoch":
        mixed.other["lsst_diaSource_midpointMjdTai"] = MJD
    elif problem == "legacy":
        mixed.other["lsst_diaSource_psfFlux"] += 1
    elif problem == "score":
        mixed.scorer.score_one.side_effect = [SCORE, ValueError("unscorable")]
    elif problem == "transaction":
        mixed.store._exec_write(lambda c: c.execute(f"""
            CREATE TRIGGER fail_split BEFORE INSERT ON lsst_alerts
            WHEN NEW.dia_object_id='{OTHER}' BEGIN SELECT RAISE(ABORT, 'interrupt'); END
        """))
    assert mixed.retry() == "failed"
    assert mixed.store.count_alerts() == 1 and mixed.store.get_lightcurve(OID) == before
    assert mixed.store.get_alert(OID)["model_stage"] == "v9.1"
    assert mixed.store.get_state("antares_split:"+LID) is None


def test_independent_newer_history_survives_split(mixed):
    mixed.store.upsert_alert(OID, SCORE, dict(latest_mjd=MJD+2), {"mjd": [MJD+2]}, source_broker="fink")
    assert mixed.retry() == "scored"
    assert mixed.store.get_lightcurve(OID) == {"mjd": [MJD+2]}
    assert mixed.store.get_lightcurve(OTHER)["dia_source_id"] == ["124"]


def test_search_budget_and_mixed_checkpoint(mixed, monkeypatch):
    loc = dict(locus_id=LID, properties=mixed.props)
    singleton = dict(locus_id="ANTother", properties={"newest_alert_id": "lsst:9"})
    def get(request):
        if request.url.path.endswith("/alerts"):
            return httpx.Response(200, json=mixed.alerts)
        return httpx.Response(200, json={"meta":{"count":2}, "data":[singleton, loc]})
    cls = httpx.Client
    monkeypatch.setattr(ant.httpx, "Client", lambda **_: cls(transport=httpx.MockTransport(get)))
    meta = {}
    assert ant.fetch_antares_lsst_loci(object_budget=2, out_meta=meta) == [singleton]
    assert meta["next_offset"] == 1 and not meta["reached_end"]
    # A known label alone must not hide missing secondary IDs.
    legacy(mixed)
    mixed.store.upsert_alert("ANTother", SCORE, dict(fink_main_label="ANTARES:ANTother"))
    def page():
        return ant.poll_live_antares_lsst(mixed.store, mixed.scorer, tags=("rubin_all",),
                                           audit_backfill=True, max_total=2)
    first = page()
    assert first["scored"] == 2 and first["audit"]["extra_objects"] == 1
    assert first["audit"]["duplicates"] == 1 and first["next_offset"] == 2
    second = page()
    assert second["scored"] == 0 and second["audit"]["duplicates"] == 2
    assert mixed.scorer.score_one.call_count == 2


def test_interactive_lookup_requires_explicit_object(mixed, monkeypatch, tmp_path):
    import asyncio
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from broker import lsst_api

    monkeypatch.setattr(lsst_api, "OnnxLSSTEnsembleScorer", lambda *a, **k: mixed.scorer)
    monkeypatch.setattr(lsst_api, "fetch_antares_locus_bundle", lambda lid: (
        mixed.loc, mixed.alerts["data"], []))
    router, _, store = lsst_api.build_lsst_router(
        db_path=tmp_path/"api.db", bundle_dir=tmp_path,
        require_admin=lambda _: None, compute_sem_getter=lambda: asyncio.Semaphore(1))
    app = FastAPI()
    app.include_router(router)
    try:
        with TestClient(app) as client:
            url = "/api/v1/lsst/classify/antares-live/" + LID
            assert client.post(url).json() == {"antares_locus_id": LID, "dia_object_ids": [OID, OTHER]}
            assert client.post(url+"?dia_object_id=1234").status_code == 404
            assert client.post(url+"?save=true").status_code == 422
            assert not mixed.scorer.score_one.called
            result = client.post(url+"?dia_object_id="+OTHER).json()
            assert result["dia_object_id"] == OTHER and result["photometry"]["dia_source_id"] == ["124"]
            assert store.count_alerts() == 0
    finally:
        store.close()


@pytest.fixture
def crossing(run):
    """A genuine stationary source and an unrelated moving body share a locus."""
    run.props["survey"]["lsst"]["ss_object_id"] = ["21000000000000001"]
    run.props.update(num_alerts=2, newest_alert_id="lsst:125", newest_alert_observation_time=MJD+1)
    run.point.update(lsst_diaObject_ra=150.001, lsst_diaObject_dec=1.249)
    run.moving = dict(run.point, lsst_diaSource_diaObjectId=0, lsst_diaSource_diaSourceId=125,
                      lsst_diaSource_ssObjectId=21000000000000001,
                      lsst_ssSource_ssObjectId=21000000000000001, lsst_ssSource_diaSourceId=125,
                      lsst_diaSource_midpointMjdTai=MJD+1, lsst_diaSource_psfFlux=1e8)
    run.alerts["meta"]["count"] = 2
    run.alerts["data"].append(dict(id="lsst:125", mjd=MJD+1, properties=run.moving))
    return run


def test_solar_crossing_does_not_set_object_epoch_or_flux(crossing):
    r = crossing
    direct = ant.tokenize_antares_v2_lsst_locus(r.loc, r.alerts["data"])
    search = ant.tokenize_antares_v2_lsst_locus(dict(locus_id=LID, properties=r.props), r.alerts["data"])
    assert direct["raw_photometry"] == search["raw_photometry"]
    assert r.retry() == "scored"
    phot = r.store.get_lightcurve(OID)
    assert r.store.get_alert(OID)["ra_deg"] == 150.001
    assert search["live_meta"]["dec"] == 1.249
    assert phot == direct["raw_photometry"]
    assert phot["dia_source_id"] == ["123"] and phot["flux_fluxcal"][0] < 0
    assert r.store.get_alert(OID)["latest_mjd"] == MJD
    assert r.retry() == "unchanged"
    assert r.scorer.score_one.call_count == 1


@pytest.mark.parametrize("change", [
    {"lsst_diaSource_diaObjectId": False},
    {"lsst_diaSource_diaObjectId": int(OID)},
    {"lsst_diaObject_diaObjectId": int(OID)},
    {"lsst_diaSource_diaSourceId": 124},
    {"lsst_ssSource_diaSourceId": 123},
    {"lsst_diaSource_ssObjectId": 0},
    {"lsst_ssSource_ssObjectId": None},
    {"lsst_diaSource_ssObjectId": 123, "lsst_ssSource_ssObjectId": 123},
    {"lsst_diaSource_midpointMjdTai": MJD},
])
def test_unverified_solar_crossing_leaves_history_unresolved(crossing, change):
    crossing.moving.update(change)
    assert crossing.retry() == "failed"
    with pytest.raises(ValueError):
        ant.tokenize_antares_v2_lsst_locus(crossing.loc, crossing.alerts["data"])
    assert crossing.store.count_alerts() == 0 and not crossing.scorer.score_one.called


def test_solar_crossing_cannot_replace_missing_stationary_history(crossing):
    crossing.props["num_alerts"] = crossing.alerts["meta"]["count"] = 1
    crossing.alerts["data"].pop(0)
    assert crossing.retry() == "failed"
    assert not crossing.scorer.score_one.called


@pytest.mark.parametrize("issue", ["missing", "invalid_owner", "no_time", "no_sid"])
def test_solar_snapshot_requires_complete_ownership(crossing, issue):
    if issue == "missing":
        crossing.props["survey"]["lsst"]["ss_object_id"].append("12")
    elif issue == "invalid_owner":
        crossing.point["lsst_diaSource_ssObjectId"] = 123.0
    elif issue == "no_time":
        del crossing.point["lsst_diaSource_midpointMjdTai"]
    else:
        del crossing.point["lsst_diaSource_diaSourceId"]
    assert crossing.retry() == "failed"
    assert not crossing.scorer.score_one.called


def test_newer_moving_source_never_retriggers_stationary_score(crossing, monkeypatch):
    loc = dict(locus_id=LID, properties=crossing.props)
    def get(request):
        if request.url.path.endswith("/alerts"):
            return httpx.Response(200, json=crossing.alerts)
        return httpx.Response(200, json={"meta": {"count": 1}, "data": [loc]})
    cls = httpx.Client
    monkeypatch.setattr(ant.httpx, "Client", lambda **_: cls(transport=httpx.MockTransport(get)))
    def page():
        return ant.poll_live_antares_lsst(crossing.store, crossing.scorer, tags=("rubin_all",),
                                         audit_backfill=True, max_total=2, skip_existing=True)
    crossing.row["locus_id"] = "ANTwrong"
    assert page()["audit"]["failed"] == 1
    crossing.row["locus_id"] = LID
    assert page()["scored"] == 1
    assert page()["audit"]["duplicates"] == 1
    assert crossing.scorer.score_one.call_count == 1
