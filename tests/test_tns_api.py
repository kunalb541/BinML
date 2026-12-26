"""Offline checks for the public, read-only TNS routes on the Rubin broker."""
import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from broker import lsst_api


BASE = "/api/v1/lsst"
OID = "313976545432567829"
# The stored row has zero valid observations. A positional TNS match must
# never supply a missing model domain or turn on the prior review flag.
DEFERRED = {"sky": None, "balanced": None, "prior_flip": False, "nearby": []}
CANDIDATE = {
    "dia_object_id": OID, "name_prefix": "AT", "name": "2026example", "type": None,
    "candidate_count": 1, "ambiguous": False, "separation_arcsec": 0.24,
    "first_detection_utc": "2026-12-20T12:00:00Z", "time_received": "2026-12-22T18:00:00Z",
    "days_before_report": 2.25, "broker_before_report": False,
}


@pytest.fixture
def api(tmp_path, monkeypatch):
    router, _, store = lsst_api.build_lsst_router(
        db_path=tmp_path / "alerts.db", bundle_dir=tmp_path,
        require_admin=lambda _: pytest.fail("public lookup required authentication"),
        compute_sem_getter=lambda: asyncio.Semaphore(1),
    )
    app = FastAPI()
    app.include_router(router)
    store._exec_write(lambda con: con.execute("""
        INSERT INTO lsst_alerts (
            dia_object_id, ra_deg, dec_deg, latest_mjd, tns_name, tns_type,
            top_class_sky, top_prob_sky, top_class_pl, top_prob_pl, probs_sky_json,
            probs_pl_json, superclass_sky_json, conformal_set_sky_json,
            conformal_set_pl_json, updated_at
        ) VALUES (?, 120.0, -25.0, 61396.5, 'SN upstream', 'SN Ia', 'SNIa', .9,
                  'SNIa', .8, '{}', '{}', '{}', '["SNIa"]', '[]', '2026-12-24T10:00:00Z')
    """, (OID,)))
    # Any attempt to persist a positional association in the alert store is a bug.
    monkeypatch.setattr(store, "_connect_rw", lambda: pytest.fail("GET tried to write an alert"))
    status = Mock(return_value=dict(state="ready", candidates=[CANDIDATE], earlier=1,
                                    broker_earlier=0, matched=1, checked=1, ambiguous=0))
    match = Mock(return_value=CANDIDATE)
    monkeypatch.setattr(lsst_api.tns_catalog, "catalog_status", status)
    monkeypatch.setattr(lsst_api.tns_catalog, "local_match", match)
    try:
        with TestClient(app, base_url="http://testserver" + BASE + "/") as client:
            yield SimpleNamespace(client=client, store=store, status=status, match=match)
    finally:
        store.close()


def test_status_keeps_local_candidates_separate_from_upstream_tns(api):
    response = api.client.get("status")
    assert response.status_code == 200
    data = response.json()
    assert data["alerts"]["tns_catalog"] == api.status.return_value
    assert data["alerts"]["tns_crossmatched"] == 1
    assert data["prospective_tns"]["recent"][0]["tns_name"] == "SN upstream"
    api.status.assert_called_once_with(api.store.db_path)
    api.match.assert_not_called()


def test_alert_preserves_upstream_label_and_score_with_local_match(api):
    before = api.store.get_alert(OID)
    response = api.client.get(f"alerts/{OID}")
    assert response.status_code == 200
    assert response.json() == {**before, "domain_evidence": DEFERRED, "tns_local": CANDIDATE}
    api.match.assert_called_once()
    path, alert = api.match.call_args.args
    assert path == api.store.db_path
    assert alert["dia_object_id"] == OID
    assert (alert["ra_deg"], alert["dec_deg"]) == (120.0, -25.0)
    assert api.store.get_alert(OID) == before
    api.status.assert_not_called()


def test_missing_alert_and_list_skip_per_object_lookup(api):
    assert api.client.get("alerts/999999999999999999").status_code == 404
    assert api.client.get("alerts", params={"tns_only": "true"}).json()["alerts"] == [api.store.get_alert(OID)]
    api.match.assert_not_called()


@pytest.mark.parametrize("state", ["disabled", "unavailable"])
def test_missing_catalog_leaves_ordinary_alerts_available(api, state):
    api.status.return_value = {"state": state, "candidates": []}
    api.match.return_value = None
    assert api.client.get("status").json()["alerts"]["tns_catalog"] == api.status.return_value
    assert api.client.get("tns/candidates").json() == api.status.return_value
    assert api.client.get(f"alerts/{OID}").json() == {
        **api.store.get_alert(OID), "domain_evidence": DEFERRED, "tns_local": None,
    }


def test_candidate_pages_forward_defaults_and_bounds(api):
    for params, limit, offset in [({}, 10, 0), ({"limit": 1, "offset": 19}, 1, 19),
                                  ({"limit": 100, "offset": 250000}, 100, 250000)]:
        api.status.reset_mock()
        response = api.client.get("tns/candidates", params=params)
        assert response.status_code == 200 and response.json() == api.status.return_value
        api.status.assert_called_once_with(api.store.db_path, limit=limit, offset=offset)
    api.match.assert_not_called()


def test_invalid_pages_do_not_query_the_catalog(api):
    for params in [{"limit": 0}, {"limit": 101}, {"limit": "bad"}, {"offset": -1}, {"offset": 250001}]:
        assert api.client.get("tns/candidates", params=params).status_code == 422
    api.status.assert_not_called()
