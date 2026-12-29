"""The Rubin dashboard changes display classes, never the underlying model scores."""
import asyncio
import csv
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from broker import lsst_api


URL = "/api/v1/lsst/alerts"


@pytest.fixture
def dashboard(tmp_path, monkeypatch):
    monkeypatch.setattr(lsst_api, "resolve_default_lsst_bundle_dir", lambda: None)
    router, _, store = lsst_api.build_lsst_router(
        db_path=tmp_path / "alerts.db", bundle_dir=None, require_admin=lambda _: None,
        compute_sem_getter=lambda: asyncio.Semaphore(1),
    )
    app = FastAPI()
    app.include_router(router)
    # The first two predictions are sparse. The last two exercise a stored
    # Flat class with enough measurements to pass the dashboard threshold.
    for oid, n, sky, sky_p, alt, alt_p, ood in (
        ("101", 2, "RRL", .99, "SNIa", .96, True),
        ("102", 3, "SNII", .98, "EB", .97, True),
        ("103", 4, "EB", .75, "SNIa", .83, True),
        ("104", 5, "SNII", .81, "Dwarf-Nova", .71, False),
        ("105", 6, "Flat", .95, "AGN", .72, True),
        ("106", 7, "Flat", .97, "Flat", .91, True),
    ):
        score = dict(
            n_valid_obs=n, top_class=sky, top_prob=sky_p, probabilities={sky: sky_p},
            top_class_plasticc=alt, top_prob_plasticc=alt_p, probabilities_plasticc={alt: alt_p},
            conformal_set_95=[sky], conformal_set_size=1, conformal_set_95_plasticc=[alt],
            superclass_probabilities={}, epistemic_jsd=0, mahalanobis_norm_score=1.3,
            is_ood_95=ood, is_ood_99=ood, is_class99_anomaly_candidate=ood,
        )
        store.upsert_alert(oid, score, dict(ra=10., dec=-15., latest_mjd=61400. + n,
                                           n_dia_sources=2, n_forced_sources=n - 2))
    try:
        with TestClient(app) as client:
            yield client, store
    finally:
        store.close()


@pytest.mark.parametrize("prior", ["sky", "plasticc", "balanced"])
def test_filters_counts_and_prior(dashboard, prior):
    client, store = dashboard
    sky = prior == "sky"
    expected = {
        "galactic_count": ["103"] if sky else ["104"],
        "extragalactic_count": ["104"] if sky else ["103", "105"],
        "class99_ood_candidates": ["103"] if sky else ["103", "105"],
        "flat_count": ["101", "102", "105", "106"] if sky else ["101", "102", "106"],
    }
    summary = store.summary_stats()
    assert summary["total_objects"] == 6
    assert summary["galactic_count"] == 2 and summary["class99_ood_candidates"] == 5
    assert client.get("/api/v1/lsst/status").json()["alerts"]["dashboard_counts"] == summary["dashboard_counts"]
    counts = summary["dashboard_counts"]["sky" if sky else "plasticc"]
    assert counts == {key: len(ids) for key, ids in expected.items()}
    for filters, ids in [
        ({"domain": "galactic"}, expected["galactic_count"]),
        ({"domain": "extragalactic"}, expected["extragalactic_count"]),
        ({"ood_only": True}, expected["class99_ood_candidates"]),
        ({"top_class": "Flat"}, expected["flat_count"]),
        ({"top_class": "SNII"}, ["104"] if sky else []),
        ({"sn_only": True}, ["104"] if sky else ["103"]),
        ({"min_prob": .8}, ["104"] if sky else ["103"]),
        ({"min_prob": 0}, ["103", "104"] if sky else ["103", "104", "105"]),
        ({"top_class": "Flat", "ood_only": True}, []),
    ]:
        params = dict(prior_mode=prior, dashboard=True, **filters)
        response = client.get(URL, params=params).json()
        assert response["total"] == response["count"] == len(ids)
        assert sorted(item["dia_object_id"] for item in response["alerts"]) == ids


@pytest.mark.parametrize("prior,ordered", [("sky", ["104", "103"]), ("balanced", ["103", "105", "104"])])
def test_display_order_pagination_and_csv(dashboard, prior, ordered):
    client, store = dashboard
    params = dict(prior_mode=prior, sort="top_prob")
    original = client.get(URL, params=params).json()["alerts"]
    assert all("display_class" not in item for item in original)
    assert original[0]["dia_object_id"] == ("101" if prior == "sky" else "102")
    params["dashboard"] = True
    rows = client.get(URL, params=params).json()["alerts"]
    assert [r["dia_object_id"] for r in rows[:len(ordered)]] == ordered
    assert all(r["display_class"] == "Flat" for r in rows[len(ordered):])
    for row in rows:
        raw = next(r for r in original if r["dia_object_id"] == row["dia_object_id"])
        selected = raw["top_class" if prior == "sky" else "top_class_plasticc"]
        assert row == dict(raw, display_class="Flat" if raw["n_valid_obs"] <= 3 else selected)
    page = client.get(URL, params=dict(params, limit=1, offset=1)).json()
    assert page["total"] == 6 and page["alerts"] == rows[1:2]
    cone = client.get(URL, params=dict(params, ra=10, dec=-15, radius=.1, top_class="Flat")).json()
    assert cone["total"] == 6 - len(ordered)
    assert cone["alerts"] == [dict(row, sep_arcsec=0.) for row in rows[len(ordered):]]
    exported = client.get(URL + ".csv", params=params).text.splitlines()
    parsed = list(csv.DictReader(exported[1:]))
    for key in ("dia_object_id", "n_valid_obs", "display_class", "top_prob", "top_prob_plasticc"):
        assert [r[key] for r in parsed] == [str(r[key]) for r in rows]
    assert "display_class" not in client.get(URL + ".csv").text.splitlines()[1]
    assert store.get_alert("101")["top_class"] == "RRL"
    assert client.get(URL, params={"dashboard": False, "top_class": "Flat"}).json()["total"] == 2


def test_dashboard_withholds_stale_and_sparse_predictions_from_feed_and_filters(dashboard):
    client, store = dashboard
    store._exec_write(lambda c: c.execute(
        "UPDATE lsst_alerts SET enriched_mjd=latest_mjd-1, model_stage='v9.1' WHERE dia_object_id IN ('101','103')"
    ))
    items = client.get(URL, params={"dashboard": True}).json()["alerts"]
    labels = {row["dia_object_id"]: row["display_class"] for row in items}
    assert labels["101"] == "Flat"
    assert labels["103"] == "Earlier score"
    for filters in ({"top_class": "EB"}, {"ood_only": True}, {"domain": "galactic"}):
        assert client.get(URL, params={"dashboard": True, **filters}).json()["total"] == 0
    assert store.summary_stats()["dashboard_counts"]["sky"]["galactic_count"] == 0
    assert client.get(URL, params={"dashboard": True, "min_prob": .5}).json()["total"] == 1
    feed = client.get("/api/v1/lsst/feeds/alerts.atom", params={"dashboard": True}).text
    assert "[Flat] LSST 101" in feed and "[Earlier score] LSST 103" in feed
    assert "RRL" not in feed and "EB 75.0%" not in feed
    assert "SNII 81.0%" in feed


def test_status_and_atom_use_complete_prediction_sets(dashboard):
    client, store = dashboard
    store._exec_write(lambda c: c.execute("""
        UPDATE lsst_alerts SET tns_type='SN II', tns_name='SN 2026' || dia_object_id,
        conformal_set_sky_json='["SNIa","EB","Dwarf-Nova","TDE","AGN","SNII"]',
        top_prob_sky=1.0 WHERE dia_object_id IN ('101','104')
    """))
    data = client.get("/api/v1/lsst/status").json()["prospective_tns"]
    assert data["n_classified_tns"] == 2
    assert data["named_agreement"]["excluded"] == {"deferred": 1}
    assert data["named_agreement"]["overall"] == dict(
        evaluated=1, top_match=1, in_prediction_set=1, always_Ia_match=0)
    url = "/api/v1/lsst/feeds/alerts.atom"
    feed = client.get(url, params={"dashboard": True, "top_class": "SNII"}).text
    assert "AGN, SNII}" in feed and "&gt;99.9%" in feed and "100.0%" not in feed
    store._exec_write(lambda c: c.execute("""UPDATE lsst_alerts SET
        conformal_set_sky_json='["SNII"]' WHERE dia_object_id='103'"""))
    assert "Top class outside the set" in client.get(url, params={"dashboard": True}).text


def test_prior_flip_filter_across_endpoints(dashboard):
    client, store = dashboard
    params = dict(prior_flip=True, dashboard=True)
    for mode, ids in [("sky", ["103"]), ("balanced", ["104"])]:
        out = client.get(URL, params=dict(params, prior_mode=mode, domain="galactic")).json()
        assert [item["dia_object_id"] for item in out["alerts"]] == ids
    page = client.get(URL, params=dict(params, limit=1, offset=1)).json()
    assert page["total"] == 2 and page["alerts"][0]["dia_object_id"] == "103"
    assert client.get(URL, params={"prior_flip": True}).json()["total"] == 2
    assert client.get(URL, params=dict(params, search="105")).json()["count"] == 0
    exported = client.get(URL + ".csv", params=params).text.splitlines()
    csv_rows = list(csv.DictReader(exported[1:]))
    assert len(csv_rows) == 2 and all(r["prior_flip"] == "True" for r in csv_rows)
    assert all(not r["galactic_score"] for r in csv_rows)  # incomplete fixture vectors
    atom = client.get("/api/v1/lsst/feeds/alerts.atom", params=params).text
    assert atom.count("<entry>") == 2 and "Domain changes with prior" in atom
    assert client.get(URL + "/103").json()["domain_evidence"]["prior_flip"]
    store._exec_write(lambda c: c.execute("UPDATE lsst_alerts SET enriched_mjd=latest_mjd-1"))
    assert client.get(URL, params=params).json()["total"] == 0
    assert not client.get(URL + "/103").json()["domain_evidence"]["prior_flip"]


def test_skymap_uses_valid_positions_and_public_scores(dashboard, monkeypatch):
    client, store = dashboard
    url = "/api/v1/lsst/skymap"
    oid = "313963405651214357"
    store._exec_write(lambda c: c.executescript(f"""
        UPDATE lsst_alerts SET ra_deg=NULL WHERE dia_object_id='101';
        UPDATE lsst_alerts SET dec_deg=91 WHERE dia_object_id='106';
        UPDATE lsst_alerts SET enriched_mjd=latest_mjd-1 WHERE dia_object_id='103';
        UPDATE lsst_alerts SET dia_object_id='{oid}', ra_deg=0, dec_deg=0,
            tns_name='AT test' WHERE dia_object_id='104';
    """))
    result = client.get(url)
    assert result.status_code == 200 and "max-age=" in result.headers["cache-control"]
    rows = result.json()["points"]
    assert [p["id"] for p in rows] == ["105", oid, "103", "102"]
    assert [(p["label"], p["score"]) for p in rows] == [
        ("Flat", None), ("SNII", .81), ("Earlier score", None), ("Flat", None)]
    assert rows[1] == dict(id=oid, ra=0., dec=0., label="SNII", score=.81, tns="AT test")
    alt = client.get(url, params={"prior_mode": "balanced"}).json()
    assert [(p["label"], p["score"]) for p in alt["points"]][:2] == [("AGN", .72), ("Dwarf-Nova", .71)]
    monkeypatch.setattr(store, "sky_points", lambda *_: pytest.fail("Repeated database read"))
    assert client.get(url, params={"prior_mode": "plasticc"}).json() == alt
    assert client.get(url).content == result.content
    assert client.get(url, params={"prior_mode": "other"}).status_code == 422


@pytest.mark.parametrize("params", [
    {"sort": "n_alerts"}, {"sort": "top_prob", "prior_mode": "balanced"},
    {"sort": "ood", "ra": 10, "dec": -15, "radius": .1}, {"domain": "galactic"},
])
def test_compact_rubin_rows_match_full_rows(dashboard, params):
    client, _ = dashboard
    params.update(dashboard=True)
    full = client.get(URL, params=params).json()
    short = client.get(URL, params=dict(params, compact=True)).json()
    assert full["total"] == short["total"] > 0
    assert len(full["alerts"]) == len(short["alerts"])
    for row, visible in zip(full["alerts"], short["alerts"]):
        assert {"dia_object_id", "top_class", "top_prob", "top_class_plasticc", "top_prob_plasticc",
                "n_valid_obs", "n_dia_sources", "display_class", "latest_mjd", "enriched_mjd",
                "tns_name", "tns_type", "simbad_otype", "vsx_type", "fink_tag"} <= visible.keys()
        assert ("sep_arcsec" in row) == ("sep_arcsec" in visible)
        assert "probabilities" not in visible
        assert visible == {key: row[key] for key in visible}


def test_lightcurve_summary_keeps_validation_and_original_response(dashboard, monkeypatch):
    client, store = dashboard
    path = URL + "/103/lightcurve"
    monkeypatch.setattr(store, "get_lightcurve", lambda oid: {"mjd": [61000.]})
    assert client.get(path).json() == {"dia_object_id": "103", "photometry": {"mjd": [61000.]}}
    assert client.get(path + "?summary=true").json() == {"dia_object_id": "103"}
    monkeypatch.setattr(store, "get_lightcurve", lambda oid: None)
    assert client.get(path + "?summary=true").status_code == 404

    def corrupt(oid):
        raise ValueError("invalid stored curve")

    monkeypatch.setattr(store, "get_lightcurve", corrupt)
    assert client.get(path + "?summary=true").status_code == 500


def test_visits_share_a_slow_count_but_a_quick_one_stays_live(dashboard, monkeypatch):
    client, store = dashboard
    count, calls = store._summary_stats, []
    status = lambda: client.get("/api/v1/lsst/status").json()["alerts"]

    def counted(wait):
        calls.append(wait)
        time.sleep(wait)
        return count()

    monkeypatch.setattr(store, "_summary_stats", lambda: counted(0))
    assert status() == status() and len(calls) == 2
    monkeypatch.setattr(store, "_summary_stats", lambda: counted(.55))
    first = status()
    assert first["total_objects"] == 6 and first["backfill_audit"]["stream_check"]["nights"] == []
    assert status() == first and len(calls) == 3
