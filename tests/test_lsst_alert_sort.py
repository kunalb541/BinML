"""Rubin list and CSV sorting use history counts separately from model inputs."""
import asyncio
import csv

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from broker.lsst_api import build_lsst_router


PATH = "/api/v1/lsst/alerts"


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("rubin-sort")
    router, _, store = build_lsst_router(
        db_path=root / "alerts.db", bundle_dir=root,
        require_admin=lambda _: None, compute_sem_getter=lambda: asyncio.Semaphore(2),
    )
    app = FastAPI()
    app.include_router(router)
    # Exact ties arrive in reverse ID order. The newest object in the cone
    # has many forced points but very few detections.
    for oid, detections, forced, mjd, ra in [
        ("103", 900, 0, 61235, 10),
        ("102", 900, 0, 61235, 10),
        ("101", 900, 0, 61234, 10),
        ("104", 1800, 0, 61233, 10),
        ("105", 4, 1900, 61236, 10),
        ("106", 1900, 0, 61232, 20),
        ("107", 12, 0, 61237, 20),
    ]:
        score = dict(
            n_valid_obs=min(384, detections + forced), top_class="AGN", top_class_plasticc="AGN",
            top_prob=.9, top_prob_plasticc=.9, probabilities={"AGN": .9},
            probabilities_plasticc={"AGN": .9}, superclass_probabilities={},
            conformal_set_95=["AGN"], conformal_set_size=1, conformal_set_95_plasticc=["AGN"],
            mahalanobis_norm_score=.5, is_ood_95=False, is_ood_99=False,
            epistemic_jsd=.01, is_class99_anomaly_candidate=False,
        )
        meta = dict(ra=ra, dec=0, latest_mjd=mjd, n_dia_sources=detections, n_forced_sources=forced)
        store.upsert_alert(oid, score, meta, fink_tag="near" if ra == 10 else "far")
    with TestClient(app) as session:
        yield session
    store.close()


def test_alert_count_differs_from_base_sequence_and_excludes_forced(client):
    rows = client.get(PATH, params={"sort": "n_alerts"}).json()["alerts"]
    assert [r["n_dia_sources"] for r in rows] == [1900, 1800, 900, 900, 900, 12, 4]
    assert rows[-1]["n_forced_sources"] == 1900
    assert rows[0]["n_valid_obs"] == rows[-1]["n_valid_obs"] == 384
    assert client.get(PATH).json()["alerts"][0]["dia_object_id"] == "107"
    assert client.get(PATH, params={"sort": "n_obs"}).json()["alerts"][0]["dia_object_id"] == "105"


@pytest.mark.parametrize("filters", [{"tag": "near"}, {"ra": 10, "dec": 0, "radius": .1}])
def test_alert_sort_filtered_pages_match_csv_across_ties(client, filters):
    expected = ["104", "102", "103", "101", "105"]
    for offset in (0, 2, 4, 6):
        params = dict(filters, sort="n_alerts", limit=2, offset=offset)
        page = client.get(PATH, params=params).json()
        ids = expected[offset:offset + 2]
        assert page["total"] == 5 and page["count"] == len(ids)
        assert [r["dia_object_id"] for r in page["alerts"]] == ids
        export = client.get(PATH + ".csv", params=params)
        assert export.status_code == 200
        rows = list(csv.DictReader(line for line in export.text.splitlines() if not line.startswith("#")))
        assert [r["dia_object_id"] for r in rows] == ids
        assert [int(r["n_dia_sources"]) for r in rows] == [r["n_dia_sources"] for r in page["alerts"]]


@pytest.mark.parametrize("path", [PATH, PATH + ".csv"])
def test_alert_sort_validation(client, path):
    for params in ({"limit": 0}, {"limit": 501}, {"offset": -1}, {"sort": "n_alerts_desc"}):
        assert client.get(path, params={"sort": "n_alerts", **params}).status_code == 422
