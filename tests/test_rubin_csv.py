"""The dashboard's own exported light curve must work as native Rubin input."""
import asyncio
import csv
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from broker import lsst_api


@pytest.fixture
def photometry(tmp_path, monkeypatch):
    scorer = SimpleNamespace(is_v2=True, score_one=lambda tok: {"n_valid_obs": tok["n_valid"]})
    monkeypatch.setattr(lsst_api, "OnnxLSSTEnsembleScorer", lambda *a, **kw: scorer)
    router, _, store = lsst_api.build_lsst_router(
        db_path=tmp_path / "alerts.db", bundle_dir=tmp_path, require_admin=lambda _: None,
        compute_sem_getter=lambda: asyncio.Semaphore(1),
    )
    app = FastAPI()
    app.include_router(router)
    curve = {
        "mjd": [61000., 61001.123456789, 61002., 61003., 61004., 62000.],
        "band": list("ugrizy"), "flux_fluxcal": [-24.123456, 3., 18., -1., 0., 2.],
        "flux_err_fluxcal": [2., 1., 1., .4, .000034, .1],
        "detected": [True, False, True, False, False, False],
    }
    score = dict(
        n_valid_obs=6, top_class="RRL", top_prob=.95, probabilities={"RRL": .95},
        top_class_plasticc="EB", top_prob_plasticc=.93, probabilities_plasticc={"EB": .93},
        conformal_set_95=["RRL"], conformal_set_size=1, conformal_set_95_plasticc=["EB"],
        superclass_probabilities={}, epistemic_jsd=0, mahalanobis_norm_score=1,
        is_ood_95=False, is_ood_99=False, is_class99_anomaly_candidate=False,
    )
    store.upsert_alert("101", score, dict(ra=42., dec=0., latest_mjd=62000.), curve)
    try:
        with TestClient(app) as client:
            yield client, store, curve
    finally:
        store.close()


URL = "/api/v1/lsst/alerts/101/photometry.csv"


def test_native_csv_round_trip_preserves_signs_flags_times_and_bands(photometry):
    client, _, curve = photometry
    text = client.get(URL).text
    assert "Class=RRL (0.95)" in text.splitlines()[0]
    rows = list(csv.DictReader(text.splitlines()[1:]))
    assert rows[0]["utc"] == "2025-11-20T23:59:23Z"
    assert rows[-1]["utc"] == ""  # UTC offset outside verified range
    assert rows[0]["ab_mag"] == "" and rows[2]["ab_mag"]
    assert [float(r["mjd"]) for r in rows] == curve["mjd"]
    parsed = lsst_api._parse_lsst_csv(text)
    assert parsed["flux"].tolist() == curve["flux_fluxcal"]
    assert parsed["flux_err"].tolist() == curve["flux_err_fluxcal"]
    result = client.post("/api/v1/lsst/classify/upload", json={"text": text}).json()
    assert result["n_valid_obs"] == 6
    assert result["photometry"] == curve


@pytest.mark.parametrize("n,stale,label", [(3, False, "Flat"), (3, True, "Flat"), (6, True, "Earlier score")])
def test_deferred_scores_are_hidden_in_lc_csv(photometry, n, stale, label):
    client, store, _ = photometry
    store._exec_write(lambda con: con.execute(
        "UPDATE lsst_alerts SET n_valid_obs=?, enriched_mjd=latest_mjd-?", (n, int(stale))))
    line = client.get(URL).text.splitlines()[0]
    assert line.endswith("Class=" + label)
    assert "RRL" not in line and ".95" not in line
    assert store.get_alert("101")["top_class"] == "RRL"
