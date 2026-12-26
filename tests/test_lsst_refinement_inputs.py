"""Exercise the worker and interactive Rubin refinement against one shared store."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from broker import lsst_api, lsst_enrichment as enrich
from broker.lsst_db import LSSTAlertStore
from pipeline.lsst.classes_lsst_v2 import CLASS_NAMES_LSST_V2


OID = "171369954303541420"
XMATCH = f"/api/v1/lsst/alerts/{OID}/xmatch"
MATCH = dict(catalog="SIMBAD", matched=True, status="ok", otype="V*", match_name="fixture")


def score(label, prob, n):
    if label == "Flat":
        probs = {"Flat": prob, "Active": 1 - prob}
    else:
        probs = {c: prob if c == label else (1 - prob) / 19 for c in CLASS_NAMES_LSST_V2}
    return dict(
        n_valid_obs=n, top_class=label, top_prob=prob, probabilities=probs,
        top_class_plasticc=label, top_prob_plasticc=prob, probabilities_plasticc=probs,
        conformal_set_95=[label], conformal_set_size=1, conformal_set_95_plasticc=[label],
        superclass_probabilities={}, epistemic_jsd=n / 100, mahalanobis_norm_score=n / 10,
        is_ood_95=False, is_ood_99=False, is_class99_anomaly_candidate=False,
    )


def ingest(run, label, prob, n, stage="v2.1"):
    mjds = [61000.0, 61001.0, 61002.0][:n]
    meta = dict(ra=150.0, dec=1.0, latest_mjd=mjds[-1], first_mjd=mjds[0], n_dia_sources=n)
    phot = dict(mjd=mjds, band=["r"] * n, flux_fluxcal=[20., 35., 24.][:n],
                flux_err_fluxcal=[2.] * n, detected=[True] * n)
    base = score(label, prob, n)
    run.worker.upsert_alert(OID, base, meta, phot, source_broker="fink", model_stage=stage)
    return base


@pytest.fixture
def run(tmp_path, monkeypatch):
    # Record both refinement inputs. No network calls or ONNX files are needed.
    scorer = SimpleNamespace(
        class_names=CLASS_NAMES_LSST_V2, is_v2=True, v91_physics_fusion=True,
        refine_with_catalogs=Mock(return_value=None),
        refine_with_physics_v91=Mock(return_value=score("Dwarf-Nova", .86, 2)),
    )
    matcher = SimpleNamespace(crossmatch_all=AsyncMock(return_value=([MATCH], "Matched SIMBAD")))
    obj = {"r:diaObjectId": OID}
    monkeypatch.setattr(lsst_api, "OnnxLSSTEnsembleScorer", lambda *a, **kw: scorer)
    monkeypatch.setattr(lsst_api, "CatalogMatcher", lambda **kw: matcher)
    monkeypatch.setattr(enrich, "fetch_fink_objects_batch", lambda ids: {OID: obj})
    monkeypatch.setattr(enrich, "fetch_fink_cutouts_and_sources_sync", lambda *a, **kw: None)
    monkeypatch.setattr(enrich, "fetch_fink_diaobject_async", AsyncMock(return_value=obj))
    monkeypatch.setattr(enrich, "fetch_fink_cutouts_and_sources_async", AsyncMock(return_value=None))
    monkeypatch.setattr(enrich, "fetch_antares_catalog_matches_async", AsyncMock(return_value=[]))
    path = tmp_path / "shared.db"
    router, _, web = lsst_api.build_lsst_router(
        db_path=path, bundle_dir=tmp_path, require_admin=lambda _: None,
        compute_sem_getter=lambda: asyncio.Semaphore(2),
    )
    api = FastAPI()
    api.include_router(router)
    worker = LSSTAlertStore(path)
    try:
        with TestClient(api) as client:
            yield SimpleNamespace(worker=worker, web=web, scorer=scorer, client=client, matcher=matcher)
    finally:
        worker.close()
        web.close()


def upgrade(run, base):
    result = enrich.enrich_batch_sync(run.worker, run.scorer, run.matcher, max_workers=1)
    assert result["upgraded"] == 1 and result["errors"] == 0
    assert run.scorer.refine_with_catalogs.call_args.args[0] == base["probabilities"]
    assert run.scorer.refine_with_physics_v91.call_args.args[0] == base["probabilities"]
    assert run.web.get_alert(OID)["model_stage"] == "v9.1"


def test_new_flat_gate_retires_active_refinement(run):
    upgrade(run, ingest(run, "AGN", .62, 2))
    assert run.web.get_alert(OID)["top_class"] == "Dwarf-Nova"
    flat = ingest(run, "Flat", .72, 3)
    row = run.web.get_alert(OID)
    assert row["n_valid_obs"] == 3 and row["top_class"] == "Flat"
    assert row["probabilities"] == flat["probabilities"]
    assert row["top_class_plasticc"] == "Flat"
    assert run.worker.pending_enrichment_count() == 0
    assert enrich.enrich_batch_sync(run.worker, run.scorer, run.matcher)["checked"] == 0
    response = run.client.post(XMATCH, params={"refresh": True})
    assert response.status_code == 200 and response.json()["catalog_only"] is True
    assert run.scorer.refine_with_catalogs.call_count == 1
    assert run.scorer.refine_with_physics_v91.call_count == 1
    assert run.web.get_alert(OID)["probabilities"] == flat["probabilities"]


def test_new_active_score_and_repeat_refresh_use_the_same_fresh_base(run):
    upgrade(run, ingest(run, "AGN", .62, 2))
    fresh = ingest(run, "SNIa", .71, 3)
    assert run.web.get_alert(OID)["top_class"] == "Dwarf-Nova"
    assert run.worker.pending_enrichment_count() == 1
    run.scorer.refine_with_physics_v91.return_value = score("SNIa", .92, 3)
    upgrade(run, fresh)
    assert run.worker.pending_enrichment_count() == 0
    for _ in range(2):
        response = run.client.post(XMATCH, params={"refresh": True})
        assert response.status_code == 200 and response.json()["matches"] == [MATCH]
        row = run.worker.get_alert(OID)
        assert row["top_class"] == "SNIa" and row["top_prob"] == .92
        assert row["latest_mjd"] == row["enriched_mjd"] == 61002.0
    for refiner in (run.scorer.refine_with_catalogs, run.scorer.refine_with_physics_v91):
        assert refiner.call_count == 4
        for call in refiner.call_args_list[1:]:
            assert call.args[0] == fresh["probabilities"]
    for call in run.scorer.refine_with_catalogs.call_args_list[1:]:
        assert call.kwargs["n_obs"] == 3
        assert call.kwargs["jsd"] == fresh["epistemic_jsd"]
        assert call.kwargs["maha_norm"] == fresh["mahalanobis_norm_score"]
    for call in run.scorer.refine_with_physics_v91.call_args_list[1:]:
        assert call.kwargs["photometry"]["mjd"] == [61000.0, 61001.0, 61002.0]


def test_refresh_cannot_commit_a_result_after_new_photometry_arrives(run):
    upgrade(run, ingest(run, "AGN", .62, 2))

    def during_refresh(*args, **kwargs):
        ingest(run, "Flat", .72, 3)
        return score("Dwarf-Nova", .98, 2)

    run.scorer.refine_with_physics_v91.side_effect = during_refresh
    response = run.client.post(XMATCH, params={"refresh": True})
    assert response.status_code == 409
    row = run.worker.get_alert(OID)
    assert row["latest_mjd"] == 61002.0 and row["top_class"] == "Flat"
    assert run.worker.pending_enrichment_count() == 0


def test_legacy_refined_row_without_base_only_returns_catalog_matches(run):
    ingest(run, "AGN", .83, 3, stage="v9.1")
    before = run.worker.get_alert(OID)
    assert run.web.get_base_alert(before) is None
    response = run.client.post(XMATCH, params={"refresh": True})
    assert response.status_code == 200
    payload = response.json()
    assert payload["catalog_only"] is True and payload["matches"] == [MATCH]
    assert payload.get("v91_physics_refined") is None
    run.scorer.refine_with_catalogs.assert_not_called()
    run.scorer.refine_with_physics_v91.assert_not_called()
    after = run.worker.get_alert(OID)
    for key in ("model_stage", "enriched_mjd", "probabilities", "top_class", "top_prob"):
        assert after[key] == before[key]
