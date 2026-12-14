"""Unit, parity, latency, and edge-case breaker tests for BinML-LSST v5 cutout morphology fusion."""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import f1_score

from broker.lsst_scorer import OnnxLSSTEnsembleScorer

BUNDLE_DIR = Path("models/lsst_v21_onnx")


def _make_synthetic_stamps(size: int = 30, seed: int = 7):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cy, cx = (size - 1) / 2.0, (size - 1) / 2.0
    # Extended offset host galaxy in Template + centered PSF supernova in Difference
    tpl = rng.normal(0.0, 1.0, (size, size)).astype(np.float32) + 25.0 * np.exp(-((yy - (cy + 3.0)) ** 2 + (xx - (cx - 2.0)) ** 2) / 10.0)
    dif = rng.normal(0.0, 1.0, (size, size)).astype(np.float32) + 40.0 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 2.5)
    sci = tpl + dif
    return sci, tpl, dif


@pytest.mark.skipif(not (BUNDLE_DIR / "cutout_morph_fusion_v5.json").is_file(), reason="v5 cutout bundle not present")
def test_v5_cutout_fusion_loads_and_refines_fast():
    scorer = OnnxLSSTEnsembleScorer(BUNDLE_DIR)
    assert scorer.v5_cutout_fusion is not None
    assert len(scorer.v5_cutout_fusion["members"]) == 10

    base_probs = {c: 1.0 / len(scorer.class_names) for c in scorer.class_names}
    base_probs["SNIa"] = 0.55
    sci, tpl, dif = _make_synthetic_stamps(30)

    t0 = time.perf_counter()
    res = scorer.refine_with_cutout(base_probs, science=sci, template=tpl, difference=dif)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    assert res is not None
    assert res["version"].startswith("binml-lsst-v5")
    assert res["top_class"] in scorer.class_names
    assert 0.0 < res["top_prob"] <= 1.0
    assert abs(sum(res["probabilities"].values()) - 1.0) < 1e-3
    assert res["conformal_set_size"] >= 1
    assert "tpl_peak_offset_px" in res["morphology"]
    assert res["morphology"]["tpl_peak_offset_px"] > 1.5  # offset host detected!
    assert dt_ms < 25.0, f"v5 CPU latency too slow: {dt_ms:.2f} ms"


@pytest.mark.skipif(not (BUNDLE_DIR / "cutout_morph_fusion_v5.json").is_file(), reason="v5 cutout bundle not present")
def test_v5_cutout_edge_cases_and_env_toggle(monkeypatch):
    scorer = OnnxLSSTEnsembleScorer(BUNDLE_DIR)
    base_probs = {c: 1.0 / len(scorer.class_names) for c in scorer.class_names}
    sci, tpl, dif = _make_synthetic_stamps(32)

    # 1. All-zero / constant dummy stamps -> None
    zeros = np.zeros((32, 32), dtype=np.float32)
    assert scorer.refine_with_cutout(base_probs, science=zeros, template=zeros, difference=zeros) is None

    # 2. All-NaN stamp -> None
    nans = np.full((32, 32), np.nan, dtype=np.float32)
    assert scorer.refine_with_cutout(base_probs, science=nans, template=tpl, difference=dif) is None

    # 3. Partial NaNs / Infs in pixels -> gracefully finite output
    sci_bad = sci.copy()
    sci_bad[0, 0] = np.nan
    sci_bad[1, 1] = np.inf
    res_bad = scorer.refine_with_cutout(base_probs, science=sci_bad, template=tpl, difference=dif)
    assert res_bad is not None
    assert all(np.isfinite(v) for v in res_bad["probabilities"].values())

    # 4. Malformed shapes / non-2D / tiny stamps -> None
    assert scorer.refine_with_cutout(base_probs, science=[1, 2, 3], template=tpl, difference=dif) is None
    assert scorer.refine_with_cutout(base_probs, science=np.ones((4, 4)), template=tpl, difference=dif) is None

    # 5. Different native sizes (30x30 and 63x63) -> work cleanly
    for sz in (30, 63):
        s, t, d = _make_synthetic_stamps(sz)
        r = scorer.refine_with_cutout(base_probs, science=s, template=t, difference=d)
        assert r is not None and np.isfinite(r["top_prob"])

    # 6. Malformed probabilities (NaN, strings, all-zero) -> handled safely
    assert scorer.refine_with_cutout({c: 0.0 for c in scorer.class_names}, science=sci, template=tpl, difference=dif) is None
    dirty_probs = dict(base_probs)
    dirty_probs["SNIa"] = float("nan")
    dirty_probs["AGN"] = "bad"  # type: ignore[assignment]
    res_dirty = scorer.refine_with_cutout(dirty_probs, science=sci, template=tpl, difference=dif)
    assert res_dirty is not None and all(np.isfinite(v) for v in res_dirty["probabilities"].values())

    # 7. Feature flag disable via env var
    monkeypatch.setenv("BINML_V5_CUTOUT_ENABLED", "0")
    scorer_off = OnnxLSSTEnsembleScorer(BUNDLE_DIR)
    assert scorer_off.v5_cutout_fusion is None
    assert scorer_off.refine_with_cutout(base_probs, science=sci, template=tpl, difference=dif) is None


@pytest.mark.skipif(
    not (
        (BUNDLE_DIR / "cutout_morph_fusion_v5.json").is_file()
        and Path("tmp/lsst_v21_finetune/real_rubin_v21_corpus.npz").is_file()
        and Path("tmp/lsst_v5_cutouts/v32_2515_cache.npz").is_file()
        and Path("tmp/lsst_v5_cutouts/real_rubin_v5_cutouts.npz").is_file()
    ),
    reason="local real Rubin v5 parity caches not present",
)
def test_v5_cutout_exact_benchmark_parity():
    """Verify pure-NumPy production scorer reproduces exact Modal A100 RealTest=80.06% & FutureTNS F1=0.2241."""
    scorer = OnnxLSSTEnsembleScorer(BUNDLE_DIR)
    classes = list(scorer.class_names)
    corpus = np.load("tmp/lsst_v21_finetune/real_rubin_v21_corpus.npz", allow_pickle=True)
    v32 = np.load("tmp/lsst_v5_cutouts/v32_2515_cache.npz", allow_pickle=True)
    cut = np.load("tmp/lsst_v5_cutouts/real_rubin_v5_cutouts.npz", allow_pickle=True)

    y = corpus["labels"].astype(np.int64)
    splits = corpus["splits"]
    is_tns = corpus["is_tns"].astype(bool)
    p_v32 = v32["p_v32"]
    cutouts = cut["cutouts"]
    has_cut = cut["has_cutout"].astype(bool)

    idx_te = np.where(splits == "test")[0]
    idx_tns = np.where((splits == "test") & is_tns)[0]

    preds_te = []
    c95_hits = []
    for i in idx_te:
        base = {c: float(p_v32[i, k]) for k, c in enumerate(classes)}
        assert has_cut[i]
        res = scorer.refine_with_cutout(base, science=cutouts[i, 0], template=cutouts[i, 1], difference=cutouts[i, 2])
        assert res is not None
        preds_te.append(classes.index(res["top_class"]))
        c95_hits.append(classes[int(y[i])] in res["conformal_set_95"])

    acc_te = float(np.mean(np.array(preds_te) == y[idx_te]))
    c95_te = float(np.mean(c95_hits))
    assert abs(acc_te - 0.8006) < 0.005, f"RealTest Acc mismatch: {acc_te:.4f}"
    assert c95_te >= 0.94, f"RealTest C95 below 0.94: {c95_te:.4f}"

    preds_tns = []
    for i in idx_tns:
        base = {c: float(p_v32[i, k]) for k, c in enumerate(classes)}
        res = scorer.refine_with_cutout(base, science=cutouts[i, 0], template=cutouts[i, 1], difference=cutouts[i, 2])
        assert res is not None
        preds_tns.append(classes.index(res["top_class"]))
    acc_tns = float(np.mean(np.array(preds_tns) == y[idx_tns]))
    mf1_tns = float(f1_score(y[idx_tns], preds_tns, labels=np.unique(y[idx_tns]), average="macro", zero_division=0))
    assert abs(acc_tns - 0.4878) < 0.005, f"FutureTNS Acc mismatch: {acc_tns:.4f}"
    assert abs(mf1_tns - 0.2241) < 0.005, f"FutureTNS MacroF1 mismatch: {mf1_tns:.4f}"


def _dummy_score_record(top_class: str = "SNIa", top_prob: float = 0.82) -> dict:
    return {
        "taxonomy": "elasticc2-20class",
        "alt_prior_name": "balanced",
        "top_class": top_class,
        "top_prob": top_prob,
        "top_class_plasticc": top_class,
        "top_prob_plasticc": top_prob,
        "hierarchical_label": top_class,
        "suppress_probabilities": top_class == "Flat",
        "n_valid_obs": 10,
        "probabilities": {"Flat": 0.98, "Active": 0.02} if top_class == "Flat" else {top_class: top_prob, "SNII": round(1.0 - top_prob, 4)},
        "probabilities_plasticc": {"Flat": 0.98, "Active": 0.02} if top_class == "Flat" else {top_class: top_prob, "SNII": round(1.0 - top_prob, 4)},
        "superclass_probabilities": {"Flat": 0.98, "Active": 0.02} if top_class == "Flat" else {"SN-like": 0.95},
        "superclass_probabilities_plasticc": {"Flat": 0.98, "Active": 0.02} if top_class == "Flat" else {"SN-like": 0.95},
        "conformal_set_95": [top_class],
        "conformal_set_size": 1,
        "conformal_set_95_plasticc": [top_class],
        "mahalanobis_norm_score": 0.65,
        "is_ood_95": False,
        "is_ood_99": False,
        "epistemic_jsd": 0.01,
        "is_class99_anomaly_candidate": False,
        "latency_ms": 1.2,
    }


def test_lsst_prob_curve_edge_cases_and_search_punctuation(tmp_path):
    """FastAPI TestClient tests for /prob-curve edge cases and search punctuation stripping."""
    pytest.importorskip("fastapi")
    import asyncio
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from broker.lsst_api import build_lsst_router

    has_real_bundle = (BUNDLE_DIR / "lsst_v2_ens3_bundle.json").is_file()
    sem = asyncio.Semaphore(2)
    router, scorer, store = build_lsst_router(
        db_path=tmp_path / "lsst_prob_curve.db",
        bundle_dir=BUNDLE_DIR if has_real_bundle else None,
        require_admin=lambda _auth: None,
        compute_sem_getter=lambda: sem,
    )
    app = FastAPI()
    app.include_router(router)

    # 1. Seed a realistic multi-epoch active SNIa-like alert with the exact EDFS candidate ID
    oid_active = "171172017820139611"
    mjds_active = [61360.0 + i * 2.5 for i in range(14)]
    bands_active = ["g", "r", "i", "z", "r", "g", "i", "r", "g", "i", "z", "r", "i", "g"]
    flux_active = [15.0, 45.0, 95.0, 140.0, 210.0, 260.0, 290.0, 275.0, 230.0, 190.0, 150.0, 120.0, 95.0, 72.0]
    err_active = [5.0] * 14
    det_active = [True] * 14
    store.upsert_alert(
        dia_object_id=oid_active,
        score=_dummy_score_record("SNIa", 0.92),
        live_meta={"ra_deg": 59.895, "dec_deg": -48.621, "latest_mjd": mjds_active[-1], "n_dia_sources": 14, "n_forced_sources": 0},
        raw_photometry={"mjd": mjds_active, "band": bands_active, "flux_fluxcal": flux_active, "flux_err_fluxcal": err_active, "detected": det_active},
        fink_tag="young_rubin_transients",
    )

    # 2. Single-epoch alert
    oid_single = "171172017820139612"
    store.upsert_alert(
        dia_object_id=oid_single,
        score=_dummy_score_record("Flat", 0.95),
        live_meta={"ra_deg": 60.1, "dec_deg": -48.5, "latest_mjd": 61370.0, "n_dia_sources": 1, "n_forced_sources": 0},
        raw_photometry={"mjd": [61370.0], "band": ["r"], "flux_fluxcal": [85.0], "flux_err_fluxcal": [6.0], "detected": [True]},
    )

    # 3. 0-epoch alert
    oid_zero = "171172017820139613"
    store.upsert_alert(
        dia_object_id=oid_zero,
        score=_dummy_score_record("Flat", 0.99),
        live_meta={"ra_deg": 60.2, "dec_deg": -48.4, "latest_mjd": 61370.0, "n_dia_sources": 0, "n_forced_sources": 0},
        raw_photometry={"mjd": [], "band": [], "flux_fluxcal": [], "flux_err_fluxcal": [], "detected": []},
    )

    # 4. Alert with NaN / Inf / zero-error fluxes mixed with valid points
    oid_nan = "171172017820139614"
    store.upsert_alert(
        dia_object_id=oid_nan,
        score=_dummy_score_record("SNII", 0.71),
        live_meta={"ra_deg": 60.3, "dec_deg": -48.3, "latest_mjd": 61380.0, "n_dia_sources": 5, "n_forced_sources": 0},
        raw_photometry={
            "mjd": [61360.0, 61362.0, 61365.0, 61368.0, 61372.0],
            "band": ["g", "r", "i", "r", "z"],
            "flux_fluxcal": [float("nan"), float("inf"), 110.0, 180.0, 140.0],
            "flux_err_fluxcal": [5.0, 5.0, 0.0, 6.0, 5.5],
            "detected": [False, False, True, True, True],
        },
    )

    # 5. Stage-0 Flat alert (all sub-threshold noise)
    oid_flat = "171172017820139615"
    store.upsert_alert(
        dia_object_id=oid_flat,
        score=_dummy_score_record("Flat", 0.97),
        live_meta={"ra_deg": 60.4, "dec_deg": -48.2, "latest_mjd": 61380.0, "n_dia_sources": 0, "n_forced_sources": 5},
        raw_photometry={
            "mjd": [61360.0, 61363.0, 61366.0, 61369.0, 61372.0],
            "band": ["g", "r", "i", "g", "r"],
            "flux_fluxcal": [0.4, -0.3, 0.5, -0.2, 0.1],
            "flux_err_fluxcal": [5.0, 5.0, 5.0, 5.0, 5.0],
            "detected": [False, False, False, False, False],
        },
    )

    with TestClient(app) as client:
        # Search punctuation stripping on /alerts and /alerts.csv
        for raw_q in (f"{oid_active})", f"({oid_active}),", f"  [{oid_active}]; "):
            r_s = client.get("/api/v1/lsst/alerts", params={"search": raw_q})
            assert r_s.status_code == 200
            body = r_s.json()
            assert body["total"] == 1
            assert body["alerts"][0]["dia_object_id"] == oid_active

        r_csv = client.get("/api/v1/lsst/alerts.csv", params={"search": f"{oid_active})"})
        assert r_csv.status_code == 200
        assert oid_active in r_csv.text

        # Malformed dia_object_id -> 400; unknown valid ID -> 404
        assert client.get("/api/v1/lsst/alerts/..evil/prob-curve").status_code == 400
        assert client.get("/api/v1/lsst/alerts/bad$id!/prob-curve").status_code == 400
        assert client.get("/api/v1/lsst/alerts/999999999999999999/prob-curve").status_code == 404

        if scorer is None:
            pytest.skip("ONNX bundle not present locally; skipped scorer-backed /prob-curve assertions")

        # Multi-epoch active alert: strictly causal, finite probs, no Flat/Active leakage, max_points cache isolation
        r_p4 = client.get(f"/api/v1/lsst/alerts/{oid_active}/prob-curve", params={"max_points": 4})
        assert r_p4.status_code == 200
        j4 = r_p4.json()
        assert j4["dia_object_id"] == oid_active
        assert 1 <= len(j4["tracked_classes"]) <= 3
        assert "Flat" not in j4["tracked_classes"] and "Active" not in j4["tracked_classes"]
        assert len(j4["points"]) == 4

        r_p10 = client.get(f"/api/v1/lsst/alerts/{oid_active}/prob-curve", params={"max_points": 10})
        assert r_p10.status_code == 200
        j10 = r_p10.json()
        assert len(j10["points"]) == 10
        mjds_out = [p["mjd"] for p in j10["points"]]
        nobs_out = [p["n_obs"] for p in j10["points"]]
        assert mjds_out == sorted(mjds_out)
        assert nobs_out == sorted(nobs_out) and nobs_out[-1] == 14
        for pt in j10["points"]:
            assert all(np.isfinite(v) and 0.0 <= v <= 1.0 for v in pt["probs"].values())

        # Single-epoch alert
        r_1 = client.get(f"/api/v1/lsst/alerts/{oid_single}/prob-curve")
        assert r_1.status_code == 200
        j1 = r_1.json()
        assert len(j1["points"]) == 1
        assert j1["points"][0]["n_obs"] == 1

        # 0-epoch alert
        r_0 = client.get(f"/api/v1/lsst/alerts/{oid_zero}/prob-curve")
        assert r_0.status_code == 200
        assert r_0.json() == {"dia_object_id": oid_zero, "tracked_classes": [], "points": []}

        # NaN / Inf / zero-error alert -> filters invalid rows cleanly (2 finite positive-error epochs remain)
        r_nan = client.get(f"/api/v1/lsst/alerts/{oid_nan}/prob-curve")
        assert r_nan.status_code == 200
        jnan = r_nan.json()
        assert len(jnan["points"]) == 2
        assert jnan["points"][-1]["n_obs"] == 2

        # Flat alert -> tracks ["Flat", "Active"] cleanly with is_flat=True
        r_fl = client.get(f"/api/v1/lsst/alerts/{oid_flat}/prob-curve")
        assert r_fl.status_code == 200
        jfl = r_fl.json()
        assert jfl["tracked_classes"] == ["Flat", "Active"]
        assert len(jfl["points"]) == 5
        assert all(p["is_flat"] for p in jfl["points"])
        assert all(p["probs"]["Flat"] >= 0.5 for p in jfl["points"])


@pytest.mark.skipif(
    not (BUNDLE_DIR / "physics_multimodal_v91.json").is_file(),
    reason="v9.1 physics_multimodal_v91.json not present in bundle",
)
def test_v91_physics_fusion_inference_and_edge_cases(monkeypatch):
    """Verify v9.1 sky-invariant pure-physics Residual LightGBM pure-NumPy scorer & edge cases."""
    scorer = OnnxLSSTEnsembleScorer(BUNDLE_DIR)
    assert scorer.v91_physics_fusion is not None
    info = scorer.info()
    assert info["v91_physics_fusion"] == "binml-lsst-v9.1-physics-lgbm-numpy"
    assert "v91" in info["bundle_version"]

    base_probs = {c: 0.01 for c in scorer.class_names}
    base_probs["SNIa"] = 0.72
    base_probs["SNII"] = 0.09

    yy, xx = np.mgrid[0:32, 0:32].astype(np.float32)
    tpl = 5.0 * np.exp(-((yy - 18.0) ** 2 + (xx - 16.0) ** 2) / 10.0)
    dif = 15.0 * np.exp(-((yy - 15.5) ** 2 + (xx - 15.5) ** 2) / 2.2)
    sci = tpl + dif

    phot = {
        "mjd": [61090.0 + k * 1.5 for k in range(10)],
        "band": ["g", "r", "i", "z", "g", "r", "i", "z", "r", "i"],
        "flux_fluxcal": [12.0, 25.0, 40.0, 48.0, 62.0, 58.0, 50.0, 44.0, 32.0, 26.0],
        "flux_err_fluxcal": [3.0] * 10,
        "detected": [True] * 10,
    }
    dia_sources = [
        {
            "r:extendedness": 0.15, "r:reliability": 0.96, "r:apFlux": 5400.0, "r:psfFlux": 5200.0,
            "r:templateFlux": 1800.0, "r:templateFluxErr": 120.0, "r:scienceFlux": 7000.0, "r:scienceFluxErr": 150.0,
            "r:ixx": 4.2, "r:iyy": 4.0, "r:ixxPSF": 3.8, "r:iyyPSF": 3.8, "r:psfChi2": 120.0, "r:psfNdata": 100,
            "r:isDipole": False, "f:xm_legacydr8_zphot": 0.28, "f:xm_legacydr8_e_zphot": 0.04, "f:xm_legacydr8_pstar": 0.02,
        }
    ]
    dia_object = {
        "r:g_scienceFluxMean": 4200.0, "r:r_scienceFluxMean": 6900.0, "r:i_scienceFluxMean": 8100.0,
        "r:g_psfFluxMean": 3000.0, "r:r_psfFluxMean": 4800.0, "r:i_psfFluxMean": 5400.0,
        "r:g_psfFluxSigma": 1200.0, "r:r_psfFluxSigma": 1500.0, "r:i_psfFluxSigma": 1600.0,
        "r:r_psfFluxMax": 7200.0, "r:r_psfFluxMin": 900.0, "r:r_psfFluxNdata": 12,
    }
    wise = {"sep_arcsec": 0.8, "w1": 18.2, "w2": 18.0, "ext_flg": 1}

    res = scorer.refine_with_physics_v91(
        base_probs,
        science=sci, template=tpl, difference=dif,
        photometry=phot, dia_sources=dia_sources, dia_object=dia_object,
        gaia=None, wise=wise, ra_deg=53.1, dec_deg=-28.1,
    )
    assert res is not None
    assert res["version"] == "binml-lsst-v9.1-physics-lgbm-numpy"
    assert abs(sum(res["probabilities"].values()) - 1.0) < 1e-3
    assert all(np.isfinite(v) and 0.0 <= v <= 1.0 for v in res["probabilities"].values())
    assert len(res["conformal_set_95"]) >= 1
    assert res["physics"]["i_minus_w1"] is not None
    assert res["physics"]["host_g_minus_r"] is not None
    assert res["physics"]["dr8_zphot"] == 0.28
    assert res["physics"]["gal_b_deg"] > 40.0

    # Partial / missing / dirty inputs must never raise or emit NaNs
    res_sparse = scorer.refine_with_physics_v91(
        {"SNIa": 0.8, "SNII": float("nan"), "AGN": -1.0},
        dia_object={"r:r_scienceFluxMean": float("inf")},
        ra_deg=float("nan"), dec_deg=None,
    )
    assert res_sparse is not None
    assert all(np.isfinite(v) for v in res_sparse["probabilities"].values())
    assert abs(sum(res_sparse["probabilities"].values()) - 1.0) < 1e-3

    # Feature flag disable
    monkeypatch.setenv("BINML_V91_PHYSICS_ENABLED", "0")
    scorer_off = OnnxLSSTEnsembleScorer(BUNDLE_DIR)
    assert scorer_off.v91_physics_fusion is None
    assert scorer_off.refine_with_physics_v91(base_probs, dia_object=dia_object) is None


def test_lsst_fresh_sn_filter_atom_feed_and_photometry_csv(tmp_path):
    """Verify sn_only + uncatalogued_only + min_prob filters, RFC 4287 Atom feed, and photometry CSV."""
    pytest.importorskip("fastapi")
    import asyncio
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from broker.lsst_api import build_lsst_router

    sem = asyncio.Semaphore(2)
    router, _scorer, store = build_lsst_router(
        db_path=tmp_path / "lsst_retention.db",
        bundle_dir=None,
        require_admin=lambda _auth: None,
        compute_sem_getter=lambda: sem,
    )
    app = FastAPI()
    app.include_router(router)

    # Seed 3 alerts: 1 fresh uncatalogued high-conf SNIa, 1 catalogued TNS SNIa, 1 RRL variable
    phot = {
        "mjd": [61090.1, 61091.2, 61093.5],
        "band": ["g", "r", "i"],
        "flux_fluxcal": [30.0, 55.0, 48.0],
        "flux_err_fluxcal": [4.0, 4.5, 4.2],
        "detected": [True, True, True],
    }
    store.upsert_alert(
        "171172017820139611",
        _dummy_score_record("SNIa", 0.96),
        {"ra_deg": 61.2, "dec_deg": -47.9, "latest_mjd": 61093.5, "first_mjd": 61090.1, "n_dia_sources": 3},
        phot,
    )
    store.upsert_alert(
        "170028526486945858",
        _dummy_score_record("SNIa", 0.98),
        {"ra_deg": 186.1, "dec_deg": 6.5, "latest_mjd": 61098.2, "first_mjd": 61090.2, "n_dia_sources": 3, "tns_name": "SN 2026fgt", "tns_type": "SN Ia"},
        phot,
    )
    store.upsert_alert(
        "170653060228448419",
        _dummy_score_record("RRL", 0.92),
        {"ra_deg": 120.0, "dec_deg": -20.0, "latest_mjd": 61095.0, "first_mjd": 61090.0, "n_dia_sources": 3},
        phot,
    )

    with TestClient(app) as client:
        # 1. Fresh uncatalogued high-conf SNe returns ONLY the uncatalogued SNIa
        r = client.get("/api/v1/lsst/alerts?sn_only=true&uncatalogued_only=true&min_prob=0.80")
        assert r.status_code == 200
        j = r.json()
        assert j["total"] == 1
        assert j["alerts"][0]["dia_object_id"] == "171172017820139611"

        # 2. Atom RSS feed returns valid Atom XML with matching entry
        ra = client.get("/api/v1/lsst/feeds/alerts.atom?sn_only=true&uncatalogued_only=true&min_prob=0.80")
        assert ra.status_code == 200
        assert "application/atom+xml" in ra.headers["content-type"]
        assert "<feed xmlns=\"http://www.w3.org/2005/Atom\">" in ra.text
        assert "171172017820139611" in ra.text
        assert "170028526486945858" not in ra.text

        # 3. 1-click Photometry CSV download
        rc = client.get("/api/v1/lsst/alerts/171172017820139611/photometry.csv")
        assert rc.status_code == 200
        assert "text/csv" in rc.headers["content-type"]
        lines = [ln for ln in rc.text.splitlines() if ln and not ln.startswith("#")]
        assert lines[0] == "mjd,utc,band,flux_fluxcal,flux_err_fluxcal,ab_mag,ab_mag_err,detected"
        assert len(lines) == 4  # header + 3 epochs
