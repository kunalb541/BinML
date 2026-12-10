"""Unit & scientific-invariant test suite for Rubin Observatory / LSST extension (`pipeline/lsst/`).

Runs 100% locally with zero network downloads and verifies:
  1. Signed negative-flux preservation (~43% negative DIA flux produces zero NaNs / Inf and distinct signed SNR).
  2. Strict causal prefix truncation (mutating future observations after `t_trigger + horizon_days` causes
     EXACTLY 0.0 bit-level change in tokenized features, normalizers, and per-band stats).
  3. Strict zero-leakage firewall: `hostgal_specz` & `true_*` NEVER affect metadata encoding; deterministic
     4-way `blake2b` split is pairwise disjoint; Class-99 OOD (`991..995`) is unconditionally routed to
     `ood_class99` and blocked from train/val shards (`assert_no_ood_in_training_shard`).
  4. `BinMLv6LSST` forward/backward pass across 6-band `ugrizy`, single-band Galactic Microlensing
     (`Zenodo-ML/LSST-Microlensing` adapter), AND completely empty edge-case inputs (zero NaNs!).
  5. Exact Malz et al. (2019) PLAsTiCC Weighted Multi-Class Log-Loss parity vs explicit manual formula.
  6. Live community broker alert ingestion (`from_fink_alert`, `from_antares_locus`, `from_lsst_dia_packet`)
     + end-to-end mini training + calibration + Mahalanobis OOD + Mondrian 95% Conformal + Class-99 OOD scoring.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from pipeline.lsst.broker_adapter import (
    from_antares_locus,
    from_fink_alert,
    from_lsst_dia_packet,
    score_lsst_tokenized_ensemble,
)
from pipeline.lsst.classes_lsst import (
    CLASS_NAMES_LSST,
    N_BANDS_LSST,
    N_CLASSES_LSST,
    OOD_TARGET_NAMES,
    PLASTICC_WEIGHTS,
)
from pipeline.lsst.datasets_lsst import (
    assert_no_ood_in_training_shard,
    load_lsst_shard,
    map_plasticc_label,
    pack_lsst_records_to_shard,
    save_lsst_shard,
    split_object_id,
    tokenize_plasticc_object,
    tokenize_zenodo_lsst_microlensing_row,
    verify_disjoint_splits,
)
from pipeline.lsst.features_lsst import (
    BAND_STAT_DIM_LSST,
    MAX_SEQ_LEN_LSST,
    META_DIM_LSST,
    NJY_TO_FLUXCAL,
    OBS_FEAT_DIM_LSST,
    encode_lsst_metadata,
    equatorial_to_galactic_sin_b,
    mag_to_lsst_relative_flux,
    tokenize_lsst_lightcurve,
)
from pipeline.lsst.metrics_lsst import (
    evaluate_class99_ood,
    plasticc_weighted_log_loss,
    summarize_lsst_classification,
)
from pipeline.lsst.model_lsst import BinMLv6LSST, apply_lsst_train_augmentations
from pipeline.v2.calibrate import (
    fit_mahalanobis_ood,
    fit_mondrian_conformal,
    fit_temperature_and_bias,
)


def test_lsst_signed_negative_flux_and_exact_causal_prefix_isolation():
    rng = np.random.default_rng(7)
    n = 120
    mjd = np.sort(59600.0 + rng.uniform(0.0, 900.0, size=n))
    bands = rng.integers(0, N_BANDS_LSST, size=n)
    # ~50% negative forced-photometry fluxes plus a transient bump around day 200
    flux = rng.normal(0.0, 3.0, size=n)
    fe = rng.uniform(1.0, 3.0, size=n)
    bump = np.exp(-0.5 * ((mjd - 59800.0) / 15.0) ** 2) * 80.0
    flux = flux + bump
    det = np.abs(flux) >= 5.0 * fe
    assert float((flux < 0.0).mean()) > 0.30

    meta = encode_lsst_metadata(hostgal_photoz=0.35, hostgal_photoz_err=0.04, mwebv=0.05, ddf_bool=0, ra_deg=150.0, dec_deg=2.0)
    tok_full = tokenize_lsst_lightcurve(mjd, bands, flux, fe, det, meta_vec=meta)
    assert tok_full["n_valid"] == n
    assert np.all(np.isfinite(tok_full["obs_feats"]))
    assert np.all(np.isfinite(tok_full["band_stats"]))
    # Negative fluxes MUST produce negative asinh flux in channel 0
    assert np.any(tok_full["obs_feats"][:n, 0] < -0.1)

    # Strict causal isolation: wildly corrupt ALL future observations past t_trigger + 15 d
    t_trig = float(np.min(mjd[det]))
    flux_corrupt = flux.copy()
    future = mjd > (t_trig + 15.0)
    assert np.any(future)
    flux_corrupt[future] = 1e6  # massive future flare/explosion

    tok_a = tokenize_lsst_lightcurve(mjd, bands, flux, fe, det, meta_vec=meta, horizon_days=15.0)
    tok_b = tokenize_lsst_lightcurve(mjd, bands, flux_corrupt, fe, det, meta_vec=meta, horizon_days=15.0)
    assert tok_a["n_valid"] == tok_b["n_valid"]
    np.testing.assert_array_equal(tok_a["obs_feats"], tok_b["obs_feats"])
    np.testing.assert_array_equal(tok_a["band_stats"], tok_b["band_stats"])
    np.testing.assert_array_equal(tok_a["times"], tok_b["times"])


def test_lsst_zero_leakage_metadata_and_class99_ood_firewall(tmp_path):
    # 1. hostgal_specz & true_* NEVER change encoded metadata
    m1 = {"hostgal_photoz": 0.42, "hostgal_photoz_err": 0.03, "mwebv": 0.08, "ddf_bool": 1, "ra": 53.1, "decl": -27.8, "hostgal_specz": 0.01, "true_z": 0.01}
    m2 = {"hostgal_photoz": 0.42, "hostgal_photoz_err": 0.03, "mwebv": 0.08, "ddf_bool": 1, "ra": 53.1, "decl": -27.8, "hostgal_specz": 2.99, "true_z": 2.99}
    t = np.array([60000.0, 60003.0, 60006.0, 60010.0])
    b = np.array([1, 2, 3, 2])
    f = np.array([1.0, 25.0, 18.0, 12.0])
    fe = np.array([1.2, 1.5, 1.4, 1.3])
    d = np.array([False, True, True, True])
    tok1 = tokenize_plasticc_object(t, b, f, fe, d, m1)
    tok2 = tokenize_plasticc_object(t, b, f, fe, d, m2)
    np.testing.assert_array_equal(tok1["meta"], tok2["meta"])

    # Photo-z dropout zeroes cols 0..3 cleanly
    tok_drop = tokenize_plasticc_object(t, b, f, fe, d, m1, drop_photoz=True)
    np.testing.assert_array_equal(tok_drop["meta"][:4], np.zeros(4, dtype=np.float32))
    assert tok_drop["meta"][4] == tok1["meta"][4]  # mwebv preserved

    # Galactic latitude sanity: North Galactic Pole -> sin(b) == +1.0, Galactic Center -> ~0.0
    assert abs(equatorial_to_galactic_sin_b(192.85948, 27.12825) - 1.0) < 1e-6
    assert abs(equatorial_to_galactic_sin_b(266.405, -28.936)) < 0.02

    # 2. Deterministic 4-way split + strict Class-99 OOD routing
    buckets = {"train": [], "val_select": [], "val_cal": [], "test": [], "ood_class99": []}
    for oid in range(2000):
        sp = split_object_id(oid, true_target=90)
        buckets[sp].append(oid)
    verify_disjoint_splits(buckets)
    assert len(buckets["ood_class99"]) == 0
    assert 1300 < len(buckets["train"]) < 1500
    assert 150 < len(buckets["test"]) < 260

    for ood_tid in OOD_TARGET_NAMES:
        for oid in range(20):
            assert split_object_id(oid, true_target=ood_tid) == "ood_class99"
            cls_i, raw_i = map_plasticc_label(ood_tid)
            assert cls_i == -1 and raw_i == ood_tid

    # 3. Shard packing + OOD firewall raises on contaminated train shard
    good_rec = dict(tok1, label=12, true_target=90, object_id=101, ddf=True)
    ood_rec = dict(tok1, label=-1, true_target=991, object_id=102, ddf=False)
    sh_ok = pack_lsst_records_to_shard([good_rec])
    p = save_lsst_shard(tmp_path / "ok.npz", sh_ok)
    loaded = load_lsst_shard(p)
    assert_no_ood_in_training_shard(loaded, "train")

    sh_bad = pack_lsst_records_to_shard([good_rec, ood_rec])
    with pytest.raises(ValueError, match="OOD FIREWALL VIOLATION"):
        assert_no_ood_in_training_shard(sh_bad, "train")
    assert_no_ood_in_training_shard(sh_bad, "ood_class99")  # allowed in ood_class99!


def test_lsst_model_forward_backward_single_band_microlensing_and_empty_safety():
    torch.manual_seed(0)
    model = BinMLv6LSST(d_model=64, n_heads=4, n_layers=2, embed_dim=64)
    assert model.count_parameters() > 10_000

    # Mix 6-band PLAsTiCC, single-band Zenodo-ML rubin-sim microlensing, AND completely empty object!
    t_ml = np.linspace(60100.0, 60800.0, 60)
    u = np.sqrt(0.15 ** 2 + ((t_ml - 60450.0) / 35.0) ** 2)
    amp = (u ** 2 + 2.0) / (u * np.sqrt(u ** 2 + 4.0))
    mag = 21.0 - 2.5 * np.log10(amp)
    merr = np.full_like(mag, 0.03)
    tok_ml = tokenize_zenodo_lsst_microlensing_row(t_ml, mag, merr, ra_deg=268.0, dec_deg=-29.0)
    assert tok_ml["n_valid"] == 60
    assert tok_ml["meta"][0] == 1.0  # is_galactic == 1
    assert np.all(tok_ml["bands"][:60] == 2)  # r-band

    tok_empty = tokenize_lsst_lightcurve(np.zeros(0), [], np.zeros(0), np.zeros(0))
    assert tok_empty["n_valid"] == 0

    recs = [tok_ml, tok_empty]
    obs = torch.from_numpy(np.stack([r["obs_feats"] for r in recs]))
    tms = torch.from_numpy(np.stack([r["times"] for r in recs]))
    bds = torch.from_numpy(np.stack([r["bands"] for r in recs])).long()
    val = torch.from_numpy(np.stack([r["valid"] for r in recs]))
    met = torch.from_numpy(np.stack([r["meta"] for r in recs]))
    bst = torch.from_numpy(np.stack([r["band_stats"] for r in recs]))

    obs, tms, bds, val, met, bst = apply_lsst_train_augmentations(obs, tms, bds, val, met, bst)
    logits, embed = model(obs, tms, bds, val, met, bst, return_embed=True)
    assert logits.shape == (2, N_CLASSES_LSST)
    assert embed.shape == (2, 64)
    assert torch.isfinite(logits).all() and torch.isfinite(embed).all()

    loss = logits.pow(2).mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0 and all(torch.isfinite(g).all() for g in grads)


def test_plasticc_weighted_logloss_exact_malz2019_parity():
    # Verify exact Malz et al. (2019) formula: class 9 (KN, w=2.0) and class 12 (SNIa, w=1.0)
    probs = np.full((3, N_CLASSES_LSST), 0.01, dtype=np.float64)
    # 2 SNIa examples (class 12, w=1) with p=0.80 and p=0.40; 1 KN example (class 9, w=2) with p=0.50
    probs[0, 12] = 0.80
    probs[1, 12] = 0.40
    probs[2, 9] = 0.50
    labels = np.array([12, 12, 9], dtype=np.int64)

    # Row-normalize manually
    p_norm = probs / probs.sum(axis=1, keepdims=True)
    l_snia = -0.5 * (math.log(p_norm[0, 12]) + math.log(p_norm[1, 12]))
    l_kn = -math.log(p_norm[2, 9])
    expected = (1.0 * l_snia + 2.0 * l_kn) / (1.0 + 2.0)

    got = plasticc_weighted_log_loss(probs, labels)
    assert abs(got - expected) < 1e-12


def test_broker_alert_adapters_and_end_to_end_calibration_class99_ood():
    # 1. Test Fink AVRO-style alert packet (nJy -> FLUXCAL) & ANTARES locus (both flux and mag!)
    fink_pkt = {
        "diaObject": {"ra": 150.1, "decl": 2.2, "hostgal_photoz": 0.25, "hostgal_photoz_err": 0.03, "mwebv": 0.02},
        "prvDiaForcedSources": [
            {"midpointMjdTai": 60500.0, "band": "g", "psfFlux": -40.0, "psfFluxErr": 55.0},
            {"midpointMjdTai": 60502.0, "band": "r", "psfFlux": 15.0, "psfFluxErr": 48.0},
        ],
        "prvDiaSources": [
            {"midpointMjdTai": 60505.0, "band": "r", "psfFlux": 950.0, "psfFluxErr": 60.0},
            {"midpointMjdTai": 60506.0, "band": "i", "psfFlux": 1200.0, "psfFluxErr": 65.0},
        ],
        "diaSource": {"midpointMjdTai": 60508.0, "band": "g", "psfFlux": 1500.0, "psfFluxErr": 70.0},
    }
    tok_fink = from_fink_alert(fink_pkt)
    assert tok_fink["n_valid"] == 5
    # Verify exact nJy -> FLUXCAL scaling preserved sign on negative forced source
    assert tok_fink["obs_feats"][0, 0] < 0.0
    assert abs(NJY_TO_FLUXCAL - 10.0 ** (-0.4 * 3.9)) < 1e-12

    antares_flux_locus = {
        "ra": 268.2, "dec": -29.1,
        "properties": {"hostgal_photoz": 0.0, "ebv": 0.65},
        "alerts": [
            {"properties": {"ant_mjd": 60510.0, "ant_passband": "r", "psfFlux": 100.0, "psfFluxErr": 40.0}},
            {"properties": {"ant_mjd": 60515.0, "ant_passband": "i", "psfFlux": 850.0, "psfFluxErr": 45.0}},
            {"properties": {"ant_mjd": 60520.0, "ant_passband": "r", "psfFlux": 2400.0, "psfFluxErr": 50.0}},
        ],
    }
    tok_ant = from_antares_locus(antares_flux_locus)
    assert tok_ant["n_valid"] == 3 and tok_ant["meta"][0] == 1.0  # Galactic

    antares_mag_locus = {
        "ra": 268.2, "dec": -29.1,
        "properties": {"hostgal_photoz": 0.0},
        "timeseries": [
            {"ant_mjd": 60500.0, "ant_passband": "r", "ant_mag": 20.5, "ant_magerr": 0.02},
            {"ant_mjd": 60510.0, "ant_passband": "r", "ant_mag": 20.5, "ant_magerr": 0.02},
            {"ant_mjd": 60515.0, "ant_passband": "r", "ant_mag": 19.2, "ant_magerr": 0.01},
        ],
    }
    tok_ant_m = from_antares_locus(antares_mag_locus)
    assert tok_ant_m["n_valid"] == 3

    # 2. End-to-end 2-member ensemble calibration + Class-99 OOD evaluation + live broker scoring
    rng = np.random.default_rng(123)
    n_cal = 280
    y_cal = np.repeat(np.arange(N_CLASSES_LSST), n_cal // N_CLASSES_LSST)
    # Build separable synthetic logits & 64-D embeddings for ID vs shifted OOD Class-99
    z_cal = rng.normal(0.0, 0.6, size=(n_cal, N_CLASSES_LSST))
    z_cal[np.arange(n_cal), y_cal] += 3.5
    e_cal = rng.normal(0.0, 0.5, size=(n_cal, 64))
    e_cal[:, :N_CLASSES_LSST] += np.eye(N_CLASSES_LSST)[y_cal] * 3.0

    cal = fit_temperature_and_bias(z_cal, y_cal, fit_bias=False, normalize_logits=False)
    p_cal = cal.apply(z_cal)
    maha = fit_mahalanobis_ood(e_cal, y_cal, n_classes=N_CLASSES_LSST)
    conf_q95 = fit_mondrian_conformal(p_cal, y_cal, n_classes=N_CLASSES_LSST, alpha=0.05)

    id_m = maha.score(e_cal)
    e_ood = rng.normal(0.0, 0.5, size=(40, 64)) + 4.5  # strongly OOD Class-99 embeddings
    ood_m = maha.score(e_ood)
    ood_targs = np.array([991] * 10 + [992] * 10 + [993] * 10 + [994] * 10, dtype=np.int64)
    ood_rep = evaluate_class99_ood(
        id_m, ood_m, ood_targs,
        id_jsd=rng.uniform(0.0, 0.02, size=n_cal),
        ood_jsd=rng.uniform(0.15, 0.40, size=40),
        maha_thrs=(maha.threshold_95, maha.threshold_99),
    )
    assert ood_rep["pooled_class99"]["mahalanobis"]["roc_auc"] > 0.99
    assert ood_rep["pooled_class99"]["combined_maha_plus_jsd"]["roc_auc"] > 0.99
    assert "991_muLens-Binary" in ood_rep["by_unseen_class"]

    cls_rep = summarize_lsst_classification(
        p_cal, y_cal, ddf=(np.arange(n_cal) % 4 == 0),
        conformal_q95=conf_q95, maha_scores=id_m, maha_thrs=(maha.threshold_95, maha.threshold_99),
    )
    assert cls_rep["accuracy"] > 0.90 and cls_rep["mondrian_95"]["overall_coverage"] >= 0.93

    # Live ensemble scoring on Fink packet!
    m1 = BinMLv6LSST(d_model=64, n_heads=4, n_layers=2, embed_dim=64)
    m2 = BinMLv6LSST(d_model=64, n_heads=4, n_layers=2, embed_dim=64)
    alert_out = score_lsst_tokenized_ensemble(
        tok_fink, [(m1, cal, maha), (m2, cal, maha)],
        ens_temperature=0.95, conformal_q95=conf_q95,
        ens_maha_thresholds=(1.0, 1.4),
    )
    assert alert_out["top_class"] in CLASS_NAMES_LSST
    assert abs(sum(alert_out["probabilities"].values()) - 1.0) < 1e-3
    assert abs(sum(alert_out["superclass_probabilities"].values()) - 1.0) < 1e-3
    assert alert_out["epistemic_jsd"] >= 0.0
    assert isinstance(alert_out["is_class99_anomaly_candidate"], bool)


def test_breaker6_regressions_causal_mag_units_ties_dupes_priors_and_gpu_prefix():
    from pipeline.lsst.features_lsst import parse_band_array
    from pipeline.lsst.metrics_lsst import (
        _recall_at_fpr_ood,
        apply_bayes_prior_shift,
        fit_lsst_base_calibration,
    )
    from pipeline.v2.calibrate import _softmax_np

    # C1: Intra-split duplicate detection
    with pytest.raises(AssertionError, match="INTRA-SPLIT DUPLICATE"):
        verify_disjoint_splits({"train": [1, 2, 2, 3], "test": [4, 5]})

    # C2: Dual-mode Bayes prior shift beats unshifted calibration on imbalanced data
    rng = np.random.default_rng(99)
    n_vs = 3000
    # Strongly imbalanced val_select (class 12 dominant, class 9 rare)
    y_vs = rng.choice(N_CLASSES_LSST, size=n_vs, p=np.array([0.01, 0.03, 0.01, 0.04, 0.05, 0.02, 0.25, 0.03, 0.06, 0.005, 0.02, 0.05, 0.405, 0.02]))
    p_eff = np.full(N_CLASSES_LSST, 1.0 / N_CLASSES_LSST)
    # Synthetic LogitNorm logits trained under uniform p_eff
    z_raw = rng.normal(0.0, 0.8, size=(n_vs, N_CLASSES_LSST))
    z_raw[np.arange(n_vs), y_vs] += 2.8
    z_ln = (z_raw / np.linalg.norm(z_raw, axis=1, keepdims=True)) / 0.04
    cal_base = fit_lsst_base_calibration(z_ln, y_vs, p_eff, normalize_logits=True)
    pi_pl = PLASTICC_WEIGHTS / PLASTICC_WEIGHTS.sum()
    z_pl = apply_bayes_prior_shift(cal_base.apply_logits(z_ln), p_eff, pi_pl)
    wll_raw = plasticc_weighted_log_loss(_softmax_np(z_ln), y_vs)
    wll_cal = plasticc_weighted_log_loss(_softmax_np(z_pl), y_vs)
    assert wll_cal < wll_raw

    # H1: On-GPU causal prefix truncation recomputes ch1 & band_stats with ZERO future leak
    t = np.linspace(60000.0, 60300.0, 100)
    b = (np.arange(100) % N_BANDS_LSST).astype(np.int8)
    f = np.zeros(100, dtype=np.float64)
    f[5:12] = 25.0   # early detection around t=60015
    f[80:95] = 5000.0  # huge late future explosion around t=60250
    fe = np.full(100, 1.5)
    det = np.abs(f) >= 5.0 * fe
    tok_full = tokenize_lsst_lightcurve(t, b, f, fe, det)
    f_no_future = f.copy()
    f_no_future[80:95] = 0.0
    tok_clean = tokenize_lsst_lightcurve(t, b, f_no_future, fe, det)

    # Force truncation to horizon=20d on both -> MUST match bit-close on visible ch1 & band_stats!
    g1 = torch.Generator().manual_seed(42)
    g2 = torch.Generator().manual_seed(42)
    out1 = apply_lsst_train_augmentations(
        torch.from_numpy(tok_full["obs_feats"][None]), torch.from_numpy(tok_full["times"][None]),
        torch.from_numpy(tok_full["bands"][None]).long(), torch.from_numpy(tok_full["valid"][None]),
        torch.from_numpy(tok_full["meta"][None]), torch.from_numpy(tok_full["band_stats"][None]),
        causal_prefix_prob=1.0, min_horizon_days=20.0, max_horizon_days=20.01,
        photoz_drop_prob=0.0, band_drop_prob=0.0, obs_drop_prob=0.0, time_jitter_days=0.0, generator=g1,
    )
    out2 = apply_lsst_train_augmentations(
        torch.from_numpy(tok_clean["obs_feats"][None]), torch.from_numpy(tok_clean["times"][None]),
        torch.from_numpy(tok_clean["bands"][None]).long(), torch.from_numpy(tok_clean["valid"][None]),
        torch.from_numpy(tok_clean["meta"][None]), torch.from_numpy(tok_clean["band_stats"][None]),
        causal_prefix_prob=1.0, min_horizon_days=20.0, max_horizon_days=20.01,
        photoz_drop_prob=0.0, band_drop_prob=0.0, obs_drop_prob=0.0, time_jitter_days=0.0, generator=g2,
    )
    np.testing.assert_allclose(out1[0].numpy(), out2[0].numpy(), atol=1e-4)
    np.testing.assert_allclose(out1[5].numpy(), out2[5].numpy(), atol=1e-4)

    # H2: Causal magnitude adapters (Zenodo-ML & ANTARES mag) have ZERO future leak!
    tm = np.linspace(60000.0, 60200.0, 40)
    mg = np.full(40, 20.5)
    mg[6:10] = 19.0  # causal trigger around idx 6 (t ~ 60030)
    me = np.full(40, 0.02)
    mg_mut = mg.copy()
    mg_mut[25:] = 14.0  # extreme future brightening
    z_a = tokenize_zenodo_lsst_microlensing_row(tm, mg, me, horizon_days=10.0)
    z_b = tokenize_zenodo_lsst_microlensing_row(tm, mg_mut, me, horizon_days=10.0)
    np.testing.assert_array_equal(z_a["obs_feats"], z_b["obs_feats"])
    np.testing.assert_array_equal(z_a["band_stats"], z_b["band_stats"])

    ant_a = from_antares_locus({"timeseries": [{"ant_mjd": float(ti), "ant_passband": "r", "ant_mag": float(mi), "ant_magerr": 0.02} for ti, mi in zip(tm, mg)]}, horizon_days=10.0)
    ant_b = from_antares_locus({"timeseries": [{"ant_mjd": float(ti), "ant_passband": "r", "ant_mag": float(mi), "ant_magerr": 0.02} for ti, mi in zip(tm, mg_mut)]}, horizon_days=10.0)
    np.testing.assert_array_equal(ant_a["obs_feats"], ant_b["obs_feats"])

    # H3: Mixed psfFlux (nJy) + explicit None + FLUXCAL flux + mag rows in ANTARES & DIA packet
    mixed_locus = {
        "ra": None, "dec": None,
        "properties": {"ant_ra": 268.0, "ant_dec": -29.0, "hostgal_photoz": 0.0},
        "alerts": [
            {"properties": {"ant_mjd": 60500.0, "ant_passband": "r", "psfFlux": 1000.0, "psfFluxErr": 50.0, "detected_bool": None}},
            {"properties": {"ant_mjd": 60501.0, "ant_passband": "r", "psfFlux": None, "psfFluxErr": None, "flux": 27.542287, "flux_err": 1.377114}},
            {"properties": {"ant_mjd": 60502.0, "ant_passband": "g", "ant_mag": 20.0, "ant_magerr": 0.02}},
        ],
    }
    tok_mix = from_antares_locus(mixed_locus)
    assert tok_mix["n_valid"] == 3
    # Row 0 (1000 nJy -> 27.542 FLUXCAL) and Row 1 (27.542 FLUXCAL) MUST have identical ch0!
    assert abs(float(tok_mix["obs_feats"][0, 0]) - float(tok_mix["obs_feats"][1, 0])) < 1e-4
    # detected_bool=None on diaSource must stay detected=1.0
    assert float(tok_mix["obs_feats"][0, 4]) == 1.0

    # H5: Exact FLUXCAL ZP=27.5 scaling & sanitized ~ok entries
    fl_z, fe_z, ok_z = mag_to_lsst_relative_flux(np.array([17.5, 16.5, np.nan]), np.array([0.01, 0.01, 0.01]), baseline_mag=17.5)
    assert ok_z.tolist() == [True, True, False]
    assert abs(fl_z[0]) < 1e-9
    # 1 mag brighter on m0=17.5 (F_base=10,000 FLUXCAL) -> delta_F = (2.511886 - 1)*10,000 = 15,118.86
    assert abs(fl_z[1] - (10.0 ** 0.4 - 1.0) * 10000.0) < 1e-2
    assert fl_z[2] == 0.0 and fe_z[2] == 1.0

    # M1: _select_indices_capped preserves t_trigger even with n=500 > 384 and 400 brighter later points
    t500 = np.linspace(60000.0, 60500.0, 500)
    b500 = np.zeros(500, dtype=np.int8)
    f500 = np.zeros(500)
    f500[1] = 10.0      # exact first detection (t_trigger!)
    f500[100:] = 200.0  # 400 much brighter later detections
    fe500 = np.full(500, 1.5)
    tok500 = tokenize_lsst_lightcurve(t500, b500, f500, fe500, np.abs(f500) >= 5.0 * fe500)
    assert tok500["n_valid"] == MAX_SEQ_LEN_LSST
    assert np.any(np.abs(tok500["times"][:MAX_SEQ_LEN_LSST]) < 1e-5)  # t_trigger pinned!

    # M2: Tie-safe OOD recall, std==0 guard, negative-prob rejection, label=-1 rejection
    y_tie = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    assert _recall_at_fpr_ood(y_tie, np.zeros(10))["fpr<=0.01"] == 0.0
    ood_deg = evaluate_class99_ood(
        np.ones(50), np.zeros(10), np.full(10, 991),
        id_jsd=rng.uniform(0.0, 0.02, size=50), ood_jsd=np.ones(10),
    )
    # Degenerate zero-variance id_maha MUST NOT divide by 1e-6 and swamp perfect JSD (ROC must remain 1.0!)
    assert ood_deg["pooled_class99"]["combined_maha_plus_jsd"]["roc_auc"] == 1.0
    with pytest.raises(ValueError, match="negative"):
        plasticc_weighted_log_loss(np.array([[-0.5] + [0.1] * (N_CLASSES_LSST - 1)]), np.array([0]))
    with pytest.raises(ValueError, match="labels must lie"):
        summarize_lsst_classification(np.full((2, N_CLASSES_LSST), 1.0 / N_CLASSES_LSST), np.array([0, -1]))

    # M3: Float band arrays, NaN ddf_bool, string object_ids
    np.testing.assert_array_equal(parse_band_array(np.array([0.0, 2.0, 5.0, np.nan])), np.array([0, 2, 5, -1], dtype=np.int8))
    m_nan = encode_lsst_metadata(ddf_bool=float("nan"))
    assert np.all(np.isfinite(m_nan)) and m_nan[5] == 0.0
    sh_str = pack_lsst_records_to_shard([dict(tok_mix, label=0, true_target=6, object_id="ANT2026abcd")])
    assert sh_str["object_id"][0] == "ANT2026abcd"

    # L1: n_bands=3 safety & float32 logits under bfloat16 autocast
    m3 = BinMLv6LSST(n_bands=3, d_model=32, n_heads=4, n_layers=1, embed_dim=32)
    lg3 = m3(
        torch.from_numpy(tok_mix["obs_feats"][None]), torch.from_numpy(tok_mix["times"][None]),
        torch.from_numpy(tok_mix["bands"][None]).long(), torch.from_numpy(tok_mix["valid"][None]),
        torch.from_numpy(tok_mix["meta"][None]), torch.from_numpy(tok_mix["band_stats"][None]),
    )
    assert lg3.dtype == torch.float32 and torch.isfinite(lg3).all()


def test_breaker7_regressions_causality_vectorized_gpu_stitching_and_dual_mode_parity():
    import math
    import pandas as pd
    from pipeline.lsst.features_lsst import parse_band_array
    from pipeline.lsst.metrics_lsst import (
        apply_ensemble_prior_mode_probs,
        fit_lsst_base_calibration,
        mix_ensemble_uniform_log_likelihoods,
    )
    from pipeline.v2.calibrate import TempBiasCalibration, fit_mahalanobis_ood

    # C3: Multi-band mag AND mixed flux+mag strict global causality in from_antares_locus
    tm = np.linspace(60000.0, 60200.0, 40)
    r_mag = np.full(40, 20.5)
    r_mag[8:12] = 19.0  # r triggers around MJD 60041
    g_mag_a = np.full(40, 21.0)
    g_mag_b = g_mag_a.copy()
    g_mag_b[30:] = 15.0  # massive future g flare at MJD ~60154 (well past +10d!)

    def _mk_mb_locus(gm):
        ts = []
        for ti, mr, mg in zip(tm, r_mag, gm):
            ts.append({"ant_mjd": float(ti), "ant_passband": "r", "ant_mag": float(mr), "ant_magerr": 0.02})
            ts.append({"ant_mjd": float(ti) + 0.1, "ant_passband": "g", "ant_mag": float(mg), "ant_magerr": 0.02})
        return {"timeseries": ts}

    mb_a = from_antares_locus(_mk_mb_locus(g_mag_a), horizon_days=10.0)
    mb_b = from_antares_locus(_mk_mb_locus(g_mag_b), horizon_days=10.0)
    assert float(mb_a["times"][:mb_a["n_valid"]].max()) <= 10.0 + 1e-4
    np.testing.assert_array_equal(mb_a["obs_feats"], mb_b["obs_feats"])
    np.testing.assert_array_equal(mb_a["band_stats"], mb_b["band_stats"])

    # Mixed flux + mag locus: r flux triggers at MJD 60010, future g mag flare at 60060
    def _mk_mixed(future_g_mag):
        ts = [
            {"ant_mjd": 60000.0, "ant_passband": "r", "flux": 0.2, "flux_err": 1.0, "detected_bool": False},
            {"ant_mjd": 60010.0, "ant_passband": "r", "flux": 40.0, "flux_err": 1.0, "detected_bool": True},
            {"ant_mjd": 60015.0, "ant_passband": "r", "flux": 60.0, "flux_err": 1.0, "detected_bool": True},
            {"ant_mjd": 60002.0, "ant_passband": "g", "ant_mag": 21.0, "ant_magerr": 0.02},
            {"ant_mjd": 60006.0, "ant_passband": "g", "ant_mag": 21.01, "ant_magerr": 0.02},
            {"ant_mjd": 60012.0, "ant_passband": "g", "ant_mag": 20.99, "ant_magerr": 0.02},
            {"ant_mjd": 60060.0, "ant_passband": "g", "ant_mag": float(future_g_mag), "ant_magerr": 0.02},
        ]
        return {"timeseries": ts}

    mx_a = from_antares_locus(_mk_mixed(21.0), horizon_days=10.0)
    mx_b = from_antares_locus(_mk_mixed(14.0), horizon_days=10.0)
    assert float(mx_a["times"][:mx_a["n_valid"]].max()) <= 10.0 + 1e-4
    np.testing.assert_array_equal(mx_a["obs_feats"], mx_b["obs_feats"])
    np.testing.assert_array_equal(mx_a["band_stats"], mx_b["band_stats"])

    # H1 + M1: Vectorized GPU recompute parity on bright flare (flux=1e7), band drop (ch5 dt_any), & obs drop!
    t_br = np.linspace(60000.0, 60100.0, 30)
    b_br = (np.arange(30) % N_BANDS_LSST).astype(np.int8)
    f_br = np.full(30, 5.0)
    f_br[4] = 1e7   # huge bright Galactic flare > 813k FLUXCAL (previously clipped by clamp(-12, 12)!)
    f_br[25] = 5e7  # late bright point to truncate away
    fe_br = np.full(30, 2.0)
    det_br = np.abs(f_br) >= 5.0 * fe_br
    tok_br_full = tokenize_lsst_lightcurve(t_br, b_br, f_br, fe_br, det_br)
    tok_br_cut = tokenize_lsst_lightcurve(t_br, b_br, f_br, fe_br, det_br, horizon_days=30.0)
    g_br = torch.Generator().manual_seed(7)
    o_aug, _, _, v_aug, m_aug, bs_aug = apply_lsst_train_augmentations(
        torch.from_numpy(tok_br_full["obs_feats"][None]),
        torch.from_numpy(tok_br_full["times"][None]),
        torch.from_numpy(tok_br_full["bands"][None]).long(),
        torch.from_numpy(tok_br_full["valid"][None]),
        torch.from_numpy(encode_lsst_metadata(0.5, 0.05, 0.2, 1, 150.0, -20.0)[None]),
        torch.from_numpy(tok_br_full["band_stats"][None]),
        causal_prefix_prob=1.0, min_horizon_days=30.0, max_horizon_days=30.001,
        photoz_drop_prob=0.0, meta_context_drop_prob=1.0, band_drop_prob=0.0, obs_drop_prob=0.0,
        time_jitter_days=0.0, generator=g_br,
    )
    nv = int(tok_br_cut["n_valid"])
    np.testing.assert_allclose(o_aug[0, :nv].numpy(), tok_br_cut["obs_feats"][:nv], atol=2e-3)
    np.testing.assert_allclose(bs_aug[0].numpy(), tok_br_cut["band_stats"], atol=1e-4)
    # C1 meta_context_drop_prob=1.0 must zero photoz_err (col 2) & mwebv/ddf/sin_b/|sin_b| (cols 4..7)
    assert float(m_aug[0, 2]) == 0.0 and torch.all(m_aug[0, 4:8] == 0.0)

    # M1: obs_drop_prob dropping the peak point must update band_stats (no ghost peak leak!)
    o_obs, _, _, v_obs, _, bs_obs = apply_lsst_train_augmentations(
        torch.from_numpy(tok_br_full["obs_feats"][None]),
        torch.from_numpy(tok_br_full["times"][None]),
        torch.from_numpy(tok_br_full["bands"][None]).long(),
        torch.from_numpy(tok_br_full["valid"][None]),
        torch.from_numpy(tok_br_full["meta"][None]),
        torch.from_numpy(tok_br_full["band_stats"][None]),
        causal_prefix_prob=0.0, photoz_drop_prob=0.0, meta_context_drop_prob=0.0,
        band_drop_prob=0.0, obs_drop_prob=0.5, time_jitter_days=0.0,
        generator=torch.Generator().manual_seed(123),
    )
    for bi in range(N_BANDS_LSST):
        mb = v_obs[0].numpy() & (tok_br_full["bands"] == bi)
        if np.any(mb):
            assert abs(float(bs_obs[0, bi * 5 + 2]) - float(o_obs[0, mb, 0].max())) < 1e-4

    # M4: Zero-detection curve uses causal mjd[0] fallback under horizon_days (no future argmax peek!)
    t_nd = np.linspace(60000.0, 60100.0, 20)
    b_nd = np.zeros(20, dtype=np.int8)
    f_nd_a = np.full(20, 1.0)
    f_nd_b = f_nd_a.copy()
    f_nd_b[18] = 4.5  # sub-5-sigma future bump
    fe_nd = np.ones(20)
    tok_nd_a = tokenize_lsst_lightcurve(t_nd, b_nd, f_nd_a, fe_nd, np.zeros(20, dtype=bool), horizon_days=10.0)
    tok_nd_b = tokenize_lsst_lightcurve(t_nd, b_nd, f_nd_b, fe_nd, np.zeros(20, dtype=bool), horizon_days=10.0)
    assert tok_nd_a["n_valid"] == tok_nd_b["n_valid"]
    np.testing.assert_array_equal(tok_nd_a["obs_feats"], tok_nd_b["obs_feats"])

    # M5 & L5: bytes passband decoding, float OID hash parity, OOD class name mapping
    np.testing.assert_array_equal(parse_band_array([b"u", b"lsstr", b"Y"]), np.array([0, 2, 5], dtype=np.int8))
    assert split_object_id(12345.0) == split_object_id(12345) == split_object_id("12345")
    assert map_plasticc_label("muLens-Binary") == (-1, 991)
    assert map_plasticc_label("PISN") == (-1, 994)

    # H3 & H4: Dual-mode ensemble calibration parity (broker_adapter == metrics_lsst) + `+inf` conformal inclusion
    rng = np.random.default_rng(77)
    m1 = BinMLv6LSST(d_model=32, n_heads=4, n_layers=1, embed_dim=32).eval()
    m2 = BinMLv6LSST(d_model=32, n_heads=4, n_layers=1, embed_dim=32).eval()
    p_eff_1 = np.linspace(1.0, 3.0, N_CLASSES_LSST)
    p_eff_1 /= p_eff_1.sum()
    p_eff_2 = np.linspace(3.0, 1.0, N_CLASSES_LSST)
    p_eff_2 /= p_eff_2.sum()
    y_vs = rng.integers(0, N_CLASSES_LSST, size=400)
    z1_vs = rng.normal(0.0, 1.0, size=(400, N_CLASSES_LSST))
    z2_vs = rng.normal(0.0, 1.0, size=(400, N_CLASSES_LSST))
    z1_vs[np.arange(400), y_vs] += 2.2
    z2_vs[np.arange(400), y_vs] += 2.0
    cal1 = fit_lsst_base_calibration(z1_vs, y_vs, p_eff_1, normalize_logits=True)
    cal2 = fit_lsst_base_calibration(z2_vs, y_vs, p_eff_2, normalize_logits=True)
    assert np.any(np.abs(cal1.prior_bias) > 1e-6)  # C2: fit_bias=True active!

    pi_unif = np.full(N_CLASSES_LSST, 1.0 / N_CLASSES_LSST)
    lp_vs, _ = mix_ensemble_uniform_log_likelihoods([z1_vs, z2_vs], [cal1, cal2], [p_eff_1, p_eff_2])
    ens_cal = fit_lsst_base_calibration(lp_vs, y_vs, pi_unif, normalize_logits=False, fit_bias=True)
    maha_dummy = fit_mahalanobis_ood(rng.normal(0, 1, size=(200, 32)), rng.integers(0, N_CLASSES_LSST, size=200), n_classes=N_CLASSES_LSST)

    with torch.no_grad():
        obs_t = torch.from_numpy(mb_a["obs_feats"][None])
        tm_t = torch.from_numpy(mb_a["times"][None])
        bd_t = torch.from_numpy(mb_a["bands"][None]).long()
        vl_t = torch.from_numpy(mb_a["valid"][None])
        mt_t = torch.from_numpy(mb_a["meta"][None])
        bs_t = torch.from_numpy(mb_a["band_stats"][None])
        lg1 = m1(obs_t, tm_t, bd_t, vl_t, mt_t, bs_t).numpy()
        lg2 = m2(obs_t, tm_t, bd_t, vl_t, mt_t, bs_t).numpy()

    sky_prior = np.array([0.002, 0.04, 0.002, 0.05, 0.04, 0.003, 0.25, 0.02, 0.05, 0.0001, 0.015, 0.03, 0.4959, 0.002])
    lp_one, jsd_one = mix_ensemble_uniform_log_likelihoods([lg1, lg2], [cal1, cal2], [p_eff_1, p_eff_2])
    probs_ref_sky = apply_ensemble_prior_mode_probs(lp_one, ens_cal, target_prior=sky_prior)[0]

    # H4: q95 with `+inf` on KN (idx 9) MUST include KN in conformal_set_95!
    q95_inf = np.full(N_CLASSES_LSST, 0.01, dtype=np.float64)
    q95_inf[9] = float("inf")
    broker_out = score_lsst_tokenized_ensemble(
        mb_a,
        [(m1, cal1, maha_dummy), (m2, cal2, maha_dummy)],
        ens_calibrator=ens_cal,
        member_source_priors=[p_eff_1, p_eff_2],
        target_prior=sky_prior,
        conformal_q95=q95_inf,
    )
    probs_broker = np.array([broker_out["probabilities"][c] for c in CLASS_NAMES_LSST])
    np.testing.assert_allclose(probs_broker, probs_ref_sky, atol=2e-5)  # rounded to 5 decimals!
    assert abs(broker_out["epistemic_jsd"] - float(jsd_one[0])) < 2e-5
    assert "KN" in broker_out["conformal_set_95"]

    # Modal helper checks (run when modal is installed, skipped cleanly in minimal CI)
    try:
        import modal  # noqa: F401
        from deploy.modal_train_lsst import (
            _compute_pure_lincc_sky_prior,
            _filter_complete_boundary_oids,
            _fit_finite_mondrian_q95,
            _select_stratified_source_parts,
            calibrate_and_evaluate_lsst_ensemble_arrays,
        )
    except ImportError:
        return

    assert _select_stratified_source_parts(1, 193) == [0]
    assert len(_select_stratified_source_parts(40, 193)) == 40
    assert len(_select_stratified_source_parts(193, 193)) == 193

    # C1: Pure-lincc sky_prior ignores skewed supplement rows!
    y_mix = np.array([12] * 99 + [9] * 1 + [9] * 50)
    is_l = np.array([True] * 100 + [False] * 50)
    p_sky = _compute_pure_lincc_sky_prior(y_mix, is_l, N_CLASSES_LSST)
    assert p_sky[12] > 50.0 * p_sky[9]  # ~99:1, NOT polluted to 2:1!

    # H2: Orphan boundary objects dropped, complete pairs kept!
    b_df = pd.DataFrame({
        "object_id": [100, 100, 200, 300],
        "_part_idx": [4, 5, 10, 10],
        "_is_min": [False, True, True, False],
        "_is_max": [True, False, False, True],
    })
    kept_b, n_orph = _filter_complete_boundary_oids(b_df, processed_parts=[4, 5, 10], total_parts=193)
    assert set(kept_b["object_id"].tolist()) == {100} and n_orph == 2

    # L4: Exact order statistic at n=19 -> finite; n=18 -> superclass fallback!
    p_19 = np.full((300, N_CLASSES_LSST), 0.01)
    y_19 = np.concatenate([np.repeat(np.arange(N_CLASSES_LSST), 21)[:280], np.zeros(20, dtype=np.int64)])
    y_19[y_19 == 9] = 12
    y_19[:19] = 9  # exactly 19 KN samples!
    p_19[np.arange(300), y_19] = 0.85
    p_19 /= p_19.sum(axis=1, keepdims=True)
    q_19, fb_19 = _fit_finite_mondrian_q95(p_19, y_19, alpha=0.05)
    assert "KN" not in fb_19 and math.isfinite(float(q_19[9]))

    # H3: Full CPU end-to-end test of calibrate_and_evaluate_lsst_ensemble_arrays (both PLAsTiCC & Sky!)
    res_ens = calibrate_and_evaluate_lsst_ensemble_arrays(
        member_calibrators=[cal1, cal2],
        member_source_priors=[p_eff_1, p_eff_2],
        vs_raw_logits=[z1_vs, z2_vs],
        vs_labels=y_vs,
        vs_is_lincc=np.ones(400, dtype=bool),
        vc_raw_logits=[z1_vs[:300], z2_vs[:300]],
        vc_labels=y_vs[:300],
        vc_maha_norm=rng.uniform(0.2, 1.2, size=300),
        te_raw_logits=[z1_vs[:200], z2_vs[:200]],
        te_labels=y_vs[:200],
        te_ddf=np.zeros(200, dtype=bool),
        te_is_lincc=np.array([True] * 150 + [False] * 50),
        te_maha_norm=rng.uniform(0.2, 1.2, size=200),
        ood_raw_logits=[rng.normal(0, 1, size=(40, N_CLASSES_LSST)), rng.normal(0, 1, size=(40, N_CLASSES_LSST))],
        ood_true_targets=np.repeat([991, 992, 993, 994], 10),
        ood_maha_norm=rng.uniform(1.5, 3.0, size=40),
    )
    assert "test_summary_plasticc_mode" in res_ens and "test_summary_sky_mode" in res_ens
    assert res_ens["test_summary_plasticc_mode"]["n_events"] == 150  # pure lincc!
    assert res_ens["test_summary_plasticc_mode_all"]["n_events"] == 200  # pooled!
    assert len(res_ens["conformal_q95_sky"]) == N_CLASSES_LSST and all(math.isfinite(x) for x in res_ens["conformal_q95_sky"])
    assert res_ens["ood_class99_summary"]["pooled_class99"]["mahalanobis"]["roc_auc"] > 0.99


