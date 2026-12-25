"""Tests for Sprint C: pipeline/assemble.py fixes + 10-Class BinML v2 (BinMLv6) pipeline."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from pipeline import assemble, photometry
from pipeline.v2.calibrate import (
    conformal_prediction_sets,
    fit_mahalanobis_ood,
    fit_mondrian_conformal,
    fit_temperature_and_bias,
)
from pipeline.v2.classes_v2 import CLASS_NAMES_V2, N_CLASSES_V2
from pipeline.v2.generators_v2 import SurveyConfigV2, bin_event_v6, simulate_event_v2
from pipeline.v2.model_v2 import BAND_BINS_V6, IN_CH_V6, BinMLv6, ModelConfigV6
from pipeline.v2.run_shard_v2 import generate_shard_v2
from pipeline.v2.train_v2 import train_binml_v2


def test_assemble_v1_fixes_audited_bands_and_multistart_pspl_refit():
    # 1. Non-integer audited cadence (12.1-min F146 vs 360-min colour) no longer crashes _band_stride
    photometry.use_band_set("audited")
    try:
        assert assemble._band_stride("F146", "F087") is None
        rng = np.random.default_rng(7)
        ev = assemble.simulate_event("PSPL", rng, assemble.SurveyConfig())
        assert ev is not None
        assert ev.bands["F146"].n_attempted > 8000  # 72d / 12.1m ~= 8569
    finally:
        photometry.use_band_set("trained")

    # 2. Multi-start _pspl_refit_dchi2 absorbs an off-center wide-binary PSPL peak cleanly
    t = np.linspace(0.0, 72.0, 1500)
    t_peak_true = 48.0   # 24 days away from CM t0=24.0 (mimics wide binary s>3, q~0.5)
    tE_true = 6.0
    u0_true = 0.25
    u = np.hypot(u0_true, (t - t_peak_true) / tE_true)
    amp = (u * u + 2.0) / (u * np.sqrt(u * u + 4.0))
    m_base = 20.5
    mag_true = m_base - 2.5 * np.log10(amp)
    sigma = np.full_like(t, 0.01)

    # Misleading CM seed at t0=24.0, tE=12.0 -> multi-start peak seed (used by v2) finds exact PSPL at t=48.0,
    # while default multistart=False keeps v1 paper (ASCOM-D-26-00349) behaviour bit-for-bit reproducible.
    dchi2, max_dev = assemble._pspl_refit_dchi2(
        t, mag_true, sigma, m_base=m_base, f_s=1.0,
        params={"t0": 24.0, "tE": 12.0, "u0": 0.5},
        multistart=True,
    )
    assert max_dev < 0.015, f"Multi-start PSPL refit failed to absorb off-center peak: max_dev={max_dev}"
    assert dchi2 < 50.0


def test_v2_all_ten_classes_and_9ch_uncertainty_binner():
    rng = np.random.default_rng(2027)
    cfg = SurveyConfigV2(m_base_min=19.5, m_base_max=22.5)
    for cls in CLASS_NAMES_V2:
        ev = None
        for _ in range(10):
            ev = simulate_event_v2(cls, rng, cfg)
            if ev is not None:
                break
        assert ev is not None, f"Failed to simulate {cls}"
        assert ev.label in CLASS_NAMES_V2
        feats, pres, cols = bin_event_v6(ev)
        assert pres["F146"] is True
        assert cols.shape == (2,)
        for b, nbins in BAND_BINS_V6.items():
            assert feats[b].shape == (nbins, IN_CH_V6)
            assert np.all(np.isfinite(feats[b]))

    # Filter-wheel displacement drops coincident F146 slots (lower count than undisplaced 8569)
    ev_fw = simulate_event_v2("Flat", np.random.default_rng(5), SurveyConfigV2(m_base_min=19.5, m_base_max=20.0, apply_rmdc_pauses=False))
    assert ev_fw is not None
    assert ev_fw.bands["F146"][0].size < 8400


def test_binml_v6_model_forward_backward_and_prior_season_tokens():
    cfg = ModelConfigV6(d_model=64, n_layers=2, n_heads=4, dim_ff=128, stem_channels=32)
    model = BinMLv6(cfg)
    B = 3
    feats = {b: torch.randn(B, nbins, IN_CH_V6) for b, nbins in BAND_BINS_V6.items()}
    pres = {
        "F146": torch.tensor([True, True, True]),
        "F087": torch.tensor([True, False, True]),
        "F213": torch.tensor([True, True, False]),
    }

    # Season 1 mode (no prior seasons)
    logits, pooled = model(feats, pres, return_pooled=True)
    assert logits.shape == (B, N_CLASSES_V2)
    assert pooled.shape == (B, cfg.d_model)
    loss = model.logit_norm_loss(logits, torch.tensor([0, 4, 9]))
    loss.backward()
    assert torch.isfinite(loss)

    # Season 2+ mode (with 6 prior-season summary tokens + partial mask)
    prior_tok = torch.randn(B, cfg.n_prior_tokens, cfg.prior_feat_dim)
    prior_mask = torch.tensor([
        [True, True, False, False, False, False],
        [True, False, False, False, False, False],
        [False, False, False, False, False, False],
    ])
    logits2 = model(feats, pres, prior_tokens=prior_tok, prior_mask=prior_mask)
    assert logits2.shape == (B, N_CLASSES_V2)
    assert torch.all(torch.isfinite(logits2))


def test_v2_calibration_mahalanobis_ood_and_mondrian_conformal():
    rng = np.random.default_rng(42)
    n, k, d = 600, 6, 32
    y = rng.integers(0, k, size=n)
    # Overconfident miscalibrated logits (too high temperature & class shift)
    logits = rng.normal(0.0, 0.8, size=(n, k))
    logits[np.arange(n), y] += 3.5
    logits[:, 0] += 1.5  # systematic prior bias

    cal = fit_temperature_and_bias(logits, y)
    assert cal.nll_after <= cal.nll_before
    assert cal.ece_after <= cal.ece_before + 1e-3

    # Mahalanobis OOD separates far-away OOD embeddings from tight Gaussian clusters
    centers = rng.normal(0.0, 4.0, size=(k, d))
    emb_id = centers[y] + rng.normal(0.0, 0.5, size=(n, d))
    emb_ood = rng.normal(12.0, 1.0, size=(40, d))
    maha = fit_mahalanobis_ood(emb_id, y, n_classes=k)
    assert float(np.median(maha.score(emb_ood))) > maha.threshold_99 * 5.0

    # Mondrian Split Conformal achieves >= 95% empirical coverage on calibration data
    probs = cal.apply(logits)
    q95 = fit_mondrian_conformal(probs, y, n_classes=k, alpha=0.05)
    sets = conformal_prediction_sets(probs, q95)
    cov = np.mean([int(yi) in s for yi, s in zip(y, sets)])
    assert cov >= 0.94


def test_v2_shard_generation_and_training_end_to_end(tmp_path):
    shard_path = str(tmp_path / "shard_0000.npz")
    stats = generate_shard_v2(shard_id=0, n_events=30, out_path=shard_path, workers=1, base_seed=101)
    assert stats["n_events"] == 30

    ckpt_path = str(tmp_path / "binml_v2_test.pt")
    tiny_cfg = ModelConfigV6(d_model=32, n_layers=1, n_heads=4, dim_ff=64, stem_channels=16)
    res = train_binml_v2(
        shard_paths=[shard_path],
        out_path=ckpt_path,
        epochs=2,
        batch_size=10,
        device_str="cpu",
        cfg=tiny_cfg,
        seed=7,
    )
    assert res["n_train"] + res["n_val"] == 30
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt["class_names"] == CLASS_NAMES_V2
    assert "calibration" in ckpt and "mahalanobis_ood" in ckpt and "conformal_q95" in ckpt


def test_v2_literature_physics_invariants():
    """Verify exact Lee+2009 ESPL, 9000K flare Planck contrast & dt=0 continuity, Keplerian + bounded EBs,
    Mandel-Agol grazing transits, 100% filter-wheel slot replacement, 66-s SNR & band depth ordering,
    sys_floor E[z^2]==1, shared BEB blending, and strict causal flare-only prefix relabelling."""
    from dataclasses import replace as _dc_replace
    from pipeline.generators import espl_magnification as exact_espl
    from pipeline.photometry import photometric_sigma
    from pipeline.v2.generators_v2 import (
        ROMAN_BANDS_V22,
        _audited_band_grid,
        _band_snr_limit_mag,
        _espl_magnification,
        _eval_class_delta,
        _flare_blackbody_ratios,
        _flare_flux_delta,
        _observe_v2,
        _transit_flux_delta,
    )

    # 1. Exact Lee+2009 / Yoo+2004 ESPL parity across Johnson+2020 FFP rho range [0.05, 5.0]
    for rho in (0.05, 0.5, 2.5, 5.0):
        us = np.linspace(0.01, max(3.0 * rho, 1.5), 100)
        np.testing.assert_allclose(_espl_magnification(us, 0.0, 1.0, 0.0, rho), exact_espl(us, 0.0, 1.0, 0.0, rho), rtol=1e-6)

    # 2. 9000 K flare blackbody contrast AND exact dt=0 continuity (zero post-peak jump!)
    r = _flare_blackbody_ratios(3300.0, 9000.0)
    assert 2.5 < r["F087"] < 3.4 and r["F146"] == 1.0 and 0.55 < r["F213"] < 0.70
    for b in ("F087", "F146", "F213"):
        tt_fl = np.array([-1e-7, 0.0, 1e-7])
        fl = _flare_flux_delta(
            tt_fl, np.array([0.0]), np.array([0.5]), np.array([0.01]), np.array([0.04]), np.array([0.16]),
            ROMAN_BANDS_V22[b].wavelength_um, 3300.0, 10000.0, 6500.0,
        )
        assert abs(fl[2] - fl[1]) < 1e-4 and abs(fl[1] - fl[0]) < 1e-4, f"Discontinuity at dt=0 in {b}: {fl}"

    # 3. Audited 66-s F146 SNR anchor (~110 at 21.2) AND F146 strictly deeper than F087 & F213 at ALL bkg_mult
    snr_212 = 1.0857 / float(photometric_sigma(ROMAN_BANDS_V22["F146"], np.array([21.2]))[0])
    assert 98.0 < snr_212 < 120.0
    for mult in (0.5, 1.0, 5.0, 10.0):
        d146 = _band_snr_limit_mag(_dc_replace(ROMAN_BANDS_V22["F146"], background_e2=ROMAN_BANDS_V22["F146"].background_e2 * mult))
        d087 = _band_snr_limit_mag(_dc_replace(ROMAN_BANDS_V22["F087"], background_e2=max(ROMAN_BANDS_V22["F087"].background_e2 * mult, 900.0)))
        d213 = _band_snr_limit_mag(_dc_replace(ROMAN_BANDS_V22["F213"], background_e2=ROMAN_BANDS_V22["F213"].background_e2 * mult))
        assert d146 > d087 + 0.4 and d146 > d213 + 1.4, f"Depth ordering failed at mult={mult}: {d146}, {d087}, {d213}"

    # 4. _observe_v2 injects sys_floor_mag scatter so E[z^2] == 1.0 even on bright m=17.5 stars!
    rng_obs = np.random.default_rng(42)
    m_bright = np.full(8000, 17.5)
    u_b, mo_b, me_b = _observe_v2(ROMAN_BANDS_V22["F146"], m_bright, rng_obs)
    ez2 = float(np.mean(((mo_b[u_b] - m_bright[u_b]) / me_b[u_b]) ** 2))
    assert 0.92 < ez2 < 1.08, f"Bright-star E[z^2] drifted from 1.0: {ez2}"

    # 5. 100.0% exact filter-wheel slot replacement on F146 across 50 random seeds (zero misses!)
    for sd in range(50):
        grid_fw = _audited_band_grid(np.random.default_rng(sd), SurveyConfigV2(apply_filter_wheel_displacement=True, apply_rmdc_pauses=False))
        col_all = np.sort(np.concatenate([grid_fw["F087"], grid_fw["F213"]]))
        dt146 = ROMAN_BANDS_V22["F146"].cadence_minutes / 1440.0
        idx = np.clip(np.searchsorted(grid_fw["F146"], col_all), 0, grid_fw["F146"].size - 1)
        prev = np.maximum(idx - 1, 0)
        dmin = np.minimum(np.abs(grid_fw["F146"][idx] - col_all), np.abs(grid_fw["F146"][prev] - col_all))
        assert float(dmin.min()) >= 0.99 * dt146, f"Simultaneous colour/F146 slot on seed {sd}: min_dt={dmin.min()}"

    # 6. Keplerian EclipsingBinary width + exact physical luminosity bounds (0% >100% eclipses!) + quadrature baseline
    rng = np.random.default_rng(77)
    t_dense = {"F146": np.linspace(0, 72, 2000), "F087": np.linspace(0, 72, 200), "F213": np.linspace(0, 72, 200)}
    long_ebs = []
    for _ in range(150):
        d, p, _ = _eval_class_delta("EclipsingBinary", t_dense, rng, 72.0, teff_k=5200.0)
        assert p["d1"] <= p["k_rad"] ** 2 + 1e-9 and p["d2"] <= p["k_rad"] ** 2 + 1e-9
        assert float(np.max(d["F146"])) >= -0.02, f"Contact-EB quadrature depressed below baseline: {np.max(d['F146'])}"
        if p["period"] > 10.0:
            long_ebs.append(p["w_phase"] * p["period"])
    assert len(long_ebs) >= 5 and max(long_ebs) < 0.85, f"Detached EB eclipse sigma too wide: {long_ebs}"

    # 7. Quadratic Mandel-Agol transit: grazing (b=0.95) is shallower/V-shaped vs central (b=0.0)
    tt = np.linspace(-0.2, 0.2, 401)
    tr_cen = _transit_flux_delta(tt, 5.0, 0.0, 0.14, 0.01, b_imp=0.0, u1=0.21, u2=0.22)
    tr_grz = _transit_flux_delta(tt, 5.0, 0.0, 0.14, 0.01, b_imp=0.95, u1=0.21, u2=0.22)
    assert tr_cen.min() < -0.0105 and abs(tr_grz.min()) < abs(tr_cen.min())

    # 8. Shared bulge blending permits diluted Blended Eclipsing Binaries (f_s < 0.25)
    eb_fs = []
    for _ in range(80):
        ev_eb = simulate_event_v2("EclipsingBinary", rng, SurveyConfigV2(m_base_min=18.5, m_base_max=22.0))
        if ev_eb is not None:
            eb_fs.append(ev_eb.params["f_s_ref"])
    assert any(fs < 0.25 for fs in eb_fs), "Expected diluted BEBs with f_s < 0.25 under shared blending prior"

    # 9. Strictly causal StellarFlare: NEVER labelled StellarFlare if earliest flare is > t_cut + 0.15d!
    rng_fl = np.random.default_rng(999)
    for _ in range(200):
        tc = float(rng_fl.uniform(8.0, 40.0))
        ev_fl = simulate_event_v2("StellarFlare", rng_fl, SurveyConfigV2(m_base_min=18.5, m_base_max=21.5), t_cut_days=tc)
        if ev_fl is not None and ev_fl.label == "StellarFlare":
            assert ev_fl.params["t_peak"] <= tc + 0.15, f"Causal flare leak: t_peak={ev_fl.params['t_peak']} > t_cut={tc}"

    # 10. Strictly causal prefix truncation: no epochs after t_cut_days survive
    ev = simulate_event_v2("PSPL", np.random.default_rng(19), SurveyConfigV2(m_base_min=19.5, m_base_max=20.5), t_cut_days=14.0)
    assert ev is not None
    for b, (t, _, _) in ev.bands.items():
        if t.size:
            assert float(t.max()) <= 14.0 + 1e-9


def test_local_ssd_trainer_4way_split_resume_logitnorm_cal_and_masked_carry(tmp_path):
    """Verify 4-way zero-leakage split, resume, LogitNorm unit calibration, 0% t_cut ConvStem invariance,
    stationary keep_prob in (0, 1], and MPS bf16 compatibility when available."""
    import json
    import subprocess
    import sys
    from pathlib import Path
    import binml
    import broker
    import pipeline.v2 as pv2

    assert binml.__version__ == "1.0.0"
    release = (Path(__file__).resolve().parents[1] / "deploy/lightsail-streaming.yml").read_text()
    assert f"image: roman-binml:v{broker.__version__}\n" in release
    assert pv2.__version__.startswith("2.2.")

    # 1. Verify L-BFGS-B unit-norm LogitNorm calibration converges cleanly below old e^-3 floor
    rng = np.random.default_rng(11)
    y = rng.integers(0, 6, size=1000)
    z = rng.normal(0, 0.1, size=(1000, 6))
    z[np.arange(1000), y] += 0.5
    z = z / np.linalg.norm(z, axis=1, keepdims=True) * 0.5
    cal_ln = fit_temperature_and_bias(z, y, normalize_logits=True, init_temperature=0.04)
    assert cal_ln.temperature < 0.045 and cal_ln.nll_after <= cal_ln.nll_before

    # 2. Verify ConvStemV6 per-timestep LayerNorm has EXACT 0.0% t_cut distortion on early tokens
    #    AND empty-bin masking does NOT corrupt brightened dm_max!
    model_small = BinMLv6(ModelConfigV6(d_model=16, n_layers=1, n_heads=4, dim_ff=32, stem_channels=16))
    model_small.eval()
    stem = model_small.stems["F146"]
    torch.manual_seed(0)
    x_full = torch.randn(2, IN_CH_V6, 64)
    x_full[:, 4, :] = 1.0
    x_trunc = x_full.clone()
    x_trunc[:, :, 32:] = 0.0  # simulate t_cut at half-window
    with torch.no_grad():
        y_full, v_full = stem(x_full, return_valid=True)
        y_trunc, v_trunc = stem(x_trunc, return_valid=True)
    # Early tokens [0:4] (outside conv receptive field of boundary 32) must match to float precision!
    assert torch.allclose(y_full[:, :, :4], y_trunc[:, :, :4], atol=1e-5)
    assert bool(v_full.all()) and bool(v_trunc[:, :8].all()) and not bool(v_trunc[:, 8:].any())

    # 3. Verify stationary keep_prob in (0, 1] and shard metadata
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    for sid in range(4):
        p = str(shard_dir / f"binml_v2_shard_{sid:04d}.npz")
        generate_shard_v2(shard_id=sid, n_events=20, out_path=p, workers=1, base_seed=500)
        with np.load(p) as sd_npz:
            kp = sd_npz["keep_prob"]
            assert float(kp.min()) > 0.0 and float(kp.max()) <= 1.0 + 1e-6
            assert sd_npz["prop_counts"].shape == (10,) and sd_npz["seen_joint"].shape == (10, 10)

    # 4. End-to-end 4-way split (train/val_select/val_cal/test) + resume
    out_dir = tmp_path / "run_s1"
    trainer = Path(__file__).resolve().parents[1] / "scripts" / "train_v2_local_ssd.py"
    use_mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    dev_flag = "mps" if use_mps else "cpu"
    prec_flag = "bf16" if use_mps else "fp32"

    base_cmd = [
        sys.executable, str(trainer),
        "--shard-dir", str(shard_dir),
        "--out-dir", str(out_dir),
        "--val-shards", "1", "--cal-shards", "1", "--test-shards", "1", "--shards-per-chunk", "1",
        "--batch-size", "10", "--device", dev_flag, "--precision", prec_flag,
        "--d-model", "32", "--n-layers", "1", "--stem-channels", "16", "--seed", "3",
    ]
    subprocess.run(base_cmd + ["--epochs", "1"], check=True)
    assert (out_dir / "latest_resume.pt").is_file()
    subprocess.run(base_cmd + ["--epochs", "2", "--resume"], check=True)

    summary = json.loads((out_dir / "binml_v22_s3_summary.json").read_text())
    assert summary["split"]["n_train_shards"] == 1
    assert summary["split"]["n_val_select_shards"] == 1
    assert summary["split"]["n_val_cal_shards"] == 1
    assert summary["split"]["n_test_shards"] == 1
    assert summary["val_calibration"]["normalize_logits"] is True
    ckpt_saved = torch.load(out_dir / "binml_v22_s3.pt", map_location="cpu", weights_only=False)
    assert len(ckpt_saved["history"]) == 2
    assert ckpt_saved["conformal_q95"].dtype == np.float64
    assert 0.0 <= summary["test_metrics"]["mondrian_95_coverage"] <= 1.0
    assert "hierarchical" in summary["test_metrics"]
    assert "level0_flat_vs_active_roc_auc" in summary["test_metrics"]["hierarchical"]


def test_stress_test_cascade_and_probability_exact_merge(tmp_path):
    """Verify exact additive merge equivalence for 3.6M-scale stress test, cascade & probability audit."""
    from scripts.stress_test_v2 import (
        empty_accumulator,
        load_v2_checkpoint,
        merge_accumulators,
        save_stress_test_plot,
        score_shard_into_acc,
        summarize_accumulator,
    )

    shard_p = str(tmp_path / "st_shard.npz")
    generate_shard_v2(shard_id=9, n_events=40, out_path=shard_p, workers=1, base_seed=321)
    ckpt_p = str(tmp_path / "st_ckpt.pt")
    train_binml_v2(
        [shard_p],
        out_path=ckpt_p,
        epochs=1,
        batch_size=10,
        device_str="cpu",
        cfg=ModelConfigV6(d_model=16, n_layers=1, n_heads=4, dim_ff=32, stem_channels=16),
    )

    model, cal, maha, q95, _ = load_v2_checkpoint(ckpt_p, torch.device("cpu"))
    with np.load(shard_p) as d:
        full = {k: d[k] for k in ("F146", "F087", "F213", "present", "label", "true_class", "m_base", "f_s_ref", "t_cut", "keep_prob")}
    p1 = {k: v[:17] for k, v in full.items()}
    p2 = {k: v[17:] for k, v in full.items()}

    acc_f, acc_1, acc_2 = empty_accumulator(), empty_accumulator(), empty_accumulator()
    score_shard_into_acc(acc_f, model, cal, maha, q95, full, torch.device("cpu"), batch_size=16)
    score_shard_into_acc(acc_1, model, cal, maha, q95, p1, torch.device("cpu"), batch_size=16)
    score_shard_into_acc(acc_2, model, cal, maha, q95, p2, torch.device("cpu"), batch_size=16)

    sf = summarize_accumulator(acc_f)
    sm = summarize_accumulator(merge_accumulators([acc_1, acc_2]))
    sf["n_shards"] = sm["n_shards"] = 0
    assert sf == sm
    assert 0.0 <= sf["probability_and_uncertainty"]["brier_score"] <= 2.0
    assert "stage2_transit_vs_diluted_beb_active_fs_lt_025" in sf["cascade_evaluation"]
    assert "tail_hits" in sf
    png = save_stress_test_plot(sf, tmp_path / "diag.png")
    assert (tmp_path / "diag.png").stat().st_size > 10000


def test_breaker3_statistical_edge_cases_aurc_ties_sky_shift_and_saturation():
    """Ruthless mathematical verification of ALL Breaker #3 fixes against exact analytical truth."""
    from scripts.stress_test_v2 import (
        ROMAN_SKY_PRIOR,
        _N_RC_BINS,
        _N_ROC_BINS,
        _RC_LOGIT_MAX,
        _RC_LOGIT_MIN,
        _ROC_LOGIT_MAX,
        _ROC_LOGIT_MIN,
        _bin_scalar,
        _logsumexp,
        _risk_coverage_from_hist,
        _roc_pr_from_hist,
        empty_accumulator,
        summarize_accumulator,
    )
    from scripts.train_v2_local_ssd import _binary_roc_pr_auc

    # 1. Tie-aware _binary_roc_pr_auc matches exact Mann-Whitney / AP under all tie orderings!
    for y_tied in (
        np.array([1, 1, 1, 0, 0, 0]),
        np.array([0, 0, 0, 1, 1, 1]),
        np.array([1, 0, 1, 0, 1, 0]),
    ):
        roc, ap = _binary_roc_pr_auc(np.ones_like(y_tied, dtype=np.float64), y_tied)
        assert abs(roc - 0.5) < 1e-12, f"Tied ROC-AUC biased: {roc}"
        assert abs(ap - 0.5) < 1e-12, f"Tied AP biased: {ap}"

    # 2. Exact analytical AURC & acc_at_coverage:
    #    (a) All samples in a single bin with 5% error -> AURC MUST equal exact 0.05 (not 0.0!)
    rc_c = np.zeros(_N_RC_BINS, dtype=np.int64)
    rc_e = np.zeros(_N_RC_BINS, dtype=np.int64)
    rc_c[-1] = 10000
    rc_e[-1] = 500
    out_single = _risk_coverage_from_hist(rc_c, rc_e)
    assert abs(out_single["aurc"] - 0.05) < 1e-6
    assert out_single["acc_at_coverage"]["cov=70%"] == 0.95

    #    (b) Calibrated LogitNorm (T=0.04) where >90% have p_max >= 0.999 -> matches exact sample-sorted AURC!
    rng = np.random.default_rng(1234)
    n_mc = 40000
    z_mc = rng.normal(0.0, 4.0, size=(n_mc, 10))
    y_mc = rng.integers(0, 10, size=n_mc)
    # Strong LogitNorm margins up to +32
    margins = rng.exponential(scale=12.0, size=n_mc)
    z_mc[np.arange(n_mc), y_mc] = np.max(z_mc, axis=1) + margins
    # Inject ~3% hard misclassifications mostly at lower margins
    err_mask = rng.random(n_mc) < (0.35 / (1.0 + np.exp(0.45 * (margins - 4.0))))
    y_mc[err_mask] = (y_mc[err_mask] + 1) % 10
    preds_mc = z_mc.argmax(axis=1)
    is_err = (preds_mc != y_mc).astype(np.int64)
    z_oth = z_mc.copy()
    z_oth[np.arange(n_mc), preds_mc] = -np.inf
    conf_l = z_mc[np.arange(n_mc), preds_mc] - _logsumexp(z_oth, axis=1)

    # Exact sample-sorted reference AURC
    ord_ex = np.argsort(-conf_l, kind="mergesort")
    cum_err_ex = np.cumsum(is_err[ord_ex])
    exact_aurc = float(np.mean(cum_err_ex / np.arange(1, n_mc + 1)))

    h_c = np.zeros(_N_RC_BINS, dtype=np.int64)
    h_e = np.zeros(_N_RC_BINS, dtype=np.int64)
    rb_c = _bin_scalar(conf_l, _RC_LOGIT_MIN, _RC_LOGIT_MAX, _N_RC_BINS)
    np.add.at(h_c, rb_c, 1)
    np.add.at(h_e, rb_c, is_err)
    hist_rc = _risk_coverage_from_hist(h_c, h_e)
    assert abs(hist_rc["aurc"] - exact_aurc) < 1e-4, f"AURC drift: {hist_rc['aurc']} vs {exact_aurc}"
    # Verify acc@70% > acc@90% > acc@99% (no [0.999, 1.0] flatline!)
    assert hist_rc["acc_at_coverage"]["cov=70%"] >= hist_rc["acc_at_coverage"]["cov=90%"] > hist_rc["acc_at_coverage"]["cov=99%"]

    # 3. Stage-0 recall_at_fixed_flat_fpr<=0.0001 does NOT collapse under LogitNorm logits up to +32!
    n_pos, n_neg = 90000, 20000
    l_pos = rng.normal(24.0, 6.0, size=n_pos)
    l_neg = np.concatenate([rng.normal(-12.0, 5.0, size=n_neg - 30), rng.uniform(15.0, 22.0, size=30)])
    hp = np.zeros(_N_ROC_BINS, dtype=np.int64)
    hn = np.zeros(_N_ROC_BINS, dtype=np.int64)
    np.add.at(hp, _bin_scalar(l_pos, _ROC_LOGIT_MIN, _ROC_LOGIT_MAX, _N_ROC_BINS), 1)
    np.add.at(hn, _bin_scalar(l_neg, _ROC_LOGIT_MIN, _ROC_LOGIT_MAX, _N_ROC_BINS), 1)
    roc_s, pr_s, rec_fpr = _roc_pr_from_hist(hp, hn)
    assert roc_s > 0.998 and pr_s > 0.999
    assert rec_fpr["fpr<=0.0001"] > 0.50, f"LogitNorm fpr<=1e-4 collapsed: {rec_fpr}"

    # 4. Exact Roman sky-prior row marginals in summarize_accumulator even under 4x shard class imbalance!
    acc = empty_accumulator()
    acc["n_shards"] = 1
    acc["n_events"] = 10000
    # Deliberately imbalanced class counts (e.g. Transit 2000, PSPL 500)
    imbal = np.array([1000, 500, 800, 1100, 2000, 900, 700, 1200, 800, 1000], dtype=np.int64)
    for c in range(10):
        acc["cm_sky_counts"][c, c] = int(imbal[c] * 0.9)
        acc["cm_sky_counts"][c, 0] += int(imbal[c] - acc["cm_sky_counts"][c, c])
    summ = summarize_accumulator(acc)
    sky_pc = summ["roman_bulge_sky_prior_96pct_flat"]["per_class"]
    for c, cname in enumerate(CLASS_NAMES_V2):
        expected_sup = round(10000.0 * float(ROMAN_SKY_PRIOR[c]), 1)
        assert abs(sky_pc[cname]["support"] - expected_sup) <= 0.11, f"Sky prior mismatch on {cname}: {sky_pc[cname]['support']} vs {expected_sup}"


def test_ensemble_stress_test_m1_parity_and_m2_epistemic_jsd(tmp_path):
    """Verify M=1 ensemble equals single-model scoring bit-for-bit, and M=2 produces exact additive JSD."""
    from scripts.stress_test_v2 import (
        empty_accumulator,
        load_v2_checkpoint,
        merge_accumulators,
        score_shard_ensemble_into_acc,
        score_shard_into_acc,
        summarize_accumulator,
    )

    shard_p = str(tmp_path / "ens_shard.npz")
    generate_shard_v2(shard_id=12, n_events=30, out_path=shard_p, workers=1, base_seed=654)
    ck1, ck2 = str(tmp_path / "m1.pt"), str(tmp_path / "m2.pt")
    cfg = ModelConfigV6(d_model=16, n_layers=1, n_heads=4, dim_ff=32, stem_channels=16)
    train_binml_v2([shard_p], out_path=ck1, epochs=1, batch_size=10, device_str="cpu", cfg=cfg, seed=1)
    train_binml_v2([shard_p], out_path=ck2, epochs=1, batch_size=10, device_str="cpu", cfg=cfg, seed=2)

    m1, c1, mh1, q1, _ = load_v2_checkpoint(ck1, torch.device("cpu"))
    m2, c2, mh2, q2, _ = load_v2_checkpoint(ck2, torch.device("cpu"))
    with np.load(shard_p) as d:
        full = {k: d[k] for k in ("F146", "F087", "F213", "present", "label", "true_class", "m_base", "f_s_ref", "t_cut", "keep_prob")}

    # M=1 ensemble MUST match single-model score_shard_into_acc identically!
    a_single, a_ens1, a_dup = empty_accumulator(), empty_accumulator(), empty_accumulator()
    score_shard_into_acc(a_single, m1, c1, mh1, q1, full, torch.device("cpu"), batch_size=16)
    score_shard_ensemble_into_acc(a_ens1, [(m1, c1, mh1)], q1, full, torch.device("cpu"), batch_size=16)
    assert summarize_accumulator(a_single) == summarize_accumulator(a_ens1)
    # Identical 2-member ensemble MUST have exact JSD == 0.0!
    score_shard_ensemble_into_acc(a_dup, [(m1, c1, mh1), (m1, c1, mh1)], q1, full, torch.device("cpu"), batch_size=16)
    assert summarize_accumulator(a_dup)["probability_and_uncertainty"]["epistemic_jsd_mean"] == 0.0

    # M=2 ensemble MUST be strictly additive under shard split/merge & yield positive epistemic JSD!
    p1 = {k: v[:13] for k, v in full.items()}
    p2 = {k: v[13:] for k, v in full.items()}
    q_avg = 0.5 * (q1 + q2)
    a_e2, a_p1, a_p2 = empty_accumulator(), empty_accumulator(), empty_accumulator()
    score_shard_ensemble_into_acc(a_e2, [(m1, c1, mh1), (m2, c2, mh2)], q_avg, full, torch.device("cpu"), batch_size=16)
    score_shard_ensemble_into_acc(a_p1, [(m1, c1, mh1), (m2, c2, mh2)], q_avg, p1, torch.device("cpu"), batch_size=16)
    score_shard_ensemble_into_acc(a_p2, [(m1, c1, mh1), (m2, c2, mh2)], q_avg, p2, torch.device("cpu"), batch_size=16)
    s_e2 = summarize_accumulator(a_e2)
    s_mg = summarize_accumulator(merge_accumulators([a_p1, a_p2]))
    s_e2["n_shards"] = s_mg["n_shards"] = 0
    assert s_e2 == s_mg
    assert s_e2["probability_and_uncertainty"]["epistemic_jsd_mean"] > 0.0

    # Breaker #5 regression checks: _logsumexp all-(-inf) safety & post-ensemble T_ens sharpening!
    from scripts.stress_test_v2 import _logsumexp, fit_ensemble_temperature
    arr_inf = np.array([[-np.inf, -np.inf], [-1.0, -2.0]], dtype=np.float64)
    lse_out = _logsumexp(arr_inf, axis=1)
    assert not np.any(np.isnan(lse_out)) and np.isneginf(lse_out[0])
    # Underconfident log-probs (true generative probs sharpened by 0.45) -> T_ens recovers ~0.45 & lowers NLL!
    rng_t = np.random.default_rng(99)
    z_true = rng_t.normal(0.0, 1.8, size=(3000, 10))
    p_true = np.exp(z_true - _logsumexp(z_true, axis=1)[:, None])
    cdf = np.cumsum(p_true, axis=1)
    u = rng_t.random(3000)[:, None]
    y_t = np.argmax(u < cdf, axis=1).astype(np.int64)
    z_under = (z_true - _logsumexp(z_true, axis=1)[:, None]) * 0.45
    t_fit = fit_ensemble_temperature(z_under, y_t)
    assert 0.35 < t_fit < 0.55, f"Unexpected T_ens on underconfident mixture: {t_fit}"
    nll_before = float(np.mean(_logsumexp(z_under, axis=1) - z_under[np.arange(3000), y_t]))
    z_after = z_under / t_fit
    nll_after = float(np.mean(_logsumexp(z_after, axis=1) - z_after[np.arange(3000), y_t]))
    assert nll_after < nll_before - 0.05




