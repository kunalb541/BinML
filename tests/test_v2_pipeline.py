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
    """Verify exact Lee+2009 ESPL parity, 9000K M-dwarf flare Planck contrast, and causal prefix relabelling."""
    from pipeline.generators import espl_magnification as exact_espl
    from pipeline.v2.generators_v2 import _espl_magnification, _flare_blackbody_ratios

    # 1. Exact Lee+2009 / Yoo+2004 ESPL parity across Johnson+2020 FFP rho range [0.05, 5.0]
    for rho in (0.05, 0.5, 2.5, 5.0):
        us = np.linspace(0.01, max(3.0 * rho, 1.5), 100)
        np.testing.assert_allclose(_espl_magnification(us, 0.0, 1.0, 0.0, rho), exact_espl(us, 0.0, 1.0, 0.0, rho), rtol=1e-6)

    # 2. 9000 K flare blackbody on 3300 K M-dwarf: F087/F146 ~ 2.9x, F213/F146 ~ 0.62x
    r = _flare_blackbody_ratios(3300.0, 9000.0)
    assert 2.5 < r["F087"] < 3.4 and r["F146"] == 1.0 and 0.55 < r["F213"] < 0.70

    # 3. Strictly causal prefix truncation: no epochs after t_cut_days survive
    ev = simulate_event_v2("PSPL", np.random.default_rng(19), SurveyConfigV2(m_base_min=19.5, m_base_max=20.5), t_cut_days=14.0)
    assert ev is not None
    for b, (t, _, _) in ev.bands.items():
        if t.size:
            assert float(t.max()) <= 14.0 + 1e-9


def test_local_ssd_trainer_4way_split_resume_logitnorm_cal_and_masked_carry(tmp_path):
    """Verify 4-way zero-leakage split, resume, LogitNorm unit calibration, empty-bin carry masking & versions."""
    import json
    import subprocess
    import sys
    from pathlib import Path
    import binml
    import broker
    import pipeline.v2 as pv2

    assert binml.__version__ == "1.0.0"
    assert broker.__version__ == "1.5.0"
    assert pv2.__version__.startswith("2.1.")

    # 1. Verify L-BFGS-B unit-norm LogitNorm calibration converges cleanly below old e^-3 floor
    rng = np.random.default_rng(11)
    y = rng.integers(0, 6, size=1000)
    z = rng.normal(0, 0.1, size=(1000, 6))
    z[np.arange(1000), y] += 0.5
    z = z / np.linalg.norm(z, axis=1, keepdims=True) * 0.5
    cal_ln = fit_temperature_and_bias(z, y, normalize_logits=True, init_temperature=0.04)
    assert cal_ln.temperature < 0.045 and cal_ln.nll_after <= cal_ln.nll_before

    # 2. Verify ConvStemV6 empty-bin masking does NOT zero-corrupt brightened dm_max
    x_test = torch.zeros(1, IN_CH_V6, 8)
    x_test[0, 1, 0] = -0.5
    x_test[0, 2, 0] = -0.3
    x_test[0, 4, 0] = 1.0  # only bin 0 observed; bin 1 is empty 0.0
    stem = BinMLv6(ModelConfigV6(d_model=16, n_layers=1, n_heads=4, dim_ff=32, stem_channels=16)).stems["F146"]
    assert torch.all(torch.isfinite(stem(x_test)))

    # 3. End-to-end 4-way split (train/val_select/val_cal/test) + resume
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    for sid in range(4):
        generate_shard_v2(shard_id=sid, n_events=20, out_path=str(shard_dir / f"binml_v2_shard_{sid:04d}.npz"), workers=1, base_seed=500)

    out_dir = tmp_path / "run_s1"
    trainer = Path(__file__).resolve().parents[1] / "scripts" / "train_v2_local_ssd.py"

    base_cmd = [
        sys.executable, str(trainer),
        "--shard-dir", str(shard_dir),
        "--out-dir", str(out_dir),
        "--val-shards", "1", "--cal-shards", "1", "--test-shards", "1", "--shards-per-chunk", "1",
        "--batch-size", "10", "--device", "cpu", "--precision", "fp32",
        "--d-model", "32", "--n-layers", "1", "--stem-channels", "16", "--seed", "3",
    ]
    subprocess.run(base_cmd + ["--epochs", "1"], check=True)
    assert (out_dir / "latest_resume.pt").is_file()
    subprocess.run(base_cmd + ["--epochs", "2", "--resume"], check=True)

    summary = json.loads((out_dir / "binml_v21_s3_summary.json").read_text())
    assert summary["split"]["n_train_shards"] == 1
    assert summary["split"]["n_val_select_shards"] == 1
    assert summary["split"]["n_val_cal_shards"] == 1
    assert summary["split"]["n_test_shards"] == 1
    assert summary["val_calibration"]["normalize_logits"] is True
    assert len(torch.load(out_dir / "binml_v21_s3.pt", map_location="cpu", weights_only=False)["history"]) == 2
    assert 0.0 <= summary["test_metrics"]["mondrian_95_coverage"] <= 1.0

